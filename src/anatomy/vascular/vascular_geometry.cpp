// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/vascular/vascular_common.h"

#include "core/parallel_for.h"

namespace bs::anatomy::vascular_detail {

namespace {

/// Deterministic phase angle in [0, 2*pi) derived purely from vessel endpoints (1T == 8T invariant).
inline float deterministic_vessel_phase(const V3& p0, const V3& p1) noexcept {
  auto q = [](float v) -> uint32_t {
    return static_cast<uint32_t>(static_cast<int32_t>(std::lround(v * 200.0f)));
  };
  uint32_t h = 2166136261u;
  auto mix = [&](uint32_t x) {
    h ^= x;
    h *= 16777619u;
  };
  mix(q(p0.x)); mix(q(p0.y)); mix(q(p0.z));
  mix(q(p1.x)); mix(q(p1.y)); mix(q(p1.z));
  h ^= (h >> 16);
  h *= 0x7feb352du;
  h ^= (h >> 15);
  return (static_cast<float>(h & 0x00FFFFFFu) / static_cast<float>(0x01000000u)) * (2.0f * kPi);
}

/// Computes well-conditioned initial unit normal orthogonal to unit tangent `t`.
inline V3 initial_ortho_axis(const V3& t) noexcept {
  const float ax = std::fabs(t.x);
  const float ay = std::fabs(t.y);
  const float az = std::fabs(t.z);
  V3 ref{0.0f, 0.0f, 1.0f};
  if (ax <= ay && ax <= az) {
    ref = {1.0f, 0.0f, 0.0f};
  } else if (ay <= az) {
    ref = {0.0f, 1.0f, 0.0f};
  }
  return norm3(cross3(ref, t));
}

/// Computes C1-smooth, twist-free Wang et al. (2008) double-reflection Rotation-Minimizing Frames
/// `(U, V, T)` along `path`, preserving exact right-handedness `U x V = T` (`T x U = V`) with
/// closed-loop holonomy distribution when start and end coincide.
void compute_rmf_frames(
    const std::vector<V3>& path,
    std::vector<V3>& tang_out,
    std::vector<V3>& u_out,
    std::vector<V3>& v_out) {
  const size_t n = path.size();
  tang_out.resize(n);
  u_out.resize(n);
  v_out.resize(n);
  if (n < 2u) {
    if (n == 1u) {
      tang_out[0] = {0.0f, 1.0f, 0.0f};
      u_out[0] = {1.0f, 0.0f, 0.0f};
      v_out[0] = {0.0f, 0.0f, 1.0f};
    }
    return;
  }

  for (size_t i = 0; i < n; ++i) {
    V3 d{};
    if (i == 0u) {
      d = path[1] - path[0];
    } else if (i + 1u == n) {
      d = path[n - 1u] - path[n - 2u];
    } else {
      d = path[i + 1u] - path[i - 1u];
      if (len3(d) < 1e-7f) d = path[i + 1u] - path[i];
      if (len3(d) < 1e-7f) d = path[i] - path[i - 1u];
    }
    if (len3(d) < 1e-7f) {
      tang_out[i] = (i > 0u) ? tang_out[i - 1u] : V3{0.0f, 1.0f, 0.0f};
    } else {
      tang_out[i] = norm3(d);
    }
  }
  // Backfill any degenerate leading tangent from first valid forward tangent.
  if (len3(path[1] - path[0]) < 1e-7f) {
    for (size_t i = 1u; i < n; ++i) {
      if (len3(path[i] - path[0]) >= 1e-7f) {
        tang_out[0] = norm3(path[i] - path[0]);
        break;
      }
    }
  }

  u_out[0] = initial_ortho_axis(tang_out[0]);
  v_out[0] = norm3(cross3(tang_out[0], u_out[0]));

  for (size_t i = 1u; i < n; ++i) {
    const V3& t_prev = tang_out[i - 1u];
    const V3& t_curr = tang_out[i];
    const V3& u_prev = u_out[i - 1u];
    const V3 v1 = path[i] - path[i - 1u];
    const float c1 = dot3(v1, v1);
    V3 u_curr{};
    if (c1 > 1e-12f) {
      const float inv_c1 = 2.0f / c1;
      const V3 r_l = u_prev - v1 * (inv_c1 * dot3(v1, u_prev));
      const V3 t_l = t_prev - v1 * (inv_c1 * dot3(v1, t_prev));
      const V3 v2 = t_curr - t_l;
      const float c2 = dot3(v2, v2);
      u_curr = (c2 > 1e-12f) ? (r_l - v2 * ((2.0f / c2) * dot3(v2, r_l))) : r_l;
    } else {
      // Minimal Rodrigues transport fallback when consecutive centerline points coincide.
      const V3 rot_ax = cross3(t_prev, t_curr);
      const float sin_a = len3(rot_ax);
      if (sin_a > 1e-5f) {
        const V3 k = rot_ax * (1.0f / sin_a);
        const float cos_a = std::clamp(dot3(t_prev, t_curr), -1.0f, 1.0f);
        u_curr = u_prev * cos_a + cross3(k, u_prev) * sin_a + k * (dot3(k, u_prev) * (1.0f - cos_a));
      } else {
        u_curr = u_prev;
      }
    }
    u_curr = u_curr - t_curr * dot3(u_curr, t_curr);
    if (len3(u_curr) < 1e-5f) {
      u_curr = initial_ortho_axis(t_curr);
    } else {
      u_curr = norm3(u_curr);
    }
    u_out[i] = u_curr;
    v_out[i] = norm3(cross3(t_curr, u_curr));
  }

  // Smoothly close holonomy twist on closed vascular loops (e.g. peripatellar genicular arches).
  if (n >= 5u && len3(path.front() - path.back()) < 1e-4f) {
    const V3 u_end_proj = norm3(u_out.back() - tang_out.front() * dot3(u_out.back(), tang_out.front()));
    const float cos_d = std::clamp(dot3(u_end_proj, u_out.front()), -1.0f, 1.0f);
    const float sin_d = dot3(u_end_proj, v_out.front());
    const float holonomy = std::atan2(sin_d, cos_d);
    if (std::fabs(holonomy) > 1e-4f) {
      const float inv_nm1 = 1.0f / static_cast<float>(n - 1u);
      for (size_t i = 1u; i < n; ++i) {
        const float ang = -holonomy * (static_cast<float>(i) * inv_nm1);
        const float ca = std::cos(ang);
        const float sa = std::sin(ang);
        const V3 u_rot = norm3(u_out[i] * ca + v_out[i] * sa);
        u_out[i] = u_rot;
        v_out[i] = norm3(cross3(tang_out[i], u_rot));
      }
    }
  }
}

struct BuiltVesselSubmesh {
  std::vector<V3> pts;
  std::vector<V3> nrm;
  std::vector<uint32_t> tris;
  std::vector<uint8_t> ao_v;
  std::vector<uint8_t> ja_v;
  std::vector<uint8_t> jb_v;
  std::vector<float> wa_v;
  size_t pushes = 0u;
  bool valid = false;
};

struct VesselSweepJob {
  VascularMeshAccum* acc = nullptr;
  std::vector<CtrlPt> ctrl;
  int rings = 0;
  int segs = 0;
  ClearanceMode clr_mode = ClearanceMode::OutsideBones;
  const BoneSpatialHash* bh = nullptr;
  const CranialVaultEnvelope* vault = nullptr;
  bool pin_start = true;
  bool pin_end = false;
  uint8_t base_ao = 228u;
  bool is_artery = false;
};

struct VascularSweepBatch {
  double age_years = 23.0;
  VascularMeshAccum* acc_art = nullptr;
  VascularMeshAccum* acc_vein = nullptr;
  size_t* out_pushes = nullptr;
  std::vector<VesselSweepJob> jobs;
};

thread_local VascularSweepBatch* g_vascular_batch = nullptr;

/// Pure, thread-safe single-vessel C1 Catmull-Rom + 90y arterial tortuosity + bone clearance +
/// bifurcation smoothing + RMF double-reflection tube builder with precomputed smooth normals.
BuiltVesselSubmesh build_vascular_submesh(const VesselSweepJob& job, double age_years) {
  BuiltVesselSubmesh out{};
  const auto& ctrl = job.ctrl;
  const int rings = job.rings;
  const int segs = job.segs;
  if (ctrl.size() < 2u || rings < 3 || segs < 5) return out;

  const int nseg = static_cast<int>(ctrl.size()) - 1;
  std::vector<V3> path(static_cast<size_t>(rings));
  std::vector<float> rad(static_cast<size_t>(rings));
  std::vector<uint8_t> ja(static_cast<size_t>(rings));
  std::vector<uint8_t> jb(static_cast<size_t>(rings));
  std::vector<float> wa(static_cast<size_t>(rings));

  for (int i = 0; i < rings; ++i) {
    const float u = (static_cast<float>(i) / static_cast<float>(rings - 1)) * static_cast<float>(nseg);
    const int s = std::min(nseg - 1, static_cast<int>(std::floor(u)));
    const float t = u - static_cast<float>(s);
    const auto& c0 = ctrl[static_cast<size_t>(std::max(0, s - 1))];
    const auto& c1 = ctrl[static_cast<size_t>(s)];
    const auto& c2 = ctrl[static_cast<size_t>(std::min(nseg, s + 1))];
    const auto& c3 = ctrl[static_cast<size_t>(std::min(nseg, s + 2))];
    const float t2 = t * t;
    const float t3 = t2 * t;
    path[static_cast<size_t>(i)] = {
        0.5f * ((2.0f * c1.p.x) + (-c0.p.x + c2.p.x) * t +
                (2.0f * c0.p.x - 5.0f * c1.p.x + 4.0f * c2.p.x - c3.p.x) * t2 +
                (-c0.p.x + 3.0f * c1.p.x - 3.0f * c2.p.x + c3.p.x) * t3),
        0.5f * ((2.0f * c1.p.y) + (-c0.p.y + c2.p.y) * t +
                (2.0f * c0.p.y - 5.0f * c1.p.y + 4.0f * c2.p.y - c3.p.y) * t2 +
                (-c0.p.y + 3.0f * c1.p.y - 3.0f * c2.p.y + c3.p.y) * t3),
        0.5f * ((2.0f * c1.p.z) + (-c0.p.z + c2.p.z) * t +
                (2.0f * c0.p.z - 5.0f * c1.p.z + 4.0f * c2.p.z - c3.p.z) * t2 +
                (-c0.p.z + 3.0f * c1.p.z - 3.0f * c2.p.z + c3.p.z) * t3),
    };
    rad[static_cast<size_t>(i)] = std::max(0.00035f, c1.r * (1.0f - t) + c2.r * t);
    if (c1.ja == c2.ja && c1.jb == c2.jb) {
      ja[static_cast<size_t>(i)] = c1.ja;
      jb[static_cast<size_t>(i)] = c1.jb;
      wa[static_cast<size_t>(i)] = c1.wa * (1.0f - t) + c2.wa * t;
    } else {
      ja[static_cast<size_t>(i)] = c1.ja;
      jb[static_cast<size_t>(i)] = c2.ja;
      wa[static_cast<size_t>(i)] = 1.0f - smoothstep01(t);
    }
  }

  // Smooth bifurcation ostial collar fillet at pinned proximal roots + gentle interior radius filtering.
  if (rings >= 6) {
    if (job.pin_start) {
      for (int i = 0; i < rings; ++i) {
        const float u = static_cast<float>(i) / static_cast<float>(rings - 1);
        const float ostial_flare = 1.0f + 0.08f * std::exp(-u * 10.0f);
        rad[static_cast<size_t>(i)] *= ostial_flare;
      }
    }
    std::vector<float> r_sm = rad;
    for (int i = 1; i + 1 < rings; ++i) {
      r_sm[static_cast<size_t>(i)] =
          0.15f * rad[static_cast<size_t>(i - 1)] +
          0.70f * rad[static_cast<size_t>(i)] +
          0.15f * rad[static_cast<size_t>(i + 1)];
    }
    rad.swap(r_sm);
  }

  // Clean 90y mild arterial tortuosity calibration (strictly 0.0 at age <= 45y so 22y Hannah is untouched).
  const float age_f = static_cast<float>(std::clamp(age_years, 18.0, 95.0));
  const float tort_age = (age_f > 45.0f) ? smoothstep01((age_f - 45.0f) / 45.0f) : 0.0f;
  if (tort_age > 0.0f && job.is_artery && job.clr_mode == ClearanceMode::OutsideBones && rings >= 8) {
    std::vector<float> arc(static_cast<size_t>(rings), 0.0f);
    float mean_r = 0.0f;
    for (int i = 0; i < rings; ++i) {
      mean_r += rad[static_cast<size_t>(i)];
      if (i > 0) {
        arc[static_cast<size_t>(i)] =
            arc[static_cast<size_t>(i - 1)] + len3(path[static_cast<size_t>(i)] - path[static_cast<size_t>(i - 1)]);
      }
    }
    const float arc_len = arc.back();
    mean_r /= static_cast<float>(rings);
    // Apply mild longitudinal elastin-loss tortuosity only on macroscopic arterial segments (>= 4.5 cm).
    if (arc_len >= 0.045f) {
      std::vector<V3> t0, u0, v0;
      compute_rmf_frames(path, t0, u0, v0);
      const float phase = deterministic_vessel_phase(ctrl.front().p, ctrl.back().p);
      const float cycles = std::clamp(arc_len / 0.085f, 1.0f, 3.5f);
      const float amp = tort_age * std::min(0.0018f, std::min(arc_len * 0.012f, mean_r * 0.42f));
      const float inv_len = 1.0f / arc_len;
      for (int i = 1; i + 1 < rings; ++i) {
        const float sf = arc[static_cast<size_t>(i)] * inv_len;
        const float s_env = std::sin(kPi * sf);
        const float env = s_env * s_env;  // C1 zero value & zero slope at both pinned endpoints
        const float ang = 2.0f * kPi * cycles * sf + phase;
        const float du = amp * env * std::sin(ang);
        const float dv = 0.55f * amp * env * std::cos(ang + 0.37f * phase);
        path[static_cast<size_t>(i)] = path[static_cast<size_t>(i)] + u0[static_cast<size_t>(i)] * du +
                                       v0[static_cast<size_t>(i)] * dv;
      }
    }
  }

  // Bone clearance or endocranial inner-table containment on centerline (keeps endpoints pinned for junctions).
  if (job.clr_mode == ClearanceMode::OutsideBones && job.bh && !job.bh->samples.empty()) {
    const int i0 = job.pin_start ? 1 : 0;
    const int i1 = job.pin_end ? (rings - 1) : rings;
    for (int pass = 0; pass < 4; ++pass) {
      for (int i = i0; i < i1; ++i) {
        BoneSpatialHash::Sample bs{};
        float bd = 0.0f;
        const float req = rad[static_cast<size_t>(i)] + 0.0020f;
        if (job.bh->nearest(path[static_cast<size_t>(i)], req + 0.016f, bs, bd)) {
          const float sd = dot3(path[static_cast<size_t>(i)] - bs.pos, bs.norm);
          if (sd < req && bd < req + 0.010f) {
            const float push = std::min(0.014f, (req - sd) * 0.85f);
            path[static_cast<size_t>(i)] = path[static_cast<size_t>(i)] + bs.norm * push;
            ++out.pushes;
          }
        }
      }
      if (pass < 3 && rings >= 5) {
        std::vector<V3> tmp = path;
        for (int i = 1; i + 1 < rings; ++i) {
          tmp[static_cast<size_t>(i)] =
              path[static_cast<size_t>(i)] * 0.64f +
              (path[static_cast<size_t>(i - 1)] + path[static_cast<size_t>(i + 1)]) * 0.18f;
        }
        path.swap(tmp);
      }
    }
  } else if (job.clr_mode == ClearanceMode::InsideCranialVault && job.vault && job.vault->valid) {
    for (int i = 0; i < rings; ++i) {
      const V3 d = path[static_cast<size_t>(i)] - job.vault->ctr;
      const float r = len3(d);
      if (r < 0.010f) continue;
      const V3 dir = d * (1.0f / r);
      const float lim = std::max(0.032f, job.vault->sample_inner_r(dir) - rad[static_cast<size_t>(i)] - 0.0018f);
      if (r > lim) {
        path[static_cast<size_t>(i)] = job.vault->ctr + dir * lim;
        ++out.pushes;
      }
    }
  }

  // Smooth double-reflection Rotation-Minimizing Frames (zero twist kinks at sharp arterial/venous bends).
  std::vector<V3> tang, u_ax, v_ax;
  compute_rmf_frames(path, tang, u_ax, v_ax);

  const size_t nv = static_cast<size_t>(rings * segs) + 2u;
  out.pts.reserve(nv);
  out.ao_v.reserve(nv);
  out.ja_v.reserve(nv);
  out.jb_v.reserve(nv);
  out.wa_v.reserve(nv);

  // Precompute unit circle offsets once per vessel.
  std::vector<float> cos_tbl(static_cast<size_t>(segs));
  std::vector<float> sin_tbl(static_cast<size_t>(segs));
  for (int s = 0; s < segs; ++s) {
    const float a = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(segs);
    cos_tbl[static_cast<size_t>(s)] = std::cos(a);
    sin_tbl[static_cast<size_t>(s)] = std::sin(a);
  }

  for (int i = 0; i < rings; ++i) {
    const size_t iu = static_cast<size_t>(i);
    const float ri = rad[iu];
    const float t_end = static_cast<float>(i) / static_cast<float>(rings - 1);
    const uint8_t ring_ao = static_cast<uint8_t>(std::clamp(
        static_cast<float>(job.base_ao) - 14.0f * std::exp(-t_end * 9.0f), 175.0f, 242.0f));
    const V3& pi_ctr = path[iu];
    const V3& ui = u_ax[iu];
    const V3& vi = v_ax[iu];
    for (int s = 0; s < segs; ++s) {
      const float cs = cos_tbl[static_cast<size_t>(s)];
      const float sn = sin_tbl[static_cast<size_t>(s)];
      out.pts.push_back(pi_ctr + (ui * cs + vi * sn) * ri);
      out.ao_v.push_back(ring_ao);
      out.ja_v.push_back(ja[iu]);
      out.jb_v.push_back(jb[iu]);
      out.wa_v.push_back(wa[iu]);
    }
  }

  const V3& t0 = tang.front();
  const V3& t1 = tang.back();
  const uint32_t c0 = static_cast<uint32_t>(out.pts.size());
  out.pts.push_back(path.front() - t0 * (rad.front() * 0.52f));
  out.ao_v.push_back(static_cast<uint8_t>(std::max<int>(160, static_cast<int>(job.base_ao) - 20)));
  out.ja_v.push_back(ja.front());
  out.jb_v.push_back(jb.front());
  out.wa_v.push_back(wa.front());

  const uint32_t c1 = static_cast<uint32_t>(out.pts.size());
  out.pts.push_back(path.back() + t1 * (rad.back() * 0.52f));
  out.ao_v.push_back(job.base_ao);
  out.ja_v.push_back(ja.back());
  out.jb_v.push_back(jb.back());
  out.wa_v.push_back(wa.back());

  out.tris.reserve(static_cast<size_t>((rings - 1) * segs * 6 + segs * 6));
  for (int i = 0; i + 1 < rings; ++i) {
    const uint32_t rA = static_cast<uint32_t>(i * segs);
    const uint32_t rB = static_cast<uint32_t>((i + 1) * segs);
    for (int s = 0; s < segs; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % segs);
      out.tris.push_back(rA + static_cast<uint32_t>(s));
      out.tris.push_back(rA + sn);
      out.tris.push_back(rB + sn);
      out.tris.push_back(rA + static_cast<uint32_t>(s));
      out.tris.push_back(rB + sn);
      out.tris.push_back(rB + static_cast<uint32_t>(s));
    }
  }
  const uint32_t last_r = static_cast<uint32_t>((rings - 1) * segs);
  for (int s = 0; s < segs; ++s) {
    const uint32_t sn = static_cast<uint32_t>((s + 1) % segs);
    out.tris.push_back(c0);
    out.tris.push_back(sn);
    out.tris.push_back(static_cast<uint32_t>(s));
    out.tris.push_back(c1);
    out.tris.push_back(last_r + static_cast<uint32_t>(s));
    out.tris.push_back(last_r + sn);
  }

  // Smooth area-weighted outward vertex normals computed inside each parallel vessel task.
  out.nrm.assign(nv, {0.0f, 0.0f, 0.0f});
  for (size_t i = 0; i + 2u < out.tris.size(); i += 3u) {
    const uint32_t a = out.tris[i];
    const uint32_t b = out.tris[i + 1u];
    const uint32_t c = out.tris[i + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    const V3 cr = cross3(out.pts[b] - out.pts[a], out.pts[c] - out.pts[a]);
    out.nrm[a] = out.nrm[a] + cr;
    out.nrm[b] = out.nrm[b] + cr;
    out.nrm[c] = out.nrm[c] + cr;
  }
  for (size_t i = 0; i < nv; ++i) {
    out.nrm[i] = norm3(out.nrm[i]);
  }
  out.valid = (nv >= 3u && out.tris.size() >= 3u);
  return out;
}

void scatter_built_submeshes(
    VascularMeshAccum* target,
    const std::vector<VesselSweepJob>& jobs,
    const std::vector<BuiltVesselSubmesh>& built) {
  if (!target) return;
  const size_t n_jobs = jobs.size();
  std::vector<size_t> v_off(n_jobs, 0u);
  std::vector<size_t> i_off(n_jobs, 0u);
  const size_t base_v = target->mesh.positions.size() / 3u;
  const size_t base_i = target->mesh.indices.size();
  size_t add_v = 0u;
  size_t add_i = 0u;
  for (size_t j = 0; j < n_jobs; ++j) {
    if (jobs[j].acc != target || !built[j].valid) continue;
    v_off[j] = base_v + add_v;
    i_off[j] = base_i + add_i;
    add_v += built[j].pts.size();
    add_i += built[j].tris.size();
  }
  if (add_v == 0u || add_i == 0u) return;

  const size_t new_v = base_v + add_v;
  const size_t new_i = base_i + add_i;
  auto& m = target->mesh;
  m.positions.resize(new_v * 3u);
  m.normals.resize(new_v * 3u);
  m.vertex_ao.resize(new_v);
  m.vertex_material.resize(new_v);
  m.vertex_joint_id.resize(new_v);
  m.vertex_joint_id_b.resize(new_v);
  m.vertex_joint_w_a.resize(new_v);
  m.indices.resize(new_i);

  const uint8_t mat_u8 = static_cast<uint8_t>(m.material);
  for (size_t j = 0; j < n_jobs; ++j) {
    if (jobs[j].acc != target || !built[j].valid) continue;
    const auto& sub = built[j];
    const size_t vo = v_off[j];
    const size_t io = i_off[j];
    const size_t nv = sub.pts.size();
    for (size_t k = 0; k < nv; ++k) {
      const size_t dst = vo + k;
      m.positions[dst * 3u + 0u] = sub.pts[k].x;
      m.positions[dst * 3u + 1u] = sub.pts[k].y;
      m.positions[dst * 3u + 2u] = sub.pts[k].z;
      m.normals[dst * 3u + 0u] = sub.nrm[k].x;
      m.normals[dst * 3u + 1u] = sub.nrm[k].y;
      m.normals[dst * 3u + 2u] = sub.nrm[k].z;
      m.vertex_ao[dst] = sub.ao_v[k];
      m.vertex_material[dst] = mat_u8;
      m.vertex_joint_id[dst] = sub.ja_v[k];
      m.vertex_joint_id_b[dst] = sub.jb_v[k];
      m.vertex_joint_w_a[dst] = sub.wa_v[k];
    }
    const uint32_t v_base_u32 = static_cast<uint32_t>(vo);
    const size_t ni = sub.tris.size();
    for (size_t k = 0; k < ni; ++k) {
      m.indices[io + k] = v_base_u32 + sub.tris[k];
    }
  }
}

}  // namespace

void begin_vascular_sweep_batch(
    double age_years,
    VascularMeshAccum* acc_art,
    VascularMeshAccum* acc_vein,
    size_t* out_pushes) {
  delete g_vascular_batch;
  g_vascular_batch = new VascularSweepBatch{};
  g_vascular_batch->age_years = age_years;
  g_vascular_batch->acc_art = acc_art;
  g_vascular_batch->acc_vein = acc_vein;
  g_vascular_batch->out_pushes = out_pushes;
  g_vascular_batch->jobs.reserve(192u);
}

void flush_and_end_vascular_sweep_batch() {
  VascularSweepBatch* batch = g_vascular_batch;
  g_vascular_batch = nullptr;
  if (!batch) return;
  const size_t n_jobs = batch->jobs.size();
  if (n_jobs > 0u) {
    std::vector<BuiltVesselSubmesh> built(n_jobs);
    const double age_years = batch->age_years;
    bs::parallel_for(0u, n_jobs, [&](size_t j) {
      built[j] = build_vascular_submesh(batch->jobs[j], age_years);
    });
    if (batch->out_pushes) {
      size_t total_pushes = 0u;
      for (size_t j = 0; j < n_jobs; ++j) total_pushes += built[j].pushes;
      *(batch->out_pushes) += total_pushes;
    }
    scatter_built_submeshes(batch->acc_art, batch->jobs, built);
    scatter_built_submeshes(batch->acc_vein, batch->jobs, built);
  }
  delete batch;
}

void abort_vascular_sweep_batch() {
  delete g_vascular_batch;
  g_vascular_batch = nullptr;
}

bool is_cortical_skeleton_part(const ProceduralBoneMesh& pt) {
  if (pt.positions.empty()) return false;
  if (pt.name.rfind("Organ_", 0) == 0 || pt.name.rfind("Muscles_", 0) == 0 ||
      pt.name.rfind("Ligaments_", 0) == 0 || pt.name.rfind("Nerves_", 0) == 0 ||
      pt.name.rfind("Vascular_", 0) == 0 || pt.name.rfind("Lymph_", 0) == 0 ||
      pt.name.rfind("Fascia_", 0) == 0 || pt.name.rfind("Adipose_", 0) == 0) {
    return false;
  }
  return pt.material == BoneMaterialKind::CorticalBone ||
         pt.material == BoneMaterialKind::CostalCartilage ||
         pt.material == BoneMaterialKind::IntervertebralDisc ||
         pt.material == BoneMaterialKind::PubicSymphysis;
}

bool is_skull_vault_bone(const std::string& nm) {
  return nm == "Head" || nm == "FrontalBone" || nm == "OccipitalBone" ||
         nm.rfind("Parietal_", 0) == 0 || nm.rfind("Temporal_", 0) == 0 ||
         nm == "SphenoidBone" || nm == "EthmoidBone" || nm == "VomerBone" ||
         nm.rfind("Malleus_", 0) == 0 || nm.rfind("Incus_", 0) == 0 || nm.rfind("Stapes_", 0) == 0 ||
         nm.rfind("Palatine_", 0) == 0 || nm.rfind("Lacrimal_", 0) == 0;
}

bool is_cervical_vertebra(const std::string& nm) {
  return nm.size() == 2u && nm[0] == 'C' && nm[1] >= '1' && nm[1] <= '7';
}

void BoneSpatialHash::build(const ProceduralSkeleton& skel) {
  samples.clear();
  bins.clear();
  struct PartSpan {
    size_t part_idx = 0u;
    size_t step = 1u;
    size_t offset = 0u;
    size_t count = 0u;
  };
  std::vector<PartSpan> spans;
  spans.reserve(skel.parts.size());
  size_t total = 0u;
  for (size_t pi = 0; pi < skel.parts.size(); ++pi) {
    const auto& pt = skel.parts[pi];
    if (!is_cortical_skeleton_part(pt)) continue;
    const size_t nv = pt.positions.size() / 3u;
    if (nv == 0u) continue;
    const size_t step = (nv > 8000u) ? 3u : ((nv > 3000u) ? 2u : 1u);
    const size_t cnt = (nv + step - 1u) / step;
    spans.push_back({pi, step, total, cnt});
    total += cnt;
  }
  if (total == 0u) return;

  samples.resize(total);
  std::vector<int64_t> keys(total);
  const float inv_cell = 1.0f / cell;

  bs::parallel_for(0u, spans.size(), [&](size_t si) {
    const PartSpan& sp = spans[si];
    const auto& pt = skel.parts[sp.part_idx];
    const size_t nv = pt.positions.size() / 3u;
    const bool has_n = (pt.normals.size() == nv * 3u);
    const uint16_t p16 = static_cast<uint16_t>(sp.part_idx);
    size_t dst = sp.offset;
    for (size_t i = 0; i < nv; i += sp.step) {
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      const V3 n = has_n
                       ? norm3({pt.normals[i * 3u], pt.normals[i * 3u + 1u], pt.normals[i * 3u + 2u]})
                       : V3{0.0f, 0.0f, 1.0f};
      samples[dst] = {p, n, p16};
      const int ix = static_cast<int>(std::floor(p.x * inv_cell));
      const int iy = static_cast<int>(std::floor(p.y * inv_cell));
      const int iz = static_cast<int>(std::floor(p.z * inv_cell));
      keys[dst] = key(ix, iy, iz);
      ++dst;
    }
  });

  if (total >= 8192u && bs::default_num_threads() > 1u) {
    constexpr size_t kShards = 8u;
    std::array<std::unordered_map<int64_t, std::vector<uint32_t>>, kShards> shards;
    bs::parallel_for(0u, kShards, [&](size_t sh) {
      auto& local = shards[sh];
      local.max_load_factor(0.5f);
      local.reserve(total / (kShards * 4u) + 64u);
      for (size_t id = 0; id < total; ++id) {
        const int64_t k = keys[id];
        const size_t s = static_cast<size_t>((static_cast<uint64_t>(k) * 11400714819323198485ULL) >> 61);
        if (s == sh) local[k].push_back(static_cast<uint32_t>(id));
      }
    });
    size_t unique_cells = 0u;
    for (size_t sh = 0; sh < kShards; ++sh) unique_cells += shards[sh].size();
    bins.max_load_factor(0.5f);
    bins.reserve(unique_cells + 32u);
    for (size_t sh = 0; sh < kShards; ++sh) {
      for (auto& kv : shards[sh]) {
        bins.emplace(kv.first, std::move(kv.second));
      }
    }
  } else {
    bins.max_load_factor(0.5f);
    bins.reserve(total / 2u + 128u);
    for (size_t id = 0; id < total; ++id) {
      bins[keys[id]].push_back(static_cast<uint32_t>(id));
    }
  }
}

bool BoneSpatialHash::nearest(const V3& q, float max_d, Sample& out_s, float& out_d) const {
  if (bins.empty()) return false;
  const float inv_cell = 1.0f / cell;
  const int ix = static_cast<int>(std::floor(q.x * inv_cell));
  const int iy = static_cast<int>(std::floor(q.y * inv_cell));
  const int iz = static_cast<int>(std::floor(q.z * inv_cell));
  const float r_pad = max_d + 1e-5f;
  const int dx0 = std::max(-1, static_cast<int>(std::floor((q.x - r_pad) * inv_cell)) - ix);
  const int dx1 = std::min(1, static_cast<int>(std::floor((q.x + r_pad) * inv_cell)) - ix);
  const int dy0 = std::max(-1, static_cast<int>(std::floor((q.y - r_pad) * inv_cell)) - iy);
  const int dy1 = std::min(1, static_cast<int>(std::floor((q.y + r_pad) * inv_cell)) - iy);
  const int dz0 = std::max(-1, static_cast<int>(std::floor((q.z - r_pad) * inv_cell)) - iz);
  const int dz1 = std::min(1, static_cast<int>(std::floor((q.z + r_pad) * inv_cell)) - iz);

  float best_d2 = max_d * max_d;
  bool found = false;
  for (int dx = dx0; dx <= dx1; ++dx) {
    for (int dy = dy0; dy <= dy1; ++dy) {
      for (int dz = dz0; dz <= dz1; ++dz) {
        const auto it = bins.find(key(ix + dx, iy + dy, iz + dz));
        if (it == bins.end()) continue;
        for (uint32_t id : it->second) {
          const auto& s = samples[id];
          const V3 df = q - s.pos;
          const float d2 = dot3(df, df);
          if (d2 < best_d2) {
            best_d2 = d2;
            out_s = s;
            found = true;
          }
        }
      }
    }
  }
  if (found) out_d = std::sqrt(best_d2);
  return found;
}

void CranialVaultEnvelope::build(const ProceduralSkeleton& skel) {
  const ProceduralBoneMesh* head = nullptr;
  for (const auto& pt : skel.parts) {
    if (pt.name == "Head" && !pt.positions.empty()) {
      head = &pt;
      break;
    }
  }
  if (!head) return;
  const size_t nv = head->positions.size() / 3u;
  if (nv == 0u) return;

  V3 bmin{1e9f, 1e9f, 1e9f}, bmax{-1e9f, -1e9f, -1e9f};
  for (size_t i = 0; i < nv; ++i) {
    const V3 p{head->positions[i * 3u], head->positions[i * 3u + 1u], head->positions[i * 3u + 2u]};
    bmin.x = std::min(bmin.x, p.x); bmin.y = std::min(bmin.y, p.y); bmin.z = std::min(bmin.z, p.z);
    bmax.x = std::max(bmax.x, p.x); bmax.y = std::max(bmax.y, p.y); bmax.z = std::max(bmax.z, p.z);
  }
  ctr = {0.5f * (bmin.x + bmax.x), bmin.y + 0.62f * (bmax.y - bmin.y), bmin.z + 0.44f * (bmax.z - bmin.z)};
  r_inner.fill(0.088f);
  std::array<float, kPhi * kTh> r_min_tbl;
  r_min_tbl.fill(1e9f);
  for (size_t i = 0; i < nv; ++i) {
    const V3 p{head->positions[i * 3u], head->positions[i * 3u + 1u], head->positions[i * 3u + 2u]};
    const V3 d = p - ctr;
    const float r = len3(d);
    if (r < 0.042f || r > 0.135f) continue;
    const float phi = std::asin(std::clamp(d.y / r, -1.0f, 1.0f));
    const float th = std::atan2(d.z, d.x);
    const int ip = std::clamp(static_cast<int>(((phi + 0.5f * kPi) / kPi) * static_cast<float>(kPhi)), 0, kPhi - 1);
    const int it = std::clamp(static_cast<int>(((th + kPi) / (2.0f * kPi)) * static_cast<float>(kTh)), 0, kTh - 1);
    const size_t idx = static_cast<size_t>(ip * kTh + it);
    r_min_tbl[idx] = std::min(r_min_tbl[idx], r);
  }

  for (size_t k = 0; k < r_inner.size(); ++k) {
    r_inner[k] = (r_min_tbl[k] < 1.0f) ? std::max(0.040f, r_min_tbl[k] - 0.0055f) : 0.068f;
  }
  valid = true;
}

float CranialVaultEnvelope::sample_inner_r(const V3& dir) const {
  const float phi = std::asin(std::clamp(dir.y, -1.0f, 1.0f));
  const float th = std::atan2(dir.z, dir.x);
  const int ip = std::clamp(static_cast<int>(((phi + 0.5f * kPi) / kPi) * static_cast<float>(kPhi)), 0, kPhi - 1);
  const int it = std::clamp(static_cast<int>(((th + kPi) / (2.0f * kPi)) * static_cast<float>(kTh)), 0, kTh - 1);
  return r_inner[static_cast<size_t>(ip * kTh + it)];
}

void VascularMeshAccum::append_submesh(
    const std::vector<V3>& pts,
    const std::vector<uint32_t>& tris,
    const std::vector<uint8_t>& ao_v,
    const std::vector<uint8_t>& ja_v,
    const std::vector<uint8_t>& jb_v,
    const std::vector<float>& wa_v) {
  const size_t nv = pts.size();
  if (nv < 3u || tris.size() < 3u) return;
  const uint32_t base = static_cast<uint32_t>(mesh.positions.size() / 3u);
  std::vector<V3> nrm(nv, {0.0f, 0.0f, 0.0f});
  for (size_t i = 0; i + 2u < tris.size(); i += 3u) {
    const uint32_t a = tris[i], b = tris[i + 1u], c = tris[i + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    const V3 cr = cross3(pts[b] - pts[a], pts[c] - pts[a]);
    nrm[a] = nrm[a] + cr;
    nrm[b] = nrm[b] + cr;
    nrm[c] = nrm[c] + cr;
  }
  const size_t prev_v = mesh.positions.size() / 3u;
  const size_t new_v = prev_v + nv;
  mesh.positions.resize(new_v * 3u);
  mesh.normals.resize(new_v * 3u);
  mesh.vertex_ao.resize(new_v);
  mesh.vertex_material.resize(new_v);
  mesh.vertex_joint_id.resize(new_v);
  mesh.vertex_joint_id_b.resize(new_v);
  mesh.vertex_joint_w_a.resize(new_v);
  const uint8_t mat_u8 = static_cast<uint8_t>(mesh.material);

  auto write_vert = [&](size_t i) {
    const size_t dst = prev_v + i;
    const V3 n = norm3(nrm[i]);
    mesh.positions[dst * 3u + 0u] = pts[i].x;
    mesh.positions[dst * 3u + 1u] = pts[i].y;
    mesh.positions[dst * 3u + 2u] = pts[i].z;
    mesh.normals[dst * 3u + 0u] = n.x;
    mesh.normals[dst * 3u + 1u] = n.y;
    mesh.normals[dst * 3u + 2u] = n.z;
    mesh.vertex_ao[dst] = ao_v[i];
    mesh.vertex_material[dst] = mat_u8;
    mesh.vertex_joint_id[dst] = ja_v[i];
    mesh.vertex_joint_id_b[dst] = jb_v[i];
    mesh.vertex_joint_w_a[dst] = wa_v[i];
  };
  if (nv >= 16384u && bs::default_num_threads() > 1u) {
    bs::parallel_for(0u, nv, write_vert);
  } else {
    for (size_t i = 0; i < nv; ++i) write_vert(i);
  }

  mesh.indices.reserve(mesh.indices.size() + tris.size());
  for (size_t i = 0; i + 2u < tris.size(); i += 3u) {
    const uint32_t a = tris[i], b = tris[i + 1u], c = tris[i + 2u];
    if (a >= nv || b >= nv || c >= nv || a == b || b == c || a == c) continue;
    mesh.indices.push_back(base + a);
    mesh.indices.push_back(base + b);
    mesh.indices.push_back(base + c);
  }
}

/// Evaluates C1-smooth Catmull-Rom resampled centerline with smoothly interpolated radius & 2-bone LBS weights,
/// optional cortical bone clearance or endocranial containment, RMF parallel-transport rings & round caps.
void append_vascular_vessel(
    VascularMeshAccum& acc,
    const std::vector<CtrlPt>& ctrl,
    int rings,
    int segs,
    ClearanceMode clr_mode,
    const BoneSpatialHash* bh,
    const CranialVaultEnvelope* vault,
    const ProceduralSkeleton* skel,
    size_t& out_pushes,
    bool pin_start,
    bool pin_end,
    uint8_t base_ao) {
  (void)skel;
  if (ctrl.size() < 2u || rings < 3 || segs < 5) return;

  const bool is_artery = (acc.mesh.material == BoneMaterialKind::SystemicArtery);
  if (g_vascular_batch != nullptr &&
      (&acc == g_vascular_batch->acc_art || &acc == g_vascular_batch->acc_vein)) {
    g_vascular_batch->jobs.push_back(VesselSweepJob{
        &acc, ctrl, rings, segs, clr_mode, bh, vault, pin_start, pin_end, base_ao, is_artery});
    return;
  }

  VesselSweepJob job{&acc, ctrl, rings, segs, clr_mode, bh, vault, pin_start, pin_end, base_ao, is_artery};
  BuiltVesselSubmesh sub = build_vascular_submesh(job, 23.0);
  out_pushes += sub.pushes;
  if (sub.valid) {
    acc.append_submesh(sub.pts, sub.tris, sub.ao_v, sub.ja_v, sub.jb_v, sub.wa_v);
  }
}

std::unordered_map<std::string, BoneBBox> index_all_parts(const ProceduralSkeleton& skel) {
  const size_t np = skel.parts.size();
  std::vector<BoneBBox> boxes(np);
  bs::parallel_for(0u, np, [&](size_t pi) {
    const auto& pt = skel.parts[pi];
    if (pt.positions.empty()) return;
    BoneBBox bb{};
    bb.ok = true;
    bb.part_idx = pi;
    const size_t nv = pt.positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      const float x = pt.positions[i * 3u];
      const float y = pt.positions[i * 3u + 1u];
      const float z = pt.positions[i * 3u + 2u];
      bb.bmin.x = std::min(bb.bmin.x, x); bb.bmin.y = std::min(bb.bmin.y, y); bb.bmin.z = std::min(bb.bmin.z, z);
      bb.bmax.x = std::max(bb.bmax.x, x); bb.bmax.y = std::max(bb.bmax.y, y); bb.bmax.z = std::max(bb.bmax.z, z);
    }
    bb.ctr = (bb.bmin + bb.bmax) * 0.5f;
    boxes[pi] = bb;
  });

  std::unordered_map<std::string, BoneBBox> m;
  m.reserve(np * 2u + 16u);
  for (size_t pi = 0; pi < np; ++pi) {
    if (boxes[pi].ok) m[skel.parts[pi].name] = boxes[pi];
  }
  return m;
}

/// Finds nearest vertex on a specific named organ mesh to a query point.
bool snap_to_part_vertex(
    const ProceduralSkeleton& skel,
    const std::unordered_map<std::string, BoneBBox>& pm,
    const std::string& part_name,
    const V3& query,
    float max_snap_m,
    V3& out_pt) {
  const auto it = pm.find(part_name);
  if (it == pm.end() || !it->second.ok) return false;
  const auto& pt = skel.parts[it->second.part_idx];
  const size_t nv = pt.positions.size() / 3u;
  float best_d2 = max_snap_m * max_snap_m;
  bool hit = false;
  for (size_t i = 0; i < nv; ++i) {
    const V3 v{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
    const V3 d = v - query;
    const float d2 = dot3(d, d);
    if (d2 < best_d2) {
      best_d2 = d2;
      out_pt = v;
      hit = true;
    }
  }
  return hit;
}

bool part_min_z_near_x(
    const ProceduralSkeleton& skel,
    const std::unordered_map<std::string, BoneBBox>& pm,
    const std::string& part_name,
    float x_ref,
    float half_dx,
    float& out_min_z) {
  const auto it = pm.find(part_name);
  if (it == pm.end() || !it->second.ok) return false;
  const auto& pt = skel.parts[it->second.part_idx];
  const size_t nv = pt.positions.size() / 3u;
  float min_z = 1e9f;
  bool hit = false;
  for (size_t i = 0; i < nv; ++i) {
    const float vx = pt.positions[i * 3u];
    const float vz = pt.positions[i * 3u + 2u];
    if (std::fabs(vx - x_ref) <= half_dx) {
      if (vz < min_z) min_z = vz;
      hit = true;
    }
  }
  if (hit) out_min_z = min_z;
  return hit;
}

float min_dist_between_parts_mm(const ProceduralBoneMesh& a, const ProceduralBoneMesh& b) {
  const size_t na = a.positions.size() / 3u;
  const size_t nb = b.positions.size() / 3u;
  if (na == 0u || nb == 0u) return 999.0f;
  const size_t sa = std::max<size_t>(1u, na / 2400u);
  const size_t sb = std::max<size_t>(1u, nb / 2400u);

  // Pack strided samples contiguously so the inner loop streams from L1 cache.
  const size_t n_a = (na + sa - 1u) / sa;
  const size_t n_b = (nb + sb - 1u) / sb;
  std::vector<V3> b_pts(n_b);
  for (size_t k = 0, j = 0; j < nb; ++k, j += sb) {
    b_pts[k] = {b.positions[j * 3u], b.positions[j * 3u + 1u], b.positions[j * 3u + 2u]};
  }

  if (n_a * n_b < 250000u || bs::default_num_threads() <= 1u) {
    float best2 = 1e9f;
    for (size_t ka = 0; ka < n_a; ++ka) {
      const size_t i = ka * sa;
      const float ax = a.positions[i * 3u];
      const float ay = a.positions[i * 3u + 1u];
      const float az = a.positions[i * 3u + 2u];
      for (size_t kb = 0; kb < n_b; ++kb) {
        const float dx = ax - b_pts[kb].x;
        const float dy = ay - b_pts[kb].y;
        const float dz = az - b_pts[kb].z;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best2) best2 = d2;
      }
    }
    return std::sqrt(best2) * 1000.0f;
  }

  constexpr size_t kBlocks = 64u;
  const size_t n_blocks = std::min<size_t>(kBlocks, std::max<size_t>(1u, (n_a + 15u) / 16u));
  std::array<float, kBlocks> block_best{};
  block_best.fill(1e9f);
  const size_t chunk = (n_a + n_blocks - 1u) / n_blocks;

  bs::parallel_for(0u, n_blocks, [&](size_t blk) {
    const size_t ka0 = blk * chunk;
    const size_t ka1 = std::min(n_a, ka0 + chunk);
    float local_best = 1e9f;
    for (size_t ka = ka0; ka < ka1; ++ka) {
      const size_t i = ka * sa;
      const float ax = a.positions[i * 3u];
      const float ay = a.positions[i * 3u + 1u];
      const float az = a.positions[i * 3u + 2u];
      for (size_t kb = 0; kb < n_b; ++kb) {
        const float dx = ax - b_pts[kb].x;
        const float dy = ay - b_pts[kb].y;
        const float dz = az - b_pts[kb].z;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < local_best) local_best = d2;
      }
    }
    block_best[blk] = local_best;
  });

  float best2 = 1e9f;
  for (size_t blk = 0; blk < n_blocks; ++blk) {
    best2 = std::min(best2, block_best[blk]);
  }
  return std::sqrt(best2) * 1000.0f;
}

}  // namespace bs::anatomy::vascular_detail
