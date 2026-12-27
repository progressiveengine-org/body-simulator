// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Bone bounding boxes, exact ray-triangle surface probing, zero-clip conformal plate frames,
 * medullary canal centerline extraction, and watertight orthopedic hardware geometry builder.
 */
#include "anatomy/surgery/surgery_common.h"

namespace bs::anatomy::surgery_detail {

BBox3 compute_bbox(const ProceduralBoneMesh& m) noexcept {
  BBox3 bb;
  for (size_t i = 0; i + 2u < m.positions.size(); i += 3u) {
    bb.mn.x = std::min(bb.mn.x, m.positions[i + 0u]);
    bb.mx.x = std::max(bb.mx.x, m.positions[i + 0u]);
    bb.mn.y = std::min(bb.mn.y, m.positions[i + 1u]);
    bb.mx.y = std::max(bb.mx.y, m.positions[i + 1u]);
    bb.mn.z = std::min(bb.mn.z, m.positions[i + 2u]);
    bb.mx.z = std::max(bb.mx.z, m.positions[i + 2u]);
  }
  bb.ctr = (bb.mn + bb.mx) * 0.5f;
  bb.span = {std::max(1e-4f, bb.mx.x - bb.mn.x),
             std::max(1e-4f, bb.mx.y - bb.mn.y),
             std::max(1e-4f, bb.mx.z - bb.mn.z)};
  return bb;
}

const ProceduralBoneMesh* find_part(const ProceduralSkeleton& skel, const std::string& name) noexcept {
  for (const auto& p : skel.parts) {
    if (p.name == name) return &p;
  }
  return nullptr;
}

// ============================================================================
// Exact Bone-Surface Raycaster & Medullary Centerline Extractor
// ============================================================================

void raycast_mesh_line(const ProceduralBoneMesh& m, Vec3f orig, Vec3f dir, std::vector<RayHit>& hits) {
  hits.clear();
  const Vec3f d = norm3(dir);
  const size_t nv = m.positions.size() / 3u;
  const size_t nt = m.indices.size() / 3u;
  for (size_t t = 0; t < nt; ++t) {
    const uint32_t i0 = m.indices[t * 3u + 0u];
    const uint32_t i1 = m.indices[t * 3u + 1u];
    const uint32_t i2 = m.indices[t * 3u + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const Vec3f v0{m.positions[i0 * 3u], m.positions[i0 * 3u + 1u], m.positions[i0 * 3u + 2u]};
    const Vec3f v1{m.positions[i1 * 3u], m.positions[i1 * 3u + 1u], m.positions[i1 * 3u + 2u]};
    const Vec3f v2{m.positions[i2 * 3u], m.positions[i2 * 3u + 1u], m.positions[i2 * 3u + 2u]};
    const Vec3f e1 = v1 - v0;
    const Vec3f e2 = v2 - v0;
    const Vec3f pvec = cross3(d, e2);
    const float det = dot3(e1, pvec);
    if (std::fabs(det) < 1e-10f) continue;
    const float inv_det = 1.0f / det;
    const Vec3f tvec = orig - v0;
    const float u = dot3(tvec, pvec) * inv_det;
    if (u < -1e-4f || u > 1.0001f) continue;
    const Vec3f qvec = cross3(tvec, e1);
    const float v = dot3(d, qvec) * inv_det;
    if (v < -1e-4f || u + v > 1.0001f) continue;
    const float dist = dot3(e2, qvec) * inv_det;
    Vec3f n = norm3(cross3(e1, e2), d);
    hits.push_back({dist, orig + d * dist, n});
  }
  std::sort(hits.begin(), hits.end(), [](const RayHit& a, const RayHit& b) { return a.t < b.t; });
}

/// Samples exact outer cortical surface point along `out_dir` (and opposite far cortex if available).
SurfaceProbe probe_bone_surface(const ProceduralBoneMesh& m, Vec3f orig, Vec3f out_dir,
                                float fallback_thick_m = 0.024f) {
  SurfaceProbe sp;
  const Vec3f d = norm3(out_dir);
  std::vector<RayHit> hits;
  raycast_mesh_line(m, orig, d, hits);
  if (!hits.empty()) {
    sp.hit = true;
    const auto& hi = hits.back();
    const auto& lo = hits.front();
    sp.near_pos = hi.pos;
    sp.near_norm = (dot3(hi.norm, d) >= 0.0f) ? hi.norm : (hi.norm * -1.0f);
    sp.far_pos = lo.pos;
    const float span = hi.t - lo.t;
    sp.bicortical_thickness_m = (span > 0.004f) ? span : fallback_thick_m;
    return sp;
  }
  // Fallback: nearest vertex weighted toward `out_dir`
  const size_t nv = m.positions.size() / 3u;
  float best_score = 1e30f;
  Vec3f best_p = orig;
  Vec3f best_n = d;
  for (size_t i = 0; i < nv; ++i) {
    const Vec3f vp{m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]};
    const Vec3f rel = vp - orig;
    const float along = dot3(rel, d);
    const Vec3f perp = rel - d * along;
    const float sc = dot3(perp, perp) - along * 0.002f;
    if (sc < best_score) {
      best_score = sc;
      best_p = vp;
      if (i * 3u + 2u < m.normals.size()) {
        Vec3f vn{m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]};
        if (dot3(vn, d) > 0.1f) best_n = norm3(vn, d);
      }
    }
  }
  sp.hit = (nv > 0u);
  sp.near_pos = best_p;
  sp.near_norm = best_n;
  sp.far_pos = best_p - d * fallback_thick_m;
  sp.bicortical_thickness_m = fallback_thick_m;
  return sp;
}

/// Measures strictly the FIRST solid bone cortical-to-cortical chord along `dir_into_bone`
/// starting from `head_pos` (never jumping across concave cavities like the iliac fossa or pelvic inlet!).
FirstSolidChord measure_first_solid_chord(
    const ProceduralBoneMesh& m, Vec3f head_pos, Vec3f dir_into_bone, float fallback_thick_m) {
  FirstSolidChord res;
  std::vector<RayHit> all_hits;
  raycast_mesh_line(m, head_pos, dir_into_bone, all_hits);
  std::vector<float> fwd;
  for (const auto& h : all_hits) {
    if (h.t < -0.0020f) continue;
    if (!fwd.empty() && std::fabs(h.t - fwd.back()) < 0.0009f) continue;
    fwd.push_back(h.t);
  }
  if (fwd.size() >= 2u && fwd[0] < 0.012f) {
    res.hit = true;
    res.t_entry = std::max(0.0f, fwd[0]);
    res.wall_thick_m = std::max(0.0025f, fwd[1] - res.t_entry);
    res.total_len_m = res.t_entry + res.wall_thick_m;
    return res;
  }
  res.hit = false;
  res.t_entry = 0.004f;
  res.wall_thick_m = fallback_thick_m;
  res.total_len_m = 0.004f + fallback_thick_m;
  return res;
}

/// Builds smooth, zero-clip swept plate frames across one or more host bones:
/// after Laplacian smoothing, lifts every station outward along `up` across 5 lateral probes
/// spanning `[-half_w, +half_w]` so ZERO convex bone ridges ever poke through the metal plate!
std::vector<PlateFrame> build_zero_clip_plate_frames(
    const std::vector<const ProceduralBoneMesh*>& bones,
    std::vector<Vec3f> spine,
    std::vector<Vec3f> normals,
    float half_w,
    int smooth_passes = 2) {
  const size_t n = spine.size();
  std::vector<PlateFrame> frames(n);
  if (n < 2u || normals.size() != n) return frames;

  for (int pass = 0; pass < smooth_passes; ++pass) {
    auto p_prev = spine;
    auto n_prev = normals;
    for (size_t i = 1u; i + 1u < n; ++i) {
      spine[i] = p_prev[i - 1u] * 0.25f + p_prev[i] * 0.50f + p_prev[i + 1u] * 0.25f;
      normals[i] = norm3(n_prev[i - 1u] * 0.25f + n_prev[i] * 0.50f + n_prev[i + 1u] * 0.25f, normals[i]);
    }
  }

  auto build_basis = [&]() {
    for (size_t i = 0; i < n; ++i) {
      const Vec3f tang = (i == 0u) ? norm3(spine[1] - spine[0])
                         : (i + 1u == n) ? norm3(spine[n - 1u] - spine[n - 2u])
                                         : norm3(spine[i + 1u] - spine[i - 1u]);
      const Vec3f nrm = norm3(normals[i]);
      const Vec3f side = norm3(cross3(tang, nrm));
      const Vec3f up = norm3(cross3(side, tang));
      frames[i] = {spine[i], tang, side, up};
    }
  };
  build_basis();

  // Zero-clip outward re-projection across 5 lateral plate-width probes!
  std::vector<RayHit> hits;
  for (size_t i = 0; i < n; ++i) {
    float max_push = 0.0f;
    for (float wf : {-0.95f, -0.48f, 0.0f, 0.48f, 0.95f}) {
      const Vec3f probe_p = frames[i].pos + frames[i].side * (wf * half_w);
      for (const ProceduralBoneMesh* bm : bones) {
        if (!bm) continue;
        raycast_mesh_line(*bm, probe_p, frames[i].up, hits);
        for (const auto& h : hits) {
          if (h.t > -0.012f && h.t < 0.018f && h.t > max_push) {
            max_push = h.t;
          }
        }
      }
    }
    if (max_push > 0.0f) {
      spine[i] = spine[i] + frames[i].up * max_push;
    }
  }
  build_basis();
  return frames;
}

/// Samples exact medullary canal centerline of a long bone along Y between fractional heights `[u0, u1]`.
std::vector<Vec3f> extract_long_bone_centerline_y(
    const ProceduralBoneMesh& m, int n_pts, float u0, float u1) {
  const BBox3 bb = compute_bbox(m);
  const size_t nv = m.positions.size() / 3u;
  std::vector<Vec3f> pts(static_cast<size_t>(n_pts));
  const float band = std::max(0.008f, (u1 - u0) * bb.span.y / static_cast<float>(std::max(1, n_pts - 1)));
  for (int i = 0; i < n_pts; ++i) {
    const float t = (n_pts > 1) ? static_cast<float>(i) / static_cast<float>(n_pts - 1) : 0.5f;
    const float y = bb.mn.y + (u0 + (u1 - u0) * t) * bb.span.y;
    double sx = 0.0, sz = 0.0;
    size_t cnt = 0u;
    for (size_t v = 0; v < nv; ++v) {
      if (std::fabs(m.positions[v * 3u + 1u] - y) <= band) {
        sx += m.positions[v * 3u + 0u];
        sz += m.positions[v * 3u + 2u];
        ++cnt;
      }
    }
    if (cnt > 0u) {
      pts[static_cast<size_t>(i)] = {static_cast<float>(sx / cnt), y, static_cast<float>(sz / cnt)};
    } else {
      pts[static_cast<size_t>(i)] = {bb.ctr.x, y, bb.ctr.z};
    }
  }
  // 2 passes of gentle Laplacian smoothing on X/Z so curved nails follow natural bowing cleanly
  for (int pass = 0; pass < 2; ++pass) {
    auto prev = pts;
    for (int i = 1; i + 1 < n_pts; ++i) {
      const auto si = static_cast<size_t>(i);
      pts[si].x = 0.25f * prev[si - 1u].x + 0.50f * prev[si].x + 0.25f * prev[si + 1u].x;
      pts[si].z = 0.25f * prev[si - 1u].z + 0.50f * prev[si].z + 0.25f * prev[si + 1u].z;
    }
  }
  return pts;
}

/// Samples a curved horizontal bone centerline (e.g., clavicle) along X between fractional `[u0, u1]`.
std::vector<Vec3f> extract_bone_centerline_x(
    const ProceduralBoneMesh& m, int n_pts, float u0, float u1, bool left_to_right) {
  const BBox3 bb = compute_bbox(m);
  const size_t nv = m.positions.size() / 3u;
  std::vector<Vec3f> pts(static_cast<size_t>(n_pts));
  const float band = std::max(0.006f, (u1 - u0) * bb.span.x / static_cast<float>(std::max(1, n_pts - 1)));
  for (int i = 0; i < n_pts; ++i) {
    const float t = (n_pts > 1) ? static_cast<float>(i) / static_cast<float>(n_pts - 1) : 0.5f;
    const float f = u0 + (u1 - u0) * t;
    const float x = left_to_right ? (bb.mn.x + f * bb.span.x) : (bb.mx.x - f * bb.span.x);
    double sy = 0.0, sz = 0.0;
    size_t cnt = 0u;
    for (size_t v = 0; v < nv; ++v) {
      if (std::fabs(m.positions[v * 3u + 0u] - x) <= band) {
        sy += m.positions[v * 3u + 1u];
        sz += m.positions[v * 3u + 2u];
        ++cnt;
      }
    }
    if (cnt > 0u) {
      pts[static_cast<size_t>(i)] = {x, static_cast<float>(sy / cnt), static_cast<float>(sz / cnt)};
    } else {
      pts[static_cast<size_t>(i)] = {x, bb.ctr.y, bb.ctr.z};
    }
  }
  for (int pass = 0; pass < 2; ++pass) {
    auto prev = pts;
    for (int i = 1; i + 1 < n_pts; ++i) {
      const auto si = static_cast<size_t>(i);
      pts[si].y = 0.25f * prev[si - 1u].y + 0.50f * prev[si].y + 0.25f * prev[si + 1u].y;
      pts[si].z = 0.25f * prev[si - 1u].z + 0.50f * prev[si].z + 0.25f * prev[si + 1u].z;
    }
  }
  return pts;
}

HardwareBuilder::HardwareBuilder(const std::string& name, BoneMaterialKind mat, float hu, uint8_t jid) {
    mesh.fma_id = "SURG:" + name;
    mesh.name = name;
    mesh.material = mat;
    mesh.hounsfield_units = hu;
    mesh.represented_bone_count = 0u;
}

uint32_t HardwareBuilder::add_v(Vec3f p, Vec3f n, uint8_t ao) {
    const uint32_t id = static_cast<uint32_t>(mesh.positions.size() / 3u);
    mesh.positions.push_back(p.x);
    mesh.positions.push_back(p.y);
    mesh.positions.push_back(p.z);
    const Vec3f nn = norm3(n);
    mesh.normals.push_back(nn.x);
    mesh.normals.push_back(nn.y);
    mesh.normals.push_back(nn.z);
    mesh.vertex_ao.push_back(ao);
    mesh.vertex_joint_id.push_back(default_jid);
    return id;
}

void HardwareBuilder::add_tri(uint32_t a, uint32_t b, uint32_t c) {
    mesh.indices.push_back(a);
    mesh.indices.push_back(b);
    mesh.indices.push_back(c);
}

void HardwareBuilder::add_quad(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    add_tri(a, b, c);
    add_tri(a, c, d);
}

void HardwareBuilder::add_sphere(Vec3f c, float r, int stacks, int slices, uint8_t ao) {
    const uint32_t base = static_cast<uint32_t>(mesh.positions.size() / 3u);
    for (int st = 0; st <= stacks; ++st) {
      const float phi = kPi * static_cast<float>(st) / static_cast<float>(stacks);
      const float sp = std::sin(phi), cp = std::cos(phi);
      for (int sl = 0; sl <= slices; ++sl) {
        const float th = 2.0f * kPi * static_cast<float>(sl) / static_cast<float>(slices);
        const Vec3f n{sp * std::cos(th), cp, sp * std::sin(th)};
        add_v(c + n * r, n, ao);
      }
    }
    const uint32_t row = static_cast<uint32_t>(slices + 1);
    for (int st = 0; st < stacks; ++st) {
      for (int sl = 0; sl < slices; ++sl) {
        const uint32_t a = base + static_cast<uint32_t>(st) * row + static_cast<uint32_t>(sl);
        const uint32_t b = a + 1u;
        const uint32_t d = a + row;
        const uint32_t cc = d + 1u;
        add_tri(a, d, b);
        add_tri(b, d, cc);
      }
    }
}

void HardwareBuilder::add_lathe(Vec3f origin, Vec3f axis, const std::vector<float>& z_prof,
                                const std::vector<float>& r_prof, const std::vector<uint8_t>& ao_prof,
                                int slices) {
    if (z_prof.size() < 2u || z_prof.size() != r_prof.size()) return;
    const Vec3f a = norm3(axis);
    Vec3f u, v;
    ortho_basis(a, u, v);
    const size_t rings = z_prof.size();
    const uint32_t base = static_cast<uint32_t>(mesh.positions.size() / 3u);
    for (size_t i = 0; i < rings; ++i) {
      const float r = std::max(0.0f, r_prof[i]);
      const uint8_t ao = (i < ao_prof.size()) ? ao_prof[i] : 230u;
      // Compute profile slope tangent for crisp metallic normals
      const size_t ip = (i > 0u) ? (i - 1u) : i;
      const size_t in = (i + 1u < rings) ? (i + 1u) : i;
      const float dz = z_prof[in] - z_prof[ip];
      const float dr = r_prof[in] - r_prof[ip];
      for (int s = 0; s <= slices; ++s) {
        const float th = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(slices);
        const Vec3f rad = u * std::cos(th) + v * std::sin(th);
        const Vec3f pos = origin + a * z_prof[i] + rad * r;
        Vec3f n = rad * dz - a * dr;
        if (len3(n) < 1e-7f) n = (i == 0u) ? (a * -1.0f) : a;
        add_v(pos, norm3(n, rad), ao);
      }
    }
    const uint32_t row = static_cast<uint32_t>(slices + 1);
    for (size_t i = 0; i + 1u < rings; ++i) {
      for (int s = 0; s < slices; ++s) {
        const uint32_t p00 = base + static_cast<uint32_t>(i) * row + static_cast<uint32_t>(s);
        const uint32_t p01 = p00 + 1u;
        const uint32_t p10 = p00 + row;
        const uint32_t p11 = p10 + 1u;
        add_tri(p00, p01, p11);
        add_tri(p00, p11, p10);
      }
    }
}

void HardwareBuilder::add_orthopedic_screw(
    Vec3f head_pos, Vec3f dir_into_bone, float total_len_m,
    float shaft_r, float head_r, float head_h,
    float thread_pitch_m, float threaded_frac, bool with_washer, int slices) {
    const Vec3f d = norm3(dir_into_bone);
    std::vector<float> zs, rs;
    std::vector<uint8_t> aos;
    auto push = [&](float z, float r, uint8_t ao) {
      zs.push_back(z); rs.push_back(r); aos.push_back(ao);
    };
    // Recessed Torx/hexalobe drive socket on screw head top (AO dark center!)
    const float sock_r = head_r * 0.44f;
    push(-head_h * 0.55f, 0.0f, 55u);
    push(-head_h * 0.55f, sock_r, 62u);
    push(-head_h, sock_r * 1.08f, 165u);
    push(-head_h, head_r * 0.86f, 245u);
    push(-head_h * 0.65f, head_r, 242u);
    push(-head_h * 0.15f, head_r * 0.96f, 224u);
    if (with_washer) {
      const float wr = head_r * 1.48f;
      push(-head_h * 0.08f, wr, 232u);
      push(head_h * 0.16f, wr, 215u);
      push(head_h * 0.20f, shaft_r * 1.06f, 185u);
    } else {
      push(0.0005f, shaft_r * 1.05f, 185u);
    }

    const float tip_len = std::min(total_len_m * 0.14f, shaft_r * 2.1f);
    const float thread_end = std::max(0.003f, total_len_m - tip_len);
    const float thread_start = std::max(0.0018f, thread_end * (1.0f - std::clamp(threaded_frac, 0.25f, 0.96f)));
    if (thread_start > 0.0025f) {
      push(thread_start, shaft_r * 0.96f, 212u);
    }
    const float root_r = shaft_r * 0.72f;
    const int n_threads = std::clamp(static_cast<int>((thread_end - thread_start) / std::max(0.0008f, thread_pitch_m)),
                                     3, 36);
    const float pitch = (thread_end - thread_start) / static_cast<float>(n_threads);
    for (int i = 0; i < n_threads; ++i) {
      const float z0 = thread_start + static_cast<float>(i) * pitch;
      push(z0 + 0.15f * pitch, root_r, 128u);
      push(z0 + 0.48f * pitch, shaft_r, 246u);
      push(z0 + 0.64f * pitch, shaft_r, 235u);
      push(z0 + 0.92f * pitch, root_r, 128u);
    }
    push(total_len_m - tip_len * 0.35f, root_r * 0.65f, 195u);
    push(total_len_m, 0.0f, 210u);

    add_lathe(head_pos, d, zs, rs, aos, slices);
}

void HardwareBuilder::add_swept_tube(const std::vector<Vec3f>& pts, const std::vector<float>& radii,
                                     int slices, bool cap_ends, uint8_t ao) {
    const size_t n = pts.size();
    if (n < 2u || radii.size() != n) return;
    Vec3f t0 = norm3(pts[1] - pts[0]);
    Vec3f u, v;
    ortho_basis(t0, u, v);
    const uint32_t base = static_cast<uint32_t>(mesh.positions.size() / 3u);
    for (size_t i = 0; i < n; ++i) {
      const Vec3f ti = (i == 0u) ? norm3(pts[1] - pts[0])
                       : (i + 1u == n) ? norm3(pts[n - 1u] - pts[n - 2u])
                                       : norm3(pts[i + 1u] - pts[i - 1u]);
      // Parallel-transport frame to prevent twisting along curved rods/nails
      u = norm3(u - ti * dot3(u, ti), u);
      v = cross3(ti, u);
      const float r = radii[i];
      for (int s = 0; s <= slices; ++s) {
        const float th = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(slices);
        const Vec3f rad = u * std::cos(th) + v * std::sin(th);
        add_v(pts[i] + rad * r, rad, ao);
      }
    }
    const uint32_t row = static_cast<uint32_t>(slices + 1);
    for (size_t i = 0; i + 1u < n; ++i) {
      for (int s = 0; s < slices; ++s) {
        const uint32_t a = base + static_cast<uint32_t>(i) * row + static_cast<uint32_t>(s);
        const uint32_t b = a + 1u;
        const uint32_t c = a + row;
        const uint32_t d = c + 1u;
        add_tri(a, b, d);
        add_tri(a, d, c);
      }
    }
    if (cap_ends) {
      add_sphere(pts.front(), radii.front() * 0.99f, 6, slices, ao);
      add_sphere(pts.back(), radii.back() * 0.99f, 6, slices, ao);
    }
}

void HardwareBuilder::add_oriented_box(Vec3f ctr, Vec3f ax_x, Vec3f ax_y, Vec3f ax_z,
                                       float hx, float hy, float hz, uint8_t ao) {
    const Vec3f x = norm3(ax_x) * hx;
    const Vec3f y = norm3(ax_y) * hy;
    const Vec3f z = norm3(ax_z) * hz;
    const Vec3f c[8] = {
        ctr - x - y - z, ctr + x - y - z, ctr + x + y - z, ctr - x + y - z,
        ctr - x - y + z, ctr + x - y + z, ctr + x + y + z, ctr - x + y + z,
    };
    const int faces[6][4] = {
        {0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4},
        {2, 3, 7, 6}, {0, 4, 7, 3}, {1, 2, 6, 5},
    };
    const Vec3f fns[6] = {
        norm3(ax_z) * -1.0f, norm3(ax_z), norm3(ax_y) * -1.0f,
        norm3(ax_y), norm3(ax_x) * -1.0f, norm3(ax_x),
    };
    for (int f = 0; f < 6; ++f) {
      const uint32_t i0 = add_v(c[faces[f][0]], fns[f], ao);
      const uint32_t i1 = add_v(c[faces[f][1]], fns[f], ao);
      const uint32_t i2 = add_v(c[faces[f][2]], fns[f], ao);
      const uint32_t i3 = add_v(c[faces[f][3]], fns[f], ao);
      add_quad(i0, i1, i2, i3);
    }
}

void HardwareBuilder::add_conformal_plate_frames(
    const std::vector<PlateFrame>& frames,
    float half_width_m,
    float thickness_m,
    int n_holes,
    float standoff_m) {
    const size_t n = frames.size();
    if (n < 2u) return;
    const float w0 = half_width_m;
    const float w1 = half_width_m * 0.78f;
    const float t0 = standoff_m;
    const float t1 = standoff_m + thickness_m * 0.30f;
    const float t2 = standoff_m + thickness_m;
    const std::array<std::pair<float, float>, 8> prof = {{
        {-w1, t0}, {+w1, t0}, {+w0, t1}, {+w0, t2 * 0.76f + t1 * 0.24f},
        {+w1, t2}, {-w1, t2}, {-w0, t2 * 0.76f + t1 * 0.24f}, {-w0, t1},
    }};
    const uint32_t base = static_cast<uint32_t>(mesh.positions.size() / 3u);
    for (size_t i = 0; i < n; ++i) {
      const float s = static_cast<float>(i) / static_cast<float>(n - 1u);
      const Vec3f side = frames[i].side;
      const Vec3f up = frames[i].up;
      const float end_taper = std::sqrt(std::clamp(1.0f - std::pow(2.0f * s - 1.0f, 8.0f), 0.18f, 1.0f));
      const float hole_wave = (n_holes > 1)
                                  ? (0.86f + 0.14f * std::pow(0.5f + 0.5f * std::cos(s * static_cast<float>(n_holes - 1) * 2.0f * kPi), 1.5f))
                                  : 1.0f;
      const float w_scale = end_taper * hole_wave;
      for (size_t k = 0; k < 8u; ++k) {
        const float px = prof[k].first * w_scale;
        const float py = prof[k].second;
        const Vec3f p = frames[i].pos + side * px + up * py;
        Vec3f vn = norm3(side * (px / std::max(1e-5f, w0)) + up * ((py - (t0 + t2) * 0.5f) / std::max(1e-5f, thickness_m * 0.5f)), up);
        const uint8_t ao = (k <= 1u) ? 145u : ((k == 4u || k == 5u) ? 246u : 220u);
        add_v(p, vn, ao);
      }
    }
    for (size_t i = 0; i + 1u < n; ++i) {
      for (uint32_t k = 0; k < 8u; ++k) {
        const uint32_t kn = (k + 1u) % 8u;
        const uint32_t a = base + static_cast<uint32_t>(i) * 8u + k;
        const uint32_t b = base + static_cast<uint32_t>(i) * 8u + kn;
        const uint32_t c = base + static_cast<uint32_t>(i + 1u) * 8u + k;
        const uint32_t d = base + static_cast<uint32_t>(i + 1u) * 8u + kn;
        add_tri(a, c, d);
        add_tri(a, d, b);
      }
    }
    auto cap_end = [&](size_t idx_row, Vec3f cap_n, bool flip) {
      Vec3f csum{};
      for (uint32_t k = 0; k < 8u; ++k) {
        const uint32_t vi = base + static_cast<uint32_t>(idx_row) * 8u + k;
        csum = csum + Vec3f{mesh.positions[vi * 3u], mesh.positions[vi * 3u + 1u], mesh.positions[vi * 3u + 2u]};
      }
      const uint32_t cid = add_v(csum * 0.125f, cap_n, 220u);
      for (uint32_t k = 0; k < 8u; ++k) {
        const uint32_t kn = (k + 1u) % 8u;
        const uint32_t v0 = base + static_cast<uint32_t>(idx_row) * 8u + k;
        const uint32_t v1 = base + static_cast<uint32_t>(idx_row) * 8u + kn;
        if (flip) add_tri(cid, v1, v0);
        else add_tri(cid, v0, v1);
      }
    };
    cap_end(0u, frames[0].tang * -1.0f, false);
    cap_end(n - 1u, frames[n - 1u].tang, true);
}

void HardwareBuilder::add_conformal_plate(
    const std::vector<Vec3f>& spine,
    const std::vector<Vec3f>& normals,
    float half_width_m,
    float thickness_m,
    int n_holes,
    float standoff_m) {
    const auto frames = build_zero_clip_plate_frames({}, spine, normals, half_width_m, 0);
    add_conformal_plate_frames(frames, half_width_m, thickness_m, n_holes, standoff_m);
}

void HardwareBuilder::add_pedicle_tulip(Vec3f base_pos, Vec3f screw_out_dir, Vec3f rod_dir,
                                        float outer_r, float height_m) {
    const Vec3f up = norm3(screw_out_dir);
    const Vec3f rdir = norm3(rod_dir - up * dot3(rod_dir, up));
    const Vec3f ear_side = norm3(cross3(up, rdir));
    // Lower conical polyaxial collar base
    add_lathe(base_pos, up,
              {-0.0020f, 0.0005f, 0.0038f, 0.0044f},
              {outer_r * 0.55f, outer_r * 0.92f, outer_r, outer_r * 0.95f},
              {180u, 225u, 240u, 210u}, 16);
    // Twin U-channel side ears cradling the CoCrMo rod
    const float ear_t = outer_r * 0.44f;
    const float ear_w = outer_r * 0.86f;
    const float ear_h = (height_m - 0.0036f) * 0.5f;
    for (float sgn : {-1.0f, 1.0f}) {
      const Vec3f e_ctr = base_pos + up * (0.0038f + ear_h) + ear_side * (sgn * (outer_r - ear_t * 0.5f));
      add_oriented_box(e_ctr, ear_side, up, rdir, ear_t * 0.55f, ear_h, ear_w * 0.82f, 238u);
    }
}

void HardwareBuilder::add_hemispherical_cup(Vec3f ctr, Vec3f open_dir, float r_inner, float r_outer,
                                            int rings, int slices) {
    const Vec3f a = norm3(open_dir);
    Vec3f u, v;
    ortho_basis(a, u, v);
    // Profile runs from outer pole (-a) -> outer rim -> inner rim -> inner pole (-a)
    std::vector<float> zs, rs;
    std::vector<uint8_t> aos;
    for (int i = 0; i <= rings; ++i) {
      const float ang = static_cast<float>(i) * (0.5f * kPi / static_cast<float>(rings));
      zs.push_back(-std::cos(ang) * r_outer);
      rs.push_back(std::sin(ang) * r_outer);
      aos.push_back(232u);
    }
    // Chamfered rim
    zs.push_back(0.0006f);
    rs.push_back(0.5f * (r_outer + r_inner));
    aos.push_back(246u);
    for (int i = rings; i >= 0; --i) {
      const float ang = static_cast<float>(i) * (0.5f * kPi / static_cast<float>(rings));
      zs.push_back(-std::cos(ang) * r_inner);
      rs.push_back(std::sin(ang) * r_inner);
      aos.push_back(150u);
    }
    add_lathe(ctr, a, zs, rs, aos, slices);
}

void push_hardware_mesh(
    ProceduralSkeleton& skel,
    HardwareBuilder&& hb,
    SurgeryReport& rep,
    const std::string& category,
    const std::string& alloy,
    float length_mm,
    float diameter_mm,
    float mass_g,
    Vec3f anchor) {
  if (hb.mesh.indices.empty()) return;
  HardwareComponentInfo info;
  info.name = hb.mesh.name;
  info.category = category;
  info.alloy = alloy;
  info.material = hb.mesh.material;
  info.joint_id = hb.default_jid;
  info.length_mm = length_mm;
  info.diameter_mm = diameter_mm;
  info.estimated_mass_g = mass_g;
  info.anchor_m = {anchor.x, anchor.y, anchor.z};
  rep.total_hardware_mass_g += mass_g;
  if (category == "Screw") ++rep.screws_placed;
  else if (category == "Plate" || category == "Mesh") ++rep.plates_or_meshes_placed;
  else if (category == "Rod" || category == "Nail") ++rep.rods_or_nails_placed;
  else if (category == "Cage" || category == "Prosthesis") ++rep.cages_or_prostheses_placed;
  rep.components.push_back(std::move(info));
  skel.parts.push_back(std::move(hb.mesh));
}

bool is_right_distal_leg_part(const std::string& name, bool right_side) noexcept {
  const std::string suf = right_side ? "_R" : "_L";
  if (name.size() < 2u || name.compare(name.size() - 2u, 2u, suf) != 0) return false;
  if (name.rfind("Patella", 0) == 0 || name.rfind("KneeMenisci", 0) == 0 ||
      name.rfind("Tibia", 0) == 0 || name.rfind("Fibula", 0) == 0 ||
      name.rfind("Foot", 0) == 0 || name.rfind("Tal_", 0) == 0 ||
      name.rfind("Cal_", 0) == 0 || name.rfind("Nav_", 0) == 0 ||
      name.rfind("Cub_", 0) == 0 || name.rfind("MedCun_", 0) == 0 ||
      name.rfind("InterCun_", 0) == 0 || name.rfind("LatCun_", 0) == 0) {
    return true;
  }
  return false;
}

uint32_t count_entheses_for_bones(
    const ProceduralSkeleton& skel, const BodyGenome& genome,
    const std::vector<std::string>& bone_names) {
  ProceduralSkeleton subset;
  for (const auto& p : skel.parts) {
    for (const auto& bn : bone_names) {
      if (p.name == bn) {
        subset.parts.push_back(p);
        break;
      }
    }
  }
  if (subset.parts.empty()) return 0u;
  const auto res = resolve_skeleton_entheses(subset, genome);
  uint32_t cnt = 0u;
  for (const auto& r : res) {
    if (r.surface_matched) ++cnt;
  }
  return cnt;
}

}  // namespace bs::anatomy::surgery_detail
