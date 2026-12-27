// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/micro_bones/micro_bones_common.h"

namespace bs::anatomy {
using namespace micro_bones_detail;

ProceduralSkeleton build_femur_proximal_trabecular(
    const ProceduralBoneMesh* ct_femur_r, const BodyGenome& genome,
    const ProceduralBoneMesh* mask_ref_femur) {
  ProceduralSkeleton skel;
  skel.morphometry = synthesize_skeleton_metrics(genome);

  // Measure proximal femur landmarks directly from clinical CT Femur_R (or calibrated anatomical fallback)
  Vec3 head_ctr{-0.068f, -0.072f, 0.002f};
  Vec3 gt_peak{-0.118f, -0.088f, -0.004f};
  Vec3 calcar{-0.091f, -0.140f, -0.002f};
  Vec3 lat_cort{-0.120f, -0.152f, -0.002f};
  Vec3 shaft_mid{-0.098f, -0.230f, 0.002f};
  float head_r = 0.0225f;
  float coronal_z_live = 0.002f;

  if (ct_femur_r && !ct_femur_r->positions.empty()) {
    const auto bb = mesh_bbox(*ct_femur_r);
    const float span_y = std::max(0.20f, bb.mx.y - bb.mn.y);
    const ProceduralBoneMesh& ref =
        (mask_ref_femur && mask_ref_femur->positions.size() == ct_femur_r->positions.size())
            ? *mask_ref_femur
            : *ct_femur_r;
    const auto ref_bb = mesh_bbox(ref);
    const float ref_span_y = std::max(0.20f, ref_bb.mx.y - ref_bb.mn.y);
    const float ref_y_cut = ref_bb.mx.y - 0.54f * ref_span_y;
    const size_t nv = ct_femur_r->positions.size() / 3u;

    // Measure exact right-femur (+X medial toward midline, -X lateral) landmarks on CT surface first!
    float head_max_x = -1e9f, gt_min_x = 1e9f;
    for (size_t i = 0; i < nv; ++i) {
      const float x = ct_femur_r->positions[i * 3u], y = ct_femur_r->positions[i * 3u + 1u];
      if (y > bb.mx.y - 0.14f * span_y) head_max_x = std::max(head_max_x, x);
      if (y > bb.mx.y - 0.22f * span_y && y < bb.mx.y - 0.04f * span_y) gt_min_x = std::min(gt_min_x, x);
    }
    Vec3 h_sum{}, gt_sum{}, cal_sum{}, lat_sum{}, sh_sum{};
    int h_n = 0, gt_n = 0, cal_n = 0, lat_n = 0, sh_n = 0;
    for (size_t i = 0; i < nv; ++i) {
      const float x = ct_femur_r->positions[i * 3u], y = ct_femur_r->positions[i * 3u + 1u], z = ct_femur_r->positions[i * 3u + 2u];
      if (y > bb.mx.y - 0.13f * span_y && x > head_max_x - 0.036f) {
        h_sum = h_sum + Vec3{x, y, z}; ++h_n;
      }
      if (y > bb.mx.y - 0.19f * span_y && y < bb.mx.y - 0.04f * span_y && x < gt_min_x + 0.018f) {
        gt_sum = gt_sum + Vec3{x, y, z}; ++gt_n;
      }
      if (y > bb.mx.y - 0.23f * span_y && y < bb.mx.y - 0.14f * span_y) {
        if (x > 0.5f * (head_max_x + gt_min_x) - 0.012f) { cal_sum = cal_sum + Vec3{x, y, z}; ++cal_n; }
        if (x < gt_min_x + 0.022f) { lat_sum = lat_sum + Vec3{x, y, z}; ++lat_n; }
      }
      if (y > bb.mx.y - 0.44f * span_y && y < bb.mx.y - 0.34f * span_y) {
        sh_sum = sh_sum + Vec3{x, y, z}; ++sh_n;
      }
    }
    if (h_n > 0) head_ctr = h_sum * (1.0f / static_cast<float>(h_n));
    if (gt_n > 0) gt_peak = gt_sum * (1.0f / static_cast<float>(gt_n));
    if (cal_n > 0) calcar = cal_sum * (1.0f / static_cast<float>(cal_n));
    if (lat_n > 0) lat_cort = lat_sum * (1.0f / static_cast<float>(lat_n));
    if (sh_n > 0) shaft_mid = sh_sum * (1.0f / static_cast<float>(sh_n));
    head_r = std::clamp(0.0215f * static_cast<float>(genome.height_m / 1.70), 0.018f, 0.027f);

    // Measure smooth height-adaptive coronal centerline `z_cut(y)` strictly on `ref` from head dome
    // all the way down the proximal shaft (`ref_y_cut`) so the entire museum coronal section opens
    // cleanly with ZERO horizontal X-Ray density step and 100% FIXED TOPOLOGY (`morph=1`)!
    constexpr int kZBins = 20;
    std::array<float, kZBins> ref_z_bin{};
    std::array<int, kZBins> ref_z_cnt{};
    for (size_t i = 0; i < nv; ++i) {
      const float ry = ref.positions[i * 3u + 1u];
      if (ry < ref_y_cut) continue;
      const float u = std::clamp((ry - ref_y_cut) / std::max(0.05f, ref_bb.mx.y - ref_y_cut), 0.0f, 0.999f);
      const int bi = static_cast<int>(u * static_cast<float>(kZBins));
      ref_z_bin[static_cast<size_t>(bi)] += ref.positions[i * 3u + 2u];
      ref_z_cnt[static_cast<size_t>(bi)] += 1;
    }
    float fallback_z = ref_bb.ctr.z;
    for (int bi = 0; bi < kZBins; ++bi) {
      if (ref_z_cnt[static_cast<size_t>(bi)] > 0) {
        ref_z_bin[static_cast<size_t>(bi)] /= static_cast<float>(ref_z_cnt[static_cast<size_t>(bi)]);
        fallback_z = ref_z_bin[static_cast<size_t>(bi)];
      } else {
        ref_z_bin[static_cast<size_t>(bi)] = fallback_z;
      }
    }
    auto sample_ref_z = [&](float ry) -> float {
      const float f = std::clamp((ry - ref_y_cut) / std::max(0.05f, ref_bb.mx.y - ref_y_cut), 0.0f, 1.0f) *
                      static_cast<float>(kZBins - 1);
      const int i0 = std::clamp(static_cast<int>(f), 0, kZBins - 1);
      const int i1 = std::min(kZBins - 1, i0 + 1);
      const float t = f - static_cast<float>(i0);
      return ref_z_bin[static_cast<size_t>(i0)] * (1.0f - t) + ref_z_bin[static_cast<size_t>(i1)] * t + 0.0018f;
    };
    coronal_z_live = 0.50f * head_ctr.z + 0.25f * gt_peak.z + 0.25f * calcar.z + 0.0018f;

    // Exact-plane full-length coronal anterior hemisection cutaway of proximal CT Femur_R (`morph=1`!)
    // + SOLID DOUBLE-WALLED INNER CORTICAL SHELL (eliminates GL_CULL_FACE invisible back-wall!)
    std::vector<float> phi(nv, -1.0f);
    for (size_t i = 0; i < nv; ++i) {
      const float ry = ref.positions[i * 3u + 1u];
      const float rz = ref.positions[i * 3u + 2u];
      phi[i] = rz - sample_ref_z(ry);
    }

    ProceduralBoneMesh prox;
    prox.fma_id = "FMA:9611";
    prox.name = "Femur_R_ProximalCortex";
    prox.material = BoneMaterialKind::CorticalBone;
    prox.hounsfield_units = ct_femur_r->hounsfield_units;
    prox.represented_bone_count = 1u;
    const bool has_ao = (ct_femur_r->vertex_ao.size() == nv);

    std::vector<int32_t> remap(nv, -1);
    std::unordered_map<uint64_t, uint32_t> edge_vert;
    edge_vert.reserve(512u);

    auto emit_orig = [&](uint32_t v) -> uint32_t {
      if (remap[v] >= 0) return static_cast<uint32_t>(remap[v]);
      const uint32_t nid = static_cast<uint32_t>(prox.positions.size() / 3u);
      remap[v] = static_cast<int32_t>(nid);
      prox.positions.push_back(ct_femur_r->positions[v * 3u + 0u]);
      prox.positions.push_back(ct_femur_r->positions[v * 3u + 1u]);
      prox.positions.push_back(ct_femur_r->positions[v * 3u + 2u]);
      prox.vertex_ao.push_back(has_ao ? ct_femur_r->vertex_ao[v] : 228u);
      return nid;
    };

    auto emit_interp = [&](uint32_t a, uint32_t b_i) -> uint32_t {
      const uint32_t lo = std::min(a, b_i), hi = std::max(a, b_i);
      const uint64_t key = (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
      auto it = edge_vert.find(key);
      if (it != edge_vert.end()) return it->second;
      const float pa = phi[lo], pb = phi[hi];
      const float denom = pb - pa;
      const float t = (std::fabs(denom) > 1e-9f) ? std::clamp(-pa / denom, 0.0f, 1.0f) : 0.5f;
      const float om = 1.0f - t;
      const uint32_t nid = static_cast<uint32_t>(prox.positions.size() / 3u);
      prox.positions.push_back(ct_femur_r->positions[lo * 3u + 0u] * om + ct_femur_r->positions[hi * 3u + 0u] * t);
      prox.positions.push_back(ct_femur_r->positions[lo * 3u + 1u] * om + ct_femur_r->positions[hi * 3u + 1u] * t);
      prox.positions.push_back(ct_femur_r->positions[lo * 3u + 2u] * om + ct_femur_r->positions[hi * 3u + 2u] * t);
      const uint8_t ao_a = has_ao ? ct_femur_r->vertex_ao[lo] : 228u;
      const uint8_t ao_b = has_ao ? ct_femur_r->vertex_ao[hi] : 228u;
      prox.vertex_ao.push_back(static_cast<uint8_t>(std::clamp(static_cast<int>(ao_a * om + ao_b * t), 165, 245)));
      edge_vert.emplace(key, nid);
      return nid;
    };

    std::vector<std::pair<uint32_t, uint32_t>> cut_edges;
    cut_edges.reserve(512u);

    for (size_t t = 0; t + 2 < ct_femur_r->indices.size(); t += 3u) {
      const uint32_t idx[3] = {ct_femur_r->indices[t], ct_femur_r->indices[t + 1u], ct_femur_r->indices[t + 2u]};
      if (idx[0] >= nv || idx[1] >= nv || idx[2] >= nv) continue;
      const float cy = (ref.positions[idx[0] * 3u + 1u] + ref.positions[idx[1] * 3u + 1u] +
                        ref.positions[idx[2] * 3u + 1u]) / 3.0f;
      if (cy < ref_y_cut) continue;
      const bool in[3] = {phi[idx[0]] <= 0.0f, phi[idx[1]] <= 0.0f, phi[idx[2]] <= 0.0f};
      const int n_in = (in[0] ? 1 : 0) + (in[1] ? 1 : 0) + (in[2] ? 1 : 0);
      if (n_in == 0) continue;
      if (n_in == 3) {
        prox.indices.push_back(emit_orig(idx[0]));
        prox.indices.push_back(emit_orig(idx[1]));
        prox.indices.push_back(emit_orig(idx[2]));
      } else if (n_in == 1) {
        int k = in[0] ? 0 : (in[1] ? 1 : 2);
        const uint32_t v0 = idx[k], v1 = idx[(k + 1) % 3], v2 = idx[(k + 2) % 3];
        const uint32_t e0 = emit_orig(v0);
        const uint32_t e1 = emit_interp(v0, v1);
        const uint32_t e2 = emit_interp(v0, v2);
        prox.indices.push_back(e0); prox.indices.push_back(e1); prox.indices.push_back(e2);
        cut_edges.emplace_back(e1, e2);
      } else {
        int k = !in[0] ? 0 : (!in[1] ? 1 : 2);
        const uint32_t v_out = idx[k], v1 = idx[(k + 1) % 3], v2 = idx[(k + 2) % 3];
        const uint32_t o1 = emit_orig(v1);
        const uint32_t o2 = emit_orig(v2);
        const uint32_t c1 = emit_interp(v_out, v1);
        const uint32_t c2 = emit_interp(v_out, v2);
        prox.indices.push_back(o1); prox.indices.push_back(o2); prox.indices.push_back(c2);
        prox.indices.push_back(o1); prox.indices.push_back(c2); prox.indices.push_back(c1);
        cut_edges.emplace_back(c2, c1);
      }
    }

    // Build SOLID DOUBLE-WALLED ENDOSTEAL BACK-SHELL (reversed winding facing into the coronal cavity!)
    // offset inward by variable physiological cortical thickness (1.4 mm femoral head -> 4.4 mm Calcar & shaft!)
    // and stitch cleanly along every cut edge -> 100% solid carved bone bowl with ZERO backface culling holes!
    compute_normals(prox, 228u);
    const size_t outer_nv = prox.positions.size() / 3u;
    const size_t outer_ni = prox.indices.size();
    const Vec3 sh_axis_c = {0.50f * (calcar.x + lat_cort.x), 0.50f * (calcar.y + lat_cort.y), coronal_z_live};
    const Vec3 neck_axis_c = head_ctr * 0.50f + (calcar + gt_peak) * 0.25f;
    prox.positions.resize(outer_nv * 2u * 3u);
    prox.vertex_ao.resize(outer_nv * 2u, 198u);
    for (size_t i = 0; i < outer_nv; ++i) {
      const Vec3 p{prox.positions[i * 3u], prox.positions[i * 3u + 1u], prox.positions[i * 3u + 2u]};
      const Vec3 n{prox.normals[i * 3u], prox.normals[i * 3u + 1u], prox.normals[i * 3u + 2u]};
      const float d_h = length(p - head_ctr);
      const Vec3 local_ctr = (d_h < head_r * 1.25f) ? head_ctr
                           : ((p.y > calcar.y - 0.015f) ? neck_axis_c : Vec3{shaft_mid.x, p.y, shaft_mid.z});
      const Vec3 to_ctr = normalize(local_ctr - p);
      // Blend inward surface normal with radial bone-center vector -> ZERO outward crease spikes!
      const Vec3 dir_in = normalize(n * -0.58f + to_ctr * 0.42f);
      const float u_head = std::clamp(1.0f - d_h / (head_r * 1.55f), 0.0f, 1.0f);
      const float u_med  = (p.x > sh_axis_c.x && p.y < head_ctr.y - 0.02f) ? 1.0f : 0.0f;
      const float wall_m = (0.0030f + 0.0012f * u_med) * (1.0f - 0.55f * u_head);
      const Vec3 pin = p + dir_in * wall_m;
      const size_t ii = outer_nv + i;
      prox.positions[ii * 3u + 0u] = pin.x;
      prox.positions[ii * 3u + 1u] = pin.y;
      prox.positions[ii * 3u + 2u] = pin.z;
      prox.vertex_ao[ii] = 186u;
    }
    prox.indices.reserve(outer_ni * 2u + cut_edges.size() * 6u);
    for (size_t t = 0; t + 2 < outer_ni; t += 3u) {
      prox.indices.push_back(static_cast<uint32_t>(outer_nv) + prox.indices[t + 0u]);
      prox.indices.push_back(static_cast<uint32_t>(outer_nv) + prox.indices[t + 2u]);
      prox.indices.push_back(static_cast<uint32_t>(outer_nv) + prox.indices[t + 1u]);
    }
    for (const auto& [ea, eb] : cut_edges) {
      const uint32_t ia = static_cast<uint32_t>(outer_nv) + ea;
      const uint32_t ib = static_cast<uint32_t>(outer_nv) + eb;
      prox.indices.push_back(ea); prox.indices.push_back(ib); prox.indices.push_back(eb);
      prox.indices.push_back(ea); prox.indices.push_back(ia); prox.indices.push_back(ib);
    }

    compute_normals(prox, 228u);
    if (!prox.indices.empty()) skel.parts.push_back(std::move(prox));

    // Fixed-topology upper diaphyseal medullary canal seated cleanly INSIDE the open posterior cortical hollow!
    {
      ProceduralBoneMesh prox_med;
      prox_med.fma_id = "FMA:9915";
      prox_med.name = "Femur_R_ProximalMedullaryCanal";
      prox_med.material = BoneMaterialKind::EndostealMarrow;
      prox_med.hounsfield_units = -45.0f;
      const float age_m = static_cast<float>(std::clamp((genome.age_years - 25.0) / 60.0, 0.0, 1.0));
      const float r_m = (0.0066f + 0.0018f * age_m) * static_cast<float>(genome.height_m / 1.70);
      const Vec3 med_top = calcar * 0.52f + lat_cort * 0.48f + Vec3{0.0f, -0.014f, -0.0018f};
      const Vec3 med_mid = {shaft_mid.x, shaft_mid.y, shaft_mid.z - 0.0008f};
      const Vec3 med_bot = {shaft_mid.x, bb.mx.y - 0.52f * span_y, shaft_mid.z - 0.0008f};
      append_tube(prox_med, {med_top, (med_top + med_mid) * 0.5f, med_mid, med_bot},
                  {r_m * 0.80f, r_m * 0.86f, r_m * 0.82f, r_m * 0.78f}, 14, 168u, true);
      // Recessed warm endosteal marrow backing cleanly tucked behind the spongiosa pores!
      const Vec3 h_bk = head_ctr + Vec3{-0.002f, -0.001f, -0.0068f};
      const Vec3 n_bk = (head_ctr * 0.50f + (calcar + gt_peak) * 0.25f) + Vec3{0.0f, 0.0f, -0.0062f};
      const Vec3 g_bk = (gt_peak * 0.55f + lat_cort * 0.45f) + Vec3{0.003f, 0.004f, -0.0062f};
      append_ellipsoid(prox_med, h_bk, {head_r * 0.62f, head_r * 0.62f, 0.0038f}, 10, 14, 148u);
      append_tube(prox_med, {h_bk, n_bk, med_top}, {head_r * 0.38f, 0.0088f, r_m * 0.76f}, 10, 148u, true);
      append_ellipsoid(prox_med, g_bk, {0.0100f, 0.0148f, 0.0038f}, 8, 12, 148u);
      compute_normals(prox_med, 162u);
      skel.parts.push_back(std::move(prox_med));
    }
  } else {
    // Procedural fallback proximal femur shell & medullary canal when CT SSM is absent (unit tests!)
    ProceduralBoneMesh prox;
    prox.fma_id = "FMA:9611";
    prox.name = "Femur_R_ProximalCortex";
    prox.material = BoneMaterialKind::CorticalBone;
    prox.hounsfield_units = 1420.0f;
    prox.represented_bone_count = 1u;
    append_ellipsoid(prox, head_ctr, {head_r, head_r, head_r}, 12, 16, 232u);
    append_tube(prox, {head_ctr, (head_ctr + calcar) * 0.5f, calcar, shaft_mid},
                {0.016f, 0.0145f, 0.017f, 0.0145f}, 14, 228u, true);
    append_ellipsoid(prox, gt_peak, {0.018f, 0.022f, 0.016f}, 10, 12, 224u);
    compute_normals(prox, 228u);
    skel.parts.push_back(std::move(prox));

    ProceduralBoneMesh med;
    med.fma_id = "FMA:9915";
    med.name = "Femur_R_ProximalMedullaryCanal";
    med.material = BoneMaterialKind::EndostealMarrow;
    med.hounsfield_units = -45.0f;
    append_tube(med, {calcar + Vec3{-0.008f, -0.010f, 0.0f}, shaft_mid}, {0.0085f, 0.0075f}, 12, 170u, true);
    compute_normals(med, 170u);
    skel.parts.push_back(std::move(med));
  }

  // Singh Index age & osteoporosis trabecular remodeling (PMID:9807585, PMID:9854685, PMID:8250992):
  //   Young adult (28y): Singh Grade 6 -> dense primary compressive, primary tensile & secondary bundles
  //   Elderly / Osteoporotic (82y): Singh Grade 3-4 -> thinned tensile/secondary arches, expanded Ward's Triangle!
  const float age_01 = static_cast<float>(std::clamp((genome.age_years - 28.0) / 57.0, 0.0, 1.1));
  const float osteo_pen =
      (genome.skeletal_pathology.kind == SkeletalPathologyKind::OsteoporosisSevere)
          ? static_cast<float>(0.42 * genome.skeletal_pathology.severity_01)
          : 0.0f;
  const float comp_scale = std::clamp(1.0f - 0.28f * age_01 - 0.30f * osteo_pen, 0.42f, 1.05f);
  const float tens_scale = std::clamp(1.0f - 0.52f * age_01 - 0.35f * osteo_pen, 0.26f, 1.05f);

  // Pull landmarks strictly INSIDE the cortical shaft/neck/head centerlines so 100% of trabecular
  // spongiosa stays enclosed cleanly inside the coronal cutaway cortical walls!
  const Vec3 head_in   = head_ctr + Vec3{-0.0035f, -0.0020f, 0.0f};
  const Vec3 neck_mid  = head_in * 0.50f + (calcar + gt_peak) * 0.25f;
  const Vec3 shaft_top = {0.50f * (calcar.x + lat_cort.x), 0.50f * (calcar.y + lat_cort.y), shaft_mid.z};
  const Vec3 calcar_in = shaft_top * 0.45f + calcar * 0.40f + neck_mid * 0.15f;
  const Vec3 lat_in    = shaft_top * 0.45f + lat_cort * 0.40f + gt_peak * 0.15f;
  const Vec3 gt_in     = gt_peak * 0.54f + neck_mid * 0.30f + shaft_top * 0.16f;

  // 1 & 2. True 3D Anisotropic SDF + Marching Tetrahedra Wolff's Law Cancellous Bone Sponges (`morph=1`!):
  //        - Primary Compressive Trabecular Sponge (Calcar Femorale -> Superior Weight-Bearing Head Dome)
  //        - Primary Tensile & Greater Trochanteric Sponge framing authentic low-density Ward's Triangle!
  {
    FemurTrabecularFrame tf{};
    tf.head_in    = {head_in.x, head_in.y, head_in.z};
    tf.neck_mid   = {neck_mid.x, neck_mid.y, neck_mid.z};
    tf.calcar_in  = {calcar_in.x, calcar_in.y, calcar_in.z};
    tf.lat_in     = {lat_in.x, lat_in.y, lat_in.z};
    tf.gt_in      = {gt_in.x, gt_in.y, gt_in.z};
    tf.shaft_top  = {shaft_top.x, shaft_top.y, shaft_top.z};
    tf.head_r     = head_r;
    tf.coronal_z  = coronal_z_live;
    tf.comp_scale = comp_scale;
    tf.tens_scale = tens_scale;
    tf.age_01     = age_01;
    tf.osteo_pen  = osteo_pen;
    auto sponges = synthesize_femur_trabecular_sponge(tf);
    skel.parts.push_back(std::move(sponges.primary_compressive));
    skel.parts.push_back(std::move(sponges.primary_tensile_and_troch));
  }

  // 3. Ward's Triangle (Trigonum Wardi) Recessed Low-BMD Marrow Cavity (age & osteoporosis expandable!)
  {
    ProceduralBoneMesh ward;
    ward.fma_id = "FMA:24018_WARD";
    ward.name = "Femur_R_WardsTriangleVoid";
    ward.material = BoneMaterialKind::EndostealMarrow;
    ward.hounsfield_units = 45.0f;  // Low-BMD yellow marrow void (PMID:9807585)
    const Vec3 ward_ctr = neck_mid + Vec3{-0.0028f, -0.0020f, -0.0038f};
    const float w_expand = 1.0f + 0.42f * age_01 + 0.35f * osteo_pen;
    append_ellipsoid(ward, ward_ctr, {0.0046f * w_expand, 0.0052f * w_expand, 0.0032f * w_expand}, 8, 12, 138u);
    compute_normals(ward, 138u);
    skel.parts.push_back(std::move(ward));
  }

  // 4. Diaphyseal Nutrient Artery & Foramen (`Foramen nutricium` along posterior `Linea aspera`)
  //    Enters posterior cortex & ascends obliquely PROXIMALLY into the femoral medullary canal!
  {
    ProceduralBoneMesh nut;
    nut.fma_id = "FMA:43898";
    nut.name = "Femur_R_NutrientForamen_LineaAspera";
    nut.material = BoneMaterialKind::ArterialCanal;
    nut.hounsfield_units = 60.0f;
    append_tube(nut, {
        shaft_mid + Vec3{ 0.003f, -0.022f, -0.026f},
        shaft_mid + Vec3{ 0.001f, -0.012f, -0.016f},  // Posterior cortical entry on Linea aspera
        shaft_mid + Vec3{ 0.000f,  0.004f, -0.004f},  // Oblique proximal intracortical canal
        shaft_mid + Vec3{-0.001f,  0.028f,  0.000f},  // Ascending medullary branch
    }, {0.0014f, 0.00125f, 0.0011f, 0.0009f}, 10, 232u, true);
    // Ascending/descending intramedullary bifurcation toward metaphysis
    append_tube(nut, {
        shaft_mid + Vec3{ 0.000f,  0.004f, -0.004f},
        shaft_mid + Vec3{-0.001f, -0.024f,  0.000f},
    }, {0.00095f, 0.00075f}, 8, 228u, true);
    compute_normals(nut, 232u);
    skel.parts.push_back(std::move(nut));
  }

  skel.canonical_bones_synthesized = 1u;
  return skel;
}

FemurMicroAuditReport audit_femur_trabecular_specimen(
    const ProceduralSkeleton& skel, const BodyGenome& genome) noexcept {
  FemurMicroAuditReport r{};
  const float age_01 = static_cast<float>(std::clamp((genome.age_years - 28.0) / 57.0, 0.0, 1.0));
  const int osteo_drop =
      (genome.skeletal_pathology.kind == SkeletalPathologyKind::OsteoporosisSevere)
          ? static_cast<int>(std::lround(2.0 * genome.skeletal_pathology.severity_01))
          : 0;
  r.singh_index_grade = std::clamp(6 - static_cast<int>(std::lround(2.4f * age_01)) - osteo_drop, 2, 6);
  for (const auto& p : skel.parts) {
    if (p.indices.empty()) continue;
    if (p.name.find("ProximalCortex") != std::string::npos) r.has_proximal_cortex = true;
    if (p.name.find("MedullaryCanal") != std::string::npos) r.has_medullary_canal = true;
    if (p.name.find("PrimaryCompressive") != std::string::npos) r.has_primary_compressive_trabs = true;
    if (p.name.find("PrimaryTensile") != std::string::npos) r.has_primary_tensile_trabs = true;
    if (p.name.find("WardsTriangle") != std::string::npos) r.has_wards_triangle_void = true;
    if (p.name.find("NutrientForamen") != std::string::npos) r.has_nutrient_foramen_artery = true;
  }
  return r;
}

void append_cervical_micro_neurovascular(ProceduralSkeleton& skel, const BodyGenome& genome) {
  (void)genome;
  // Collect C1..C7 actual CT meshes & bboxes from the isolated cervical spine
  std::array<const ProceduralBoneMesh*, 7> cm{};
  std::array<BBox, 7> cb{};
  for (int i = 0; i < 7; ++i) {
    const std::string nm = "C" + std::to_string(i + 1);
    for (const auto& p : skel.parts) {
      if (p.name == nm) {
        cm[static_cast<size_t>(i)] = &p;
        cb[static_cast<size_t>(i)] = mesh_bbox(p);
        break;
      }
    }
  }
  if (!cb[0].valid || !cb[5].valid) return;

  // Chaikin spline smoother for organic vascular & neural trajectories
  auto chaikin = [](std::vector<Vec3>& pts, std::vector<float>& rads, int iters) {
    for (int it = 0; it < iters && pts.size() >= 3u; ++it) {
      std::vector<Vec3> np;
      std::vector<float> nr;
      np.reserve(pts.size() * 2u);
      nr.reserve(rads.size() * 2u);
      np.push_back(pts.front());
      nr.push_back(rads.front());
      for (size_t i = 0; i + 1 < pts.size(); ++i) {
        np.push_back(pts[i] * 0.75f + pts[i + 1u] * 0.25f);
        nr.push_back(rads[i] * 0.75f + rads[i + 1u] * 0.25f);
        np.push_back(pts[i] * 0.25f + pts[i + 1u] * 0.75f);
        nr.push_back(rads[i] * 0.25f + rads[i + 1u] * 0.75f);
      }
      np.push_back(pts.back());
      nr.push_back(rads.back());
      pts = std::move(np);
      rads = std::move(nr);
    }
  };

  // Measure actual open vertebral canal Z center and bilateral Foramen Transversarium centers from CT meshes!
  std::array<float, 7> canal_z{};
  std::array<float, 7> ft_x_abs{};
  std::array<float, 7> ft_z{};
  float c1_arch_top_y = cb[0].mx.y;
  for (int i = 0; i < 7; ++i) {
    if (!cb[static_cast<size_t>(i)].valid || !cm[static_cast<size_t>(i)]) continue;
    const auto& b = cb[static_cast<size_t>(i)];
    const auto& m = *cm[static_cast<size_t>(i)];
    const float hw = 0.5f * (b.mx.x - b.mn.x);
    const float sz = b.mx.z - b.mn.z;
    // Open vertebral foramen sits between posterior vertebral body (~65% Z) and anterior lamina (~32% Z)
    canal_z[static_cast<size_t>(i)] = b.mn.z + ((i == 0) ? 0.46f : 0.48f) * sz;

    // Measure lateral transverse-process compartment to locate bilateral Foramina Transversaria accurately!
    double sum_x = 0.0, sum_z = 0.0;
    int cnt = 0;
    const float x_lo = (i == 0) ? 0.56f * hw : 0.50f * hw;
    const float x_hi = (i == 0) ? 0.80f * hw : 0.76f * hw;
    const size_t nv = m.positions.size() / 3u;
    for (size_t v = 0; v < nv; ++v) {
      const float ax = std::fabs(m.positions[v * 3u] - b.ctr.x);
      const float y = m.positions[v * 3u + 1u];
      const float z = m.positions[v * 3u + 2u];
      if (ax >= x_lo && ax <= x_hi) {
        sum_x += static_cast<double>(ax);
        sum_z += static_cast<double>(z);
        ++cnt;
      }
      if (i == 0 && ax >= 0.22f * hw && ax <= 0.52f * hw && z < b.ctr.z) {
        c1_arch_top_y = std::max(c1_arch_top_y, y);
      }
    }
    if (cnt >= 8) {
      ft_x_abs[static_cast<size_t>(i)] = static_cast<float>(sum_x / static_cast<double>(cnt));
      ft_z[static_cast<size_t>(i)] = static_cast<float>(sum_z / static_cast<double>(cnt));
    } else {
      ft_x_abs[static_cast<size_t>(i)] = hw * ((i == 0) ? 0.68f : 0.60f);
      ft_z[static_cast<size_t>(i)] = b.ctr.z + ((i == 0) ? 0.002f : 0.004f);
    }
  }

  // 1. Bilateral Vertebral Arteries (`A. vertebralis`) ascending cleanly through C6->C1 `Foramina transversaria`
  //    and looping smoothly posteromedially ABOVE the C1 posterior arch (`Sulcus arteriae vertebralis`) -> ZERO C1/C2 bone clip!
  ProceduralBoneMesh va;
  va.fma_id = "FMA:3956";
  va.name = "Cervical_VertebralArteries_ForaminaTransversaria";
  va.material = BoneMaterialKind::ArterialCanal;
  va.hounsfield_units = 62.0f;

  ProceduralBoneMesh nerves;
  nerves.fma_id = "FMA:5861";
  nerves.name = "Cervical_SpinalCord_NerveRoots_C1C7";
  nerves.material = BoneMaterialKind::NeuralCanal;
  nerves.hounsfield_units = 52.0f;

  // 2. Organic Elliptical Cervical Spinal Cord (`Intumescentia cervicalis` C4-C6 enlargement + median sulci!)
  std::vector<Vec3> cord_pts;
  std::vector<float> cord_rx;
  std::vector<float> cord_rz;
  // Extend gracefully 6 mm below C7 and 7 mm above C1 into medulla transition
  if (cb[6].valid) {
    cord_pts.push_back({cb[6].ctr.x, cb[6].mn.y - 0.005f, canal_z[6]});
    cord_rx.push_back(0.0058f); cord_rz.push_back(0.0044f);
  }
  for (int i = 6; i >= 0; --i) {
    if (!cb[static_cast<size_t>(i)].valid) continue;
    const auto& b = cb[static_cast<size_t>(i)];
    cord_pts.push_back({b.ctr.x, b.ctr.y, canal_z[static_cast<size_t>(i)]});
    // Authentic Cervical Enlargement (Intumescentia cervicalis) peaking over C4-C6 (indices 3..5)
    const float enl = (i >= 3 && i <= 5) ? 1.14f : ((i == 2 || i == 6) ? 1.06f : 0.96f);
    cord_rx.push_back(0.0061f * enl);
    cord_rz.push_back(0.0046f * (0.96f + 0.04f * enl));
  }
  if (cb[0].valid) {
    cord_pts.push_back({cb[0].ctr.x, cb[0].mx.y + 0.007f, canal_z[0] + 0.001f});
    cord_rx.push_back(0.0058f); cord_rz.push_back(0.0047f);
  }
  if (cord_pts.size() >= 3u) {
    // Chaikin smooth center & bilateral elliptical radii
    for (int it = 0; it < 3; ++it) {
      std::vector<Vec3> np;
      std::vector<float> nrx, nrz;
      np.push_back(cord_pts.front()); nrx.push_back(cord_rx.front()); nrz.push_back(cord_rz.front());
      for (size_t i = 0; i + 1 < cord_pts.size(); ++i) {
        np.push_back(cord_pts[i] * 0.75f + cord_pts[i + 1u] * 0.25f);
        nrx.push_back(cord_rx[i] * 0.75f + cord_rx[i + 1u] * 0.25f);
        nrz.push_back(cord_rz[i] * 0.75f + cord_rz[i + 1u] * 0.25f);
        np.push_back(cord_pts[i] * 0.25f + cord_pts[i + 1u] * 0.75f);
        nrx.push_back(cord_rx[i] * 0.25f + cord_rx[i + 1u] * 0.75f);
        nrz.push_back(cord_rz[i] * 0.25f + cord_rz[i + 1u] * 0.75f);
      }
      np.push_back(cord_pts.back()); nrx.push_back(cord_rx.back()); nrz.push_back(cord_rz.back());
      cord_pts = std::move(np); cord_rx = std::move(nrx); cord_rz = std::move(nrz);
    }
    // Emit elliptical spinal cord with anterior median fissure (sin=-1 -> +Z) & posterior median sulcus (-Z)!
    constexpr int kSegs = 20;
    const uint32_t base_v = static_cast<uint32_t>(nerves.positions.size() / 3u);
    const size_t n = cord_pts.size();
    for (size_t i = 0; i < n; ++i) {
      const float t_end = (i == 0 || i + 1 == n) ? 0.88f : 1.0f;
      const float rx = cord_rx[i] * t_end;
      const float rz = cord_rz[i] * t_end;
      for (int s = 0; s < kSegs; ++s) {
        const float th = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kSegs);
        const float ct = std::cos(th), st = std::sin(th);
        // Subtle anterior median fissure (+Z, st ~ +1) & posterior median sulcus (-Z, st ~ -1)
        const float fiss_ant = std::exp(-14.0f * ct * ct) * std::max(0.0f, st);
        const float sulc_post = std::exp(-18.0f * ct * ct) * std::max(0.0f, -st);
        const float r_mod = 1.0f - 0.14f * fiss_ant - 0.08f * sulc_post;
        const Vec3 q{cord_pts[i].x + ct * rx * r_mod, cord_pts[i].y, cord_pts[i].z + st * rz * r_mod};
        nerves.positions.push_back(q.x);
        nerves.positions.push_back(q.y);
        nerves.positions.push_back(q.z);
        const int ao = std::clamp(static_cast<int>(236.0f - 28.0f * fiss_ant - 18.0f * sulc_post), 195, 240);
        nerves.vertex_ao.push_back(static_cast<uint8_t>(ao));
      }
    }
    for (size_t i = 0; i + 1 < n; ++i) {
      for (int s = 0; s < kSegs; ++s) {
        const int sn = (s + 1) % kSegs;
        const uint32_t i0 = base_v + static_cast<uint32_t>(i * kSegs + s);
        const uint32_t i1 = base_v + static_cast<uint32_t>(i * kSegs + sn);
        const uint32_t i2 = base_v + static_cast<uint32_t>((i + 1u) * kSegs + s);
        const uint32_t i3 = base_v + static_cast<uint32_t>((i + 1u) * kSegs + sn);
        // Increasing i goes +Y, increasing s goes +X -> +Z: cross(T_i (+Y), T_s (+Z at +X)) = +X outward!
        nerves.indices.push_back(i0); nerves.indices.push_back(i2); nerves.indices.push_back(i1);
        nerves.indices.push_back(i1); nerves.indices.push_back(i2); nerves.indices.push_back(i3);
      }
    }
    // Smooth dome-rounded endcaps so the top/bottom spinal cord sections look organic (no flat cylinder cut!)
    const uint32_t c_bot = static_cast<uint32_t>(nerves.positions.size() / 3u);
    nerves.positions.push_back(cord_pts.front().x); nerves.positions.push_back(cord_pts.front().y - 0.0022f); nerves.positions.push_back(cord_pts.front().z);
    nerves.vertex_ao.push_back(224u);
    const uint32_t c_top = c_bot + 1u;
    nerves.positions.push_back(cord_pts.back().x); nerves.positions.push_back(cord_pts.back().y + 0.0024f); nerves.positions.push_back(cord_pts.back().z);
    nerves.vertex_ao.push_back(228u);
    const uint32_t top_r = base_v + static_cast<uint32_t>((n - 1u) * kSegs);
    for (int s = 0; s < kSegs; ++s) {
      const int sn = (s + 1) % kSegs;
      nerves.indices.push_back(c_bot); nerves.indices.push_back(base_v + static_cast<uint32_t>(s)); nerves.indices.push_back(base_v + static_cast<uint32_t>(sn));
      nerves.indices.push_back(c_top); nerves.indices.push_back(top_r + static_cast<uint32_t>(sn)); nerves.indices.push_back(top_r + static_cast<uint32_t>(s));
    }
  }

  for (float sgn : {-1.0f, 1.0f}) {
    std::vector<Vec3> pts;
    std::vector<float> rads;
    const auto& c6 = cb[5];
    // V1 pre-foraminal ascent entering C6 transverse foramen cleanly from below
    pts.push_back({c6.ctr.x + sgn * ft_x_abs[5] * 0.96f, c6.mn.y - 0.012f, ft_z[5] + 0.002f});
    rads.push_back(0.0020f);
    // V2 foraminal segment ascending straight through C6 -> C5 -> C4 -> C3 -> C2 transverse foramina
    for (int i = 5; i >= 1; --i) {
      if (!cb[static_cast<size_t>(i)].valid) continue;
      const auto& b = cb[static_cast<size_t>(i)];
      const float x_pos = b.ctr.x + sgn * ft_x_abs[static_cast<size_t>(i)];
      pts.push_back({x_pos, b.ctr.y, ft_z[static_cast<size_t>(i)]});
      rads.push_back(0.0019f);
    }
    // Smooth lateral step from C2 foramen out to C1 wide transverse foramen (clears C2-C1 lateral mass!)
    const auto& c1 = cb[0];
    const auto& c2 = cb[1];
    const float w1 = 0.5f * (c1.mx.x - c1.mn.x);
    pts.push_back({c1.ctr.x + sgn * (ft_x_abs[0] * 0.96f), 0.5f * (c2.mx.y + c1.mn.y), ft_z[0] + 0.001f});
    rads.push_back(0.0019f);
    pts.push_back({c1.ctr.x + sgn * ft_x_abs[0], c1.ctr.y + 0.002f, ft_z[0]});
    rads.push_back(0.0019f);
    // V3 suboccipital horizontal loop curving posteromedially CLEARLY ABOVE Sulcus arteriae vertebralis on C1!
    pts.push_back({c1.ctr.x + sgn * w1 * 0.60f, c1_arch_top_y + 0.0032f, canal_z[0] - 0.003f});
    rads.push_back(0.0018f);
    pts.push_back({c1.ctr.x + sgn * w1 * 0.34f, c1_arch_top_y + 0.0046f, canal_z[0] - 0.002f});
    rads.push_back(0.0018f);
    // V4 intracranial ascent curving medially into Foramen Magnum toward basilar confluence
    pts.push_back({c1.ctr.x + sgn * w1 * 0.16f, c1_arch_top_y + 0.0110f, canal_z[0] + 0.002f});
    rads.push_back(0.0017f);
    chaikin(pts, rads, 3);
    append_tube(va, pts, rads, 14, 234u, true);

    // Exiting cervical spinal nerves (C2..C7) with paired dorsal + ventral rootlets, fusiform Dorsal Root Ganglion
    // seated strictly inside each open anterior Foramen Intervertebrale (ZERO lamina/facet clipping!)
    for (int i = 0; i < 6; ++i) {
      if (!cb[static_cast<size_t>(i)].valid || !cb[static_cast<size_t>(i + 1)].valid) continue;
      const auto& bu = cb[static_cast<size_t>(i)];
      const auto& bl = cb[static_cast<size_t>(i + 1)];
      const float hw = 0.5f * (bl.mx.x - bl.mn.x);
      // Open Foramen Intervertebrale sits at disc height & anterolateral to facet column (tucked forward for C6-C7!)
      const float y_ivf = (i == 0) ? (0.34f * bu.mn.y + 0.66f * bl.mx.y)
                                   : (0.44f * bu.mn.y + 0.56f * bl.mx.y);
      const float z_fwd = (i >= 4) ? 0.0055f : 0.0032f;
      const float z_ivf = 0.5f * (canal_z[static_cast<size_t>(i)] + canal_z[static_cast<size_t>(i + 1)]) + z_fwd;
      const float x_cord = 0.5f * (bu.ctr.x + bl.ctr.x);
      const Vec3 drg_pos{x_cord + sgn * hw * 0.52f, y_ivf - 0.0005f, z_ivf};

      // Ventral motor rootlet + Dorsal sensory rootlet emerging from cord into DRG
      std::vector<Vec3> vr = {
          {x_cord + sgn * 0.0048f, y_ivf + 0.0026f, z_ivf + 0.0018f},
          {x_cord + sgn * hw * 0.30f, y_ivf + 0.0010f, z_ivf + 0.0010f},
          drg_pos,
      };
      std::vector<float> vr_r = {0.00085f, 0.00095f, 0.00105f};
      chaikin(vr, vr_r, 2);
      append_tube(nerves, vr, vr_r, 8, 236u, true);

      std::vector<Vec3> dr = {
          {x_cord + sgn * 0.0046f, y_ivf + 0.0030f, z_ivf - 0.0020f},
          {x_cord + sgn * hw * 0.30f, y_ivf + 0.0012f, z_ivf - 0.0010f},
          drg_pos,
      };
      std::vector<float> dr_r = {0.00095f, 0.00105f, 0.00115f};
      chaikin(dr, dr_r, 2);
      append_tube(nerves, dr, dr_r, 8, 236u, true);

      // Organic fusiform Dorsal Root Ganglion (Ganglion spinale) nested inside the foramen!
      append_ellipsoid(nerves, drg_pos, {0.0022f, 0.0018f, 0.0017f}, 8, 10, 238u);

      // Mixed cervical spinal nerve curving gracefully anterolaterally & inferiorly (brachial plexus slope!)
      std::vector<Vec3> trunk = {
          drg_pos,
          {x_cord + sgn * hw * 0.78f, y_ivf - 0.0038f, z_ivf + 0.0030f},
          {x_cord + sgn * hw * 1.00f, y_ivf - 0.0092f, z_ivf + 0.0068f},
          {x_cord + sgn * hw * 1.12f, y_ivf - 0.0145f, z_ivf + 0.0098f},
      };
      std::vector<float> tr_r = {0.00150f, 0.00135f, 0.00110f, 0.00060f};
      chaikin(trunk, tr_r, 2);
      append_tube(nerves, trunk, tr_r, 10, 236u, true);
    }
  }
  compute_normals(va, 234u);
  compute_normals(nerves, 234u);
  skel.parts.push_back(std::move(va));
  skel.parts.push_back(std::move(nerves));
}


}  // namespace bs::anatomy
