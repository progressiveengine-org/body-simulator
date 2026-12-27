// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Wolff's-Law enthesis cortical sculpting and live-surface anchor resolution.
 *
 * Verbatim slice of `src/anatomy/skeleton_entheses.cpp` (surface projection, cortical relief sculpting, anchor resolution, name lookup).
 */
#include "anatomy/entheses/entheses_common.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "anatomy/skeleton_entheses.h"
#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {

namespace entheses_detail {

BoneBBox compute_bbox(const ProceduralBoneMesh& b) {
  BoneBBox bb;
  const size_t nv = b.positions.size() / 3u;
  for (size_t i = 0; i < nv; ++i) {
    const float x = b.positions[i * 3u + 0u];
    const float y = b.positions[i * 3u + 1u];
    const float z = b.positions[i * 3u + 2u];
    bb.mn.x = std::min(bb.mn.x, x); bb.mx.x = std::max(bb.mx.x, x);
    bb.mn.y = std::min(bb.mn.y, y); bb.mx.y = std::max(bb.mx.y, y);
    bb.mn.z = std::min(bb.mn.z, z); bb.mx.z = std::max(bb.mx.z, z);
  }
  bb.span = {std::max(1e-4f, bb.mx.x - bb.mn.x),
             std::max(1e-4f, bb.mx.y - bb.mn.y),
             std::max(1e-4f, bb.mx.z - bb.mn.z)};
  return bb;
}

void recompute_bone_normals(ProceduralBoneMesh& m) {
  const size_t nv = m.positions.size() / 3u;
  m.normals.assign(nv * 3u, 0.0f);
  for (size_t t = 0; t + 2 < m.indices.size(); t += 3u) {
    const uint32_t i0 = m.indices[t], i1 = m.indices[t + 1u], i2 = m.indices[t + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const Vec3f p0{m.positions[i0 * 3u], m.positions[i0 * 3u + 1u], m.positions[i0 * 3u + 2u]};
    const Vec3f p1{m.positions[i1 * 3u], m.positions[i1 * 3u + 1u], m.positions[i1 * 3u + 2u]};
    const Vec3f p2{m.positions[i2 * 3u], m.positions[i2 * 3u + 1u], m.positions[i2 * 3u + 2u]};
    const Vec3f fn = cross3(p1 - p0, p2 - p0);
    for (uint32_t k : {i0, i1, i2}) {
      m.normals[k * 3u + 0u] += fn.x;
      m.normals[k * 3u + 1u] += fn.y;
      m.normals[k * 3u + 2u] += fn.z;
    }
  }
  for (size_t i = 0; i < nv; ++i) {
    const Vec3f nn = norm3({m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]});
    m.normals[i * 3u + 0u] = nn.x;
    m.normals[i * 3u + 1u] = nn.y;
    m.normals[i * 3u + 2u] = nn.z;
  }
}

bool project_site_to_bone(
    const ProceduralBoneMesh& bone, const EnthesisSiteSpec& spec, const BoneBBox& bb,
    Vec3f& out_center, Vec3f& out_normal, Vec3f& out_tangent) {
  const size_t nv = bone.positions.size() / 3u;
  if (nv == 0u) return false;
  const bool has_norm = (bone.normals.size() == nv * 3u);
  const float side_sgn = (spec.side < 0) ? -1.0f : 1.0f;

  // Map normalized bone coordinates into live world-space bounding box.
  // For paired bones (`side != 0`), u_x=0 is MEDIAL, u_x=1 is LATERAL (mirrored across Left/Right).
  float tx = 0.0f;
  if (spec.side > 0) {
    tx = bb.mn.x + spec.u_x * bb.span.x;
  } else if (spec.side < 0) {
    tx = bb.mx.x - spec.u_x * bb.span.x;
  } else {
    tx = bb.mn.x + spec.u_x * bb.span.x;
  }
  const Vec3f target{tx, bb.mn.y + spec.u_y * bb.span.y, bb.mn.z + spec.u_z * bb.span.z};
  const Vec3f exp_n = norm3({(spec.side != 0 ? side_sgn * spec.dir_x : spec.dir_x),
                             spec.dir_y, spec.dir_z}, {0.0f, 0.0f, 1.0f});
  const Vec3f raw_axis{(spec.side != 0 ? side_sgn * spec.axis_x : spec.axis_x),
                       spec.axis_y, spec.axis_z};

  const float max_span = std::max({bb.span.x, bb.span.y, bb.span.z});
  const float n_pen_scale = std::max(0.0004f, 0.085f * max_span * max_span);

  size_t best_i = 0u;
  float best_score = 1e30f;
  for (size_t i = 0; i < nv; ++i) {
    const Vec3f vp{bone.positions[i * 3u], bone.positions[i * 3u + 1u], bone.positions[i * 3u + 2u]};
    const Vec3f d = vp - target;
    float score = dot3(d, d);
    if (has_norm) {
      const Vec3f vn{bone.normals[i * 3u], bone.normals[i * 3u + 1u], bone.normals[i * 3u + 2u]};
      const float nd = dot3(vn, exp_n);
      if (nd < 0.25f) {
        const float pen = (0.25f - nd);
        score += n_pen_scale * pen * pen;
      }
    }
    if (score < best_score) {
      best_score = score;
      best_i = i;
    }
  }

  // Smooth local surface centroid within 3.5 mm of the best vertex to guarantee rock-solid stability
  const Vec3f bp{bone.positions[best_i * 3u], bone.positions[best_i * 3u + 1u], bone.positions[best_i * 3u + 2u]};
  const float r2 = 0.0038f * 0.0038f;
  Vec3f sp{0.0f, 0.0f, 0.0f}, sn{0.0f, 0.0f, 0.0f};
  float sw = 0.0f;
  for (size_t i = 0; i < nv; ++i) {
    const Vec3f vp{bone.positions[i * 3u], bone.positions[i * 3u + 1u], bone.positions[i * 3u + 2u]};
    const Vec3f dv = vp - bp;
    const float d2 = dot3(dv, dv);
    if (d2 > r2) continue;
    Vec3f vn = exp_n;
    if (has_norm) {
      vn = {bone.normals[i * 3u], bone.normals[i * 3u + 1u], bone.normals[i * 3u + 2u]};
      if (dot3(vn, exp_n) < 0.0f) continue;
    }
    const float w = 1.0f / (1.0f + d2 / (0.0015f * 0.0015f));
    sp = sp + vp * w;
    sn = sn + vn * w;
    sw += w;
  }
  out_center = (sw > 1e-6f) ? (sp * (1.0f / sw)) : bp;
  out_normal = (sw > 1e-6f && len3(sn) > 1e-5f) ? norm3(sn, exp_n) : exp_n;

  // Orthonormalize principal longitudinal crest/groove tangent onto the local surface tangent plane
  Vec3f tang = raw_axis;
  if (len3(tang) < 0.05f) {
    const Vec3f ref = (std::fabs(out_normal.y) < 0.90f) ? Vec3f{0.0f, 1.0f, 0.0f} : Vec3f{1.0f, 0.0f, 0.0f};
    tang = cross3(ref, out_normal);
  }
  tang = tang - out_normal * dot3(tang, out_normal);
  if (len3(tang) < 1e-4f) {
    const Vec3f ref = (std::fabs(out_normal.y) < 0.90f) ? Vec3f{0.0f, 1.0f, 0.0f} : Vec3f{1.0f, 0.0f, 0.0f};
    tang = cross3(ref, out_normal);
  }
  out_tangent = norm3(tang, {0.0f, 1.0f, 0.0f});
  return true;
}

float compute_wolff_scale(const BodyGenome& genome, const EnthesisSiteSpec& s) noexcept {
  const float sex_f = (genome.sex == BiologicalSex::Male) ? 1.16f : 0.94f;
  const float smmi = std::clamp(static_cast<float>(genome.metabolic.skeletal_muscle_mass_index), 4.5f, 14.0f);
  const float frame = std::clamp(static_cast<float>(genome.skeletal_frame_scale), 0.80f, 1.25f);
  const float robust = std::clamp((0.86f + (smmi - 7.5f) * 0.065f) * frame, 0.72f, 1.32f);
  const float age = std::clamp(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  // Age-related calcific enthesophyte spurring on high-load fibrocartilaginous entheses (>55y)
  float age_f = 1.0f;
  if (age > 55.0f) {
    const float t_age = std::clamp((age - 55.0f) / 35.0f, 0.0f, 1.0f);
    if (s.histology == EnthesisHistology::Fibrocartilaginous && s.peak_load_n >= 1100.0f && s.relief_mm > 0.0f) {
      age_f = 1.0f + 0.34f * t_age;  // Authentic age enthesophytes (Achilles, plantar fascia, patella, iliac crest!)
    } else {
      age_f = 1.0f - 0.08f * t_age;
    }
  }
  return sex_f * robust * age_f;
}

float max_safe_displacement_mm(std::string_view bone_name) noexcept {
  if (bone_name == "Head" || bone_name == "Jaw" || bone_name == "Sternum") return 1.15f;
  if (bone_name.rfind("Rib", 0) == 0 || bone_name == "Scapula_L" || bone_name == "Scapula_R") return 1.45f;
  if (bone_name.rfind("Hand", 0) == 0 || bone_name.rfind("Foot", 0) == 0 ||
      bone_name == "Nav_L" || bone_name == "Nav_R" || bone_name == "Cub_L" || bone_name == "Cub_R" ||
      bone_name == "Tal_L" || bone_name == "Tal_R" || bone_name.find("Cun_") != std::string_view::npos) {
    return 0.95f;
  }
  if (bone_name.size() <= 3u && (bone_name[0] == 'C' || bone_name[0] == 'T' || bone_name[0] == 'L')) {
    return 1.10f;
  }
  return 2.20f;  // Robust load-bearing bones (Femur, Tibia, Pelvis, Humerus, Cal, Sacrum, Clavicula, Radius, Ulna)
}

}  // namespace entheses_detail

using namespace entheses_detail;

void sculpt_bone_entheses_from_atlas(ProceduralBoneMesh& bone, const BodyGenome& genome) {
  if (bone.positions.empty() || bone.material != BoneMaterialKind::CorticalBone) return;
  const auto& sites = entheses_for_bone(bone.name);
  if (sites.empty()) return;

  const size_t nv = bone.positions.size() / 3u;
  if (bone.normals.size() != nv * 3u) recompute_bone_normals(bone);
  const bool has_vmat = (bone.vertex_material.size() == nv);
  const bool has_ao = (bone.vertex_ao.size() == nv);
  const BoneBBox bb = compute_bbox(bone);

  // Pre-project all active sites onto the un-displaced CT bone surface first (order-independent!)
  struct ActivePatch {
    const EnthesisSiteSpec* spec = nullptr;
    Vec3f center{};
    Vec3f normal{};
    Vec3f t_long{};
    Vec3f t_trans{};
    float half_len_m = 0.008f;
    float half_wid_m = 0.006f;
    float relief_m = 0.0f;
    float max_r2 = 0.0f;
    float sharpey = 0.0f;
  };
  std::vector<ActivePatch> patches;
  patches.reserve(sites.size());

  const float height_scale = std::clamp(static_cast<float>(genome.height_m) / 1.70f, 0.85f, 1.18f);
  for (const auto* s : sites) {
    if (std::fabs(s->relief_mm) < 0.01f && s->sharpey_roughness < 0.15f) continue;
    ActivePatch p;
    p.spec = s;
    if (!project_site_to_bone(bone, *s, bb, p.center, p.normal, p.t_long)) continue;
    p.t_trans = norm3(cross3(p.normal, p.t_long), {1.0f, 0.0f, 0.0f});
    p.half_len_m = std::max(0.0025f, (s->half_len_mm * 0.001f) * height_scale);
    p.half_wid_m = std::max(0.0020f, (s->half_wid_mm * 0.001f) * height_scale);
    const float wolff = compute_wolff_scale(genome, *s);
    p.relief_m = (s->relief_mm * 0.001f) * wolff;
    p.sharpey = s->sharpey_roughness * std::clamp(wolff, 0.75f, 1.25f);
    const float mr = std::max(p.half_len_m, p.half_wid_m) * 2.25f + 0.004f;
    p.max_r2 = mr * mr;
    patches.push_back(p);
  }
  if (patches.empty()) return;

  const float cap_m = max_safe_displacement_mm(bone.name) * 0.001f;
  bool any_displaced = false;

  for (size_t i = 0; i < nv; ++i) {
    // Strictly preserve smooth hyaline articular cartilage surfaces (`vm == 18` or `>= 100`)
    if (has_vmat && bone.vertex_material[i] != 0u) continue;
    const Vec3f vp{bone.positions[i * 3u], bone.positions[i * 3u + 1u], bone.positions[i * 3u + 2u]};
    const Vec3f vn{bone.normals[i * 3u], bone.normals[i * 3u + 1u], bone.normals[i * 3u + 2u]};

    float total_disp = 0.0f;
    float total_ao_drop = 0.0f;

    for (const auto& p : patches) {
      const Vec3f dv = vp - p.center;
      const float d2 = dot3(dv, dv);
      if (d2 > p.max_r2) continue;

      // Strict opposite-cortex normal gate: guarantees thin flat bones (Scapula, Ilium, Head, Ribs)
      // NEVER bleed enthesis relief onto their opposite wall!
      const float nd = dot3(vn, p.normal);
      const float ng = sstep(0.14f, 0.56f, nd);
      if (ng <= 1e-4f) continue;

      const float along = dot3(dv, p.t_long) / p.half_len_m;
      const float across = dot3(dv, p.t_trans) / p.half_wid_m;
      const float norm_off = dot3(dv, p.normal) / std::max(0.007f, p.half_wid_m * 1.45f);
      if (std::fabs(along) > 2.1f || std::fabs(across) > 2.2f || std::fabs(norm_off) > 1.8f) continue;

      const float z_gate = std::exp(-norm_off * norm_off * 0.9f);
      const auto morph = p.spec->morphology;
      float env = 0.0f;
      float disp_shape = 0.0f;

      if (morph == EM::Crest || morph == EM::Line) {
        // Crisp longitudinal bone crest / gluteal / temporal / soleal line!
        const float env_l = std::exp(-std::pow(std::fabs(along), 2.35f) * 1.15f);
        const float sharp = (morph == EM::Crest) ? 1.85f : 2.35f;
        const float env_w = std::exp(-(across * across) * sharp);
        env = env_l * env_w * z_gate * ng;
        disp_shape = env;
      } else if (morph == EM::Sulcus) {
        // Recessed gliding tendon groove framed by subtle raised retaining bony lips!
        const float env_l = std::exp(-std::pow(std::fabs(along), 2.2f) * 1.1f);
        const float groove = std::exp(-(across * across) * 2.1f);
        const float lip = std::exp(-std::pow(std::fabs(across) - 1.18f, 2.0f) * 4.2f) * 0.28f;
        env = env_l * groove * z_gate * ng;
        disp_shape = env_l * (groove - lip) * z_gate * ng;
      } else if (morph == EM::Fossa) {
        // Smooth concave muscular/ligamentous attachment bed
        const float r2_e = along * along + across * across;
        env = std::exp(-r2_e * 1.15f) * z_gate * ng;
        disp_shape = env;
      } else {
        // Tuberosity / Tubercle / EpicondyleProcess: compact sculpted bony prominence
        const float r2_e = along * along + across * across;
        env = std::exp(-r2_e * 1.35f) * z_gate * ng;
        disp_shape = env;
      }

      if (std::fabs(disp_shape) > 1e-4f && std::fabs(p.relief_m) > 1e-6f) {
        const Vec3f rel = vp - bb.mn;
        const float grain = sharpey_grain(rel.x, rel.y, rel.z);
        const float micro = (morph == EM::Sulcus || morph == EM::Fossa)
                                ? (1.0f + 0.08f * p.sharpey * grain)
                                : (1.0f + 0.24f * p.sharpey * grain);
        total_disp += p.relief_m * disp_shape * micro;
      }
      if (env > 0.05f && p.sharpey > 0.15f) {
        // Subtle Sharpey-fiber cortical crevice AO darkening (authentic dry-bone micro-texture!)
        const Vec3f rel = vp - bb.mn;
        const float g = 0.5f + 0.5f * sharpey_grain(rel.x * 1.6f, rel.y * 1.6f, rel.z * 1.6f);
        const float ao_k = (morph == EM::Fossa || morph == EM::Sulcus) ? 14.0f : 17.0f;
        total_ao_drop += env * p.sharpey * ao_k * (0.45f + 0.55f * g);
      }
    }

    if (std::fabs(total_disp) > 1e-6f) {
      total_disp = std::clamp(total_disp, -cap_m, cap_m);
      bone.positions[i * 3u + 0u] += vn.x * total_disp;
      bone.positions[i * 3u + 1u] += vn.y * total_disp;
      bone.positions[i * 3u + 2u] += vn.z * total_disp;
      any_displaced = true;
    }
    if (has_ao && total_ao_drop > 0.5f) {
      const int drop = std::min(28, static_cast<int>(total_ao_drop));
      bone.vertex_ao[i] = static_cast<uint8_t>(std::max(88, static_cast<int>(bone.vertex_ao[i]) - drop));
    }
  }

  if (any_displaced) {
    recompute_bone_normals(bone);
  }
}

std::vector<ResolvedEnthesisSite> resolve_skeleton_entheses(
    const ProceduralSkeleton& skel, const BodyGenome& genome) {
  std::vector<ResolvedEnthesisSite> out;
  const auto& atlas = canonical_enthesis_atlas();
  out.reserve(atlas.size());

  // Index skeleton cortical bone parts by name + precompute bounding boxes once
  std::unordered_map<std::string_view, const ProceduralBoneMesh*> bone_map;
  std::unordered_map<std::string_view, BoneBBox> bbox_map;
  bone_map.reserve(skel.parts.size() * 2u);
  for (const auto& p : skel.parts) {
    if (p.positions.empty()) continue;
    if (bone_map.find(p.name) == bone_map.end()) {
      bone_map.emplace(p.name, &p);
      bbox_map.emplace(p.name, compute_bbox(p));
    }
  }

  const float height_scale = std::clamp(static_cast<float>(genome.height_m) / 1.70f, 0.85f, 1.18f);
  for (const auto& s : atlas) {
    auto it = bone_map.find(s.bone_name);
    if (it == bone_map.end()) continue;
    const auto* bone = it->second;
    const auto& bb = bbox_map[s.bone_name];

    Vec3f ctr{}, nrm{}, tang{};
    const bool matched = project_site_to_bone(*bone, s, bb, ctr, nrm, tang);

    ResolvedEnthesisSite r;
    r.id = s.id;
    r.bone_name = s.bone_name;
    r.ta2_code = s.ta2_code;
    r.latin_name = s.latin_name;
    r.english_name = s.english_name;
    r.attached_structures = s.attached_structures;
    r.region = s.region;
    r.kind = s.kind;
    r.histology = s.histology;
    r.morphology = s.morphology;
    r.side = s.side;
    r.joint_id = static_cast<uint8_t>(classify_bone_joint(s.bone_name));
    r.center_m = {ctr.x, ctr.y, ctr.z};
    r.normal = {nrm.x, nrm.y, nrm.z};
    r.tangent = {tang.x, tang.y, tang.z};
    r.half_len_m = (s.half_len_mm * 0.001f) * height_scale;
    r.half_wid_m = (s.half_wid_mm * 0.001f) * height_scale;
    r.footprint_area_mm2 = s.footprint_area_mm2 * height_scale * height_scale;
    r.peak_load_n = s.peak_load_n * compute_wolff_scale(genome, s);
    r.effective_relief_mm = s.relief_mm * compute_wolff_scale(genome, s);
    r.surface_matched = matched;
    out.push_back(std::move(r));
  }
  return out;
}

const char* enthesis_kind_name(EnthesisAttachmentKind k) noexcept {
  switch (k) {
    case EnthesisAttachmentKind::MuscleOrigin: return "Muscle Origin";
    case EnthesisAttachmentKind::MuscleInsertion: return "Muscle Insertion";
    case EnthesisAttachmentKind::Ligament: return "Ligament";
    case EnthesisAttachmentKind::AponeurosisFascia: return "Aponeurosis / Fascia";
    case EnthesisAttachmentKind::JointCapsule: return "Joint Capsule";
    case EnthesisAttachmentKind::TendonGroove: return "Tendon Groove / Pulley";
  }
  return "Unknown";
}

const char* enthesis_histology_name(EnthesisHistology h) noexcept {
  switch (h) {
    case EnthesisHistology::Fibrocartilaginous: return "Fibrocartilaginous (4-zone tidemark)";
    case EnthesisHistology::FibrousPeriosteal: return "Fibrous Periosteal (Sharpey fibers)";
    case EnthesisHistology::OsteofibrousGroove: return "Osteofibrous Tendon Pulley";
  }
  return "Unknown";
}

const char* enthesis_morphology_name(EnthesisMorphology m) noexcept {
  switch (m) {
    case EnthesisMorphology::Tuberosity: return "Tuberosity";
    case EnthesisMorphology::Tubercle: return "Tubercle";
    case EnthesisMorphology::Crest: return "Crest / Ridge";
    case EnthesisMorphology::Line: return "Periosteal Line";
    case EnthesisMorphology::EpicondyleProcess: return "Epicondyle / Process";
    case EnthesisMorphology::Fossa: return "Fossa / Impression";
    case EnthesisMorphology::Sulcus: return "Sulcus / Groove";
  }
  return "Unknown";
}

const char* enthesis_region_name(EnthesisRegion r) noexcept {
  switch (r) {
    case EnthesisRegion::CraniumMandible: return "Cranium & Mandible";
    case EnthesisRegion::CervicalSpine: return "Cervical Spine";
    case EnthesisRegion::ThoracicSpine: return "Thoracic Spine";
    case EnthesisRegion::LumbarSpine: return "Lumbar Spine";
    case EnthesisRegion::SacrumCoccyx: return "Sacrum & Coccyx";
    case EnthesisRegion::ThoracicCage: return "Thoracic Cage";
    case EnthesisRegion::ShoulderGirdle: return "Shoulder Girdle";
    case EnthesisRegion::ArmForearm: return "Arm & Forearm";
    case EnthesisRegion::Hand: return "Hand";
    case EnthesisRegion::Pelvis: return "Pelvis";
    case EnthesisRegion::ThighLeg: return "Thigh & Leg";
    case EnthesisRegion::Foot: return "Foot";
  }
  return "Unknown";
}

}  // namespace bs::anatomy
