// SPDX-License-Identifier: AGPL-3.0-only
/**
 * BodyParts3D bone/concept mapping, visceral exclusion allowlist, IS-A
 * catalog parsing, and the muscle/tendon/fascia element manifest
 * (`bs_myology_builder`).
 */

#include "myology_builder_common.h"

namespace bs::myology_builder_detail {

// Map BodyParts3D anatomical bone concept name -> OpenSkeleton CT bone name
std::string map_bp3d_bone_to_os(const std::string& bp_name_raw) {
  const std::string n = to_lower(bp_name_raw);
  if (n == "frontal bone" || n == "occipital bone" || n == "sphenoid bone" || n == "ethmoid" ||
      contains(n, "parietal bone") || contains(n, "temporal bone") || contains(n, "maxilla") ||
      contains(n, "zygomatic bone") || contains(n, "nasal bone")) {
    return "Head";
  }
  if (n == "mandible") return "Jaw";
  if (n == "hyoid bone") return "Hyoid";
  if (n == "manubrium" || n == "body of sternum" || n == "xiphoid process") return "Sternum";
  if (n == "sacrum") return "Sacrum";
  if (n == "atlas") return "C1";
  if (n == "axis") return "C2";

  const std::array<std::pair<const char*, int>, 12> ords{{
      {"first ", 1}, {"second ", 2}, {"third ", 3}, {"fourth ", 4}, {"fifth ", 5}, {"sixth ", 6},
      {"seventh ", 7}, {"eighth ", 8}, {"ninth ", 9}, {"tenth ", 10}, {"eleventh ", 11}, {"twelfth ", 12},
  }};
  for (const auto& [w, num] : ords) {
    if (contains(n, w)) {
      if (contains(n, "cervical vertebra")) return "C" + std::to_string(num);
      if (contains(n, "thoracic vertebra")) return "T" + std::to_string(num);
      if (contains(n, "lumbar vertebra")) return "L" + std::to_string(num);
      if (contains(n, "rib")) {
        const char* suf = contains(n, "left ") ? "_L" : (contains(n, "right ") ? "_R" : "");
        if (*suf) return "Rib" + std::to_string(num) + suf;
      }
      if (contains(n, "metacarpal")) {
        const char* suf = contains(n, "left ") ? "_L" : (contains(n, "right ") ? "_R" : "");
        if (*suf) return "HandMeta" + std::to_string(num) + suf;
      }
      if (contains(n, "metatarsal")) {
        const char* suf = contains(n, "left ") ? "_L" : (contains(n, "right ") ? "_R" : "");
        if (*suf) return "FootMeta" + std::to_string(num) + suf;
      }
    }
  }

  const char* suf = contains(n, "left ") ? "_L" : (contains(n, "right ") ? "_R" : "");
  if (!*suf) return "";
  if (contains(n, "clavicle")) return std::string("Clavicula") + suf;
  if (contains(n, "scapula") && !contains(n, "levator") && !contains(n, "subscap")) return std::string("Scapula") + suf;
  if (contains(n, "humerus")) return std::string("Humerus") + suf;
  if (contains(n, "radius")) return std::string("Radius") + suf;
  if (contains(n, "ulna")) return std::string("Ulna") + suf;
  if (contains(n, "hip bone")) return std::string("Pelvis") + suf;
  if (contains(n, "femur")) return std::string("Femur") + suf;
  if (contains(n, "patella")) return std::string("Patella") + suf;
  if (contains(n, "tibia")) return std::string("Tibia") + suf;
  if (contains(n, "fibula")) return std::string("Fibula") + suf;
  if (contains(n, "calcaneus")) return std::string("Cal") + suf;
  if (contains(n, "talus")) return std::string("Tal") + suf;
  if (contains(n, "cuboid")) return std::string("Cub") + suf;
  if (contains(n, "navicular bone of")) return std::string("Nav") + suf;
  if (contains(n, "capitate")) return std::string("HandCapitatum") + suf;
  if (contains(n, "proximal phalanx of")) {
    if (contains(n, "thumb")) return std::string("HandProxP1") + suf;
    if (contains(n, "index")) return std::string("HandProxP2") + suf;
    if (contains(n, "middle")) return std::string("HandProxP3") + suf;
    if (contains(n, "ring")) return std::string("HandProxP4") + suf;
    if (contains(n, "little finger")) return std::string("HandProxP5") + suf;
    if (contains(n, "big toe")) return std::string("FootProxP1") + suf;
    if (contains(n, "second toe")) return std::string("FootProxP2") + suf;
    if (contains(n, "third toe")) return std::string("FootProxP3") + suf;
    if (contains(n, "fourth toe")) return std::string("FootProxP4") + suf;
    if (contains(n, "little toe")) return std::string("FootProxP5") + suf;
  }
  return "";
}

int bone_landmark_mode(const std::string& os_name) {
  if (os_name == "Head" || os_name == "Jaw" || os_name == "Sternum" || os_name == "Sacrum" ||
      os_name.rfind("Pelvis_", 0) == 0 || os_name.rfind("Scapula_", 0) == 0) return 2;
  if (os_name.rfind("Femur_", 0) == 0 || os_name.rfind("Tibia_", 0) == 0 || os_name.rfind("Fibula_", 0) == 0 ||
      os_name.rfind("Humerus_", 0) == 0 || os_name.rfind("Radius_", 0) == 0 || os_name.rfind("Ulna_", 0) == 0 ||
      os_name.rfind("Clavicula_", 0) == 0) return 1;
  if (os_name.rfind("Rib", 0) == 0) return 3;
  return 0;
}

bool should_exclude_structure(const std::string& name_lower) {
  static const char* kExcl[] = {
      "lateral rectus", "medial rectus", "superior rectus", "inferior rectus",
      "superior oblique", "inferior oblique", "levator palpebrae",
      "uvular", "veli palatini", "pharyngeal constrictor", "palatopharyngeus",
      "salpingopharyngeus", "stylopharyngeus", "crico-arytenoid", "arytenoid",
      "thyro-arytenoid", "vocalis", "cricothyroid", "aryepiglotticus",
      "genioglossus", "hyoglossus", "external anal sphincter", "superficial perineal muscle",
      "set of dorsal interossei", "set of palmar interossei", "set of lumbricals",
      "interosseous membrane", "long plantar ligament", "check ligament",
      "artery", "vein", "nerve", "plexus", "ligament",
  };
  for (const char* w : kExcl) {
    if (contains(name_lower, w)) return true;
  }
  return false;
}

/// Parses the BodyParts3D IS-A concept list and element table, then loads the
/// 203 reference bones with multi-piece aggregation (Head, Sternum).
void Builder::parse_bp3d_catalog() {
  // 2. Parse BodyParts3D 4.0 IS-A concept list and element table
  {
    std::ifstream in(bp_dir / "isa_parts_list_e.txt");
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) {
      std::stringstream ss(line);
      std::string fma, bp, nm;
      if (std::getline(ss, fma, '\t') && std::getline(ss, bp, '\t') && std::getline(ss, nm, '\t')) {
        while (!nm.empty() && (nm.back() == '\r' || nm.back() == ' ')) nm.pop_back();
        fma_to_name[fma] = nm;
      }
    }
  }
  {
    std::ifstream in(bp_dir / "isa_element_parts.txt");
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) {
      std::stringstream ss(line);
      std::string fma, nm, el;
      if (std::getline(ss, fma, '\t') && std::getline(ss, nm, '\t') && std::getline(ss, el, '\t')) {
        while (!el.empty() && (el.back() == '\r' || el.back() == ' ')) el.pop_back();
        fma_to_els[fma].push_back(el);
      }
    }
  }

  // Assign each element its most specific FMA concept (smallest element count)
  for (const auto& [fma, els] : fma_to_els) {
    const auto itn = fma_to_name.find(fma);
    const std::string nm = (itn != fma_to_name.end()) ? itn->second : fma;
    for (const auto& el : els) {
      auto& cur = el_meta[el];
      if (els.size() < cur.group_sz) {
        cur = {els.size(), fma, nm};
      }
    }
  }

  // 3. Load 203 BP3D reference bones & aggregate multi-piece bones (Head, Sternum)
  std::unordered_set<std::string> bone_els;
  if (auto it = fma_to_els.find("FMA5018"); it != fma_to_els.end()) {
    bone_els.insert(it->second.begin(), it->second.end());
  }
  for (const auto& [fma, nm] : fma_to_name) {
    const std::string nl = to_lower(nm);
    if (nl == "manubrium" || nl == "body of sternum" || nl == "xiphoid process" ||
        nl == "sacrum" || nl == "mandible" || nl == "hyoid bone") {
      if (auto it = fma_to_els.find(fma); it != fma_to_els.end()) {
        bone_els.insert(it->second.begin(), it->second.end());
      }
    }
  }

  for (const auto& el : bone_els) {
    const auto itm = el_meta.find(el);
    if (itm == el_meta.end()) continue;
    const std::string os_name = map_bp3d_bone_to_os(itm->second.name);
    if (os_name.empty()) continue;
    TriMesh tm;
    if (!load_bp3d_obj(obj_dir / (el + ".obj"), tm)) continue;
    auto& dst = bp_bones[os_name];
    dst.insert(dst.end(), tm.verts.begin(), tm.verts.end());
  }

}

/// Collects every skeletal muscle, tendon, aponeurosis, and deep fascia element.
void Builder::collect_muscle_elements() {
  // 5. Collect all unique skeletal muscle / tendon / aponeurosis / fascia OBJ elements
  std::unordered_set<std::string> mus_els;
  const std::array<const char*, 4> root_fmas{"FMA5022", "FMA85453", "FMA10474", "FMA32558"};
  for (const char* rf : root_fmas) {
    if (auto it = fma_to_els.find(rf); it != fma_to_els.end()) {
      mus_els.insert(it->second.begin(), it->second.end());
    }
  }
  for (const auto& [fma, nm] : fma_to_name) {
    const std::string nl = to_lower(nm);
    if (contains(nl, "iliotibial") || contains(nl, "calcaneal tendon") || contains(nl, "linea alba") ||
        contains(nl, "flexor retinaculum") || contains(nl, "decussation") || contains(nl, "intermediate tendon") ||
        contains(nl, "trapezius") || contains(nl, "tendinous arch of levator ani")) {
      if (auto it = fma_to_els.find(fma); it != fma_to_els.end()) {
        mus_els.insert(it->second.begin(), it->second.end());
      }
    }
  }
  // Remove legacy unilateral pelvic-floor duplicates superseded by the complete bilateral FJ2542..FJ2553 MRI set!
  for (const char* dup_el : {"FJ1449M", "FJ1450", "FJ1450M", "FJ1453M", "FJ1457M", "FJ1458M", "FJ1465", "FJ1465M"}) {
    mus_els.erase(dup_el);
  }

  sorted_els.assign(mus_els.begin(), mus_els.end());
  std::sort(sorted_els.begin(), sorted_els.end());
}

}  // namespace bs::myology_builder_detail
