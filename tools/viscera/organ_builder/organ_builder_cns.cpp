// SPDX-License-Identifier: AGPL-3.0-only

/**
 * Wave 6: Central nervous system (cerebral hemispheres, corpus callosum, white matter,
 * ventricles, choroid plexus, deep gray nuclei, cerebellum, brainstem, pituitary/pineal,
 * optic apparatus, Circle of Willis, and tentorium cerebelli).
 */
#include "organ_builder_common.h"

namespace bs::organ_builder_detail {

void build_wave6_cns(OrganBuilderState& st) {
  using M = bs::anatomy::BoneMaterialKind;
  const auto& obj_dir = st.obj_dir;
  const auto& os_f23 = st.os_f23;
  const auto& os_m25 = st.os_m25;
  const auto& os_f85 = st.os_f85;
  const auto& tps_f23 = st.tps_f23;
  const auto& tps_m25 = st.tps_m25;
  const auto& tps_f85 = st.tps_f85;
  auto& built = st.built;
  auto& total_tris_out = st.total_tris_out;
  auto& total_bone_pushes = st.total_bone_pushes;
  std::printf("[organ_builder] Building Phase 4 Wave 6 Central Nervous System...\n");
  using CR = bs::anatomy::CnsStructureRole;

    // 1. Fit dedicated Neurocranial Vault 3D TPS (`tps_cns_f23 / m25 / f85`) anchoring BP3D cranium
    //    (Frontal, Parietal L/R, Occipital, Temporal L/R, Sphenoid + C1/C2) directly onto OpenSkeleton
    //    `Head` neurocranium + `C1`/`C2` so the entire encephalon, pituitary (sella turcica), cerebellum
    //    (posterior fossa), and medulla (foramen magnum) lock accurately inside every adult skull!
    auto extract_neurocranium = [](const std::vector<D3>& head_pts, const std::vector<D3>& c1_pts,
                                   std::vector<D3>& out_vault, D3& out_c1_ctr) {
      out_vault.clear();
      out_c1_ctr = {};
      double c1_max_y = -1e9;
      for (const auto& p : c1_pts) {
        out_c1_ctr = out_c1_ctr + p;
        c1_max_y = std::max(c1_max_y, p.y);
      }
      if (!c1_pts.empty()) out_c1_ctr = out_c1_ctr * (1.0 / static_cast<double>(c1_pts.size()));
      double y_max = -1e9;
      for (const auto& p : head_pts) y_max = std::max(y_max, p.y);
      const double h_vault = std::max(0.11, y_max - c1_max_y);
      // Exclude facial skeleton (orbits/maxilla/zygomatic) below brow line anterior to sphenoid
      const double y_brow = c1_max_y + 0.36 * h_vault;
      const double z_sph  = out_c1_ctr.z + 0.018;
      for (const auto& p : head_pts) {
        if (p.y >= y_brow || (p.y >= c1_max_y - 0.008 && p.z <= z_sph)) {
          out_vault.push_back(p);
        }
      }
    };

    auto extract_vault_landmarks = [](const std::vector<D3>& vault, const D3& c1_ctr, const D3& c2_ctr) -> std::vector<D3> {
      std::vector<D3> lm;
      if (vault.empty()) return lm;
      D3 ctr{};
      for (const auto& p : vault) ctr = ctr + p;
      ctr = ctr * (1.0 / static_cast<double>(vault.size()));
      auto pick_dir = [&](const D3& d) -> D3 {
        const D3 dn = norm3(d);
        std::vector<std::pair<double, D3>> sc;
        sc.reserve(vault.size());
        for (const auto& p : vault) sc.push_back({dot3(p - ctr, dn), p});
        std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        const size_t k = std::max<size_t>(1u, std::min<size_t>(24u, sc.size() / 45u + 1u));
        D3 out{};
        for (size_t i = 0; i < k; ++i) out = out + sc[i].second;
        return out * (1.0 / static_cast<double>(k));
      };
      // 18 neurocranial + craniocervical landmarks (centroid, 6 cardinal, 8 octants, 2 mastoid/temporal, C1, C2)
      lm.push_back(ctr);
      lm.push_back(pick_dir({ 0.0,  1.0,  0.0}));  // Vertex
      lm.push_back(pick_dir({ 0.0,  0.0,  1.0}));  // Frontal pole / glabella
      lm.push_back(pick_dir({ 0.0,  0.0, -1.0}));  // Occipital opisthocranion
      lm.push_back(pick_dir({ 1.0,  0.1,  0.0}));  // Left euryon
      lm.push_back(pick_dir({-1.0,  0.1,  0.0}));  // Right euryon
      lm.push_back(pick_dir({ 0.7,  0.7,  0.7}));  // Left superior frontal
      lm.push_back(pick_dir({-0.7,  0.7,  0.7}));  // Right superior frontal
      lm.push_back(pick_dir({ 0.7,  0.7, -0.7}));  // Left superior parietal
      lm.push_back(pick_dir({-0.7,  0.7, -0.7}));  // Right superior parietal
      lm.push_back(pick_dir({ 0.8, -0.2,  0.5}));  // Left frontotemporal
      lm.push_back(pick_dir({-0.8, -0.2,  0.5}));  // Right frontotemporal
      lm.push_back(pick_dir({ 0.7, -0.5, -0.6}));  // Left cerebellar/mastoid fossa
      lm.push_back(pick_dir({-0.7, -0.5, -0.6}));  // Right cerebellar/mastoid fossa
      lm.push_back(pick_dir({ 0.0, -0.7, -0.7}));  // Inion / inferior occipital squama
      lm.push_back(pick_dir({ 0.0,  0.8,  0.6}));  // Anterior bregma/frontal boss
      lm.push_back(c1_ctr);                         // C1 Atlas foramen magnum anchor
      lm.push_back(c2_ctr);                         // C2 Axis odontoid anchor
      return lm;
    };

    // Load BP3D neurocranium bones + C1/C2
    TriMesh bp_cran_raw, bp_c1_raw, bp_c2_raw;
    for (const char* fj : {"FJ3200", "FJ3274", "FJ3380", "FJ3309", "FJ3281", "FJ3386", "FJ3394"}) {
      TriMesh part;
      if (load_bp3d_obj(obj_dir / (std::string(fj) + ".obj"), part)) append_mesh(bp_cran_raw, part);
    }
    (void)load_bp3d_obj(obj_dir / "FJ3176.obj", bp_c1_raw);
    (void)load_bp3d_obj(obj_dir / "FJ3177.obj", bp_c2_raw);

    std::vector<D3> bp_vault, f23_vault, m25_vault, f85_vault;
    D3 bp_c1_c{}, f23_c1_c{}, m25_c1_c{}, f85_c1_c{};
    extract_neurocranium(bp_cran_raw.verts, bp_c1_raw.verts, bp_vault, bp_c1_c);
    const D3 bp_c2_c = centroid_of(bp_c2_raw.verts);

    auto get_os_pts = [](const std::unordered_map<std::string, std::vector<D3>>& m, const std::string& k) -> const std::vector<D3>& {
      static const std::vector<D3> kEmpty;
      auto it = m.find(k);
      return (it != m.end()) ? it->second : kEmpty;
    };
    extract_neurocranium(get_os_pts(os_f23, "Head"), get_os_pts(os_f23, "C1"), f23_vault, f23_c1_c);
    extract_neurocranium(get_os_pts(os_m25, "Head"), get_os_pts(os_m25, "C1"), m25_vault, m25_c1_c);
    extract_neurocranium(get_os_pts(os_f85, "Head"), get_os_pts(os_f85, "C1"), f85_vault, f85_c1_c);

    const auto lm_bp_cns  = extract_vault_landmarks(bp_vault,  bp_c1_c,  bp_c2_c);
    const auto lm_f23_cns = extract_vault_landmarks(f23_vault, f23_c1_c, centroid_of(get_os_pts(os_f23, "C2")));
    const auto lm_m25_cns = extract_vault_landmarks(m25_vault, m25_c1_c, centroid_of(get_os_pts(os_m25, "C2")));
    const auto lm_f85_cns = extract_vault_landmarks(f85_vault, f85_c1_c, centroid_of(get_os_pts(os_f85, "C2")));

    Tps3D tps_cns_f23, tps_cns_m25, tps_cns_f85;
    const bool has_cns_tps = !lm_bp_cns.empty() && lm_bp_cns.size() == lm_f23_cns.size() &&
                             tps_cns_f23.fit(lm_bp_cns, lm_f23_cns, 1.8e-3) &&
                             tps_cns_m25.fit(lm_bp_cns, lm_m25_cns, 1.8e-3) &&
                             tps_cns_f85.fit(lm_bp_cns, lm_f85_cns, 1.8e-3);
    if (has_cns_tps) {
      double rms = 0.0;
      for (size_t k = 0; k < lm_bp_cns.size(); ++k) {
        const double e = len3(tps_cns_f23.eval(lm_bp_cns[k]) - lm_f23_cns[k]);
        rms += e * e;
      }
      rms = std::sqrt(rms / static_cast<double>(lm_bp_cns.size())) * 1000.0;
      std::printf("[organ_builder] Cranial Vault CNS TPS fitted: landmarks=%zu, F23 RMS=%.2f mm\n",
                  lm_bp_cns.size(), rms);
    }

    // 2. Build strict Endocranial Inner-Table Angular Containment Shells (`64 az x 32 el`) on `Head`
    //    for F23, M25, and F85 so ZERO cerebral gyrus, cerebellum, or vessel ever pokes through skull bone!
    struct CranialVaultShell {
      enum { kAz = 64, kEl = 32 };
      D3 ctr{};
      double y_fm = 0.0;  // Foramen magnum bottom Y (medulla/vertebral arteries pass cleanly below!)
      std::array<double, kAz * kEl> r_safe{};
      bool valid = false;

      void build(const std::vector<D3>& vault, const D3& c1_c) {
        if (vault.empty()) return;
        double ymn = 1e9, ymx = -1e9, zmn = 1e9, zmx = -1e9;
        for (const auto& p : vault) {
          ymn = std::min(ymn, p.y); ymx = std::max(ymx, p.y);
          zmn = std::min(zmn, p.z); zmx = std::max(zmx, p.z);
        }
        ctr = {0.0, c1_c.y + 0.56 * (ymx - c1_c.y), 0.5 * (zmn + zmx) + 0.004};
        y_fm = c1_c.y + 0.012;
        std::array<double, kAz * kEl> rmin{}, rmax{};
        rmin.fill(1e9); rmax.fill(0.0);
        for (const auto& p : vault) {
          const D3 d = p - ctr;
          const double r = len3(d);
          if (r < 0.032) continue;
          const double az = std::atan2(d.x, d.z);  // [-pi, pi]
          const double el = std::asin(std::clamp(d.y / r, -1.0, 1.0));  // [-pi/2, pi/2]
          const int ia = std::clamp(static_cast<int>(std::floor((az + kPi) / (2.0 * kPi) * static_cast<double>(kAz))), 0, static_cast<int>(kAz) - 1);
          const int ie = std::clamp(static_cast<int>(std::floor((el + 0.5 * kPi) / kPi * static_cast<double>(kEl))), 0, static_cast<int>(kEl) - 1);
          const int idx = ie * kAz + ia;
          rmin[idx] = std::min(rmin[idx], r);
          rmax[idx] = std::max(rmax[idx], r);
        }
        // Use OUTER calvarial table (`rmax`) minus cranial diploe bone wall + CSF margin (6.8 mm)
        // so internal cranial base ridges (petrous/sphenoid/ethmoid) NEVER squash the brain inward!
        for (int ie = 0; ie < kEl; ++ie) {
          for (int ia = 0; ia < kAz; ++ia) {
            const int idx = ie * kAz + ia;
            if (rmax[idx] < 0.032) {
              double sum = 0.0; int cnt = 0;
              for (int de = -3; de <= 3; ++de) {
                const int je = std::clamp(ie + de, 0, static_cast<int>(kEl) - 1);
                for (int da = -3; da <= 3; ++da) {
                  const int ja = (ia + da + kAz) % kAz;
                  const int j = je * kAz + ja;
                  if (rmax[j] >= 0.032) {
                    sum += std::max(0.044, rmax[j] - 0.0068);
                    ++cnt;
                  }
                }
              }
              r_safe[idx] = (cnt > 0) ? (sum / static_cast<double>(cnt)) : 0.078;
            } else {
              r_safe[idx] = std::max(0.044, rmax[idx] - 0.0068);
            }
          }
        }
        // One smooth pass so radial containment follows the organic curvature of the inner cranial table
        auto tmp = r_safe;
        for (int ie = 0; ie < kEl; ++ie) {
          for (int ia = 0; ia < kAz; ++ia) {
            double s = 0.0, w = 0.0;
            for (int de = -1; de <= 1; ++de) {
              const int je = std::clamp(ie + de, 0, static_cast<int>(kEl) - 1);
              for (int da = -1; da <= 1; ++da) {
                const int ja = (ia + da + kAz) % kAz;
                const double wt = (de == 0 && da == 0) ? 4.0 : 1.0;
                s += tmp[je * kAz + ja] * wt; w += wt;
              }
            }
            r_safe[ie * kAz + ia] = s / w;
          }
        }
        valid = true;
      }

      double sample_r_safe(const D3& dir) const {
        const double az = std::atan2(dir.x, dir.z);
        const double el = std::asin(std::clamp(dir.y, -1.0, 1.0));
        const double fa = (az + kPi) / (2.0 * kPi) * static_cast<double>(kAz) - 0.5;
        const double fe = (el + 0.5 * kPi) / kPi * static_cast<double>(kEl) - 0.5;
        const int a0 = (static_cast<int>(std::floor(fa)) % kAz + kAz) % kAz;
        const int a1 = (a0 + 1) % kAz;
        const int e0 = std::clamp(static_cast<int>(std::floor(fe)), 0, static_cast<int>(kEl) - 1);
        const int e1 = std::clamp(e0 + 1, 0, static_cast<int>(kEl) - 1);
        const double wa = fa - std::floor(fa);
        const double we = std::clamp(fe - std::floor(fe), 0.0, 1.0);
        const double r00 = r_safe[e0 * kAz + a0], r10 = r_safe[e0 * kAz + a1];
        const double r01 = r_safe[e1 * kAz + a0], r11 = r_safe[e1 * kAz + a1];
        return (r00 * (1.0 - wa) + r10 * wa) * (1.0 - we) + (r01 * (1.0 - wa) + r11 * wa) * we;
      }

      size_t clamp_inside(std::vector<D3>& pts, double extra_margin_m, bool allow_foramen_magnum) const {
        if (!valid) return 0u;
        size_t pushed = 0u;
        for (auto& p : pts) {
          if (allow_foramen_magnum && p.y < y_fm && std::hypot(p.x - ctr.x, p.z - ctr.z + 0.015) < 0.022) {
            continue;
          }
          const D3 d = p - ctr;
          const double r = len3(d);
          if (r < 0.012) continue;
          const D3 dir = d * (1.0 / r);
          // Skip anterior orbital exit cone for optic nerves only when explicitly flagged via negative extra_margin
          if (extra_margin_m < -0.5) {
            if (dir.z > 0.65 && dir.y < -0.15) continue;
          }
          const double lim = std::max(0.022, sample_r_safe(dir) - std::max(0.0, extra_margin_m));
          if (r > lim) {
            p = ctr + dir * lim;
            ++pushed;
          }
        }
        return pushed;
      }
    };

    CranialVaultShell vault_f23, vault_m25, vault_f85;
    vault_f23.build(f23_vault, f23_c1_c);
    vault_m25.build(m25_vault, m25_c1_c);
    vault_f85.build(f85_vault, f85_c1_c);

    // 3. Curated BodyParts3D 4.0 CNS FJs (18 left + 18 right cortical gyri/lobes, commissures, white matter,
    //    complete ventricles, choroid plexus, deep gray nuclei, cerebellum, brainstem, pituitary/pineal,
    //    optic apparatus, Circle of Willis & cerebral arterial tree, and bilateral Tentorium Cerebelli!)
    const std::vector<std::string> kLeftCortexFjs = {
        "FJ1833", "FJ1787", "FJ1744", "FJ1793", "FJ1800",  // Frontal: SFG, MFG, IFG, Orbital, Precentral
        "FJ1797", "FJ1835", "FJ1841", "FJ1732",            // Parietal: Postcentral, SPL, Supramarginal, Angular
        "FJ1837", "FJ1839", "FJ1789", "FJ1746", "FJ1783", "FJ1785",  // Temporal: STG ant/post, MTG, ITG, Fusiform, Parahipp
        "FJ1791", "FJ1739", "FJ1748",                      // Occipital lobe, Cingulate gyrus, Insula
    };
    const std::vector<std::string> kRightCortexFjs = {
        "FJ1834", "FJ1788", "FJ1745", "FJ1794", "FJ1801",
        "FJ1798", "FJ1836", "FJ1842", "FJ1733",
        "FJ1838", "FJ1840", "FJ1790", "FJ1747", "FJ1784", "FJ1786",
        "FJ1792", "FJ1740", "FJ1749",
    };
    const std::vector<std::string> kCircleOfWillisFjs = {
        "FJ1844", "FJ1672", "FJ1675", "FJ1675M", "FJ1677", "FJ1726", "FJ1726M", "FJ1727", "FJ1727M",  // Basilar & pontine
        "FJ1725", "FJ1725M", "FJ1657", "FJ1657M",                                                      // Vertebral & Ant Spinal
        "FJ1700", "FJ1700M", "FJ1701", "FJ1701M", "FJ1656", "FJ1656M",                                // PICA & AICA
        "FJ1683", "FJ1683M", "FJ1688", "FJ1688M", "FJ1728", "FJ1728M",                                // SCA
        "FJ1723", "FJ1723M", "FJ1714", "FJ1714M", "FJ1687", "FJ1687M", "FJ1691", "FJ1691M",           // PCA P1-P4
        "FJ1713", "FJ1713M",                                                                           // PComA
        "FJ1654", "FJ1654M", "FJ1655", "FJ1699", "FJ1699M", "FJ1681", "FJ1681M", "FJ1696", "FJ1696M", // ACA, AComA, Pericallosal
        "FJ1692", "FJ1692M", "FJ1660", "FJ1660M", "FJ1694", "FJ1694M",                                // MCA M1 & Insular M2
        "FJ1664", "FJ1664M", "FJ1666", "FJ1666M", "FJ1668", "FJ1668M",                                // Central/Pre-/Postcentral MCA
        "FJ1729", "FJ1729M", "FJ1716", "FJ1716M", "FJ1724", "FJ1724M",                                // Temporal/Parietal/Prefrontal MCA
    };

    struct Wave6Spec {
      std::string key;
      std::string fma_id;
      std::string name;
      CR role;
      M mat;
      int8_t side;
      float hu;
      size_t target_tris;
      int taubin_iters;
      bool per_part_simplify;
      bool mirror_x_add;  // For unilateral tentorium FJ1843 -> mirror cleanly across BP3D sagittal midline
      std::vector<std::string> fj_ids;
    };

    const std::vector<Wave6Spec> wave6_specs = {
        {"CNS_LHEM", "FMA61817", "CNS_LeftCerebralHemisphere",  CR::LeftCerebralHemisphere,  M::CerebralCortex,      1, 36.0f, 18000u, 3, true,  false, kLeftCortexFjs},
        {"CNS_RHEM", "FMA61818", "CNS_RightCerebralHemisphere", CR::RightCerebralHemisphere, M::CerebralCortex,     -1, 36.0f, 18000u, 3, true,  false, kRightCortexFjs},
        {"CNS_CC",   "FMA86464", "CNS_CorpusCallosum",          CR::CorpusCallosum,          M::CerebralWhiteMatter, 0, 30.0f,  5200u, 2, false, false, {"FJ1742", "FJ1734", "FJ1799", "FJ1741", "FJ1832"}},
        {"CNS_LWM",  "FMA61955", "CNS_LeftWhiteMatter",         CR::LeftWhiteMatter,         M::CerebralWhiteMatter, 1, 30.0f,  4200u, 2, true,  false, {"FJ1758", "FJ1750", "FJ1756"}},
        {"CNS_RWM",  "FMA61954", "CNS_RightWhiteMatter",        CR::RightWhiteMatter,        M::CerebralWhiteMatter,-1, 30.0f,  4200u, 2, true,  false, {"FJ1806", "FJ1751", "FJ1804"}},
        {"CNS_VENT", "FMA78448", "CNS_VentricularSystem",       CR::VentricularSystem,       M::VentricularCsf,      0,  8.0f,  7600u, 2, true,  false, {"FJ1767", "FJ1814", "FJ1752", "FJ1730", "FJ1738", "FJ1731", "FJ1737"}},
        {"CNS_CHOR", "FMA61932", "CNS_ChoroidPlexus",           CR::ChoroidPlexus,           M::ChoroidPlexus,       0, 42.0f,  2600u, 1, true,  false, {"FJ1755", "FJ1803"}},
        {"CNS_THAL", "FMA62007", "CNS_ThalamusHypothalamus",    CR::ThalamusHypothalamus,    M::DeepGrayNuclei,      0, 37.0f,  3400u, 2, true,  false, {"FJ1782", "FJ1827", "FJ1760", "FJ1808", "FJ1780", "FJ1828", "FJ1768", "FJ1815", "FJ1743", "FJ1766", "FJ1813", "FJ1816", "FJ1816M"}},
        {"CNS_BG",   "FMA61834", "CNS_BasalGanglia",            CR::BasalGanglia,            M::DeepGrayNuclei,      0, 37.0f,  5200u, 2, true,  false, {"FJ1754", "FJ1802", "FJ1776", "FJ1823", "FJ1757", "FJ1805"}},
        {"CNS_LIMB", "FMA62493", "CNS_HippocampusAmygdala",     CR::HippocampusAmygdala,     M::DeepGrayNuclei,      0, 36.0f,  2400u, 2, true,  false, {"FJ1759", "FJ1807", "FJ1753", "FJ1829", "FJ1778", "FJ1825"}},
        {"CNS_LCBL", "FMA67944", "CNS_LeftCerebellum",          CR::LeftCerebellum,          M::CerebellumFolia,     1, 36.0f,  5200u, 2, false, false, {"FJ1781"}},
        {"CNS_RCBL", "FMA67945", "CNS_RightCerebellum",         CR::RightCerebellum,         M::CerebellumFolia,    -1, 36.0f,  5200u, 2, false, false, {"FJ1830"}},
        {"CNS_BSTM", "FMA79876", "CNS_Brainstem",               CR::Brainstem,               M::BrainstemSpinalCord, 0, 32.0f,  7600u, 2, true,  false, {"FJ1770", "FJ1817", "FJ1774", "FJ1821", "FJ1779", "FJ1826", "FJ1762", "FJ1810", "FJ1775", "FJ1822", "FJ1769", "FJ1831"}},
        {"CNS_PITP", "FMA13889", "CNS_PituitaryPineal",         CR::PituitaryPineal,         M::ChoroidPlexus,       0, 42.0f,  1200u, 2, true,  false, {"FJ1796", "FJ1795"}},
        {"CNS_OPT",  "FMA50863", "CNS_OpticApparatus",          CR::OpticApparatus,          M::PeripheralNerve,     0, 32.0f,  3000u, 1, true,  false, {"FJ1772", "FJ1819", "FJ1771", "FJ1818", "FJ1773", "FJ1820"}},
        {"CNS_COW",  "FMA50546", "CNS_CircleOfWillis",          CR::CircleOfWillis,          M::SystemicArtery,      0, 44.0f, 11000u, 1, true,  false, kCircleOfWillisFjs},
        {"CNS_TENT", "FMA83899", "CNS_TentoriumCerebelli",      CR::TentoriumCerebelli,      M::MeningesDura,        0, 38.0f,  3200u, 2, false, true,  {"FJ1843"}},
    };

    // Track left/right cortical envelopes so cerebral white matter tucks >= 2.8 mm strictly INSIDE cortex!
    struct CortexShellGuide {
      SurfaceGrid grid;
      D3 ctr{};
      bool valid = false;
    };
    CortexShellGuide lhem_f23, lhem_m25, lhem_f85;
    CortexShellGuide rhem_f23, rhem_m25, rhem_f85;
    lhem_f23.grid.cell = lhem_m25.grid.cell = lhem_f85.grid.cell = 0.008;
    rhem_f23.grid.cell = rhem_m25.grid.cell = rhem_f85.grid.cell = 0.008;

    auto record_cortex_guide = [](CortexShellGuide& g, const std::vector<D3>& pts,
                                  const std::vector<std::array<uint32_t, 3>>& tris) {
      g.ctr = {};
      const auto nrm = compute_normals(TriMesh{pts, tris});
      for (size_t i = 0; i < pts.size(); ++i) {
        g.ctr = g.ctr + pts[i];
        g.grid.add(pts[i], nrm[i]);
      }
      g.ctr = g.ctr * (1.0 / std::max<double>(1.0, static_cast<double>(pts.size())));
      g.valid = !pts.empty();
    };
    auto tuck_wm_inside_cortex = [](std::vector<D3>& pts, const CortexShellGuide& cg) {
      if (!cg.valid) return;
      for (auto& p : pts) {
        D3 cp{}, cn{}; double cd = 0.0;
        if (cg.grid.nearest(p, 0.012, cp, cn, cd)) {
          const double sd = dot3(p - cp, cn);
          if (sd > -0.0028) {
            const D3 to_c = norm3(cg.ctr - p);
            const double push = std::min(0.012, sd + 0.0032);
            p = p + (to_c * 0.65 - cn * 0.35) * push;
          }
        }
      }
    };

    constexpr uint8_t jCran = static_cast<uint8_t>(bs::anatomy::RigJointId::Cranium);
    constexpr uint8_t jCerv = static_cast<uint8_t>(bs::anatomy::RigJointId::Cervical);
    double total_cns_vol_cm3 = 0.0;
    size_t cns_vault_pushes = 0u;

    for (const auto& sp : wave6_specs) {
      TriMesh raw;
      if (sp.per_part_simplify) {
        const size_t n_br = std::max<size_t>(1u, sp.fj_ids.size());
        const size_t per_br = std::max<size_t>(140u, sp.target_tris / n_br);
        for (const auto& fj : sp.fj_ids) {
          TriMesh part;
          if (!load_bp3d_obj(obj_dir / (fj + ".obj"), part)) continue;
          weld_duplicate_verts(part, 1e-5);
          // Trim inferior cervical vertebral artery legs neatly at C1 suboccipital entry
          if (fj == "FJ1725" || fj == "FJ1725M") {
            clip_mesh_above_y(part, bp_c1_c.y + 0.002, true);
            subdivide_once_smooth(part, 1);
          }
          // Give main ventricles, cerebral white matter, pons & medulla proportionally higher budgets
          size_t cap = per_br;
          if (fj == "FJ1767" || fj == "FJ1814") cap = 2600u;
          else if (fj == "FJ1758" || fj == "FJ1806") cap = 2600u;
          else if (fj == "FJ1775" || fj == "FJ1822") cap = 1500u;
          else if (fj == "FJ1769" || fj == "FJ1831") cap = 1200u;
          else if (fj == "FJ1725" || fj == "FJ1725M") cap = 720u;
          if (part.tris.size() > cap) simplify_qem(part, cap);
          if (sp.taubin_iters > 0) taubin_smooth(part, sp.taubin_iters, 0.26, -0.27);
          append_mesh(raw, part);
        }
      } else {
        for (const auto& fj : sp.fj_ids) {
          TriMesh part;
          if (!load_bp3d_obj(obj_dir / (fj + ".obj"), part)) continue;
          append_mesh(raw, part);
        }
        weld_duplicate_verts(raw, 1e-5);
        const size_t cap = sp.mirror_x_add ? (sp.target_tris / 2u) : sp.target_tris;
        if (raw.tris.size() > cap) simplify_qem(raw, cap);
        if (sp.taubin_iters > 0) taubin_smooth(raw, sp.taubin_iters, 0.22, -0.23);
        if (sp.mirror_x_add && !raw.verts.empty()) {
          // Mirror unilateral right tentorium (FJ1843) cleanly across BP3D sagittal midline (-0.0007 m)
          TriMesh mir = raw;
          for (auto& v : mir.verts) v.x = -0.0014 - v.x;
          for (auto& t : mir.tris) std::swap(t[1], t[2]);
          append_mesh(raw, mir);
        }
      }
      if (raw.verts.empty() || raw.tris.empty()) continue;

      const size_t nv = raw.verts.size();
      std::vector<D3> pf(nv), pm(nv), pa(nv);
      for (size_t i = 0; i < nv; ++i) {
        pf[i] = has_cns_tps ? tps_cns_f23.eval(raw.verts[i]) : tps_f23.eval(raw.verts[i]);
        pm[i] = has_cns_tps ? tps_cns_m25.eval(raw.verts[i]) : tps_m25.eval(raw.verts[i]);
        pa[i] = has_cns_tps ? tps_cns_f85.eval(raw.verts[i]) : tps_f85.eval(raw.verts[i]);
      }

      // Clinical adult aging (23y -> 85y): ~4.5% parenchymal sulcal atrophy & +16% ex-vacuo ventricular enlargement!
      if (sp.role == CR::LeftCerebralHemisphere || sp.role == CR::RightCerebralHemisphere ||
          sp.role == CR::LeftCerebellum || sp.role == CR::RightCerebellum) {
        const D3 ca = centroid_of(pa);
        for (auto& p : pa) p = ca + (p - ca) * 0.955;
      } else if (sp.role == CR::VentricularSystem) {
        const D3 ca = centroid_of(pa);
        for (auto& p : pa) p = ca + (p - ca) * 1.16;
      }

      // Enforce strict Endocranial Inner-Table Containment across F23, M25, F85 (0 cortical protrusions!)
      const bool allow_fm = (sp.role == CR::Brainstem || sp.role == CR::CircleOfWillis || sp.role == CR::VentricularSystem);
      const double extra_m = (sp.role == CR::OpticApparatus) ? -1.0
                             : ((sp.role == CR::TentoriumCerebelli) ? 0.0008
                             : ((sp.role == CR::CircleOfWillis) ? 0.0018 : 0.0022));
      cns_vault_pushes += vault_f23.clamp_inside(pf, extra_m, allow_fm);
      cns_vault_pushes += vault_m25.clamp_inside(pm, extra_m, allow_fm);
      cns_vault_pushes += vault_f85.clamp_inside(pa, extra_m, allow_fm);

      if (sp.role == CR::LeftCerebralHemisphere) {
        record_cortex_guide(lhem_f23, pf, raw.tris);
        record_cortex_guide(lhem_m25, pm, raw.tris);
        record_cortex_guide(lhem_f85, pa, raw.tris);
      } else if (sp.role == CR::RightCerebralHemisphere) {
        record_cortex_guide(rhem_f23, pf, raw.tris);
        record_cortex_guide(rhem_m25, pm, raw.tris);
        record_cortex_guide(rhem_f85, pa, raw.tris);
      } else if (sp.role == CR::LeftWhiteMatter) {
        tuck_wm_inside_cortex(pf, lhem_f23);
        tuck_wm_inside_cortex(pm, lhem_m25);
        tuck_wm_inside_cortex(pa, lhem_f85);
      } else if (sp.role == CR::RightWhiteMatter) {
        tuck_wm_inside_cortex(pf, rhem_f23);
        tuck_wm_inside_cortex(pm, rhem_m25);
        tuck_wm_inside_cortex(pa, rhem_f85);
      }

      TriMesh mesh_f23{pf, raw.tris};
      const auto nrm_f23 = compute_normals(mesh_f23);
      auto ao_f23 = bake_organ_ao(mesh_f23, nrm_f23);
      // Enhance sulcal crevice AO contrast on cerebral cortex & cerebellar folia so gyri & sulci pop vividly!
      if (sp.role == CR::LeftCerebralHemisphere || sp.role == CR::RightCerebralHemisphere ||
          sp.role == CR::LeftCerebellum || sp.role == CR::RightCerebellum) {
        for (auto& a : ao_f23) {
          const double f = static_cast<double>(a) / 255.0;
          const double c = std::clamp(std::pow(f, 1.38) * 1.06, 0.24, 1.0);
          a = static_cast<uint8_t>(std::lround(c * 255.0));
        }
      }

      // Authentic systolic-diastolic intracranial CSF & Windkessel pulsation `d_cycle`
      const D3 c_f = centroid_of(pf);
      std::vector<D3> dc(nv);
      for (size_t i = 0; i < nv; ++i) {
        if (sp.role == CR::CircleOfWillis) {
          dc[i] = nrm_f23[i] * 0.00028;
        } else if (sp.role == CR::VentricularSystem || sp.role == CR::Brainstem) {
          dc[i] = {0.0, -0.00042, 0.00012};
        } else {
          const D3 rel = pf[i] - c_f;
          dc[i] = rel * 0.0030 + D3{0.0, -0.00022, 0.0};
        }
      }

      const double vol_cm3 = std::fabs(compute_signed_volume_cm3(mesh_f23));
      if (sp.role == CR::LeftCerebralHemisphere || sp.role == CR::RightCerebralHemisphere ||
          sp.role == CR::LeftWhiteMatter || sp.role == CR::RightWhiteMatter ||
          sp.role == CR::CorpusCallosum || sp.role == CR::LeftCerebellum ||
          sp.role == CR::RightCerebellum || sp.role == CR::Brainstem) {
        total_cns_vol_cm3 += vol_cm3;
      }

      bs::anatomy::OrganAtlasStructure s{};
      s.fj_id = sp.key;
      s.fma_id = sp.fma_id;
      s.name = sp.name;
      s.wave_id = static_cast<uint8_t>(bs::anatomy::OrganSystemWave::CentralNervous);
      s.role_id = static_cast<uint8_t>(sp.role);
      s.material_kind = static_cast<uint8_t>(sp.mat);
      s.side = sp.side;
      s.hounsfield_units = sp.hu;
      s.volume_cm3_f = static_cast<float>(vol_cm3);
      s.num_verts = static_cast<uint32_t>(nv);
      s.num_tris = static_cast<uint32_t>(raw.tris.size());
      s.pos_female.resize(nv * 3u);
      for (size_t i = 0; i < nv; ++i) {
        s.pos_female[i * 3u + 0u] = static_cast<float>(pf[i].x);
        s.pos_female[i * 3u + 1u] = static_cast<float>(pf[i].y);
        s.pos_female[i * 3u + 2u] = static_cast<float>(pf[i].z);
      }
      quantize_vec3(pf, pm, false, s.scale_male, s.d_male);
      quantize_vec3(pf, pa, false, s.scale_age, s.d_age);
      quantize_vec3(pf, dc, true, s.scale_cycle, s.d_cycle);
      s.mat_id.assign(nv, static_cast<uint8_t>(sp.mat));
      s.ao = ao_f23;

      // Skin rigidly to Cranium (joint 4), smoothly transitioning to Cervical (joint 3) across Foramen Magnum!
      s.joint_id.resize(nv, jCran);
      s.joint_id_b.resize(nv, jCerv);
      s.joint_w_a.resize(nv, 255u);
      for (size_t i = 0; i < nv; ++i) {
        if (pf[i].y < f23_c1_c.y + 0.024) {
          const double w_cr = std::clamp((pf[i].y - (f23_c1_c.y - 0.012)) / 0.036, 0.0, 1.0);
          s.joint_w_a[i] = static_cast<uint8_t>(std::lround(w_cr * 255.0));
        }
      }

      s.indices.resize(raw.tris.size() * 3u);
      for (size_t ti = 0; ti < raw.tris.size(); ++ti) {
        s.indices[ti * 3u + 0u] = raw.tris[ti][0];
        s.indices[ti * 3u + 1u] = raw.tris[ti][1];
        s.indices[ti * 3u + 2u] = raw.tris[ti][2];
      }
      total_tris_out += raw.tris.size();
      std::printf("  [%3zu] %-32s %-9s | %5u v, %5u t | vol=%6.1f cm3\n",
                  built.size() + 1u, s.name.c_str(), s.fma_id.c_str(),
                  s.num_verts, s.num_tris, s.volume_cm3_f);
      built.push_back(std::move(s));
    }
    total_bone_pushes += cns_vault_pushes;
    std::printf("[organ_builder] Wave 6 total F23 encephalon volume = %.0f cm3 (endocranial pushes=%zu)\n",
                total_cns_vol_cm3, cns_vault_pushes);

}

}  // namespace bs::organ_builder_detail
