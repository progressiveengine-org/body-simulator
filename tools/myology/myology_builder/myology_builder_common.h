// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Native C++26 Clinical Whole-Body MRI Myology Atlas Builder (`bs_myology_builder`).
 *
 * Registers ~360-390 authentic whole-body MRI skeletal muscles, tendons, and deep fasciae
 * from BodyParts3D 4.0 (BodyParts3D, (c) The Database Center for Life Science licensed under
 * CC Attribution 4.0 International) onto our 102-adult OpenSkeleton clinical CT statistical
 * shape model (`bs_osteology_ssm.bin`) via 6 regional bone-anchored 3D Thin-Plate Splines,
 * Garland-Heckbert QEM mesh simplification, cortical bone clearance, automatic MTJ tendon
 * grading, baked crevice AO, and exact `morph=1, rig=1` sex/age/bulge morph encoding.
 *
 * Output: `vault_staging/bodyparts3d/bs_myology_atlas.bin` (`BMYO0001`).
 */
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/skeleton_ssm.h"
#include "core/body_params.h"

namespace bs::myology_builder_detail {

// ==================================================================================================
// Scalar, 3D vector, and string primitives
// ==================================================================================================
constexpr double kPi = 3.14159265358979323846;

struct D3 {
  double x = 0.0, y = 0.0, z = 0.0;
  D3 operator+(const D3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  D3 operator-(const D3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  D3 operator*(double s) const noexcept { return {x * s, y * s, z * s}; }
};

/// 3D dot product.
double dot3(const D3& a, const D3& b) noexcept;
/// 3D cross product.
D3 cross3(const D3& a, const D3& b) noexcept;
/// 3D Euclidean length.
double len3(const D3& a) noexcept;
/// 3D unit vector, falling back to +Y for a degenerate input.
D3 norm3(const D3& a) noexcept;

/// Lower-cases an ASCII string (used for every anatomical name match).
std::string to_lower(std::string_view s);
/// Substring test used by the anatomical classification rules.
bool contains(const std::string& hay, std::string_view needle);

/// Triangulated surface mesh in Body Simulator meters.
struct TriMesh {
  std::vector<D3> verts;
  std::vector<std::array<uint32_t, 3>> tris;
};
/// Loads a Wavefront OBJ file in BodyParts3D mm coordinates and converts directly to
/// Body Simulator meters (`+X = Left`, `+Y = Up`, `+Z = Anterior`, proper rotation det=+1).
bool load_bp3d_obj(const std::filesystem::path& path, TriMesh& out);

// ================================================================================================
// Garland-Heckbert Quadric Error Metric (QEM) Edge-Collapse Simplifier
// ================================================================================================
struct Quadric {
  double q[10]{};  // a^2, ab, ac, ad, b^2, bc, bd, c^2, cd, d^2
  void add_plane(double a, double b, double c, double d, double w = 1.0) noexcept {
    q[0] += w * a * a; q[1] += w * a * b; q[2] += w * a * c; q[3] += w * a * d;
    q[4] += w * b * b; q[5] += w * b * c; q[6] += w * b * d;
    q[7] += w * c * c; q[8] += w * c * d;
    q[9] += w * d * d;
  }
  Quadric operator+(const Quadric& o) const noexcept {
    Quadric r{};
    for (int i = 0; i < 10; ++i) r.q[i] = q[i] + o.q[i];
    return r;
  }
  double eval(const D3& p) const noexcept {
    return q[0]*p.x*p.x + 2.0*q[1]*p.x*p.y + 2.0*q[2]*p.x*p.z + 2.0*q[3]*p.x
         + q[4]*p.y*p.y + 2.0*q[5]*p.y*p.z + 2.0*q[6]*p.y
         + q[7]*p.z*p.z + 2.0*q[8]*p.z + q[9];
  }
  bool solve_optimal(D3& out) const noexcept {
    const double a00 = q[0], a01 = q[1], a02 = q[2];
    const double a11 = q[4], a12 = q[5], a22 = q[7];
    const double c00 = a11 * a22 - a12 * a12;
    const double c01 = a02 * a12 - a01 * a22;
    const double c02 = a01 * a12 - a02 * a11;
    const double det = a00 * c00 + a01 * c01 + a02 * c02;
    if (std::fabs(det) < 1e-14) return false;
    const double c11 = a00 * a22 - a02 * a02;
    const double c12 = a01 * a02 - a00 * a12;
    const double c22 = a00 * a11 - a01 * a01;
    const double inv = -1.0 / det;
    out.x = (c00 * q[3] + c01 * q[6] + c02 * q[8]) * inv;
    out.y = (c01 * q[3] + c11 * q[6] + c12 * q[8]) * inv;
    out.z = (c02 * q[3] + c12 * q[6] + c22 * q[8]) * inv;
    return std::isfinite(out.x) && std::isfinite(out.y) && std::isfinite(out.z);
  }
};

/// Garland-Heckbert QEM edge-collapse decimation to a triangle budget.
void simplify_qem(TriMesh& mesh, size_t target_tris);

// ================================================================================================
// 3D Thin-Plate Spline (TPS, phi(r) = r, regularized biharmonic RBF + affine)
// ================================================================================================
struct Tps3D {
  std::vector<D3> src;
  std::vector<D3> w;   // RBF weights (size = N)
  D3 c0{}, cx{}, cy{}, cz{};  // Affine part: c0 + cx*x + cy*y + cz*z
  bool valid = false;

  bool fit(const std::vector<D3>& s_pts, const std::vector<D3>& t_pts, double lambda = 8e-4) {
    const size_t n = s_pts.size();
    if (n < 6u || n != t_pts.size()) return false;
    src = s_pts;
    const size_t m = n + 4u;
    std::vector<double> A(m * m, 0.0);
    std::vector<double> bx(m, 0.0), by(m, 0.0), bz(m, 0.0);

    for (size_t i = 0; i < n; ++i) {
      A[i * m + i] = lambda;
      for (size_t j = i + 1u; j < n; ++j) {
        // 3D biharmonic TPS kernel phi(r) = -r is conditionally POSITIVE definite,
        // so +lambda on the diagonal guarantees strictly positive regularization (zero singular blowup)!
        const double r = -len3(s_pts[i] - s_pts[j]);
        A[i * m + j] = r;
        A[j * m + i] = r;
      }
      A[i * m + n + 0] = 1.0;       A[(n + 0) * m + i] = 1.0;
      A[i * m + n + 1] = s_pts[i].x; A[(n + 1) * m + i] = s_pts[i].x;
      A[i * m + n + 2] = s_pts[i].y; A[(n + 2) * m + i] = s_pts[i].y;
      A[i * m + n + 3] = s_pts[i].z; A[(n + 3) * m + i] = s_pts[i].z;
      bx[i] = t_pts[i].x;
      by[i] = t_pts[i].y;
      bz[i] = t_pts[i].z;
    }

    // Gaussian elimination with partial pivoting (3 simultaneous RHS columns!)
    for (size_t col = 0; col < m; ++col) {
      size_t piv = col;
      double best = std::fabs(A[col * m + col]);
      for (size_t r = col + 1u; r < m; ++r) {
        const double v = std::fabs(A[r * m + col]);
        if (v > best) { best = v; piv = r; }
      }
      if (best < 1e-13) return false;
      if (piv != col) {
        for (size_t j = col; j < m; ++j) std::swap(A[col * m + j], A[piv * m + j]);
        std::swap(bx[col], bx[piv]);
        std::swap(by[col], by[piv]);
        std::swap(bz[col], bz[piv]);
      }
      const double diag = A[col * m + col];
      for (size_t r = col + 1u; r < m; ++r) {
        const double fac = A[r * m + col] / diag;
        if (std::fabs(fac) < 1e-15) continue;
        A[r * m + col] = 0.0;
        for (size_t j = col + 1u; j < m; ++j) A[r * m + j] -= fac * A[col * m + j];
        bx[r] -= fac * bx[col];
        by[r] -= fac * by[col];
        bz[r] -= fac * bz[col];
      }
    }
    std::vector<double> xx(m, 0.0), xy(m, 0.0), xz(m, 0.0);
    for (size_t ii = m; ii-- > 0;) {
      double sx = bx[ii], sy = by[ii], sz = bz[ii];
      for (size_t j = ii + 1u; j < m; ++j) {
        const double a = A[ii * m + j];
        sx -= a * xx[j]; sy -= a * xy[j]; sz -= a * xz[j];
      }
      const double inv = 1.0 / A[ii * m + ii];
      xx[ii] = sx * inv; xy[ii] = sy * inv; xz[ii] = sz * inv;
    }

    w.resize(n);
    for (size_t i = 0; i < n; ++i) w[i] = {xx[i], xy[i], xz[i]};
    c0 = {xx[n + 0], xy[n + 0], xz[n + 0]};
    cx = {xx[n + 1], xy[n + 1], xz[n + 1]};
    cy = {xx[n + 2], xy[n + 2], xz[n + 2]};
    cz = {xx[n + 3], xy[n + 3], xz[n + 3]};
    valid = true;
    return true;
  }

  D3 eval(const D3& p) const noexcept {
    D3 r = c0 + cx * p.x + cy * p.y + cz * p.z;
    for (size_t i = 0; i < src.size(); ++i) {
      const double d = -len3(p - src[i]);
      r.x += w[i].x * d;
      r.y += w[i].y * d;
      r.z += w[i].z * d;
    }
    return r;
  }
};

// Extract anatomically monotonic bone landmarks (ZERO end-swapping on long bones!):
//   mode 0 (small bones / vertebrae / carpals / tarsals / patella): centroid only
//   mode 1 (long bones: Humerus, Radius, Ulna, Femur, Tibia, Fibula, Clavicula):
//          5 strictly monotonic longitudinal slice centroids (5%, 25%, 50%, 75%, 95%)
//   mode 2 (broad bones: Head, Jaw, Sternum, Sacrum, Pelvis, Scapula):
//          centroid + 6 cardinal poles (filtered by bone-centroid consistency!)
//   mode 3 (ribs): centroid + posterior (-Z) + anterior (+Z) + lateral (+X/-X) poles
std::vector<D3> extract_bone_landmarks(const std::vector<D3>& pts, int mode,
                                             int8_t side_hint = 0);

// ================================================================================================
// Spatial Hash Grid over CT Skeleton for Fast Cortical Clearance & Joint-ID Assignment
// ================================================================================================
struct SkelVertex {
  D3 pos;
  D3 norm;
  uint8_t jid = 0u;
};

struct SkelHash {
  double cell = 0.020;
  std::vector<SkelVertex> verts;
  std::unordered_map<int64_t, std::vector<uint32_t>> grid;

  static int64_t key(int ix, int iy, int iz) noexcept {
    return (static_cast<int64_t>(ix) * 73856093LL) ^
           (static_cast<int64_t>(iy) * 19349663LL) ^
           (static_cast<int64_t>(iz) * 83492791LL);
  }

  void build(const bs::anatomy::ProceduralSkeleton& skel) {
    verts.clear();
    grid.clear();
    for (const auto& p : skel.parts) {
      const size_t nv = p.positions.size() / 3u;
      const bool hn = (p.normals.size() == nv * 3u);
      const bool hj = (p.vertex_joint_id.size() == nv);
      const uint8_t def_j = static_cast<uint8_t>(bs::anatomy::classify_bone_joint(p.name));
      const size_t step = (nv > 12000u) ? 2u : 1u;
      for (size_t i = 0; i < nv; i += step) {
        SkelVertex sv{};
        sv.pos = {p.positions[i * 3u], p.positions[i * 3u + 1u], p.positions[i * 3u + 2u]};
        sv.norm = hn ? norm3({p.normals[i * 3u], p.normals[i * 3u + 1u], p.normals[i * 3u + 2u]}) : D3{0, 1, 0};
        sv.jid = hj ? p.vertex_joint_id[i] : def_j;
        const uint32_t idx = static_cast<uint32_t>(verts.size());
        verts.push_back(sv);
        const int ix = static_cast<int>(std::floor(sv.pos.x / cell));
        const int iy = static_cast<int>(std::floor(sv.pos.y / cell));
        const int iz = static_cast<int>(std::floor(sv.pos.z / cell));
        grid[key(ix, iy, iz)].push_back(idx);
      }
    }
  }

  bool nearest(const D3& q, double max_r, SkelVertex& out_sv, double& out_d,
               int8_t req_side = 0, uint32_t allowed_jmask = 0xFFFFFFFFu) const {
    auto jid_allowed = [req_side, allowed_jmask](uint8_t jid) -> bool {
      if (jid >= 20u || ((allowed_jmask >> jid) & 1u) == 0u) return false;
      if (req_side == 0 || jid < 6u) return true;  // Midline joints 0..5 always valid
      const bool is_left_j = (jid % 2u == 0u);     // 6,8,10,12,14,16,18 = Left; 7,9,11,13,15,17,19 = Right
      return (req_side > 0) ? is_left_j : !is_left_j;
    };
    const int cx = static_cast<int>(std::floor(q.x / cell));
    const int cy = static_cast<int>(std::floor(q.y / cell));
    const int cz = static_cast<int>(std::floor(q.z / cell));
    const int rad = std::max(1, static_cast<int>(std::ceil(max_r / cell)));
    double best_d2 = max_r * max_r;
    uint32_t best_i = std::numeric_limits<uint32_t>::max();
    for (int dx = -rad; dx <= rad; ++dx)
      for (int dy = -rad; dy <= rad; ++dy)
        for (int dz = -rad; dz <= rad; ++dz) {
          auto it = grid.find(key(cx + dx, cy + dy, cz + dz));
          if (it == grid.end()) continue;
          for (uint32_t idx : it->second) {
            if (!jid_allowed(verts[idx].jid)) continue;
            const D3 d = verts[idx].pos - q;
            const double d2 = dot3(d, d);
            if (d2 < best_d2) { best_d2 = d2; best_i = idx; }
          }
        }
    if (best_i == std::numeric_limits<uint32_t>::max()) return false;
    out_sv = verts[best_i];
    out_d = std::sqrt(best_d2);
    return true;
  }
};

// ==================================================================================================
// BodyParts3D catalog mapping and clinical muscle classification
// ==================================================================================================
/// Maps a BodyParts3D bone concept name to the OpenSkeleton CT bone name.
std::string map_bp3d_bone_to_os(const std::string& bp_name_raw);
/// Selects the landmark extraction mode for a CT bone.
int bone_landmark_mode(const std::string& os_name);
/// True for structures excluded from the atlas (viscera, extraocular muscles).
bool should_exclude_structure(const std::string& name_lower);

/// Returns: region_id (0=HeadNeck, 1=TrunkCore, 2=UpperLimb, 3=HipThigh, 4=LowerLeg)
/// and TPS chain index (0=HeadNeck, 1=TrunkCore, 2=UpperLimbL, 3=UpperLimbR, 4=LowerLimbL, 5=LowerLimbR).
void classify_muscle(const std::string& name_lower, int8_t side, uint8_t& out_region,
                     int& out_tps, size_t& out_target_tris,
                     bool& out_is_aponeurosis, bool& out_is_tendon);

// ==================================================================================================
// Mesh analytics helpers
// ==================================================================================================
/// Principal fiber axis via power iteration on the covariance matrix.
D3 compute_pca_axis(const std::vector<D3>& pts, D3& out_ctr);
/// Area-weighted per-vertex normals.
std::vector<D3> compute_vertex_normals(
    const std::vector<D3>& verts,
    const std::vector<std::array<uint32_t, 3>>& tris);
/// Signed volume in cubic meters (the sign encodes outward winding).
double signed_volume_m3(const std::vector<D3>& verts,
                        const std::vector<std::array<uint32_t, 3>>& tris);

// ==================================================================================================
// Binary `BMYO0001` atlas serialization primitives
// ==================================================================================================
template <typename T>
void write_pod(std::ofstream& out, const T& v) {
  out.write(reinterpret_cast<const char*>(&v), sizeof(T));
}

/// Writes a length-prefixed UTF-8 string (uint16 length + payload).
void write_string(std::ofstream& out, const std::string& s);

// ==================================================================================================
// Catalog and per-structure build records
// ==================================================================================================
  struct ElMeta { size_t group_sz = 999999u; std::string fma; std::string name; };

  struct BuiltStruct {
    std::string fj_id, fma_id, name;
    uint8_t region_id = 1u;
    int8_t side = 0;
    uint8_t is_aponeurosis = 0u;
    float scale_male = 0.0f, scale_age = 0.0f, scale_bulge = 0.0f;
    float vol_cm3 = 0.0f, pcsa_cm2 = 0.0f, rest_len_mm = 0.0f;
    std::vector<float> pos_f;
    std::vector<int16_t> d_male, d_age, d_bulge;
    std::vector<uint8_t> mat_id, ao, joint_id, joint_id_b, joint_w_a;
    std::vector<int8_t> fiber_oct;  // nv * 2 octahedral unit 3D anatomical fiber tangent
    std::vector<uint32_t> indices;
  };

// ==================================================================================================
// Atlas builder: pipeline state and per-stage entry points
// ==================================================================================================
/// Pipeline state. Each field used to be a `main()` local that outlived one
/// stage. Promoting them lets every stage be a member function while the stage
/// bodies remain byte-identical to the original code.
struct Builder {
  // Inputs and outputs (command line).
  std::filesystem::path bp_dir;
  std::filesystem::path ssm_path;
  std::filesystem::path out_path;
  std::filesystem::path obj_dir;
  bool debug_tps = false;

  // BodyParts3D 4.0 IS-A catalog.
  std::unordered_map<std::string, std::string> fma_to_name;
  std::unordered_map<std::string, std::vector<std::string>> fma_to_els;
  std::unordered_map<std::string, ElMeta> el_meta;

  // BP3D reference bone clouds and evaluated CT skeleton clouds (F23, M25, F85).
  std::unordered_map<std::string, std::vector<D3>> bp_bones;
  std::unordered_map<std::string, std::vector<D3>> os_f23;
  std::unordered_map<std::string, std::vector<D3>> os_m25;
  std::unordered_map<std::string, std::vector<D3>> os_f85;

  bs::anatomy::SkeletonRig rig_f23{};
  bs::anatomy::SkeletonRig rig_m25{};
  bs::anatomy::SkeletonRig rig_f85{};

  SkelHash hash_f23;
  SkelHash hash_m25;
  SkelHash hash_f85;

  std::array<Tps3D, 6> tps_f23{};
  std::array<Tps3D, 6> tps_m25{};
  std::array<Tps3D, 6> tps_f85{};

  // Element manifest and the built atlas.
  std::vector<std::string> sorted_els;
  std::vector<BuiltStruct> built;
  size_t total_raw_tris = 0u;
  size_t total_dec_tris = 0u;
  size_t skipped = 0u;
  std::array<size_t, 5> region_counts{};

  // Pipeline stages, in execution order.
  bool parse_args(int argc, char** argv);
  bool run(int argc, char** argv);
  bool load_reference_skeletons();
  void parse_bp3d_catalog();
  bool fit_regional_tps();
  void collect_muscle_elements();
  void build_all_structures();
  void bake_cross_muscle_ao();
  bool write_atlas();
};

}  // namespace bs::myology_builder_detail
