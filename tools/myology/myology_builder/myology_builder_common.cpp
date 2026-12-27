// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Scalar and 3D vector math, string helpers, and the BodyParts3D OBJ loader
 * for the clinical whole-body MRI myology atlas builder (`bs_myology_builder`).
 */

#include "myology_builder_common.h"

namespace bs::myology_builder_detail {

double dot3(const D3& a, const D3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
D3 cross3(const D3& a, const D3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
double len3(const D3& a) noexcept { return std::sqrt(std::max(0.0, dot3(a, a))); }
D3 norm3(const D3& a) noexcept {
  const double l = len3(a);
  return (l > 1e-12) ? (a * (1.0 / l)) : D3{0.0, 1.0, 0.0};
}

std::string to_lower(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  return out;
}

bool contains(const std::string& hay, std::string_view needle) {
  return hay.find(needle) != std::string::npos;
}

bool load_bp3d_obj(const std::filesystem::path& path, TriMesh& out) {
  out.verts.clear();
  out.tris.clear();
  std::ifstream in(path);
  if (!in.is_open()) return false;
  std::string line;
  while (std::getline(in, line)) {
    if (line.size() < 3) continue;
    if (line[0] == 'v' && line[1] == ' ') {
      double bx = 0.0, by = 0.0, bz = 0.0;
      if (std::sscanf(line.c_str() + 2, "%lf %lf %lf", &bx, &by, &bz) == 3) {
        out.verts.push_back({bx * 0.001, bz * 0.001, -by * 0.001});
      }
    } else if (line[0] == 'f' && line[1] == ' ') {
      std::vector<uint32_t> face;
      const char* p = line.c_str() + 2;
      while (*p) {
        while (*p == ' ' || *p == '\t' || *p == '\r') ++p;
        if (!*p) break;
        char* endp = nullptr;
        const long idx = std::strtol(p, &endp, 10);
        if (endp == p) break;
        if (idx > 0) face.push_back(static_cast<uint32_t>(idx - 1));
        else if (idx < 0) face.push_back(static_cast<uint32_t>(static_cast<long>(out.verts.size()) + idx));
        p = endp;
        while (*p && *p != ' ' && *p != '\t' && *p != '\r') ++p;
      }
      for (size_t k = 1u; k + 1u < face.size(); ++k) {
        if (face[0] != face[k] && face[k] != face[k + 1u] && face[0] != face[k + 1u]) {
          out.tris.push_back({face[0], face[k], face[k + 1u]});
        }
      }
    }
  }
  // Remove invalid out-of-range indices
  const uint32_t nv = static_cast<uint32_t>(out.verts.size());
  out.tris.erase(std::remove_if(out.tris.begin(), out.tris.end(),
                                [nv](const auto& t) { return t[0] >= nv || t[1] >= nv || t[2] >= nv; }),
                 out.tris.end());
  return !out.verts.empty() && !out.tris.empty();
}

}  // namespace bs::myology_builder_detail
