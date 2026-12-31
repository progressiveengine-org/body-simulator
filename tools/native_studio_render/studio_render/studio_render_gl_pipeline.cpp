// SPDX-License-Identifier: AGPL-3.0-only
/** Headless EGL context, studio shader programs, mesh upload and the 4-pass render targets. */

#include "studio_render_common.h"

namespace bs::studio_render_detail {

Mat4 mat4_id() {
  return {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
}
Mat4 mat4_mul(const Mat4& a, const Mat4& b) {
  Mat4 o{};
  for (int c = 0; c < 4; ++c) {
    for (int r = 0; r < 4; ++r) {
      o[static_cast<size_t>(c * 4 + r)] =
          a[static_cast<size_t>(r)] * b[static_cast<size_t>(c * 4)] +
          a[static_cast<size_t>(4 + r)] * b[static_cast<size_t>(c * 4 + 1)] +
          a[static_cast<size_t>(8 + r)] * b[static_cast<size_t>(c * 4 + 2)] +
          a[static_cast<size_t>(12 + r)] * b[static_cast<size_t>(c * 4 + 3)];
    }
  }
  return o;
}
Mat4 mat4_scale_trans(float s, float tx, float ty, float tz) {
  return {s,0,0,0, 0,s,0,0, 0,0,s,0, tx,ty,tz,1};
}
Mat4 mat4_persp(float fovy, float aspect, float zn, float zf) {
  const float f = 1.0f / std::tan(fovy * 0.5f), nf = 1.0f / (zn - zf);
  return {f / aspect,0,0,0, 0,f,0,0, 0,0,(zf + zn) * nf,-1, 0,0,2 * zf * zn * nf,0};
}
Mat4 mat4_ortho(float half_h, float aspect, float zn, float zf) {
  const float half_w = half_h * aspect, nf = 1.0f / (zn - zf);
  return {1.0f / half_w,0,0,0, 0,1.0f / half_h,0,0, 0,0,2.0f * nf,0, 0,0,(zf + zn) * nf,1};
}
Mat4 mat4_look_at(std::array<float, 3> eye, std::array<float, 3> ctr, std::array<float, 3> up) {
  float zx = eye[0] - ctr[0], zy = eye[1] - ctr[1], zz = eye[2] - ctr[2];
  float l = std::sqrt(zx * zx + zy * zy + zz * zz);
  if (l < 1e-6f) l = 1.0f;
  zx /= l; zy /= l; zz /= l;
  float xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
  l = std::sqrt(xx * xx + xy * xy + xz * xz);
  if (l < 1e-6f) l = 1.0f;
  xx /= l; xy /= l; xz /= l;
  const float yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  return {
      xx, yx, zx, 0,
      xy, yy, zy, 0,
      xz, yz, zz, 0,
      -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
      -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
      -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
      1,
  };
}
Mat4 mat4_invert(const Mat4& m) {
  Mat4 o{};
  const float a00=m[0],a01=m[1],a02=m[2],a03=m[3], a10=m[4],a11=m[5],a12=m[6],a13=m[7];
  const float a20=m[8],a21=m[9],a22=m[10],a23=m[11], a30=m[12],a31=m[13],a32=m[14],a33=m[15];
  const float b00=a00*a11-a01*a10, b01=a00*a12-a02*a10, b02=a00*a13-a03*a10, b03=a01*a12-a02*a11;
  const float b04=a01*a13-a03*a11, b05=a02*a13-a03*a12, b06=a20*a31-a21*a30, b07=a20*a32-a22*a30;
  const float b08=a20*a33-a23*a30, b09=a21*a32-a22*a31, b10=a21*a33-a23*a31, b11=a22*a33-a23*a32;
  float det = b00*b11 - b01*b10 + b02*b09 + b03*b08 - b04*b07 + b05*b06;
  if (std::fabs(det) < 1e-12f) return mat4_id();
  det = 1.0f / det;
  o[0]=(a11*b11-a12*b10+a13*b09)*det; o[1]=(a02*b10-a01*b11-a03*b09)*det;
  o[2]=(a31*b05-a32*b04+a33*b03)*det; o[3]=(a22*b04-a21*b05-a23*b03)*det;
  o[4]=(a12*b08-a10*b11-a13*b07)*det; o[5]=(a00*b11-a02*b08+a03*b07)*det;
  o[6]=(a32*b02-a30*b05-a33*b01)*det; o[7]=(a20*b05-a22*b02+a23*b01)*det;
  o[8]=(a10*b10-a11*b08+a13*b06)*det; o[9]=(a01*b08-a00*b10-a03*b06)*det;
  o[10]=(a30*b04-a31*b02+a33*b00)*det; o[11]=(a21*b02-a20*b04-a23*b00)*det;
  o[12]=(a11*b07-a10*b09-a12*b06)*det; o[13]=(a00*b09-a01*b07+a02*b06)*det;
  o[14]=(a31*b01-a30*b03-a32*b00)*det; o[15]=(a20*b03-a21*b01+a22*b00)*det;
  return o;
}

GLuint compile_prog(const char* vs_src, const char* fs_src, const char* label) {
  auto comp = [&](GLenum type, const char* src) -> GLuint {
    GLuint sh = glCreateShader(type);
    glShaderSource(sh, 1, &src, nullptr);
    glCompileShader(sh);
    GLint ok = 0;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
      char log[2048]{};
      glGetShaderInfoLog(sh, sizeof(log), nullptr, log);
      std::fprintf(stderr, "[bs_studio_render] Shader compile error (%s, sh=%u, err=0x%x): %s\n",
                   label, sh, glGetError(), log);
      std::exit(2);
    }
    return sh;
  };
  GLuint p = glCreateProgram();
  GLuint vs = comp(GL_VERTEX_SHADER, vs_src);
  GLuint fs = comp(GL_FRAGMENT_SHADER, fs_src);
  glAttachShader(p, vs);
  glAttachShader(p, fs);
  glLinkProgram(p);
  GLint ok = 0;
  glGetProgramiv(p, GL_LINK_STATUS, &ok);
  if (!ok) {
    char log[2048];
    glGetProgramInfoLog(p, sizeof(log), nullptr, log);
    std::fprintf(stderr, "[bs_studio_render] Program link error (%s): %s\n", label, log);
    std::exit(2);
  }
  glDeleteShader(vs);
  glDeleteShader(fs);
  return p;
}

GLuint make_tex(int w, int h, GLint int_fmt, GLenum fmt, GLenum type, GLint filter) {
  GLuint t = 0;
  glGenTextures(1, &t);
  glBindTexture(GL_TEXTURE_2D, t);
  glTexImage2D(GL_TEXTURE_2D, 0, int_fmt, w, h, 0, fmt, type, nullptr);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  glBindTexture(GL_TEXTURE_2D, 0);
  return t;
}

GlSession create_gl_context() {
  // 2. Initialize headless EGL 1.5 + OpenGL ES 3.2 context:
  //    Prefer REAL hardware GPU via `eglQueryDevicesEXT` + `EGL_PLATFORM_DEVICE_EXT` (e.g. Intel Iris Xe,
  //    AMD RDNA, NVIDIA RTX), skipping software `llvmpipe`/`swrast` whenever hardware DRM render nodes exist,
  //    then cleanly falling back to `EGL_PLATFORM_SURFACELESS_MESA` -> `EGL_DEFAULT_DISPLAY` on headless CI!
  using QueryDevicesFn = EGLBoolean (*)(EGLint, void**, EGLint*);
  using GetPlatformDisplayFn = EGLDisplay (*)(EGLenum, void*, const EGLAttrib*);
  using GetPlatformDisplayExtFn = EGLDisplay (*)(EGLenum, void*, const EGLint*);
  auto query_devices = reinterpret_cast<QueryDevicesFn>(eglGetProcAddress("eglQueryDevicesEXT"));
  auto get_plat_dpy = reinterpret_cast<GetPlatformDisplayFn>(eglGetProcAddress("eglGetPlatformDisplay"));
  auto get_plat_dpy_ext = reinterpret_cast<GetPlatformDisplayExtFn>(eglGetProcAddress("eglGetPlatformDisplayEXT"));
  constexpr EGLenum kPlatformSurfacelessMesa = 0x31DDu;
  constexpr EGLenum kPlatformDeviceExt = 0x313Fu;

  auto try_init_display = [](EGLDisplay dpy, GlSession& out_sess, bool& out_is_sw) -> bool {
    if (dpy == EGL_NO_DISPLAY || !eglInitialize(dpy, nullptr, nullptr)) return false;
    eglBindAPI(EGL_OPENGL_ES_API);
    EGLConfig cfg = nullptr;
    EGLint ncfg = 0;
    const EGLint cfg_surfaceless[] = {
        EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
        EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
        EGL_NONE,
    };
    const EGLint cfg_pbuf[] = {
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
        EGL_RENDERABLE_TYPE, EGL_OPENGL_ES2_BIT,
        EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
        EGL_NONE,
    };
    bool use_pbuffer = false;
    if (!eglChooseConfig(dpy, cfg_surfaceless, &cfg, 1, &ncfg) || ncfg < 1) {
      if (!eglChooseConfig(dpy, cfg_pbuf, &cfg, 1, &ncfg) || ncfg < 1) {
        eglTerminate(dpy);
        return false;
      }
      use_pbuffer = true;
    }
    const EGLint ctx_attr[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
    EGLContext ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctx_attr);
    EGLSurface surf = EGL_NO_SURFACE;
    bool ctx_current = false;
    if (ctx != EGL_NO_CONTEXT && !use_pbuffer) {
      ctx_current = (eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx) == EGL_TRUE);
    }
    if (!ctx_current) {
      const EGLint pb_attr[] = {EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE};
      surf = eglCreatePbufferSurface(dpy, cfg, pb_attr);
      if (ctx == EGL_NO_CONTEXT || surf == EGL_NO_SURFACE || !eglMakeCurrent(dpy, surf, surf, ctx)) {
        if (surf != EGL_NO_SURFACE) eglDestroySurface(dpy, surf);
        if (ctx != EGL_NO_CONTEXT) eglDestroyContext(dpy, ctx);
        eglTerminate(dpy);
        return false;
      }
    }
    const char* ren = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
    std::string rstr = ren ? ren : "";
    for (char& c : rstr) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    out_is_sw = (rstr.find("llvmpipe") != std::string::npos ||
                 rstr.find("softpipe") != std::string::npos ||
                 rstr.find("swrast") != std::string::npos);
    out_sess = GlSession{dpy, ctx, surf};
    return true;
  };

  auto destroy_sess = [](GlSession& s) {
    if (s.dpy != EGL_NO_DISPLAY) {
      eglMakeCurrent(s.dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
      if (s.surf != EGL_NO_SURFACE) eglDestroySurface(s.dpy, s.surf);
      if (s.ctx != EGL_NO_CONTEXT) eglDestroyContext(s.dpy, s.ctx);
      eglTerminate(s.dpy);
    }
    s = GlSession{};
  };

  GlSession sw_fallback{};
  if (query_devices && (get_plat_dpy || get_plat_dpy_ext)) {
    void* devs[16]{};
    EGLint ndev = 0;
    if (query_devices(16, devs, &ndev) && ndev > 0) {
      for (EGLint i = 0; i < ndev; ++i) {
        EGLDisplay d = get_plat_dpy ? get_plat_dpy(kPlatformDeviceExt, devs[i], nullptr)
                                    : get_plat_dpy_ext(kPlatformDeviceExt, devs[i], nullptr);
        GlSession cand{};
        bool is_sw = true;
        if (try_init_display(d, cand, is_sw)) {
          if (!is_sw) {
            destroy_sess(sw_fallback);
            return cand;
          }
          if (sw_fallback.dpy == EGL_NO_DISPLAY) sw_fallback = cand;
          else destroy_sess(cand);
        }
      }
    }
  }
  if (sw_fallback.dpy != EGL_NO_DISPLAY) {
    eglMakeCurrent(sw_fallback.dpy, sw_fallback.surf, sw_fallback.surf, sw_fallback.ctx);
    return sw_fallback;
  }

  if (get_plat_dpy) {
    GlSession cand{};
    bool is_sw = true;
    if (try_init_display(get_plat_dpy(kPlatformSurfacelessMesa, EGL_DEFAULT_DISPLAY, nullptr), cand, is_sw)) {
      return cand;
    }
  }
  GlSession cand{};
  bool is_sw = true;
  if (try_init_display(eglGetDisplay(EGL_DEFAULT_DISPLAY), cand, is_sw)) {
    return cand;
  }
  std::fprintf(stderr, "[bs_studio_render] Failed to initialize EGL GLES3 context.\n");
  return GlSession{};
}

GlPrograms create_gl_programs(
    bool xray_mode,
    bool exterior_fast) {
  // 3. Compile shared C++26 studio shaders
  const auto sh = bs::render::studio_gles3_shaders();
  const GLuint p_shadow = compile_prog(sh.shadow_vs, sh.shadow_fs, "shadow");
  const char* bone_fs_src = (exterior_fast && sh.exterior_bone_fs != nullptr) ? sh.exterior_bone_fs : sh.bone_fs;
  const GLuint p_bone   = compile_prog(sh.bone_vs, bone_fs_src, exterior_fast ? "bone_exterior" : "bone");
  const GLuint p_bg     = compile_prog(sh.quad_vs, sh.bg_fs, "bg");
  const GLuint p_floor  = compile_prog(sh.floor_vs, sh.floor_fs, "floor");
  const GLuint p_ssao   = compile_prog(sh.quad_vs, sh.ssao_fs, "ssao");
  const GLuint p_aob    = compile_prog(sh.quad_vs, sh.ssao_blur_fs, "ssao_blur");
  const GLuint p_bext   = compile_prog(sh.quad_vs, sh.bloom_extract_fs, "bloom_ext");
  const GLuint p_bblur  = compile_prog(sh.quad_vs, sh.bloom_blur_fs, "bloom_blur");
  const GLuint p_post   = compile_prog(sh.quad_vs, sh.post_fs, "post");
  const GLuint p_sssss  = (!xray_mode && sh.sssss_fs != nullptr)
                              ? compile_prog(sh.quad_vs, sh.sssss_fs, "sssss") : 0u;
  const GLuint p_trans  = (!xray_mode && sh.trans_fs != nullptr)
                              ? compile_prog(sh.bone_vs, sh.trans_fs, "trans") : 0u;
  const GLuint p_xacc   = xray_mode ? compile_prog(sh.xray_acc_vs, sh.xray_acc_fs, "xray_acc") : 0u;
  const GLuint p_xpost  = xray_mode ? compile_prog(sh.quad_vs, sh.xray_post_fs, "xray_post") : 0u;
  return GlPrograms{p_shadow, p_bone, p_bg, p_floor, p_ssao, p_aob, p_bext, p_bblur,
                    p_post, p_sssss, p_trans, p_xacc, p_xpost};
}

GlMesh create_gl_mesh(
    const MeshBuffers& mb,
    const RenderOptions& opts,
    const RenderAssets& assets) {
  // Aliases onto the shared state (auto& keeps every const qualification).
  auto& xray_mode = opts.xray_mode; auto& has_skin_map_params = opts.has_skin_map_params;
  auto& active_skin_map_params = assets.active_skin_map_params; auto& vpos = mb.vpos; auto& vnrm = mb.vnrm;
  auto& vmat = mb.vmat; auto& vao = mb.vao; auto& vfib = mb.vfib; auto& vuv = mb.vuv; auto& idxs = mb.idxs;
  auto& idxs_trans = mb.idxs_trans;

  // Upload mesh VAO + floor quad + empty fullscreen VAO
  GLuint mesh_vao = 0, quad_vao = 0, floor_vao = 0;
  glGenVertexArrays(1, &mesh_vao);
  glGenVertexArrays(1, &quad_vao);
  glGenVertexArrays(1, &floor_vao);

  glBindVertexArray(mesh_vao);
  auto up_buf = [](GLuint loc, const std::vector<float>& arr, GLint comps) -> GLuint {
    GLuint b = 0;
    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(arr.size() * sizeof(float)), arr.data(), GL_STATIC_DRAW);
    glEnableVertexAttribArray(loc);
    glVertexAttribPointer(loc, comps, GL_FLOAT, GL_FALSE, 0, nullptr);
    return b;
  };
  const GLuint vbo_pos = up_buf(0, vpos, 3);
  const GLuint vbo_nrm = up_buf(1, vnrm, 3);
  const GLuint vbo_mat = up_buf(2, vmat, 1);
  const GLuint vbo_ao  = up_buf(3, vao, 1);
  const GLuint vbo_fib = up_buf(4, vfib, 2);
  const GLuint vbo_uv  = up_buf(5, vuv, 2);
  GLuint ibo = 0, ibo_trans = 0;
  glGenBuffers(1, &ibo);
  glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
  glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(idxs.size() * sizeof(uint32_t)), idxs.data(), GL_STATIC_DRAW);
  glBindVertexArray(0);
  if (!idxs_trans.empty()) {
    glGenBuffers(1, &ibo_trans);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo_trans);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(idxs_trans.size() * sizeof(uint32_t)), idxs_trans.data(), GL_STATIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
  }

  glBindVertexArray(floor_vao);
  const float fverts[12] = {-5.5f,-5.5f, 5.5f,-5.5f, -5.5f,5.5f, 5.5f,-5.5f, 5.5f,5.5f, -5.5f,5.5f};
  GLuint fbo_v = 0;
  glGenBuffers(1, &fbo_v);
  glBindBuffer(GL_ARRAY_BUFFER, fbo_v);
  glBufferData(GL_ARRAY_BUFFER, sizeof(fverts), fverts, GL_STATIC_DRAW);
  glEnableVertexAttribArray(0);
  glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
  glBindVertexArray(0);

  // Synthesize & upload Stage 4.5 (v114) 11-layer mipmapped procedural facial skin & optical eye GPU textures!
  GLuint tex_face_chromo = 0u, tex_face_micro = 0u, tex_eye = 0u;
  int has_gpu_skin_maps = 0;
  if (has_skin_map_params && !xray_mode) {
    const auto pack = bs::render::synthesize_procedural_skin_maps(active_skin_map_params);
    auto upload_mip_rgba = [](int res, const std::vector<uint8_t>& data) -> GLuint {
      GLuint t = 0u;
      glGenTextures(1, &t);
      glBindTexture(GL_TEXTURE_2D, t);
      glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
      glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, res, res, 0, GL_RGBA, GL_UNSIGNED_BYTE, data.data());
      glGenerateMipmap(GL_TEXTURE_2D);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
      glBindTexture(GL_TEXTURE_2D, 0);
      return t;
    };
    tex_face_chromo = upload_mip_rgba(pack.face_res, pack.face_chromo_rgba);
    tex_face_micro  = upload_mip_rgba(pack.face_res, pack.face_micro_rgba);
    tex_eye         = upload_mip_rgba(pack.eye_res, pack.eye_iris_sclera_rgba);
    has_gpu_skin_maps = 1;
    std::printf("[bs_studio_render] Synthesized 11-layer procedural skin (%dx%d) & optical eye (%dx%d) mipmapped maps\n",
                pack.face_res, pack.face_res, pack.eye_res, pack.eye_res);
  }
  return GlMesh{mesh_vao, quad_vao, floor_vao, vbo_pos, vbo_nrm, vbo_mat, vbo_ao, vbo_fib, vbo_uv,
                ibo, ibo_trans, tex_face_chromo, tex_face_micro, tex_eye, has_gpu_skin_maps};
}

void update_gl_mesh_buffers(GlMesh& mesh, const MeshBuffers& mb) {
  auto stream_f = [](GLuint vbo, const std::vector<float>& arr) {
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(arr.size() * sizeof(float)), arr.data(), GL_STREAM_DRAW);
  };
  stream_f(mesh.vbo_pos, mb.vpos);
  stream_f(mesh.vbo_nrm, mb.vnrm);
  stream_f(mesh.vbo_mat, mb.vmat);
  stream_f(mesh.vbo_ao,  mb.vao);
  stream_f(mesh.vbo_fib, mb.vfib);
  stream_f(mesh.vbo_uv,  mb.vuv);
  glBindBuffer(GL_ARRAY_BUFFER, 0);

  glBindVertexArray(mesh.mesh_vao);
  glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, mesh.ibo);
  glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(mb.idxs.size() * sizeof(uint32_t)), mb.idxs.data(), GL_STREAM_DRAW);
  glBindVertexArray(0);
  if (!mb.idxs_trans.empty()) {
    if (mesh.ibo_trans == 0u) glGenBuffers(1, &mesh.ibo_trans);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, mesh.ibo_trans);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(mb.idxs_trans.size() * sizeof(uint32_t)), mb.idxs_trans.data(), GL_STREAM_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
  }
}

RenderTargets create_render_targets(
    int width,
    int height,
    bool xray_mode,
    GLuint p_sssss) {
  RenderTargets rt;
  // Aliases onto the shared state (auto& keeps every const qualification).
  auto& sh_size = rt.sh_size; auto& sh_fbo = rt.sh_fbo; auto& sh_depth = rt.sh_depth; auto& sc_fbo = rt.sc_fbo;
  auto& sc_col = rt.sc_col; auto& sc_nrm = rt.sc_nrm; auto& sc_spec = rt.sc_spec; auto& sc_dep = rt.sc_dep;
  auto& hdr_ok = rt.hdr_ok; auto& hdr_enc = rt.hdr_enc; auto& hdr_dec = rt.hdr_dec;
  auto& use_sssss = rt.use_sssss; auto& sss_fbo_a = rt.sss_fbo_a; auto& sss_fbo_b = rt.sss_fbo_b;
  auto& sss_tex_a = rt.sss_tex_a; auto& sss_tex_b = rt.sss_tex_b; auto& ao_w = rt.ao_w; auto& ao_h = rt.ao_h;
  auto& ao_fbo_a = rt.ao_fbo_a; auto& ao_fbo_b = rt.ao_fbo_b; auto& ao_tex_a = rt.ao_tex_a;
  auto& ao_tex_b = rt.ao_tex_b; auto& gi_tex_a = rt.gi_tex_a; auto& gi_tex_b = rt.gi_tex_b;
  auto& gi_ok = rt.gi_ok; auto& bm_w = rt.bm_w; auto& bm_h = rt.bm_h; auto& bm_fbo_a = rt.bm_fbo_a;
  auto& bm_fbo_b = rt.bm_fbo_b; auto& bm_tex_a = rt.bm_tex_a; auto& bm_tex_b = rt.bm_tex_b;
  auto& out_fbo = rt.out_fbo;

  // Build 4-pass render targets (Shadow 4096px for 2K/4K/8K, MRT HDR Scene, Half-Res SSAO, Quarter-Res Bloom, Output)
  // Prefer GL_DEPTH_COMPONENT32F (GL_FLOAT) over GL_DEPTH_COMPONENT24 to guarantee zero depth-unpack contour banding on Mesa llvmpipe!
  sh_size = (width >= 1400 || height >= 1400) ? 4096 : 2048;
  sh_fbo = 0;
  sh_depth = make_tex(sh_size, sh_size, GL_DEPTH_COMPONENT32F, GL_DEPTH_COMPONENT, GL_FLOAT, GL_NEAREST);
  glGenFramebuffers(1, &sh_fbo);
  glBindFramebuffer(GL_FRAMEBUFFER, sh_fbo);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, sh_depth, 0);
  const GLenum none_buf = GL_NONE;
  glDrawBuffers(1, &none_buf);
  bool sh_32f_ok = (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
  if (!sh_32f_ok) {
    glDeleteTextures(1, &sh_depth);
    sh_depth = make_tex(sh_size, sh_size, GL_DEPTH_COMPONENT24, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, GL_NEAREST);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, sh_depth, 0);
  }

  const GLint hdr_int = GL_RGBA16F;
  const GLenum hdr_typ = GL_HALF_FLOAT;
  sc_fbo = 0;
  sc_col  = make_tex(width, height, hdr_int, GL_RGBA, hdr_typ, GL_LINEAR);
  sc_nrm  = make_tex(width, height, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, GL_NEAREST);
  sc_spec = make_tex(width, height, hdr_int, GL_RGBA, hdr_typ, GL_LINEAR);
  sc_dep  = make_tex(width, height, sh_32f_ok ? GL_DEPTH_COMPONENT32F : GL_DEPTH_COMPONENT24,
                            GL_DEPTH_COMPONENT, sh_32f_ok ? GL_FLOAT : GL_UNSIGNED_INT, GL_NEAREST);
  glGenFramebuffers(1, &sc_fbo);
  glBindFramebuffer(GL_FRAMEBUFFER, sc_fbo);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, sc_col, 0);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, sc_nrm, 0);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT2, GL_TEXTURE_2D, sc_spec, 0);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, sc_dep, 0);
  const GLenum (&mrt_bufs)[3] = kMrtColorAttachments;
  glDrawBuffers(3, mrt_bufs);
  hdr_ok = (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
  hdr_enc = hdr_ok ? 1.0f : 0.25f;
  hdr_dec = hdr_ok ? 1.0f : 4.0f;
  if (!hdr_ok) {
    glDeleteTextures(1, &sc_col);
    glDeleteTextures(1, &sc_spec);
    sc_col  = make_tex(width, height, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, GL_LINEAR);
    sc_spec = make_tex(width, height, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, GL_LINEAR);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, sc_col, 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT2, GL_TEXTURE_2D, sc_spec, 0);
  }
  use_sssss = (!xray_mode && p_sssss != 0u &&
                          glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
  if (use_sssss) {
    sss_tex_a = make_tex(width, height, hdr_ok ? hdr_int : GL_RGBA8, GL_RGBA, hdr_ok ? hdr_typ : GL_UNSIGNED_BYTE, GL_LINEAR);
    sss_tex_b = make_tex(width, height, hdr_ok ? hdr_int : GL_RGBA8, GL_RGBA, hdr_ok ? hdr_typ : GL_UNSIGNED_BYTE, GL_LINEAR);
    glGenFramebuffers(1, &sss_fbo_a); glBindFramebuffer(GL_FRAMEBUFFER, sss_fbo_a);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, sss_tex_a, 0);
    glGenFramebuffers(1, &sss_fbo_b); glBindFramebuffer(GL_FRAMEBUFFER, sss_fbo_b);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, sss_tex_b, 0);
  }
  const char* gl_ren = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
  std::printf("[bs_studio_render] GL='%s' depth32f=%d hdr16f=%d sssss=%d\n",
              gl_ren ? gl_ren : "?", sh_32f_ok ? 1 : 0, hdr_ok ? 1 : 0, use_sssss ? 1 : 0);

  ao_w = std::max(1, width / 2);
  ao_h = std::max(1, height / 2);
  ao_fbo_a = 0;
  ao_fbo_b = 0;
  ao_tex_a = make_tex(ao_w, ao_h, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, GL_LINEAR);
  ao_tex_b = make_tex(ao_w, ao_h, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, GL_LINEAR);
  gi_tex_a = make_tex(ao_w, ao_h, hdr_ok ? hdr_int : GL_RGBA8, GL_RGBA, hdr_ok ? hdr_typ : GL_UNSIGNED_BYTE, GL_LINEAR);
  gi_tex_b = make_tex(ao_w, ao_h, hdr_ok ? hdr_int : GL_RGBA8, GL_RGBA, hdr_ok ? hdr_typ : GL_UNSIGNED_BYTE, GL_LINEAR);
  const GLenum (&ao_mrt)[2] = kAoColorAttachments;
  glGenFramebuffers(1, &ao_fbo_a); glBindFramebuffer(GL_FRAMEBUFFER, ao_fbo_a);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, ao_tex_a, 0);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, gi_tex_a, 0);
  glDrawBuffers(2, ao_mrt);
  gi_ok = (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
  glGenFramebuffers(1, &ao_fbo_b); glBindFramebuffer(GL_FRAMEBUFFER, ao_fbo_b);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, ao_tex_b, 0);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, gi_tex_b, 0);
  glDrawBuffers(2, ao_mrt);
  gi_ok = gi_ok && (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
  if (!gi_ok) {
    const GLenum ao_one = GL_COLOR_ATTACHMENT0;
    glBindFramebuffer(GL_FRAMEBUFFER, ao_fbo_a);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, 0, 0);
    glDrawBuffers(1, &ao_one);
    glBindFramebuffer(GL_FRAMEBUFFER, ao_fbo_b);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, 0, 0);
    glDrawBuffers(1, &ao_one);
  }

  bm_w = std::max(1, width / 4);
  bm_h = std::max(1, height / 4);
  bm_fbo_a = 0;
  bm_fbo_b = 0;
  bm_tex_a = make_tex(bm_w, bm_h, hdr_ok ? hdr_int : GL_RGBA8, GL_RGBA, hdr_ok ? hdr_typ : GL_UNSIGNED_BYTE, GL_LINEAR);
  bm_tex_b = make_tex(bm_w, bm_h, hdr_ok ? hdr_int : GL_RGBA8, GL_RGBA, hdr_ok ? hdr_typ : GL_UNSIGNED_BYTE, GL_LINEAR);
  glGenFramebuffers(1, &bm_fbo_a); glBindFramebuffer(GL_FRAMEBUFFER, bm_fbo_a);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, bm_tex_a, 0);
  glGenFramebuffers(1, &bm_fbo_b); glBindFramebuffer(GL_FRAMEBUFFER, bm_fbo_b);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, bm_tex_b, 0);

  out_fbo = 0;
  GLuint out_tex = make_tex(width, height, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, GL_NEAREST);
  glGenFramebuffers(1, &out_fbo);
  glBindFramebuffer(GL_FRAMEBUFFER, out_fbo);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, out_tex, 0);
  return rt;
}

}  // namespace bs::studio_render_detail
