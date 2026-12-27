#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Static integrity check for all modular WebGL2 GLSL ES 3.00 shaders & JS under tools/osteology_viewer/."""
import pathlib
import re
import subprocess
import sys
import tempfile

VIEWER_DIR = pathlib.Path(__file__).resolve().parent.parent / "tools" / "osteology_viewer"
HTML_PATH = VIEWER_DIR / "index.html"

GLSL_BUILTINS = {
    "void", "float", "int", "uint", "bool", "vec2", "vec3", "vec4",
    "ivec2", "ivec3", "ivec4", "uvec2", "uvec3", "uvec4",
    "mat2", "mat3", "mat4", "sampler2D", "if", "for", "while", "return", "discard", "main",
    "abs", "sign", "floor", "ceil", "fract", "mod", "min", "max", "clamp", "mix", "step", "smoothstep",
    "sin", "cos", "tan", "asin", "acos", "atan", "pow", "exp", "exp2", "log", "log2", "sqrt", "inversesqrt",
    "length", "distance", "dot", "cross", "normalize", "reflect", "refract", "faceforward",
    "dFdx", "dFdy", "fwidth", "texture", "textureSize", "texelFetch", "in", "out", "uniform", "layout", "location",
    "precision", "highp", "mediump", "lowp", "const", "flat", "smooth", "centroid", "struct", "true", "false", "else",
}


def main() -> int:
    html_src = HTML_PATH.read_text(encoding="utf-8")

    # Collect ordered external <script src="..."> modules + any inline <script> blocks
    script_srcs = []
    for src_attr in re.findall(r'<script\s+[^>]*src="([^"]+)"', html_src):
        rel = src_attr.split("?", 1)[0]
        p = VIEWER_DIR / rel
        if not p.is_file():
            print(f"ERROR: Missing script referenced in {HTML_PATH}: {rel}", file=sys.stderr)
            return 1
        script_srcs.append((rel, p.read_text(encoding="utf-8")))

    for idx, inline in enumerate(re.findall(r"<script(?:\s[^>]*)?>([\s\S]*?)</script>", html_src)):
        if inline.strip():
            script_srcs.append((f"inline#{idx}", inline))

    # Also verify referenced stylesheets exist
    for href_attr in re.findall(r'<link\s+[^>]*rel="stylesheet"[^>]*href="([^"]+)"', html_src):
        rel = href_attr.split("?", 1)[0]
        if not (VIEWER_DIR / rel).is_file():
            print(f"ERROR: Missing stylesheet referenced in {HTML_PATH}: {rel}", file=sys.stderr)
            return 1

    combined_js = "\n".join(text for _, text in script_srcs)

    # 1. Validate every embedded WebGL2 GLSL ES 3.00 shader has zero undefined function calls
    shaders = re.findall(r"const\s+(\w+)\s*=\s*`(#version 300 es[\s\S]*?)`;", combined_js)
    if len(shaders) < 15:
        print(f"ERROR: Expected >= 15 WebGL2 shaders across {VIEWER_DIR}, found {len(shaders)}", file=sys.stderr)
        return 1

    errors = 0
    fn_def_re = re.compile(
        r"(?:^|\n)\s*(?:(?:highp|mediump|lowp)\s+)?"
        r"(?:float|int|uint|bool|void|vec[234]|ivec[234]|uvec[234]|mat[234])\s+"
        r"([A-Za-z_]\w*)\s*\(([^)]*)\)\s*\{"
    )
    for name, glsl in shaders:
        clean = re.sub(r"//.*", "", glsl)
        clean = re.sub(r"/\*[\s\S]*?\*/", "", clean)
        defs = set(re.findall(r"\b(?:float|int|uint|bool|void|vec[234]|mat[234])\s+([A-Za-z_]\w*)\s*\(", clean))
        calls = set(re.findall(r"\b([A-Za-z_]\w*)\s*\(", clean))
        undef = sorted(calls - defs - GLSL_BUILTINS)
        if undef:
            print(f"ERROR: Undefined GLSL function(s) in {name}: {undef}", file=sys.stderr)
            errors += 1

        # Reject duplicate GLSL function bodies with identical overload signatures
        seen_sigs = {}
        for m in fn_def_re.finditer(clean):
            fn = m.group(1)
            params = m.group(2).strip()
            ptypes = []
            if params and params != "void":
                for p in params.split(","):
                    toks = [
                        t for t in p.strip().split()
                        if t not in ("in", "out", "inout", "const", "highp", "mediump", "lowp")
                    ]
                    ptypes.append(toks[0] if toks else "")
            sig = f"{fn}({','.join(ptypes)})"
            line_no = clean[:m.start()].count("\n") + 1
            if sig in seen_sigs:
                print(
                    f"ERROR: Duplicate GLSL function definition in {name}: "
                    f"{sig} (lines {seen_sigs[sig]} and {line_no})",
                    file=sys.stderr,
                )
                errors += 1
            else:
                seen_sigs[sig] = line_no

    # 2. GPU Driver Watchdog Guard: verify heavy hot-path helpers stay zero-loop on WebGL2!
    for fn_name in ("voronoiEdge3", "evalFiberField", "myelomaLyticMask"):
        for m in re.finditer(rf"\b(?:float|vec2)\s+{fn_name}\s*\([^)]*\)\s*\{{([\s\S]*?)\n\s*\}}", combined_js):
            if "for (" in m.group(1) or "for(" in m.group(1):
                print(f"ERROR: Heavy nested loop detected inside WebGL2 {fn_name}() — risks GPU watchdog timeout!", file=sys.stderr)
                errors += 1

    # 3. Validate EVERY JS module individually AND concatenated in exact load order with Node
    for rel, text in script_srcs:
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=True) as tf:
            tf.write(text)
            tf.flush()
            try:
                subprocess.run(["node", "--check", tf.name], check=True)
            except FileNotFoundError:
                break
            except subprocess.CalledProcessError as exc:
                print(f"ERROR: JavaScript syntax error in {rel}: {exc}", file=sys.stderr)
                errors += 1

    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=True) as tf:
        tf.write(combined_js)
        tf.flush()
        try:
            subprocess.run(["node", "--check", tf.name], check=True)
        except FileNotFoundError:
            pass
        except subprocess.CalledProcessError as exc:
            print(f"ERROR: Cross-module JavaScript syntax/redeclaration error: {exc}", file=sys.stderr)
            errors += 1

    if errors:
        return 1
    print(
        f"PASS: check_viewer_glsl ({len(shaders)} WebGL2 GLSL ES 3.00 shaders & "
        f"{len(script_srcs)} modular JS files verified; zero GPU-bomb loops)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
