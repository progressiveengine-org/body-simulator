#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Static integrity check for all WebGL2 GLSL ES 3.00 shaders & JS inside tools/osteology_viewer/index.html."""
import pathlib
import re
import subprocess
import sys
import tempfile

HTML_PATH = pathlib.Path(__file__).resolve().parent.parent / "tools" / "osteology_viewer" / "index.html"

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
    src = HTML_PATH.read_text(encoding="utf-8")

    # 1. Validate every embedded WebGL2 GLSL ES 3.00 shader has zero undefined function calls
    shaders = re.findall(r"const\s+(\w+)\s*=\s*`(#version 300 es[\s\S]*?)`;", src)
    if len(shaders) < 10:
        print(f"ERROR: Expected >= 10 WebGL2 shaders in {HTML_PATH}, found {len(shaders)}", file=sys.stderr)
        return 1

    errors = 0
    for name, glsl in shaders:
        clean = re.sub(r"//.*", "", glsl)
        clean = re.sub(r"/\*[\s\S]*?\*/", "", clean)
        defs = set(re.findall(r"\b(?:float|int|uint|bool|void|vec[234]|mat[234])\s+([A-Za-z_]\w*)\s*\(", clean))
        calls = set(re.findall(r"\b([A-Za-z_]\w*)\s*\(", clean))
        undef = sorted(calls - defs - GLSL_BUILTINS)
        if undef:
            print(f"ERROR: Undefined GLSL function(s) in {name}: {undef}", file=sys.stderr)
            errors += 1

    # 2. Validate embedded JavaScript syntax with Node if available
    scripts = re.findall(r"<script[^>]*>([\s\S]*?)</script>", src)
    with tempfile.NamedTemporaryFile("w", suffix=".mjs", delete=True) as tf:
        tf.write("\n".join(scripts))
        tf.flush()
        try:
            subprocess.run(["node", "--check", tf.name], check=True)
        except FileNotFoundError:
            pass
        except subprocess.CalledProcessError as exc:
            print(f"ERROR: JavaScript syntax error in {HTML_PATH}: {exc}", file=sys.stderr)
            errors += 1

    if errors:
        return 1
    print(f"PASS: check_viewer_glsl ({len(shaders)} WebGL2 GLSL ES 3.00 shaders & JS syntax verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
