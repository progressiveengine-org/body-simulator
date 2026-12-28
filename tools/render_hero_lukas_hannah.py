#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""
Fast dedicated CPU Path-Traced Hero Reference Benchmark for #01 Lukas Weber (Courtyard Plaza)
and #07 Hannah Moeller (Clinic Infirmary Photo 1 & Photo 2) + 4K Skin/Eye/Hair Face Macros!

Renders all 5 exact 3:4 vertical portraits with physical 3D procedural environments, random-walk
subsurface scattering, thin-lens optical Bokeh, and composites Sheet 22 comparison grids.
"""
import os
import subprocess
import sys
import time
from PIL import Image, ImageDraw, ImageFont


def load_font(sz: int):
    for fp in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]:
        if os.path.exists(fp):
            return ImageFont.truetype(fp, sz)
    return ImageFont.load_default()


def run_render(cmd: list, label: str) -> None:
    t0 = time.time()
    print(f"[hero_benchmark] Rendering {label} -> {cmd[-1]} ...", flush=True)
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    dt = time.time() - t0
    if res.returncode != 0:
        sys.stderr.write(f"[FAIL] {label} ({dt:.1f}s)\n{res.stdout}\n")
        raise RuntimeError(f"bs_studio_render failed ({res.returncode}) for {label}")
    for line in res.stdout.splitlines():
        if "[bs_studio_render]" in line:
            print("  " + line, flush=True)
    print(f"[hero_benchmark] Done {label} in {dt:.1f}s", flush=True)


def save_grid(out_path: str, title: str, items: list, cols: int, cell_w: int, cell_h: int,
              ft, fl, pad: int = 6) -> None:
    rows = (len(items) + cols - 1) // cols
    hdr_h = 56
    lbl_h = 38
    row_h = cell_h + lbl_h + pad * 2
    img = Image.new("RGB", (cols * cell_w, hdr_h + rows * row_h), (14, 18, 26))
    dr = ImageDraw.Draw(img)
    dr.text((20, 14), title, fill=(238, 244, 255), font=ft)
    for idx, (lbl, path) in enumerate(items):
        r, c = idx // cols, idx % cols
        x0, y0 = c * cell_w, hdr_h + r * row_h
        dr.rectangle([x0 + pad, y0, x0 + cell_w - pad, y0 + lbl_h], fill=(22, 29, 42))
        dr.text((x0 + pad + 10, y0 + 9), lbl, fill=(255, 224, 130), font=fl)
        im = Image.open(path).convert("RGB").resize((cell_w - pad * 2, cell_h), Image.LANCZOS)
        img.paste(im, (x0 + pad, y0 + lbl_h))
    img.save(out_path, optimize=True)
    print(f"[hero_benchmark] Saved grid {out_path}", flush=True)


def main() -> int:
    # Supports positional args `[tag] [spp] [skin_res]` plus optional `--only <shot>`, `--macro-res <1k|2k>`,
    # or `--composite-only` so GitHub Actions renders all 5 portraits in parallel (with 2K 1536x2048 face macros!).
    pos_args = []
    only_shot = ""
    macro_res = "2k"
    composite_only = False
    argv = sys.argv[1:]
    i = 0
    while i < len(argv):
        if argv[i] == "--only" and i + 1 < len(argv):
            only_shot = argv[i + 1]
            i += 2
        elif argv[i] == "--macro-res" and i + 1 < len(argv):
            macro_res = argv[i + 1].lower()
            i += 2
        elif argv[i] == "--composite-only":
            composite_only = True
            i += 1
        else:
            pos_args.append(argv[i])
            i += 1

    tag = pos_args[0] if len(pos_args) > 0 else "v181"
    spp = pos_args[1] if len(pos_args) > 1 else "48"
    skin_res = pos_args[2] if len(pos_args) > 2 else "4096"
    out = os.path.join("hero_renders", tag)
    os.makedirs(out, exist_ok=True)
    exe = "./build/bs_studio_render"

    base = [
        exe, "--target", "FullSkeleton206", "--muscles", "all", "--adipose", "full",
        "--skin", "full", "--face", "full", "--hair", "full", "--extremities", "full",
        "--pathtrace", "--pt-spp", spp, "--pt-bounces", "6", "--skin-res", skin_res,
        "--grain", "0.0055",
    ]

    is_2k_macro = (macro_res in ("2k", "1536x2048", "2048"))
    macro_w = "1536" if is_2k_macro else "768"
    macro_h = "2048" if is_2k_macro else "1024"
    macro_spp = str(max(56 if is_2k_macro else 64, int(spp)))
    macro_base = [
        exe, "--target", "FullSkeleton206", "--muscles", "all", "--adipose", "full",
        "--skin", "full", "--face", "full", "--hair", "full", "--extremities", "full",
        "--pathtrace", "--pt-spp", macro_spp, "--pt-bounces", "6", "--skin-res", "8192",
        "--grain", "0.0018",
    ]

    p_lukas = f"{out}/{tag}_hero01_lukas_courtyard.png"
    p_han1  = f"{out}/{tag}_hero02_hannah_clinic_hip.png"
    p_han2  = f"{out}/{tag}_hero03_hannah_clinic_chest.png"
    p_lface = f"{out}/{tag}_hero04_lukas_face_macro.png"
    p_hface = f"{out}/{tag}_hero05_hannah_face_macro.png"
    p_hside = f"{out}/{tag}_hero08_hannah_side_profile.png"
    p_hsider = f"{out}/{tag}_hero09_hannah_right_profile.png"
    p_hback = f"{out}/{tag}_hero10_hannah_back_ponytail.png"
    p_hswim = f"{out}/{tag}_hero11_hannah_white_swimsuit.png"
    p_hfull = f"{out}/{tag}_hero12_hannah_white_swimsuit_full_legs.png"
    p_hsleg = f"{out}/{tag}_hero13_hannah_white_swimsuit_side_legs.png"
    p_hbsw  = f"{out}/{tag}_hero14_hannah_white_swimsuit_back.png"
    p_hvsp  = f"{out}/{tag}_hero15_hannah_vertical_split.png"
    p_kira1 = f"{out}/{tag}_hero06_kira_skatepark_portrait.png"
    p_kface = f"{out}/{tag}_hero07_kira_face_macro.png"

    jobs = [
        ("lukas_courtyard", "01 Lukas Courtyard Plaza (Ref 1, 3:4)",
         base + ["--character", "lukas_weber", "--outfit", "lukas", "--pose", "lukas_courtyard_clipboard",
                 "--pt-env", "courtyard_lukas", "--pt-hdri", "courtyard", "--pt-exposure", "-0.28", "--light-yaw", "0",
                 "--gaze-camera", "--yaw", "0", "--pitch", "1", "--cam-x", "0.012", "--cam-y", "0.322", "--dist", "2.08",
                 "--fov", "32", "--pt-aperture", "6.8", "--width", "768", "--height", "1024", "--out", p_lukas]),
        ("hannah_hip", "02 Hannah Clinic Hip Clipboard (Ref 2, 3:4)",
         base + ["--character", "hannah_moeller", "--outfit", "hannah", "--pose", "hannah_clinic_hip_clipboard",
                 "--pt-env", "clinic_hannah", "--pt-hdri", "clinic", "--pt-exposure", "0.22", "--gaze-camera",
                 "--yaw", "0", "--pitch", "1", "--cam-x", "-0.005", "--cam-y", "0.342", "--dist", "2.02",
                 "--fov", "32", "--pt-aperture", "7.2", "--width", "768", "--height", "1024", "--out", p_han1]),
        ("hannah_chest", "03 Hannah Clinic Chest Clipboard (Ref 3, 3:4)",
         base + ["--character", "hannah_moeller", "--outfit", "hannah", "--pose", "hannah_clinic_chest_clipboard",
                 "--pt-env", "clinic_hannah", "--pt-hdri", "clinic", "--pt-exposure", "0.22", "--gaze-camera",
                 "--yaw", "0", "--pitch", "1", "--cam-y", "0.380", "--dist", "1.94",
                 "--fov", "32", "--pt-aperture", "7.2", "--width", "768", "--height", "1024", "--out", p_han2]),
        ("lukas_macro", f"04 Lukas Face/Hair/Skin 8K Macro ({macro_w}x{macro_h})",
         macro_base + ["--character", "lukas_weber", "--outfit", "lukas", "--pose", "lukas_courtyard_clipboard",
                       "--pt-env", "courtyard_lukas", "--pt-hdri", "courtyard", "--pt-exposure", "-0.18", "--light-yaw", "0",
                       "--gaze-camera", "--yaw", "0", "--pitch", "1", "--cam-y", "0.708", "--cam-z", "0.05",
                       "--dist", "1.65", "--fov", "9.8", "--pt-aperture", "7.2", "--width", macro_w, "--height", macro_h, "--out", p_lface]),
        ("hannah_macro", f"05 Hannah Face/Eyes/Hair 8K Macro ({macro_w}x{macro_h})",
         macro_base + ["--character", "hannah_moeller", "--outfit", "hannah", "--pose", "hannah_clinic_hip_clipboard",
                       "--pt-env", "clinic_hannah", "--pt-hdri", "clinic", "--pt-exposure", "0.39", "--gaze-camera",
                       "--yaw", "0", "--pitch", "1", "--cam-y", "0.696", "--cam-z", "0.05",
                       "--dist", "1.65", "--fov", "9.8", "--pt-aperture", "7.2", "--width", macro_w, "--height", macro_h, "--out", p_hface]),
        ("hannah_side", "08 Hannah Left Side Profile Face/Ear/Ponytail (1024x1365, 8K skin)",
         macro_base + ["--character", "hannah_moeller", "--outfit", "hannah", "--pose", "hannah_clinic_hip_clipboard",
                       "--pt-env", "clinic_hannah", "--pt-hdri", "clinic", "--pt-exposure", "0.30",
                       "--yaw", "83", "--pitch", "0", "--cam-y", "0.680", "--cam-z", "-0.012",
                       "--dist", "1.55", "--fov", "9.55", "--pt-aperture", "6.8", "--width", "1024", "--height", "1365", "--out", p_hside]),
        ("hannah_side_right", "09 Hannah Right Side Profile Face/Ear/Ponytail (1024x1365, 8K skin)",
         macro_base + ["--character", "hannah_moeller", "--outfit", "hannah", "--pose", "hannah_clinic_hip_clipboard",
                       "--pt-env", "clinic_hannah", "--pt-hdri", "clinic", "--pt-exposure", "-0.30",
                       "--yaw", "-83", "--pitch", "0", "--cam-y", "0.672", "--cam-z", "-0.002",
                       "--dist", "0.84", "--fov", "16.0", "--pt-aperture", "6.8", "--width", "1024", "--height", "1365", "--out", p_hsider]),
        ("hannah_back", "10 Hannah Back View Occiput/Ponytail (1024x1152, 8K hair)",
         macro_base + ["--character", "hannah_moeller", "--outfit", "hannah", "--pose", "hannah_clinic_hip_clipboard",
                       "--pt-env", "clinic_hannah", "--pt-hdri", "clinic", "--pt-exposure", "0.30",
                       "--yaw", "180", "--pitch", "1", "--cam-y", "0.600", "--cam-z", "0.00",
                       "--dist", "1.75", "--fov", "14.2", "--pt-aperture", "6.8", "--width", "1024", "--height", "1152", "--out", p_hback]),
        ("hannah_white_swimsuit", "11 Hannah Front White One-Piece Swimsuit Studio Audit (1024x1365, 8K skin)",
         base + ["--character", "hannah_moeller", "--outfit", "hannah_white_swimsuit", "--pose", "standing_relaxed",
                 "--pt-env", "studio", "--pt-hdri", "clinic", "--pt-exposure", "0.34", "--gaze-camera",
                 "--yaw", "0", "--pitch", "0", "--cam-y", "0.23", "--dist", "2.18", "--fov", "31.0",
                 "--pt-aperture", "7.2", "--width", "1024", "--height", "1365", "--out", p_hswim]),
        ("hannah_full_legs", "12 Hannah Full-Body Front White Swimsuit & Barefoot Legs Audit (768x1536)",
         base + ["--character", "hannah_moeller", "--outfit", "hannah_white_swimsuit", "--pose", "standing_relaxed",
                 "--pt-env", "studio", "--pt-hdri", "clinic", "--pt-exposure", "0.34", "--gaze-camera",
                 "--yaw", "0", "--pitch", "0", "--cam-y", "-0.02", "--dist", "3.12", "--fov", "32.0",
                 "--pt-aperture", "7.2", "--width", "768", "--height", "1536", "--out", p_hfull]),
        ("hannah_side_legs", "13 Hannah Full-Body Left Side White Swimsuit Straps Pose & Legs Audit (768x1536)",
         base + ["--character", "hannah_moeller", "--outfit", "hannah_white_swimsuit", "--pose", "hannah_swimsuit_side_straps",
                 "--pt-env", "studio", "--pt-hdri", "clinic", "--pt-exposure", "0.30",
                 "--yaw", "72", "--pitch", "0", "--cam-y", "-0.02", "--dist", "3.12", "--fov", "32.0",
                 "--pt-aperture", "7.2", "--width", "768", "--height", "1536", "--out", p_hsleg]),
        ("hannah_back_swimsuit", "14 Hannah Full-Body Back White Swimsuit Hands-Front Pose & Legs Audit (768x1536)",
         base + ["--character", "hannah_moeller", "--outfit", "hannah_white_swimsuit", "--pose", "hannah_swimsuit_back_hands_front",
                 "--pt-env", "studio", "--pt-hdri", "clinic", "--pt-exposure", "0.34",
                 "--yaw", "180", "--pitch", "0", "--cam-y", "-0.02", "--dist", "3.12", "--fov", "32.0",
                 "--pt-aperture", "7.2", "--width", "768", "--height", "1536", "--out", p_hbsw]),
        ("hannah_vertical_split", "15 Hannah Standing Vertical Split White Swimsuit Pose Audit (768x1536)",
         base + ["--character", "hannah_moeller", "--outfit", "hannah_white_swimsuit", "--pose", "hannah_vertical_split",
                 "--pt-env", "studio", "--pt-hdri", "clinic", "--pt-exposure", "0.32",
                 "--yaw", "-88", "--pitch", "0", "--cam-y", "0.10", "--cam-z", "0.18", "--dist", "3.55", "--fov", "32.0",
                 "--pt-aperture", "7.2", "--width", "768", "--height", "1536", "--out", p_hvsp]),
        ("kira_portrait", "06 Kira Neumann Skatepark Halter Portrait (Ref K1, 3:4)",
         base + ["--character", "kira_neumann", "--outfit", "kira_halter", "--pose", "kira_skatepark_portrait",
                 "--pt-env", "skatepark_kira", "--pt-hdri", "skatepark", "--pt-exposure", "-0.58", "--light-yaw", "0",
                 "--gaze-camera", "--yaw", "0", "--pitch", "1", "--cam-x", "0.000", "--cam-y", "0.075", "--dist", "3.82",
                 "--fov", "32", "--pt-aperture", "6.2", "--width", "768", "--height", "1024", "--out", p_kira1]),
        ("kira_macro", f"07 Kira Face/Smile/Iris/Freckles 8K Macro ({macro_w}x{macro_h})",
         macro_base + ["--character", "kira_neumann", "--outfit", "kira_halter", "--pose", "kira_skatepark_portrait",
                       "--pt-env", "skatepark_kira", "--pt-hdri", "skatepark", "--pt-exposure", "-1.10", "--light-yaw", "0",
                       "--gaze-camera", "--yaw", "0", "--pitch", "1", "--cam-y", "0.684", "--cam-z", "0.05",
                       "--dist", "1.65", "--fov", "9.8", "--pt-aperture", "7.2", "--width", macro_w, "--height", macro_h, "--out", p_kface]),
    ]

    if not composite_only:
        matched = False
        for key, label, cmd in jobs:
            if only_shot and key != only_shot:
                continue
            matched = True
            run_render(cmd, label)
        if only_shot:
            if not matched:
                sys.stderr.write(f"[FAIL] Unknown --only shot: {only_shot}\n")
                return 2
            return 0

    ft, fl = load_font(24), load_font(18)
    if os.path.exists(p_lukas) and os.path.exists(p_han1) and os.path.exists(p_han2):
        save_grid(
            f"{out}/{tag}_sheet22_hero_lukas_hannah_3x1.png",
            f"HERO PIXEL-MATCH BENCHMARK — LUKAS & HANNAH ({tag}, CPU PATH TRACER {spp}spp, {skin_res}px SKIN)",
            [
                ("1. #01 Lukas Weber — Courtyard Plaza + Map Clipboard", p_lukas),
                ("2. #07 Hannah Moeller (Ref 1) — Clinic Hip Clipboard", p_han1),
                ("3. #07 Hannah Moeller (Ref 2) — Clinic Chest Clipboard", p_han2),
            ],
            cols=3, cell_w=768, cell_h=1024, ft=ft, fl=fl, pad=6,
        )
    if os.path.exists(p_lface) and os.path.exists(p_hface):
        save_grid(
            f"{out}/{tag}_sheet22_hero_macros_2x1.png",
            f"HERO FACE, EYES, SKIN & HAIR 8K MACRO AUDIT — LUKAS & HANNAH ({tag}, {macro_w}x{macro_h}, {macro_spp}spp, 8192px SKIN)",
            [
                ("A. #01 Lukas Weber — Courtyard Sunlight, Eyes, Skin & Side-Sweep (2K / 8K)", p_lface),
                ("B. #07 Hannah Moeller — Blonde Hairline, Eyes, Freckles & Left Window (2K / 8K)", p_hface),
            ],
            cols=2, cell_w=int(macro_w), cell_h=int(macro_h), ft=ft, fl=fl, pad=6,
        )
    if os.path.exists(p_kira1) and os.path.exists(p_kface):
        save_grid(
            f"{out}/{tag}_sheet22_hero_kira_2x1.png",
            f"HERO KIRA NEUMANN (#29) SKATEPARK & 8K MACRO AUDIT — {tag} ({macro_w}x{macro_h}, 8192px SKIN)",
            [
                ("1. #29 Kira Neumann — Sunlit Skatepark & Ribbed Tie-Front Halter", p_kira1),
                ("2. #29 Kira Neumann — Duchenne Smile, Olive-Amber Iris & 8K Freckles", p_kface),
            ],
            cols=2, cell_w=768, cell_h=1024, ft=ft, fl=fl, pad=6,
        )
    vert_items = [
        (lbl, pth)
        for lbl, pth in [
            ("1. Lukas Courtyard (Ref 1)", p_lukas),
            ("2. Lukas 8K Face Macro", p_lface),
            ("3. Hannah Clinic Hip (Ref 2)", p_han1),
            ("4. Hannah 8K Face Macro", p_hface),
            ("5. Hannah Clinic Chest (Ref 3)", p_han2),
            ("6. Kira Skatepark Halter (K1)", p_kira1),
        ]
        if os.path.exists(pth)
    ]
    if len(vert_items) >= 2:
        save_grid(
            f"{out}/{tag}_sheet22_hero_vertical_2x3.png",
            f"LUKAS, HANNAH & KIRA HERO BENCHMARK — {tag} (2x3 VERTICAL)",
            vert_items,
            cols=2, cell_w=768, cell_h=1024, ft=ft, fl=fl, pad=6,
        )
    print(f"[hero_benchmark] SUCCESS: All hero renders & Sheet 22 grids saved in {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
