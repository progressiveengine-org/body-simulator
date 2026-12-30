#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""
Multi-Hero Parallel CPU Path-Traced Benchmark for Lukas Weber (#01), Hannah Moeller (#07),
Kira Neumann (#29), and Sabina Steinbach (S2 #05).

Supports single-shot fan-out (`--only <shot>`) across parallel GitHub Actions matrix runners
covering 360-deg face macros, profile audits, and barefoot swimwear/outfit views, plus
`--composite-only` Sheet 22 comparison grids.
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
    # `--with-swimwear` (enables newly wired swimwear presets after coordinator merge), or `--composite-only`.
    pos_args = []
    only_shot = ""
    macro_res = "2k"
    composite_only = False
    with_swimwear = False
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
        elif argv[i] == "--with-swimwear":
            with_swimwear = True
            i += 1
        else:
            pos_args.append(argv[i])
            i += 1

    tag = pos_args[0] if len(pos_args) > 0 else "v224"
    spp = pos_args[1] if len(pos_args) > 1 else "40"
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
    p_han1 = f"{out}/{tag}_hero02_hannah_clinic_hip.png"
    p_han2 = f"{out}/{tag}_hero03_hannah_clinic_chest.png"
    p_lface = f"{out}/{tag}_hero04_lukas_face_macro.png"
    p_hface = f"{out}/{tag}_hero05_hannah_face_macro.png"
    p_kira1 = f"{out}/{tag}_hero06_kira_skatepark_portrait.png"
    p_kface = f"{out}/{tag}_hero07_kira_face_macro.png"
    p_hside = f"{out}/{tag}_hero08_hannah_side_profile.png"
    p_hsider = f"{out}/{tag}_hero09_hannah_right_profile.png"
    p_hback = f"{out}/{tag}_hero10_hannah_back_ponytail.png"
    p_hswim = f"{out}/{tag}_hero11_hannah_white_swimsuit.png"
    p_hfull = f"{out}/{tag}_hero12_hannah_white_swimsuit_full_legs.png"
    p_hsleg = f"{out}/{tag}_hero13_hannah_white_swimsuit_side_legs.png"
    p_hbsw = f"{out}/{tag}_hero14_hannah_white_swimsuit_back.png"
    p_hvsp = f"{out}/{tag}_hero15_hannah_vertical_split.png"
    p_lside = f"{out}/{tag}_hero16_lukas_side_profile.png"
    p_kside = f"{out}/{tag}_hero17_kira_side_profile.png"
    p_slook = f"{out}/{tag}_hero18_sabine_lookout_full.png"
    p_sface = f"{out}/{tag}_hero19_sabine_face_macro.png"
    p_sside = f"{out}/{tag}_hero20_sabine_side_profile.png"
    # Ready-to-enable SOTA swimwear presets (activate with `--with-swimwear` after wiring merge)
    p_kswim = f"{out}/{tag}_hero21_kira_white_bikini.png"
    p_kswimb = f"{out}/{tag}_hero22_kira_white_bikini_back.png"
    p_lswim = f"{out}/{tag}_hero23_lukas_white_swim_shorts.png"
    p_lswimn = f"{out}/{tag}_hero24_lukas_navy_swim_shorts.png"
    p_sswim = f"{out}/{tag}_hero25_sabine_white_swimsuit.png"
    p_sswimb = f"{out}/{tag}_hero26_sabine_white_swimsuit_back.png"
    # Bare 90-year-old Hannah Moeller clinical aging & pose-gravity audit (FULL edition, 7 ref poses + face macro)
    p_h90_front = f"{out}/{tag}_hannah90_01_standing_front.png"
    p_h90_side = f"{out}/{tag}_hannah90_02_standing_side.png"
    p_h90_back = f"{out}/{tag}_hannah90_03_standing_back.png"
    p_h90_lean = f"{out}/{tag}_hannah90_04_leaning_forward.png"
    p_h90_arms = f"{out}/{tag}_hannah90_05_arms_raised.png"
    p_h90_seat = f"{out}/{tag}_hannah90_06_seated.png"
    p_h90_sup = f"{out}/{tag}_hannah90_07_supine.png"
    p_h90_face = f"{out}/{tag}_hannah90_08_face_macro.png"

    jobs = [
        # --- Hannah Moeller (#07) ---
        ("hannah_white_swimsuit", "11 Hannah Front White One-Piece Swimsuit Studio Audit (1024x1365, 8K skin)",
         base + ["--character", "hannah_moeller", "--outfit", "hannah_white_swimsuit", "--pose", "neutral",
                 "--pt-env", "studio", "--pt-hdri", "clinic", "--pt-exposure", "0.34", "--gaze-camera",
                 "--yaw", "0", "--pitch", "0", "--cam-y", "0.23", "--dist", "2.18", "--fov", "31.0",
                 "--pt-aperture", "7.2", "--width", "1024", "--height", "1365", "--out", p_hswim]),
        ("hannah_full_legs", "12 Hannah Full-Body Front White Swimsuit & Barefoot Legs Audit (768x1536)",
         base + ["--character", "hannah_moeller", "--outfit", "hannah_white_swimsuit", "--pose", "neutral",
                 "--pt-env", "studio", "--pt-hdri", "clinic", "--pt-exposure", "0.34", "--gaze-camera",
                 "--yaw", "0", "--pitch", "0", "--cam-y", "-0.02", "--dist", "3.12", "--fov", "32.0",
                 "--pt-aperture", "7.2", "--width", "768", "--height", "1536", "--out", p_hfull]),
        ("hannah_side_legs", "13 Hannah Full-Body Right Side White Swimsuit & Legs Audit (768x1536)",
         base + ["--character", "hannah_moeller", "--outfit", "hannah_white_swimsuit", "--pose", "neutral",
                 "--pt-env", "studio", "--pt-hdri", "clinic", "--pt-exposure", "0.30",
                 "--yaw", "-88", "--pitch", "0", "--cam-y", "-0.02", "--dist", "3.12", "--fov", "32.0",
                 "--pt-aperture", "7.2", "--width", "768", "--height", "1536", "--out", p_hsleg]),
        ("hannah_back_swimsuit", "14 Hannah Full-Body Back White Swimsuit & Legs Audit (768x1536)",
         base + ["--character", "hannah_moeller", "--outfit", "hannah_white_swimsuit", "--pose", "neutral",
                 "--pt-env", "studio", "--pt-hdri", "clinic", "--pt-exposure", "0.34",
                 "--yaw", "180", "--pitch", "0", "--cam-y", "-0.02", "--dist", "3.12", "--fov", "32.0",
                 "--pt-aperture", "7.2", "--width", "768", "--height", "1536", "--out", p_hbsw]),
        ("hannah_vertical_split", "15 Hannah Standing Vertical Split White Swimsuit Pose Audit (768x1536)",
         base + ["--character", "hannah_moeller", "--outfit", "hannah_white_swimsuit", "--pose", "hannah_vertical_split",
                 "--pt-env", "studio", "--pt-hdri", "clinic", "--pt-exposure", "0.32",
                 "--yaw", "-88", "--pitch", "0", "--cam-y", "0.10", "--cam-z", "0.04", "--dist", "3.72", "--fov", "32.0",
                 "--pt-aperture", "7.2", "--width", "768", "--height", "1536", "--out", p_hvsp]),
        ("hannah_macro", f"05 Hannah Face/Eyes/Hair 8K Macro ({macro_w}x{macro_h})",
         macro_base + ["--character", "hannah_moeller", "--outfit", "hannah", "--pose", "hannah_clinic_hip_clipboard",
                       "--pt-env", "clinic_hannah", "--pt-hdri", "clinic", "--pt-exposure", "0.39", "--gaze-camera",
                       "--yaw", "0", "--pitch", "1", "--cam-y", "0.690", "--cam-z", "0.05",
                       "--dist", "1.65", "--fov", "9.8", "--pt-aperture", "7.2", "--width", macro_w, "--height", macro_h, "--out", p_hface]),
        ("hannah_side", "08 Hannah Left Side Profile Face/Ear/Ponytail (1024x1365, 8K skin)",
         macro_base + ["--character", "hannah_moeller", "--outfit", "hannah_white_swimsuit", "--pose", "neutral",
                       "--pt-env", "studio", "--pt-hdri", "studio", "--light-yaw", "44", "--pt-exposure", "0.85",
                       "--yaw", "84", "--pitch", "0", "--cam-y", "0.682", "--cam-z", "0.005",
                       "--dist", "1.74", "--fov", "10.8", "--pt-aperture", "6.8", "--width", "1024", "--height", "1365", "--out", p_hside]),
        ("hannah_side_right", "09 Hannah Right Side Profile Face/Ear/Ponytail (1024x1365, 8K skin)",
         macro_base + ["--character", "hannah_moeller", "--outfit", "hannah_white_swimsuit", "--pose", "neutral",
                       "--pt-env", "studio", "--pt-hdri", "studio", "--light-yaw", "-108", "--pt-exposure", "0.85",
                       "--yaw", "-84", "--pitch", "0", "--cam-y", "0.682", "--cam-z", "0.005",
                       "--dist", "1.74", "--fov", "10.8", "--pt-aperture", "6.8", "--width", "1024", "--height", "1365", "--out", p_hsider]),
        ("hannah_back", "10 Hannah Back View Occiput/Ponytail (1024x1152, 8K hair)",
         macro_base + ["--character", "hannah_moeller", "--outfit", "hannah", "--pose", "hannah_clinic_hip_clipboard",
                       "--pt-env", "clinic_hannah", "--pt-hdri", "clinic", "--pt-exposure", "0.30",
                       "--yaw", "180", "--pitch", "1", "--cam-y", "0.600", "--cam-z", "0.00",
                       "--dist", "1.75", "--fov", "14.2", "--pt-aperture", "6.8", "--width", "1024", "--height", "1152", "--out", p_hback]),
        ("hannah_clinic_hip", "02 Hannah Clinic Hip Clipboard (Ref 2, 3:4)",
         base + ["--character", "hannah_moeller", "--outfit", "hannah", "--pose", "hannah_clinic_hip_clipboard",
                 "--pt-env", "clinic_hannah", "--pt-hdri", "clinic", "--pt-exposure", "0.22", "--gaze-camera",
                 "--yaw", "0", "--pitch", "1", "--cam-x", "-0.005", "--cam-y", "0.342", "--dist", "2.02",
                 "--fov", "32", "--pt-aperture", "7.2", "--width", "768", "--height", "1024", "--out", p_han1]),
        ("hannah_clinic_chest", "03 Hannah Clinic Chest Clipboard (Ref 3, 3:4)",
         base + ["--character", "hannah_moeller", "--outfit", "hannah", "--pose", "hannah_clinic_chest_clipboard",
                 "--pt-env", "clinic_hannah", "--pt-hdri", "clinic", "--pt-exposure", "0.22", "--gaze-camera",
                 "--yaw", "0", "--pitch", "1", "--cam-y", "0.380", "--dist", "1.94",
                 "--fov", "32", "--pt-aperture", "7.2", "--width", "768", "--height", "1024", "--out", p_han2]),

        # --- Kira Neumann (#29) ---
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
        ("kira_side", "17 Kira Neumann Side Profile & Silhouette Audit (1024x1365)",
         base + ["--character", "kira_neumann", "--outfit", "kira_halter", "--pose", "standing_relaxed",
                 "--pt-env", "skatepark_kira", "--pt-hdri", "skatepark", "--pt-exposure", "-0.35",
                 "--yaw", "82", "--pitch", "0", "--cam-y", "0.05", "--cam-z", "0.00", "--dist", "3.05",
                 "--fov", "28.0", "--pt-aperture", "6.8", "--width", "1024", "--height", "1365", "--out", p_kside]),

        # --- Lukas Weber (#01) ---
        ("lukas_courtyard", "01 Lukas Courtyard Plaza (Ref 1, 3:4)",
         base + ["--character", "lukas_weber", "--outfit", "lukas", "--pose", "lukas_courtyard_clipboard",
                 "--pt-env", "courtyard_lukas", "--pt-hdri", "courtyard", "--pt-exposure", "-0.28", "--light-yaw", "0",
                 "--gaze-camera", "--yaw", "0", "--pitch", "0", "--cam-x", "0.012", "--cam-y", "0.290", "--dist", "2.08",
                 "--fov", "32", "--pt-aperture", "6.8", "--width", "768", "--height", "1024", "--out", p_lukas]),
        ("lukas_macro", f"04 Lukas Face/Hair/Skin 8K Macro ({macro_w}x{macro_h})",
         macro_base + ["--character", "lukas_weber", "--outfit", "lukas", "--pose", "lukas_courtyard_clipboard",
                       "--pt-env", "courtyard_lukas", "--pt-hdri", "courtyard", "--pt-exposure", "-0.18", "--light-yaw", "0",
                       "--gaze-camera", "--yaw", "0", "--pitch", "0", "--cam-y", "0.684", "--cam-z", "0.05",
                       "--dist", "1.65", "--fov", "9.8", "--pt-aperture", "7.2", "--width", macro_w, "--height", macro_h, "--out", p_lface]),
        ("lukas_side", "16 Lukas Weber Side Profile & Stance Audit (1024x1365)",
         base + ["--character", "lukas_weber", "--outfit", "lukas", "--pose", "standing_relaxed",
                 "--pt-env", "courtyard_lukas", "--pt-hdri", "courtyard", "--pt-exposure", "-0.20",
                 "--yaw", "82", "--pitch", "0", "--cam-y", "0.05", "--cam-z", "0.00", "--dist", "3.05",
                 "--fov", "28.0", "--pt-aperture", "6.8", "--width", "1024", "--height", "1365", "--out", p_lside]),

        # --- Sabina Steinbach (S2 #05) ---
        ("sabina_lookout", "18 Sabina Steinbach Lookout Full-Body Audit (768x1024)",
         base + ["--character", "sabine_sova2", "--outfit", "sabine_sova2", "--pose", "standing_relaxed",
                 "--pt-env", "studio", "--pt-hdri", "daylight", "--pt-exposure", "0.10",
                 "--gaze-camera", "--yaw", "0", "--pitch", "1", "--cam-y", "0.08", "--dist", "3.15",
                 "--fov", "32.0", "--pt-aperture", "7.2", "--width", "768", "--height", "1024", "--out", p_slook]),
        ("sabina_macro", f"19 Sabina Steinbach Face/Eyes/Braid 8K Macro ({macro_w}x{macro_h})",
         macro_base + ["--character", "sabine_sova2", "--outfit", "sabine_sova2", "--pose", "standing_relaxed",
                       "--pt-env", "studio", "--pt-hdri", "daylight", "--pt-exposure", "0.89", "--gaze-camera",
                       "--yaw", "0", "--pitch", "1", "--cam-y", "0.692", "--cam-z", "0.05",
                       "--dist", "1.65", "--fov", "9.8", "--pt-aperture", "7.2", "--width", macro_w, "--height", macro_h, "--out", p_sface]),
        ("sabina_side", "20 Sabina Steinbach Side Profile Audit (1024x1365)",
         base + ["--character", "sabine_sova2", "--outfit", "sabine_sova2", "--pose", "standing_relaxed",
                 "--pt-env", "studio", "--pt-hdri", "daylight", "--pt-exposure", "0.12",
                 "--yaw", "82", "--pitch", "0", "--cam-y", "0.08", "--cam-z", "0.00", "--dist", "3.05",
                 "--fov", "28.0", "--pt-aperture", "7.2", "--width", "1024", "--height", "1365", "--out", p_sside]),

        # --- Hannah Moeller @ Age 90 (Bare Clinical Aging, Skin Folds & Gravity Hang across all 7 ref poses!) ---
        ("hannah90_standing_front", "90y-01 Hannah 90y Bare Standing Front (#04/#05/#12)",
         base + ["--character", "hannah_moeller", "--age", "90", "--outfit", "none",
                 "--pose", "geriatric_90_standing_front",
                 "--pt-env", "studio", "--pt-hdri", "clinic", "--pt-exposure", "0.34", "--gaze-camera",
                 "--yaw", "0", "--pitch", "0", "--cam-y", "-0.02", "--dist", "3.05", "--fov", "32.0",
                 "--pt-aperture", "7.2", "--width", "768", "--height", "1536", "--out", p_h90_front]),
        ("hannah90_standing_side", "90y-02 Hannah 90y Bare Standing Side Profile (#01)",
         base + ["--character", "hannah_moeller", "--age", "90", "--outfit", "none",
                 "--pose", "geriatric_90_standing_side",
                 "--pt-env", "studio", "--pt-hdri", "clinic", "--pt-exposure", "0.32",
                 "--yaw", "86", "--pitch", "0", "--cam-y", "-0.02", "--dist", "3.05", "--fov", "32.0",
                 "--pt-aperture", "7.2", "--width", "768", "--height", "1536", "--out", p_h90_side]),
        ("hannah90_standing_back", "90y-03 Hannah 90y Bare Standing Back (#16)",
         base + ["--character", "hannah_moeller", "--age", "90", "--outfit", "none",
                 "--pose", "geriatric_90_standing_back",
                 "--pt-env", "studio", "--pt-hdri", "clinic", "--pt-exposure", "0.34",
                 "--yaw", "180", "--pitch", "0", "--cam-y", "-0.02", "--dist", "3.05", "--fov", "32.0",
                 "--pt-aperture", "7.2", "--width", "768", "--height", "1536", "--out", p_h90_back]),
        ("hannah90_leaning_forward", "90y-04 Hannah 90y Bare Leaning Forward 45deg Gravity Hang (#06)",
         base + ["--character", "hannah_moeller", "--age", "90", "--outfit", "none",
                 "--pose", "geriatric_90_leaning_forward",
                 "--pt-env", "studio", "--pt-hdri", "clinic", "--pt-exposure", "0.34",
                 "--yaw", "68", "--pitch", "4", "--cam-y", "0.14", "--dist", "2.25", "--fov", "32.0",
                 "--pt-aperture", "7.2", "--width", "1024", "--height", "1024", "--out", p_h90_lean]),
        ("hannah90_arms_raised", "90y-05 Hannah 90y Bare Arms Raised Overhead (#13/#20)",
         base + ["--character", "hannah_moeller", "--age", "90", "--outfit", "none",
                 "--pose", "geriatric_90_arms_raised",
                 "--pt-env", "studio", "--pt-hdri", "clinic", "--pt-exposure", "0.34",
                 "--yaw", "0", "--pitch", "0", "--cam-y", "0.16", "--dist", "2.55", "--fov", "34.0",
                 "--pt-aperture", "7.2", "--width", "768", "--height", "1365", "--out", p_h90_arms]),
        ("hannah90_seated", "90y-06 Hannah 90y Bare Seated 3/4 Lap Contact (#00/#02/#15/#19)",
         base + ["--character", "hannah_moeller", "--age", "90", "--outfit", "none",
                 "--pose", "geriatric_90_seated",
                 "--pt-env", "studio", "--pt-hdri", "clinic", "--pt-exposure", "0.34",
                 "--yaw", "28", "--pitch", "8", "--cam-y", "0.10", "--dist", "2.25", "--fov", "32.0",
                 "--pt-aperture", "7.2", "--width", "960", "--height", "1280", "--out", p_h90_seat]),
        ("hannah90_supine", "90y-07 Hannah 90y Bare Supine Lateral Splay (#08)",
         base + ["--character", "hannah_moeller", "--age", "90", "--outfit", "none",
                 "--pose", "geriatric_90_supine",
                 "--pt-env", "studio", "--pt-hdri", "clinic", "--pt-exposure", "0.34",
                 "--yaw", "48", "--pitch", "28", "--cam-y", "-0.05", "--dist", "2.65", "--fov", "32.0",
                 "--pt-aperture", "7.2", "--width", "1280", "--height", "800", "--out", p_h90_sup]),
        ("hannah90_face_macro", "90y-08 Hannah 90y Face, Platysma & Silver Hair 8K Macro (#02/#07)",
         macro_base + ["--character", "hannah_moeller", "--age", "90", "--outfit", "none",
                       "--pose", "geriatric_90_standing_front",
                       "--pt-env", "studio", "--pt-hdri", "clinic", "--pt-exposure", "0.34", "--gaze-camera",
                       "--yaw", "0", "--pitch", "2", "--cam-y", "0.56", "--cam-z", "0.12",
                       "--dist", "1.65", "--fov", "15.5", "--pt-aperture", "7.2",
                       "--width", "1024", "--height", "1365", "--out", p_h90_face]),
    ]

    # Optional ready-to-enable multi-hero swimwear jobs (require `subM4_swimwear_wiring.txt` presets merged)
    optional_swimwear_jobs = [
        ("kira_white_bikini", "21 Kira Neumann White Triangle Bikini Front Audit (1024x1365)",
         base + ["--character", "kira_neumann", "--outfit", "kira_white_bikini", "--pose", "standing_relaxed",
                 "--pt-env", "studio", "--pt-hdri", "clinic", "--pt-exposure", "0.34", "--gaze-camera",
                 "--yaw", "0", "--pitch", "0", "--cam-y", "0.23", "--dist", "2.18", "--fov", "31.0",
                 "--pt-aperture", "7.2", "--width", "1024", "--height", "1365", "--out", p_kswim]),
        ("kira_white_bikini_back", "22 Kira Neumann White Triangle Bikini Back Audit (1024x1365)",
         base + ["--character", "kira_neumann", "--outfit", "kira_white_bikini", "--pose", "standing_relaxed",
                 "--pt-env", "studio", "--pt-hdri", "clinic", "--pt-exposure", "0.34",
                 "--yaw", "180", "--pitch", "0", "--cam-y", "0.20", "--dist", "2.28", "--fov", "31.0",
                 "--pt-aperture", "7.2", "--width", "1024", "--height", "1365", "--out", p_kswimb]),
        ("lukas_white_swim_shorts", "23 Lukas Weber White Drawstring Swim Shorts Front Audit (1024x1365)",
         base + ["--character", "lukas_weber", "--outfit", "lukas_white_swim_shorts", "--pose", "standing_relaxed",
                 "--pt-env", "studio", "--pt-hdri", "clinic", "--pt-exposure", "0.34", "--gaze-camera",
                 "--yaw", "0", "--pitch", "0", "--cam-y", "0.05", "--dist", "2.95", "--fov", "32.0",
                 "--pt-aperture", "7.2", "--width", "1024", "--height", "1365", "--out", p_lswim]),
        ("lukas_navy_swim_shorts", "24 Lukas Weber Navy Drawstring Swim Shorts Front Audit (1024x1365)",
         base + ["--character", "lukas_weber", "--outfit", "lukas_navy_swim_shorts", "--pose", "standing_relaxed",
                 "--pt-env", "studio", "--pt-hdri", "clinic", "--pt-exposure", "0.34", "--gaze-camera",
                 "--yaw", "0", "--pitch", "0", "--cam-y", "0.05", "--dist", "2.95", "--fov", "32.0",
                 "--pt-aperture", "7.2", "--width", "1024", "--height", "1365", "--out", p_lswimn]),
        ("sabine_white_swimsuit", "25 Sabina Steinbach White Scoop-Back One-Piece Front Audit (1024x1365)",
         base + ["--character", "sabine_sova2", "--outfit", "sabine_white_swimsuit", "--pose", "standing_relaxed",
                 "--pt-env", "studio", "--pt-hdri", "clinic", "--pt-exposure", "0.34", "--gaze-camera",
                 "--yaw", "0", "--pitch", "0", "--cam-y", "0.23", "--dist", "2.18", "--fov", "31.0",
                 "--pt-aperture", "7.2", "--width", "1024", "--height", "1365", "--out", p_sswim]),
        ("sabine_white_swimsuit_back", "26 Sabina Steinbach White Scoop-Back One-Piece Back Audit (1024x1365)",
         base + ["--character", "sabine_sova2", "--outfit", "sabine_white_swimsuit", "--pose", "standing_relaxed",
                 "--pt-env", "studio", "--pt-hdri", "clinic", "--pt-exposure", "0.34",
                 "--yaw", "180", "--pitch", "0", "--cam-y", "0.20", "--dist", "2.28", "--fov", "31.0",
                 "--pt-aperture", "7.2", "--width", "1024", "--height", "1365", "--out", p_sswimb]),
    ]

    all_jobs = list(jobs)
    if with_swimwear:
        all_jobs.extend(optional_swimwear_jobs)

    if not composite_only:
        matched = False
        for key, label, cmd in all_jobs:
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

    macro_items = [
        (lbl, pth)
        for lbl, pth in [
            ("A. #01 Lukas Weber — Courtyard 8K Macro", p_lface),
            ("B. #07 Hannah Moeller — Infirmary 8K Macro", p_hface),
            ("C. #29 Kira Neumann — Skatepark 8K Macro", p_kface),
            ("D. S2 Sabine Steinbach — Daylight 8K Macro", p_sface),
        ]
        if os.path.exists(pth)
    ]
    if len(macro_items) >= 2:
        m_cols = len(macro_items)
        save_grid(
            f"{out}/{tag}_sheet22_hero_macros_{m_cols}x1.png",
            f"4-HERO FACE, EYES, SKIN & HAIR 8K MACRO AUDIT ({tag}, {macro_w}x{macro_h}, {macro_spp}spp, 8192px SKIN)",
            macro_items,
            cols=m_cols, cell_w=int(macro_w), cell_h=int(macro_h), ft=ft, fl=fl, pad=6,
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

    swim_items = [
        (lbl, pth)
        for lbl, pth in [
            ("1. Hannah Front White One-Piece (v224)", p_hswim),
            ("2. Hannah Full-Body Front & Legs", p_hfull),
            ("3. Hannah Left Side Straps & Legs", p_hsleg),
            ("4. Hannah Back Racerback & Glutes", p_hbsw),
            ("5. Hannah Vertical Split Pose", p_hvsp),
            ("6. Kira White Triangle Bikini Front", p_kswim),
            ("7. Kira White Triangle Bikini Back", p_kswimb),
            ("8. Lukas White Drawstring Shorts", p_lswim),
            ("9. Lukas Navy Drawstring Shorts", p_lswimn),
            ("10. Sabina White Scoop-Back Swimsuit Front", p_sswim),
            ("11. Sabina White Scoop-Back Swimsuit Back", p_sswimb),
            ("12. Sabina Side Profile", p_sside),
        ]
        if os.path.exists(pth)
    ]
    if len(swim_items) >= 2:
        save_grid(
            f"{out}/{tag}_sheet22_hero_swimwear_audit.png",
            f"4-HERO SWIMWEAR & FULL-BODY AUDIT — {tag} ({spp}spp, {skin_res}px SKIN)",
            swim_items,
            cols=4, cell_w=512, cell_h=768, ft=ft, fl=fl, pad=6,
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
            ("7. Sabina Lookout Full-Body", p_slook),
            ("8. Sabina 8K Face Macro", p_sface),
        ]
        if os.path.exists(pth)
    ]
    if len(vert_items) >= 2:
        save_grid(
            f"{out}/{tag}_sheet22_hero_vertical_2x4.png",
            f"4-HERO BENCHMARK — LUKAS, HANNAH, KIRA & SABINA — {tag} (2x4 VERTICAL)",
            vert_items,
            cols=2, cell_w=768, cell_h=1024, ft=ft, fl=fl, pad=6,
        )
    h90_items = [
        (lbl, pth)
        for lbl, pth in [
            ("1. 90y Standing Front (#04/#12)", p_h90_front),
            ("2. 90y Standing Side (#01)", p_h90_side),
            ("3. 90y Standing Back (#16)", p_h90_back),
            ("4. 90y Leaning Forward (#06)", p_h90_lean),
            ("5. 90y Arms Raised (#13/#20)", p_h90_arms),
            ("6. 90y Seated Lap Contact (#15)", p_h90_seat),
            ("7. 90y Supine Lateral Splay (#08)", p_h90_sup),
            ("8. 90y Face & Platysma Macro (#02)", p_h90_face),
        ]
        if os.path.exists(pth)
    ]
    if len(h90_items) >= 2:
        save_grid(
            f"{out}/{tag}_sheet23_hannah_90y_bare_7poses.png",
            f"HANNAH MOELLER (AGE 90, BARE FULL EDITION) — 7 REFERENCE POSES & GRAVITY AUDIT ({tag})",
            h90_items,
            cols=4, cell_w=512, cell_h=768, ft=ft, fl=fl, pad=6,
        )
    print(f"[hero_benchmark] SUCCESS: All hero renders & Sheet 22 grids saved in {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
