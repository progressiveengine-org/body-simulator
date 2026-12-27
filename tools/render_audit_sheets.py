#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""
Renders all 2K visual audit panels & composited sheets (Sheet 0..7) for Body Simulator CI.
Runs 2 concurrent Mesa EGL `bs_studio_render` jobs for fast wall-clock execution with safe RAM usage.
"""
import concurrent.futures
import os
import subprocess
import sys
from PIL import Image, ImageDraw, ImageFont


def load_font(sz: int):
    for fp in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]:
        if os.path.exists(fp):
            return ImageFont.truetype(fp, sz)
    return ImageFont.load_default()


def run_render(cmd):
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)
    if res.returncode != 0:
        sys.stderr.write(f"[FAIL] {' '.join(cmd)}\n{res.stdout}\n")
        raise RuntimeError(f"bs_studio_render exited {res.returncode} for {cmd[-1]}")
    return cmd[-1]


def main() -> int:
    tag = sys.argv[1] if len(sys.argv) > 1 else "v146"
    out = os.path.join("audit_renders", tag)
    os.makedirs(out, exist_ok=True)
    exe = "./build/bs_studio_render"

    full_base = [
        exe, "--target", "FullSkeleton206", "--muscles", "all", "--adipose", "full",
        "--skin", "full", "--face", "full", "--hair", "full", "--extremities", "full",
    ]

    jobs = [
        # Sheet 1 — 2048px Biophysical Skin A/B, Natural AO Eyelids, Plica Semilunaris, Peach-Fuzz & Dual-Scattering Hair
        full_base + ["--outfit", "auto", "--character", "hannah_moeller", "--no-skin-maps", "--gaze-camera",
                     "--yaw", "10", "--pitch", "2", "--cam-y", "0.692", "--cam-z", "0.06", "--dist", "0.44",
                     "--fov", "18", "--width", "1024", "--height", "1024", "--out", f"{out}/{tag}_s01_hannah_macro_before_nomaps.png"],
        full_base + ["--outfit", "auto", "--character", "hannah_moeller", "--skin-res", "3072", "--gaze-camera",
                     "--dof", "0.30", "--grain", "0.005", "--yaw", "10", "--pitch", "2", "--cam-y", "0.692",
                     "--cam-z", "0.06", "--dist", "0.44", "--fov", "18", "--width", "1024", "--height", "1024",
                     "--out", f"{out}/{tag}_s02_hannah_macro_v120_2k_skin.png"],
        full_base + ["--outfit", "auto", "--character", "hannah_moeller", "--skin-res", "3072", "--gaze-camera",
                     "--dof", "0.32", "--grain", "0.005", "--yaw", "28", "--pitch", "0", "--cam-y", "0.678",
                     "--cam-z", "0.06", "--dist", "0.42", "--fov", "18", "--width", "1024", "--height", "1024",
                     "--out", f"{out}/{tag}_s03_hannah_3q_pores_lips_sss.png"],
        full_base + ["--outfit", "auto", "--character", "hannah_moeller", "--skin-res", "3072", "--gaze-camera",
                     "--dof", "0.22", "--grain", "0.004", "--yaw", "-8", "--pitch", "4", "--cam-x", "0.025",
                     "--cam-y", "0.708", "--cam-z", "0.07", "--dist", "0.28", "--fov", "16", "--width", "1024",
                     "--height", "1024", "--out", f"{out}/{tag}_s04_eye_iris_cornea_meniscus_ultra.png"],

        # Sheet 2 — Mature / Beard / Scar / Dense Crop 2K Macros
        full_base + ["--outfit", "auto", "--character", "heinrich_engelhardt", "--skin-res", "2048", "--gaze-camera",
                     "--dof", "0.32", "--grain", "0.005", "--yaw", "-14", "--pitch", "2", "--cam-y", "0.67",
                     "--cam-z", "0.05", "--dist", "0.68", "--fov", "22", "--width", "1024", "--height", "1024",
                     "--out", f"{out}/{tag}_s05_doc_64m_ar_lenses_wrinkles.png"],
        full_base + ["--outfit", "auto", "--character", "anna_hartmann", "--skin-res", "2048", "--gaze-camera",
                     "--dof", "0.32", "--grain", "0.005", "--yaw", "14", "--pitch", "2", "--cam-y", "0.67",
                     "--cam-z", "0.05", "--dist", "0.68", "--fov", "22", "--width", "1024", "--height", "1024",
                     "--out", f"{out}/{tag}_s06_anna_58f_clean_chin_skin.png"],
        full_base + ["--outfit", "auto", "--character", "kemal_keller", "--skin-res", "2048", "--gaze-camera",
                     "--dof", "0.32", "--grain", "0.005", "--yaw", "16", "--pitch", "2", "--cam-y", "0.67",
                     "--cam-z", "0.05", "--dist", "0.68", "--fov", "22", "--width", "1024", "--height", "1024",
                     "--out", f"{out}/{tag}_s07_kemal_fitz4_5200_beard.png"],
        full_base + ["--outfit", "auto", "--character", "maxim_walter", "--skin-res", "2048", "--gaze-camera",
                     "--dof", "0.32", "--grain", "0.005", "--yaw", "-18", "--pitch", "2", "--cam-y", "0.67",
                     "--cam-z", "0.05", "--dist", "0.64", "--fov", "22", "--width", "1024", "--height", "1024",
                     "--out", f"{out}/{tag}_s08_maxim_dense_crop_scar.png"],

        # Sheet 3 — Spotless Hand/Foot, Fixed Posed Rig Contrapposto & 90y Clinical Geriatric Aging
        full_base + ["--outfit", "none", "--skin-res", "1024", "--character", "hannah_moeller", "--yaw", "32",
                     "--pitch", "10", "--cam-x", "0.25", "--cam-y", "-0.14", "--dist", "0.56", "--fov", "28",
                     "--width", "1024", "--height", "1024", "--out", f"{out}/{tag}_m01_hand_clean_nails_macro.png"],
        full_base + ["--outfit", "none", "--skin-res", "1024", "--character", "hannah_moeller", "--yaw", "24",
                     "--pitch", "18", "--cam-x", "0.08", "--cam-y", "-0.82", "--dist", "0.62", "--fov", "28",
                     "--width", "1024", "--height", "1024", "--out", f"{out}/{tag}_m02_foot_clean_toenails_macro.png"],
        full_base + ["--outfit", "auto", "--pose", "contrapposto_l", "--skin-res", "1024", "--character", "hannah_moeller",
                     "--gaze-camera", "--yaw", "14", "--pitch", "4", "--dist", "2.65", "--fov", "38",
                     "--width", "1024", "--height", "1024", "--out", f"{out}/{tag}_m03_hannah_contrapposto_fullbody.png"],
        full_base + ["--preset", "daylight", "--outfit", "katja", "--sex", "female", "--age", "90", "--pose", "geriatric_standing",
                     "--skin-res", "2048", "--gaze-camera", "--dof", "0.28", "--grain", "0.005", "--yaw", "16",
                     "--pitch", "2", "--cam-y", "0.62", "--cam-z", "0.05", "--dist", "0.78", "--fov", "22",
                     "--width", "1024", "--height", "1024", "--out", f"{out}/{tag}_m04_geriatric_90f_clinical_portrait.png"],
        full_base + ["--preset", "daylight", "--outfit", "katja", "--sex", "female", "--age", "90", "--pose", "geriatric_standing",
                     "--skin-res", "2048", "--dof", "0.26", "--grain", "0.005", "--yaw", "54",
                     "--pitch", "2", "--cam-y", "0.63", "--cam-z", "0.04", "--dist", "0.74", "--fov", "22",
                     "--width", "1024", "--height", "1024", "--out", f"{out}/{tag}_m05_geriatric_90f_profile_kyphosis.png"],
        full_base + ["--preset", "daylight", "--outfit", "katja", "--sex", "female", "--age", "90", "--pose", "geriatric_standing",
                     "--skin-res", "1024", "--gaze-camera", "--dof", "0.22", "--grain", "0.004", "--yaw", "26",
                     "--pitch", "4", "--dist", "2.60", "--fov", "38",
                     "--width", "1024", "--height", "1024", "--out", f"{out}/{tag}_m06_geriatric_90f_clothed_standing.png"],
        full_base + ["--preset", "daylight", "--outfit", "katja", "--sex", "female", "--age", "90", "--pose", "geriatric_standing",
                     "--skin-res", "1024", "--dof", "0.22", "--grain", "0.004", "--yaw", "84",
                     "--pitch", "2", "--dist", "2.60", "--fov", "38",
                     "--width", "1024", "--height", "1024", "--out", f"{out}/{tag}_m07_geriatric_90f_clothed_side_kyphosis.png"],

        # Sheet 4 — Stage 4.9 SOTA Anatomical Tongue, Muscular Hydrostat (10 Muscles), Ventral Veins & Pathology
        full_base + ["--outfit", "auto", "--character", "hannah_moeller", "--tongue", "protrude", "--skin-res", "2048",
                     "--gaze-camera", "--dof", "0.24", "--grain", "0.004", "--yaw", "12", "--pitch", "6",
                     "--cam-y", "0.635", "--cam-z", "0.075", "--dist", "0.36", "--fov", "19", "--width", "1024",
                     "--height", "1024", "--out", f"{out}/{tag}_t01_hannah_open_mouth_protrude.png"],
        [exe, "--target", "CraniumMandible", "--oral-only", "--tongue", "tip_up", "--sex", "female", "--age", "23",
         "--yaw", "20", "--pitch", "6", "--dist", "2.35", "--fov", "26", "--width", "1024", "--height", "1024",
         "--out", f"{out}/{tag}_t02_ventral_frenulum_lingual_veins.png"],
        [exe, "--target", "CraniumMandible", "--oral-only", "--tongue", "rest", "--tongue-cutaway", "--sex", "male",
         "--age", "25", "--yaw", "-82", "--pitch", "6", "--dist", "2.45", "--fov", "26", "--width", "1024",
         "--height", "1024", "--out", f"{out}/{tag}_t03_sagittal_hydrostat_10muscles.png"],
        [exe, "--target", "CraniumMandible", "--oral-only", "--tongue", "protrude", "--tongue-geographic", "0.92",
         "--tongue-fissured", "0.55", "--tongue-coating", "0.44", "--sex", "female", "--age", "28", "--yaw", "16",
         "--pitch", "36", "--dist", "2.35", "--fov", "26", "--width", "1024", "--height", "1024",
         "--out", f"{out}/{tag}_t04_dorsum_papillae_geographic_patho.png"],

        # Sheet 5 — Stage 4.10 SOTA Lacrimal Apparatus, Tear Physiology & Pass 2T Physical Refractive Tears
        full_base + ["--outfit", "auto", "--character", "hannah_moeller", "--tears", "emotional", "--tear-time", "3.5",
                     "--skin-res", "2048", "--gaze-camera", "--dof", "0.24", "--grain", "0.004", "--yaw", "12",
                     "--pitch", "2", "--cam-y", "0.678", "--cam-z", "0.06", "--dist", "0.42", "--fov", "18",
                     "--width", "1024", "--height", "1024", "--out", f"{out}/{tag}_l01_hannah_emotional_tears_2k.png"],
        full_base + ["--outfit", "auto", "--character", "hannah_moeller", "--tears", "sobbing", "--tear-time", "4.2",
                     "--skin-res", "2048", "--gaze-camera", "--dof", "0.22", "--grain", "0.004", "--yaw", "28",
                     "--pitch", "1", "--cam-y", "0.676", "--cam-z", "0.06", "--dist", "0.36", "--fov", "18",
                     "--width", "1024", "--height", "1024", "--out", f"{out}/{tag}_l02_hannah_sobbing_3q_droplets.png"],
        full_base + ["--outfit", "auto", "--character", "anna_hartmann", "--tears", "epiphora_l", "--tear-time", "3.8",
                     "--skin-res", "2048", "--gaze-camera", "--dof", "0.24", "--grain", "0.004", "--yaw", "14",
                     "--pitch", "2", "--cam-y", "0.672", "--cam-z", "0.05", "--dist", "0.46", "--fov", "20",
                     "--width", "1024", "--height", "1024", "--out", f"{out}/{tag}_l03_anna_unilateral_epiphora.png"],
        [exe, "--target", "CraniumMandible", "--face", "eyes", "--lacrimal-anatomy", "--tears", "welling",
         "--sex", "female", "--age", "23", "--yaw", "20", "--pitch", "6", "--dist", "1.95", "--fov", "24",
         "--width", "1024", "--height", "1024", "--out", f"{out}/{tag}_l04_lacrimal_gland_canaliculi_nld.png"],

        # Sheet 6 — Stage 4.11 SOTA Pupillometry, Wyatt (2000) Elastic Iris Stroma, Anisocoria & Senile Miosis
        full_base + ["--outfit", "auto", "--character", "hannah_moeller", "--pupil-preset", "pinpoint", "--skin-res", "2048",
                     "--gaze-camera", "--dof", "0.20", "--grain", "0.003", "--yaw", "10", "--pitch", "1",
                     "--cam-y", "0.691", "--cam-z", "0.08", "--dist", "0.23", "--fov", "16", "--width", "1024",
                     "--height", "1024", "--out", f"{out}/{tag}_p01_pinpoint_miosis_stretched_iris.png"],
        full_base + ["--outfit", "auto", "--character", "hannah_moeller", "--pupil-preset", "atropine", "--coaxial-flash", "0.72",
                     "--skin-res", "2048", "--gaze-camera", "--dof", "0.20", "--grain", "0.003", "--yaw", "10",
                     "--pitch", "1", "--cam-y", "0.691", "--cam-z", "0.08", "--dist", "0.23", "--fov", "16",
                     "--width", "1024", "--height", "1024", "--out", f"{out}/{tag}_p02_mydriasis_furrows_fundus_reflex.png"],
        full_base + ["--outfit", "auto", "--character", "hannah_moeller", "--pupil-preset", "cn3_r", "--skin-res", "2048",
                     "--gaze-camera", "--dof", "0.22", "--grain", "0.003", "--yaw", "0", "--pitch", "1",
                     "--cam-y", "0.690", "--cam-z", "0.08", "--dist", "0.30", "--fov", "17", "--width", "1024",
                     "--height", "1024", "--out", f"{out}/{tag}_p03_clinical_anisocoria_cn3_ptosis.png"],
        full_base + ["--outfit", "auto", "--character", "anna_hartmann", "--age", "90", "--pupil-preset", "scotopic",
                     "--skin-res", "2048", "--gaze-camera", "--dof", "0.22", "--grain", "0.004", "--yaw", "10",
                     "--pitch", "1", "--cam-y", "0.678", "--cam-z", "0.07", "--dist", "0.28", "--fov", "17",
                     "--width", "1024", "--height", "1024", "--out", f"{out}/{tag}_p04_geriatric_90f_senile_miosis_arcus.png"],

        # Sheet 7 — Stage 4.12 Beyond-HairWorks XPBD/Cosserat Wind/Wet Hair Physics & Facial Vellus Peach-Fuzz
        full_base + ["--outfit", "auto", "--character", "hannah_moeller", "--hair-wind", "8.5,0.4,-1.5", "--hair-turbulence", "0.35",
                     "--skin-res", "2048", "--gaze-camera", "--dof", "0.22", "--grain", "0.004", "--yaw", "38",
                     "--pitch", "2", "--cam-y", "0.67", "--cam-z", "0.02", "--dist", "0.72", "--fov", "22",
                     "--width", "1024", "--height", "1024", "--out", f"{out}/{tag}_h01_hannah_ponytail_wind_xpbd.png"],
        full_base + ["--outfit", "auto", "--character", "nico_becker", "--hair-wind", "-7.5,0.2,1.2", "--hair-turbulence", "0.42",
                     "--skin-res", "2048", "--gaze-camera", "--dof", "0.24", "--grain", "0.004", "--yaw", "-18",
                     "--pitch", "2", "--cam-y", "0.675", "--cam-z", "0.05", "--dist", "0.58", "--fov", "21",
                     "--width", "1024", "--height", "1024", "--out", f"{out}/{tag}_h02_nico_windswept_xpbd_locks.png"],
        full_base + ["--outfit", "auto", "--character", "hannah_moeller", "--hairstyle", "shoulder_waves", "--hair-wetness", "0.88",
                     "--skin-res", "2048", "--gaze-camera", "--dof", "0.24", "--grain", "0.004", "--yaw", "16",
                     "--pitch", "2", "--cam-y", "0.66", "--cam-z", "0.05", "--dist", "0.68", "--fov", "22",
                     "--width", "1024", "--height", "1024", "--out", f"{out}/{tag}_h03_wet_clumped_shoulder_drape.png"],
        full_base + ["--outfit", "auto", "--character", "hannah_moeller", "--skin-res", "2048", "--gaze-camera",
                     "--dof", "0.18", "--grain", "0.003", "--yaw", "52", "--pitch", "0", "--cam-y", "0.676",
                     "--cam-z", "0.04", "--dist", "0.36", "--fov", "17", "--width", "1024", "--height", "1024",
                     "--out", f"{out}/{tag}_h04_vellus_peach_fuzz_rim_macro.png"],

        # Sheet 8 — Stage 4.13 SOTA External Ear (Auricle) Micro-Anatomy, GWAS Biodiversity, Frank's Sign & Backlit Cartilage SSS
        full_base + ["--outfit", "auto", "--character", "hannah_moeller", "--ear-preset", "free_lobule", "--skin-res", "2048",
                     "--dof", "0.18", "--grain", "0.003", "--yaw", "82", "--pitch", "2", "--cam-x", "0.078",
                     "--cam-y", "0.680", "--cam-z", "-0.015", "--dist", "0.24", "--fov", "19", "--width", "1024",
                     "--height", "1024", "--out", f"{out}/{tag}_e01_hannah_free_pendulous_lobe_sss.png"],
        full_base + ["--outfit", "auto", "--character", "timur_eckhardt", "--ear-preset", "attached_lobule", "--skin-res", "2048",
                     "--dof", "0.18", "--grain", "0.003", "--yaw", "82", "--pitch", "2", "--cam-x", "0.082",
                     "--cam-y", "0.680", "--cam-z", "-0.015", "--dist", "0.25", "--fov", "19", "--width", "1024",
                     "--height", "1024", "--out", f"{out}/{tag}_e02_timur_edar_attached_lobule.png"],
        full_base + ["--outfit", "auto", "--character", "maxim_walter", "--ear-preset", "darwin_tubercle", "--ear-flare", "42",
                     "--skin-res", "2048", "--dof", "0.18", "--grain", "0.003", "--yaw", "78", "--pitch", "2",
                     "--cam-x", "0.084", "--cam-y", "0.682", "--cam-z", "-0.015", "--dist", "0.25", "--fov", "19",
                     "--width", "1024", "--height", "1024", "--out", f"{out}/{tag}_e03_maxim_darwin_tubercle_42deg_flare.png"],
        full_base + ["--outfit", "auto", "--character", "heinrich_engelhardt", "--ear-preset", "franks_senior", "--skin-res", "2048",
                     "--dof", "0.18", "--grain", "0.003", "--yaw", "82", "--pitch", "2", "--cam-x", "0.082",
                     "--cam-y", "0.678", "--cam-z", "-0.015", "--dist", "0.25", "--fov", "19", "--width", "1024",
                     "--height", "1024", "--out", f"{out}/{tag}_e04_doc_64m_franks_crease_silver_tragi.png"],

        # Sheet 9 — Stage 4.14 SOTA Nasal Cavity, Hyaline Cartilages, Erectile Turbinates, 4 Sinuses & 14-Axis GWAS Biodiversity
        full_base + ["--outfit", "auto", "--character", "kemal_keller", "--nasal-preset", "aquiline_hump", "--skin-res", "2048",
                     "--gaze-camera", "--dof", "0.18", "--grain", "0.003", "--yaw", "58", "--pitch", "0",
                     "--cam-y", "0.668", "--cam-z", "0.070", "--dist", "0.34", "--fov", "18", "--width", "1024",
                     "--height", "1024", "--out", f"{out}/{tag}_n01_aquiline_hump_profile_macro.png"],
        full_base + ["--outfit", "none", "--character", "fitz6", "--nasal-preset", "platyrrhine_broad", "--skin-res", "2048",
                     "--gaze-camera", "--dof", "0.18", "--grain", "0.003", "--yaw", "26", "--pitch", "-8",
                     "--cam-y", "0.665", "--cam-z", "0.075", "--dist", "0.34", "--fov", "18", "--width", "1024",
                     "--height", "1024", "--out", f"{out}/{tag}_n02_platyrrhine_broad_alae_nostrils.png"],
        [exe, "--target", "CraniumMandible", "--nasal-anatomy", "--nasal-preset", "canonical", "--sex", "female",
         "--age", "23", "--yaw", "32", "--pitch", "8", "--dist", "2.35", "--fov", "26", "--width", "1024",
         "--height", "1024", "--out", f"{out}/{tag}_n03_hyaline_cartilages_and_4sinuses.png"],
        [exe, "--target", "CraniumMandible", "--nasal-sagittal", "--nasal-preset", "deviated_rhinitis", "--sex", "male",
         "--age", "32", "--yaw", "-82", "--pitch", "4", "--dist", "2.25", "--fov", "25", "--width", "1024",
         "--height", "1024", "--out", f"{out}/{tag}_n04_sagittal_turbinates_kiesselbach_cn1.png"],

        # Sheet 10 — Stage 4.16 SOTA Pharynx, Larynx, Dynamic Vocal Folds (`Plicae vocales`) & Clinical Laryngoscopy
        [exe, "--target", "CraniumMandible", "--larynx-laryngoscopy", "--larynx-state", "inspiration",
         "--sex", "female", "--age", "24", "--yaw", "180", "--pitch", "74", "--dist", "1.92", "--fov", "25",
         "--width", "1024", "--height", "1024", "--out", f"{out}/{tag}_x01_laryngoscopy_deep_inspiration_glottis.png"],
        [exe, "--target", "CraniumMandible", "--larynx-laryngoscopy", "--larynx-state", "phonation",
         "--larynx-pathology", "nodules", "--sex", "female", "--age", "24", "--yaw", "180", "--pitch", "74",
         "--dist", "1.92", "--fov", "25", "--width", "1024", "--height", "1024",
         "--out", f"{out}/{tag}_x02_laryngoscopy_phonation_singers_nodules.png"],
        [exe, "--target", "CraniumMandible", "--larynx-only", "--larynx-state", "swallow", "--sex", "male",
         "--age", "28", "--yaw", "38", "--pitch", "12", "--dist", "2.35", "--fov", "26", "--width", "1024",
         "--height", "1024", "--out", f"{out}/{tag}_x03_male_larynx_adams_apple_swallow_seal.png"],
        [exe, "--target", "CraniumMandible", "--larynx-sagittal", "--larynx-state", "breathing",
         "--larynx-pathology", "osa_tonsils", "--sex", "male", "--age", "46", "--yaw", "-84", "--pitch", "4",
         "--dist", "2.35", "--fov", "26", "--width", "1024", "--height", "1024",
         "--out", f"{out}/{tag}_x04_sagittal_pharynx_torus_tonsils_trachea.png"],

        # Sheet 11 — Phases G1-G8 Geriatric 90y Clinical Anatomy (Anterior, Kyphosis Profile, Dorsal Back, Hand & Foot Macros)
        full_base + ["--preset", "daylight", "--outfit", "none", "--sex", "female", "--age", "90", "--pose", "geriatric_standing",
                     "--skin-res", "1024", "--gaze-camera", "--yaw", "14", "--pitch", "2", "--dist", "2.58", "--fov", "38",
                     "--width", "1024", "--height", "1024", "--out", f"{out}/{tag}_g01_90f_anterior_sarcopenia_ptosis.png"],
        full_base + ["--preset", "daylight", "--outfit", "none", "--sex", "female", "--age", "90", "--pose", "geriatric_standing",
                     "--skin-res", "1024", "--yaw", "86", "--pitch", "2", "--dist", "2.58", "--fov", "38",
                     "--width", "1024", "--height", "1024", "--out", f"{out}/{tag}_g02_90f_sagittal_kyphosis_profile.png"],
        full_base + ["--preset", "daylight", "--outfit", "none", "--sex", "female", "--age", "90", "--pose", "geriatric_standing",
                     "--skin-res", "1024", "--yaw", "164", "--pitch", "4", "--dist", "2.55", "--fov", "38",
                     "--width", "1024", "--height", "1024", "--out", f"{out}/{tag}_g03_90f_dorsal_scapulae_gluteal.png"],
        full_base + ["--preset", "daylight", "--outfit", "none", "--sex", "female", "--age", "90", "--skin-res", "1024",
                     "--yaw", "28", "--pitch", "12", "--cam-x", "0.24", "--cam-y", "-0.15", "--dist", "0.56", "--fov", "28",
                     "--width", "1024", "--height", "1024", "--out", f"{out}/{tag}_g04_90f_hand_tendons_purpura_nails.png"],
        full_base + ["--preset", "daylight", "--outfit", "none", "--sex", "female", "--age", "90", "--skin-res", "1024",
                     "--yaw", "24", "--pitch", "22", "--cam-x", "0.08", "--cam-y", "-0.82", "--dist", "0.60", "--fov", "28",
                     "--width", "1024", "--height", "1024", "--out", f"{out}/{tag}_g05_90f_foot_tendons_stasis_toenails.png"],

        # Sheet 12 — Stage 4.23 Internal Organ Micro-Anatomy Cutaways (Alveolar Acini, Kerckring Folds, Heart & Renal)
        [exe, "--target", "FullSkeleton206", "--organs", "lungs_cutaway", "--organs-only", "--sex", "female",
         "--age", "24", "--yaw", "16", "--pitch", "4", "--dist", "1.95", "--fov", "28",
         "--width", "1024", "--height", "1024", "--out", f"{out}/{tag}_o01_lungs_alveolar_acini_capillaries.png"],
        [exe, "--target", "FullSkeleton206", "--organs", "gi_cutaway", "--organs-only", "--sex", "female",
         "--age", "24", "--yaw", "14", "--pitch", "4", "--dist", "1.98", "--fov", "28",
         "--width", "1024", "--height", "1024", "--out", f"{out}/{tag}_o02_duodenum_kerckring_rugae_cutaway.png"],
        [exe, "--target", "FullSkeleton206", "--organs", "heart_conduction", "--organs-only", "--sex", "male",
         "--age", "28", "--yaw", "18", "--pitch", "6", "--dist", "1.90", "--fov", "26",
         "--width", "1024", "--height", "1024", "--out", f"{out}/{tag}_o03_heart_valves_trabeculae_conduction.png"],
        [exe, "--target", "FullSkeleton206", "--organs", "renal_cutaway", "--organs-only", "--sex", "female",
         "--age", "24", "--yaw", "12", "--pitch", "4", "--dist", "1.95", "--fov", "28",
         "--width", "1024", "--height", "1024", "--out", f"{out}/{tag}_o04_renal_pyramids_calyces_cutaway.png"],

        # Sheet 13 — Stage 4.28 Natural Environmental IBL Lighting, Eye Photorealism 2.0 & Clothing 3.0
        full_base + ["--preset", "daylight", "--outfit", "auto", "--character", "hannah_moeller", "--skin-res", "2048",
                     "--gaze-camera", "--dof", "0.28", "--grain", "0.004", "--yaw", "14", "--pitch", "2",
                     "--cam-y", "0.68", "--cam-z", "0.05", "--dist", "0.52", "--fov", "20", "--width", "1024",
                     "--height", "1024", "--out", f"{out}/{tag}_k01_hannah_daylight_window_eye2.png"],
        full_base + ["--preset", "golden", "--outfit", "auto", "--character", "lukas_weber", "--skin-res", "2048",
                     "--gaze-camera", "--dof", "0.28", "--grain", "0.004", "--yaw", "-16", "--pitch", "2",
                     "--cam-y", "0.67", "--cam-z", "0.05", "--dist", "0.66", "--fov", "22", "--width", "1024",
                     "--height", "1024", "--out", f"{out}/{tag}_k02_lukas_golden_hour_wool_fuzz.png"],
        full_base + ["--preset", "loft", "--outfit", "auto", "--character", "heinrich_engelhardt", "--skin-res", "2048",
                     "--gaze-camera", "--dof", "0.28", "--grain", "0.004", "--yaw", "-14", "--pitch", "2",
                     "--cam-y", "0.67", "--cam-z", "0.05", "--dist", "0.66", "--fov", "22", "--width", "1024",
                     "--height", "1024", "--out", f"{out}/{tag}_k03_doc_industrial_loft_ar_eyes.png"],
        full_base + ["--preset", "daylight", "--outfit", "auto", "--pose", "contrapposto_l", "--skin-res", "1024",
                     "--character", "hannah_moeller", "--gaze-camera", "--yaw", "14", "--pitch", "4", "--dist", "2.65",
                     "--fov", "38", "--width", "1024", "--height", "1024",
                     "--out", f"{out}/{tag}_k04_hannah_cloth3_boots_daylight.png"],

        # Sheet 14 — Stage 4.31 Living-Body Clinical Disease Visual Phenotypes (SLE, Graves+Jaundice, Cushing+Psoriasis, IPF Clubbing+Cyanosis)
        full_base + ["--preset", "daylight", "--outfit", "auto", "--character", "hannah_moeller", "--disease", "sle:0.95,anemia:0.70",
                     "--skin-res", "2048", "--gaze-camera", "--dof", "0.24", "--grain", "0.004", "--yaw", "12", "--pitch", "2",
                     "--cam-y", "0.68", "--cam-z", "0.05", "--dist", "0.52", "--fov", "20", "--width", "1024",
                     "--height", "1024", "--out", f"{out}/{tag}_d01_sle_butterfly_rash_anemia.png"],
        full_base + ["--preset", "daylight", "--outfit", "auto", "--character", "anna_hartmann", "--disease", "graves:0.95,cirrhosis:0.95",
                     "--skin-res", "2048", "--gaze-camera", "--dof", "0.24", "--grain", "0.004", "--yaw", "-14", "--pitch", "2",
                     "--cam-y", "0.68", "--cam-z", "0.05", "--dist", "0.50", "--fov", "20", "--width", "1024",
                     "--height", "1024", "--out", f"{out}/{tag}_d02_graves_exophthalmos_jaundice.png"],
        full_base + ["--preset", "daylight", "--outfit", "auto", "--character", "lukas_weber", "--disease", "cushing:0.95,psoriasis:0.90",
                     "--skin-res", "2048", "--gaze-camera", "--dof", "0.24", "--grain", "0.004", "--yaw", "24", "--pitch", "2",
                     "--cam-y", "0.66", "--cam-z", "0.05", "--dist", "0.66", "--fov", "22", "--width", "1024",
                     "--height", "1024", "--out", f"{out}/{tag}_d03_cushing_moonface_hump_psoriasis.png"],
        full_base + ["--preset", "daylight", "--outfit", "none", "--character", "lukas_weber", "--disease", "ipf:0.95,copd:0.85",
                     "--skin-res", "1024", "--yaw", "32", "--pitch", "10", "--cam-x", "0.25", "--cam-y", "-0.14",
                     "--dist", "0.56", "--fov", "28", "--width", "1024", "--height", "1024",
                     "--out", f"{out}/{tag}_d04_ipf_digital_clubbing_cyanosis.png"],

        # Sheet 15 — Stage 4.27 3D Sub-Millimeter Histological & Cellular Micro-Anatomy Specimens (6-Panel Atlas!)
        [exe, "--histology", "nephron", "--preset", "studio", "--yaw", "18", "--pitch", "10", "--dist", "2.65",
         "--fov", "32", "--width", "800", "--height", "800", "--out", f"{out}/{tag}_mi01_renal_nephron_glomerulus.png"],
        [exe, "--histology", "lobule", "--preset", "studio", "--yaw", "24", "--pitch", "26", "--dist", "2.75",
         "--fov", "32", "--width", "800", "--height", "800", "--out", f"{out}/{tag}_mi02_hepatic_lobule_6triads.png"],
        [exe, "--histology", "villus", "--preset", "studio", "--yaw", "18", "--pitch", "12", "--dist", "2.60",
         "--fov", "32", "--width", "800", "--height", "800", "--out", f"{out}/{tag}_mi03_intestinal_villus_lacteal.png"],
        [exe, "--histology", "islet", "--preset", "studio", "--yaw", "22", "--pitch", "14", "--dist", "2.65",
         "--fov", "32", "--width", "800", "--height", "800", "--out", f"{out}/{tag}_mi04_pancreatic_islet_langerhans.png"],
        [exe, "--histology", "sarcomere", "--preset", "studio", "--yaw", "22", "--pitch", "18", "--dist", "2.75",
         "--fov", "32", "--width", "800", "--height", "800", "--out", f"{out}/{tag}_mi05_sarcomere_myosin_actin_nmj.png"],
        [exe, "--histology", "villus", "--disease", "celiac:0.95", "--preset", "studio", "--yaw", "18", "--pitch", "12",
         "--dist", "2.60", "--fov", "32", "--width", "800", "--height", "800",
         "--out", f"{out}/{tag}_mi06_celiac_marsh3_villous_atrophy.png"],
    ]

    # Sheet 0 — Full 12-Character Baunatal Union Cast Grid (Stage 4.38 Diverse Editorial 35mm Portrait Stances!)
    cast_specs = [
        ("c01_lukas",  "lukas_weber",         "portrait_3q_l",    -10),
        ("c02_artjom", "artjom_reichert",     "portrait_3q_r",     10),
        ("c03_kemal",  "kemal_keller",        "portrait_relaxed",   8),
        ("c04_marek",  "marek_schaefer",      "portrait_3q_l",    -10),
        ("c05_anna",   "anna_hartmann",       "portrait_relaxed",  10),
        ("c06_timur",  "timur_eckhardt",      "portrait_3q_r",     10),
        ("c07_hannah", "hannah_moeller",      "contrapposto_l",     8),
        ("c08_doc",    "heinrich_engelhardt", "portrait_3q_l",     -8),
        ("c09_jonas",  "jonas_schilling",     "portrait_3q_r",     10),
        ("c10_maxim",  "maxim_walter",        "portrait_3q_l",    -12),
        ("c11_nico",   "nico_becker",         "portrait_3q_r",     12),
        ("c12_leon",   "leon_dietrich",       "portrait_relaxed", -10),
    ]
    for slug, ch, pose, yaw in cast_specs:
        jobs.append(full_base + [
            "--preset", "daylight", "--outfit", "auto", "--pose", pose, "--gaze-camera", "--dof", "0.18", "--grain", "0.004",
            "--skin-res", "1024", "--character", ch, "--yaw", str(yaw), "--pitch", "3",
            "--cam-y", "0.42", "--dist", "1.78", "--fov", "28", "--width", "768", "--height", "768",
            "--out", f"{out}/{tag}_{slug}.png",
        ])

    # Sheet 16 — Akiem Technik (S2) 6-Character 3x2 + 2x3 Cast Grid (Industrial Loft + Overcast Daylight!)
    s2_specs = [
        ("s2_01_katja",  "katja_lindemann", "portrait_3q_l",    "loft",     -10),
        ("s2_02_hannes", "hannes_vogt",     "portrait_relaxed", "loft",       8),
        ("s2_03_malik",  "malik_oeztuerk",  "portrait_3q_r",    "loft",     -10),
        ("s2_04_olaf",   "olaf_kramer",     "portrait_3q_r",    "loft",      12),
        ("s2_05_sabine", "sabine_sova2",    "portrait_3q_l",    "daylight",  -8),
        ("s2_06_jens",   "jens_sova1",      "portrait_relaxed", "daylight",  10),
    ]
    for slug, ch, pose, lpre, yaw in s2_specs:
        jobs.append(full_base + [
            "--preset", lpre, "--outfit", "auto", "--pose", pose, "--gaze-camera", "--dof", "0.18", "--grain", "0.004",
            "--skin-res", "1024", "--character", ch, "--yaw", str(yaw), "--pitch", "3",
            "--cam-y", "0.42", "--dist", "1.74", "--fov", "28", "--width", "800", "--height", "800",
            "--out", f"{out}/{tag}_{slug}.png",
        ])

    # Sheet 17 — Outer Zone, Kassel & Epochs (1910 / 1810) 8-Character 4x2 + 2x4 Cast Grid!
    oz_specs = [
        ("z_01_inga",      "inga_richter",          "portrait_3q_l",    "daylight",  -8),
        ("z_02_viktor",    "viktor_kowalski",       "portrait_relaxed", "daylight",   8),
        ("z_03_marta",     "marta_vogel",           "portrait_3q_r",    "daylight", -10),
        ("z_04_damir",     "damir_kovac",           "portrait_3q_l",    "loft",      10),
        ("z_05_meilin",    "meilin_chen",           "portrait_relaxed", "loft",      -8),
        ("z_06_karlheinz", "karlheinz_brenner",     "portrait_3q_r",    "loft",      10),
        ("z_07_klara",     "klara_bergmann",        "portrait_3q_l",    "golden",   -10),
        ("z_08_friedrich", "friedrich_lichtenberg", "portrait_3q_r",    "golden",    10),
    ]
    for slug, ch, pose, lpre, yaw in oz_specs:
        jobs.append(full_base + [
            "--preset", lpre, "--outfit", "auto", "--pose", pose, "--gaze-camera", "--dof", "0.18", "--grain", "0.004",
            "--skin-res", "1024", "--character", ch, "--yaw", str(yaw), "--pitch", "3",
            "--cam-y", "0.42", "--dist", "1.74", "--fov", "28", "--width", "640", "--height", "640",
            "--out", f"{out}/{tag}_{slug}.png",
        ])

    # Sheet 19 — Automated 8-Angle Cavity, Seam & Defect-Hunter Atlas (Nostrils, Open Mouth, Crown/Ear, Collar, Axilla, Groin, Popliteal, Sole!)
    defect_hunter_jobs = [
        full_base + ["--preset", "daylight", "--outfit", "none", "--character", "hannah_moeller", "--skin-res", "2048",
                     "--yaw", "8", "--pitch", "-38", "--cam-y", "0.652", "--cam-z", "0.055", "--dist", "0.34", "--fov", "20",
                     "--width", "768", "--height", "768", "--out", f"{out}/{tag}_q01_worms_eye_nostrils_chin_neck.png"],
        full_base + ["--preset", "daylight", "--outfit", "auto", "--character", "hannah_moeller", "--tongue", "protrude",
                     "--skin-res", "2048", "--yaw", "0", "--pitch", "-4", "--cam-y", "0.635", "--cam-z", "0.075",
                     "--dist", "0.30", "--fov", "18", "--width", "768", "--height", "768",
                     "--out", f"{out}/{tag}_q02_intraoral_open_mouth_teeth_palate.png"],
        full_base + ["--preset", "daylight", "--outfit", "auto", "--character", "hannah_moeller", "--skin-res", "1024",
                     "--yaw", "54", "--pitch", "42", "--cam-y", "0.72", "--cam-z", "0.0", "--dist", "0.56", "--fov", "24",
                     "--width", "768", "--height", "768", "--out", f"{out}/{tag}_q03_crown_parting_behind_ear_seam.png"],
        full_base + ["--preset", "daylight", "--outfit", "auto", "--character", "heinrich_engelhardt", "--skin-res", "1024",
                     "--yaw", "-28", "--pitch", "24", "--cam-y", "0.54", "--cam-z", "0.02", "--dist", "0.78", "--fov", "26",
                     "--width", "768", "--height", "768", "--out", f"{out}/{tag}_q04_collar_shoulder_layer_audit.png"],
        full_base + ["--preset", "daylight", "--outfit", "none", "--sex", "female", "--age", "24", "--pose", "overhead",
                     "--skin-res", "1024", "--yaw", "62", "--pitch", "4", "--cam-y", "0.22", "--dist", "1.48", "--fov", "32",
                     "--width", "768", "--height", "768", "--out", f"{out}/{tag}_q05_overhead_axilla_flank_hip_seam.png"],
        full_base + ["--preset", "daylight", "--outfit", "none", "--sex", "female", "--age", "24", "--pose", "standing_abducted",
                     "--skin-res", "1024", "--yaw", "12", "--pitch", "-6", "--cam-y", "-0.05", "--dist", "1.15", "--fov", "30",
                     "--width", "768", "--height", "768", "--out", f"{out}/{tag}_q06_abducted_groin_pelvis_thigh_seam.png"],
        full_base + ["--preset", "daylight", "--outfit", "none", "--sex", "female", "--age", "24", "--pose", "squat",
                     "--skin-res", "1024", "--yaw", "152", "--pitch", "10", "--cam-y", "-0.30", "--dist", "1.28", "--fov", "32",
                     "--width", "768", "--height", "768", "--out", f"{out}/{tag}_q07_squat_popliteal_gluteal_achilles.png"],
        full_base + ["--preset", "daylight", "--outfit", "none", "--sex", "female", "--age", "24", "--skin-res", "1024",
                     "--yaw", "34", "--pitch", "-22", "--cam-x", "0.07", "--cam-y", "-0.82", "--dist", "0.54", "--fov", "26",
                     "--width", "768", "--height", "768", "--out", f"{out}/{tag}_q08_low_foot_ankle_cuff_toes.png"],
    ]
    jobs.extend(defect_hunter_jobs)

    # Sheet 20 — Phase C1+C2 SOTA Cloth XPBD & 25-Character Wardrobe Showcase (Skirts, Shorts, Sneakers, Harness, Fur, Headwear!)
    c2_specs = [
        ("c01_lina_climber_harness",    "lina_berger",    "lina",         "climb_reach",  "daylight", -14, "0.04", "2.18"),
        ("c02_kira_skater_black_carve", "kira_neumann",   "kira",         "skate_carve",  "daylight",  18, "-0.02", "2.25"),
        ("c03_kira_cargo_miniskirt",    "kira_neumann",   "kira_skirt",   "contrapposto", "golden",   -12, "0.02", "2.22"),
        ("c04_kira_sup_bikini_barefoot","kira_neumann",   "kira_sup",     "sup_paddle",   "daylight",  14, "0.02", "2.22"),
        ("c05_hannah_pleated_skirt",    "hannah_moeller", "hannah_skirt", "trail_run",    "golden",   -16, "0.02", "2.25"),
        ("c06_klara_1910_full_skirt",   "klara_bergmann", "klara",        "contrapposto", "golden",   -12, "0.02", "2.25"),
        ("c07_bandit_balaclava_rig",    "damir_kovac",    "bandit",       "contrapposto", "loft",      12, "0.06", "2.15"),
        ("c08_bandit_hooded_duster",    "damir_kovac",    "bandit_hood",  "walk_stride",  "loft",     -16, "0.04", "2.25"),
    ]
    for slug, ch, outf, pose, lpre, yaw, cy, dst_m in c2_specs:
        jobs.append(full_base + [
            "--preset", lpre, "--outfit", outf, "--pose", pose, "--gaze-camera", "--dof", "0.14", "--grain", "0.004",
            "--skin-res", "1024", "--character", ch, "--yaw", str(yaw), "--pitch", "4",
            "--cam-y", cy, "--dist", dst_m, "--fov", "30", "--width", "640", "--height", "640",
            "--out", f"{out}/{tag}_{slug}.png",
        ])

    # Sheet 21 — Phase RT1+RT2+RT3+M1+C3 Native C++26 CPU Path-Traced Photorealism Showcase (6-panel!)
    pt_jobs = [
        full_base + ["--pathtrace", "--pt-hdri", "studio", "--pt-spp", "32", "--pt-bounces", "6", "--pt-aperture", "4.2",
                     "--outfit", "auto", "--character", "hannah_moeller", "--skin-res", "1536", "--gaze-camera",
                     "--yaw", "16", "--pitch", "2", "--cam-y", "0.688", "--cam-z", "0.055", "--dist", "0.48", "--fov", "20",
                     "--width", "512", "--height", "512", "--out", f"{out}/{tag}_pt01_hannah_loft_closeup.png"],
        full_base + ["--pathtrace", "--pt-hdri", "overcast", "--pt-spp", "32", "--pt-bounces", "6", "--pt-aperture", "3.5",
                     "--outfit", "katja", "--sex", "female", "--age", "90", "--pose", "geriatric_standing", "--skin-res", "1536",
                     "--gaze-camera", "--yaw", "18", "--pitch", "2", "--cam-y", "0.64", "--cam-z", "0.05", "--dist", "0.60",
                     "--fov", "22", "--width", "512", "--height", "512", "--out", f"{out}/{tag}_pt02_geriatric_90f_sss.png"],
        full_base + ["--pathtrace", "--pt-hdri", "golden", "--pt-spp", "28", "--pt-bounces", "6", "--pt-aperture", "3.8",
                     "--outfit", "auto", "--character", "heinrich_engelhardt", "--skin-res", "1536", "--gaze-camera",
                     "--yaw", "-16", "--pitch", "2", "--cam-y", "0.67", "--cam-z", "0.05", "--dist", "0.66", "--fov", "22",
                     "--width", "512", "--height", "512", "--out", f"{out}/{tag}_pt03_doc_64m_golden_lenses.png"],
        full_base + ["--pathtrace", "--pt-hdri", "forest", "--pt-spp", "24", "--pt-bounces", "5", "--pt-aperture", "3.0",
                     "--outfit", "lina", "--character", "lina_berger", "--pose", "climb_reach", "--skin-res", "1024",
                     "--gaze-camera", "--yaw", "-14", "--pitch", "4", "--cam-y", "0.14", "--dist", "1.88", "--fov", "28",
                     "--width", "512", "--height", "512", "--out", f"{out}/{tag}_pt04_lina_forest_harness.png"],
        full_base + ["--pathtrace", "--pt-hdri", "urban", "--pt-spp", "24", "--pt-bounces", "5", "--pt-aperture", "3.0",
                     "--outfit", "kira", "--character", "kira_neumann", "--pose", "skate_carve", "--skin-res", "1024",
                     "--gaze-camera", "--yaw", "18", "--pitch", "4", "--cam-y", "0.04", "--dist", "2.08", "--fov", "30",
                     "--width", "512", "--height", "512", "--out", f"{out}/{tag}_pt05_kira_urban_skater.png"],
        full_base + ["--pathtrace", "--pt-hdri", "golden", "--pt-spp", "24", "--pt-bounces", "5", "--pt-aperture", "3.2",
                     "--outfit", "hannah_skirt", "--character", "hannah_moeller", "--pose", "contrapposto", "--skin-res", "1024",
                     "--gaze-camera", "--yaw", "-14", "--pitch", "4", "--cam-y", "0.04", "--dist", "2.05", "--fov", "30",
                     "--width", "512", "--height", "512", "--out", f"{out}/{tag}_pt06_hannah_golden_skirt.png"],
    ]
    jobs.extend(pt_jobs)

    print(f"[render_audit_sheets] Dispatching {len(jobs)} renders across 2 workers for {tag}...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(run_render, c) for c in jobs]
        for idx, f in enumerate(concurrent.futures.as_completed(futs), 1):
            done_path = f.result()
            print(f"  [{idx:02d}/{len(jobs)}] rendered {os.path.basename(done_path)}", flush=True)

    ft, fs, fl = load_font(25), load_font(17), load_font(20)

    def sheet(name: str, title: str, items):
        im = Image.new("RGB", (2048, 2140), (14, 18, 26))
        dr = ImageDraw.Draw(im)
        dr.text((20, 14), title, fill=(235, 242, 255), font=ft)
        for idx, (lbl, path) in enumerate(items):
            r, c = idx // 2, idx % 2
            x0, y0 = c * 1024, 56 + r * 1062
            dr.rectangle([x0, y0, x0 + 1024, y0 + 38], fill=(22, 29, 42))
            dr.text((x0 + 14, y0 + 9), lbl, fill=(255, 224, 130), font=fs)
            im.paste(Image.open(path).resize((1024, 1024), Image.LANCZOS), (x0, y0 + 38))
        im.save(os.path.join(out, name), optimize=True)

    sheet(f"{tag}_sheet1_skin_ab_and_2k_macros.png",
          f"Body Simulator {tag} — Chiang+Zinke Dual-Scattering Hair, Natural Eyelids, Plica Semilunaris, Peach-Fuzz & Bokeh",
          [("A. BEFORE (--no-skin-maps): Analytical 3D Skin + AO-Modulated SSS + Crystal Cornea Baseline", f"{out}/{tag}_s01_hannah_macro_before_nomaps.png"),
           ("B. AFTER (v120 2048px): Zero Orange Eyelids, Clean Hairline, Sealed Lips & Dual-Scattering Hair", f"{out}/{tag}_s02_hannah_macro_v120_2k_skin.png"),
           ("C. 3/4 Portrait: 3D Nasolabial/Tear-Trough Sculpt, Jimenez SSSSS, Sharp Pores & Optical Bokeh", f"{out}/{tag}_s03_hannah_3q_pores_lips_sss.png"),
           ("D. Ultra-Macro Eye & Nose: Plica Semilunaris, Dual Tear Menisci, 3-Row Lashes & Clear Cornea", f"{out}/{tag}_s04_eye_iris_cornea_meniscus_ultra.png")])

    sheet(f"{tag}_sheet2_mature_beard_chin_scar_macros.png",
          f"Body Simulator {tag} — Tailored Collars, Crystal Irises, 4200-Strand Silky Crop & Dual-Scattering Hair (2K)",
          [("A. #08 Doc (64M): Clear Zeiss-AR Lenses, Vivid Blue-Grey Irises, Tailored Collar & 3D Jowls", f"{out}/{tag}_s05_doc_64m_ar_lenses_wrinkles.png"),
           ("B. #05 Anna (58F): Clean Neck/Collar, Sealed Lips, Coiled Silver-Streaked Bun & Mature SSSSS", f"{out}/{tag}_s06_anna_58f_clean_chin_skin.png"),
           ("C. #03 Kemal (23M): Rich Dark-Brown Irises, 5200-Strand Beard & 4200-Strand Silky Short Wavy Hair", f"{out}/{tag}_s07_kemal_fitz4_5200_beard.png"),
           ("D. #10 Maxim (21M): 4200-Strand Smooth Close-Crop (0 Spikes!), Tailored Collar & Eyebrow Scar", f"{out}/{tag}_s08_maxim_dense_crop_scar.png")])

    sheet(f"{tag}_sheet3_hands_feet_contrapposto_geriatric.png",
          f"Body Simulator {tag} — 100% Spotless Hand/Foot, Fixed Posed Rig Contrapposto & 90y Clinical Geriatric Aging",
          [("A. Stage 4A Left Hand Macro (0 Wrist/Hand Bones! Fleshy SSSSS Digits + UV Lunula Nails)", f"{out}/{tag}_m01_hand_clean_nails_macro.png"),
           ("B. Stage 4A Left Foot Macro (0 Bones/Fat! Fleshy SSSSS Toes + UV Lunula Toenails)", f"{out}/{tag}_m02_foot_clean_toenails_macro.png"),
           ("C. #07 Hannah Contrapposto Full-Body (Fixed Posed Skin/Cloth Rig! 0 Fat Poke-Through, Woven Scrubs)", f"{out}/{tag}_m03_hannah_contrapposto_fullbody.png"),
           ("D. 90y Clinical Geriatric Female Portrait (Fixed Posed Skull/Face! Regnault/Platysma/Bimodal Skin)", f"{out}/{tag}_m04_geriatric_90f_clinical_portrait.png")])

    sheet(f"{tag}_sheet4_sota_tongue_oral_cavity.png",
          f"Body Simulator {tag} — Stage 4.9 SOTA Tongue, 10-Muscle Hydrostat, Papillae, Ventral Veins, Palate/Uvula & Pathology (2K)",
          [("A. Living Open-Mouth Protrusion (Hannah 22F): Filiform Velvet, Fungiform Dots, Scalloped Gingiva & Uvula", f"{out}/{tag}_t01_hannah_open_mouth_protrude.png"),
           ("B. Ventral Tongue Tip-Up Macro: Frenulum Linguae, Plicae Fimbriatae, Blue Deep Lingual Veins & Sublingual Glands", f"{out}/{tag}_t02_ventral_frenulum_lingual_veins.png"),
           ("C. Sagittal Muscular-Hydrostat Cutaway: 4 Intrinsic + 4 Extrinsic + 2 Floor Muscles, Fibrous Septum & Palatine Rugae", f"{out}/{tag}_t03_sagittal_hydrostat_10muscles.png"),
           ("D. Dorsal Papillae & Clinical Pathology: 9 Vallate Moats, Foliate Ridges, Geographic Tongue & Lingua Plicata", f"{out}/{tag}_t04_dorsum_papillae_geographic_patho.png")])

    sheet(f"{tag}_sheet5_sota_lacrimal_tears.png",
          f"Body Simulator {tag} — Stage 4.10 SOTA Lacrimal Apparatus, Tear-Lake Welling, Geodesic Cheek Streams & Droplets (2K)",
          [("A. Emotional Crying (Hannah 22F 2K): Brimming Lacrimal Lake, Asymmetric Cheek Streams & Sessile Droplets", f"{out}/{tag}_l01_hannah_emotional_tears_2k.png"),
           ("B. Heavy Sobbing 3/4 Macro: Multi-Stream Refractive Water Drops, Wet Capillary Wakes & Nostril Sheen", f"{out}/{tag}_l02_hannah_sobbing_3q_droplets.png"),
           ("C. Clinical Unilateral Epiphora (Anna 58F): Left Nasolacrimal Duct Obstruction Overflow (Zero Emotional Flush)", f"{out}/{tag}_l03_anna_unilateral_epiphora.png"),
           ("D. 3D Lacrimal Apparatus Anatomy: Orbital/Palpebral Gland, 12 Ductules, Canaliculi, Lacrimal Sac & NLD", f"{out}/{tag}_l04_lacrimal_gland_canaliculi_nld.png")])

    sheet(f"{tag}_sheet6_sota_pupil_iris_dynamics.png",
          f"Body Simulator {tag} — Stage 4.11 SOTA Pupillometry, Wyatt (2000) Elastic Iris Stroma, Anisocoria & Senile Miosis (2K)",
          [("A. Pinpoint Miosis (1.6 mm Opioid): Stretched Radial Collagen, Wide Pupillary Zone & Crenated Ruff", f"{out}/{tag}_p01_pinpoint_miosis_stretched_iris.png"),
           ("B. Extreme Mydriasis (8.3 mm Atropine): Accordion-Compressed Collarette, Schwalbe Furrows & Fundus Reflex", f"{out}/{tag}_p02_mydriasis_furrows_fundus_reflex.png"),
           ("C. Clinical Anisocoria (CN III Palsy Right): Left 3.1 mm vs Right 7.7 mm Blown Pupil + Partial Ptosis", f"{out}/{tag}_p03_clinical_anisocoria_cn3_ptosis.png"),
           ("D. Geriatric 90F Dark-Adapted Senile Miosis: Watson-Yellott 4.5 mm Max Aperture + Corneal Arcus Senilis", f"{out}/{tag}_p04_geriatric_90f_senile_miosis_arcus.png")])

    sheet(f"{tag}_sheet7_sota_hair_xpbd_vellus.png",
          f"Body Simulator {tag} — Stage 4.12 Beyond-HairWorks Cosserat/XPBD Hair Physics, Shoulder Drape, Wet Clumping & Peach-Fuzz (2K)",
          [("A. Hannah Ponytail in 8.5 m/s Turbulent Wind: Inextensible FTL/XPBD Cascade & Dynamic Flutter", f"{out}/{tag}_h01_hannah_ponytail_wind_xpbd.png"),
           ("B. #11 Nico Wind-Swept Locks (-7.5 m/s): Multi-Strand XPBD Curl Memory & Cranial Non-Penetration", f"{out}/{tag}_h02_nico_windswept_xpbd_locks.png"),
           ("C. Wet Shoulder Waves (88% Wetness): Capillary Lock Clumping, Glossy Darkening & Clavicle/Shoulder Capsule Drape", f"{out}/{tag}_h03_wet_clumped_shoulder_drape.png"),
           ("D. 3/4 Backlit Facial Peach-Fuzz Macro: Pass 2T Chiang TT Translucent Downy Vellus Rim Halo on Cheek & Ear", f"{out}/{tag}_h04_vellus_peach_fuzz_rim_macro.png")])

    sheet(f"{tag}_sheet8_sota_auricle_ear_biodiversity.png",
          f"Body Simulator {tag} — Stage 4.13 SOTA External Ear Anatomy, GWAS Biodiversity, Frank's Sign, Tragi & Backlit Cartilage SSS (2K)",
          [("A. #07 Hannah (22F) Free Pendulous Lobule: Tucked 16.5 deg Pinna, Rolled Helix & Ruby Thin-Cartilage SSS", f"{out}/{tag}_e01_hannah_free_pendulous_lobe_sss.png"),
           ("B. #06 Timur (20M) EDAR Attached Lobule: Cheek-Fused Earlobe, Softer Helix Roll & ABCC11 Dry Cerumen", f"{out}/{tag}_e02_timur_edar_attached_lobule.png"),
           ("C. #10 Maxim (21M) Darwin's Tubercle + 42 deg Flare: Posterosuperior Cartilage Knob & Prominent Auricle", f"{out}/{tag}_e03_maxim_darwin_tubercle_42deg_flare.png"),
           ("D. #08 Doc (64M) Mature Senior Ear: 45 deg Frank's Sign Diagonal Crease, Age Elongation & Silver Tragi Hairs", f"{out}/{tag}_e04_doc_64m_franks_crease_silver_tragi.png")])

    sheet(f"{tag}_sheet9_sota_nasal_cavity_biodiversity.png",
          f"Body Simulator {tag} — Stage 4.14 SOTA Nasal Cavity, Hyaline Cartilages, Erectile Turbinates, 4 Sinuses & GWAS Biodiversity (2K)",
          [("A. #03 Kemal Aquiline Dorsal Hump Profile: Rhinion Convexity, High Bridge & Thin Alar Rim SSS", f"{out}/{tag}_n01_aquiline_hump_profile_macro.png"),
           ("B. Fitz VI Platyrrhine Broad Alae & Nostrils: GLI3/PAX1 Alar Flare, Wide Nostrils & Vestibule Depth", f"{out}/{tag}_n02_platyrrhine_broad_alae_nostrils.png"),
           ("C. 3D Nasal Hyaline Cartilages & 4 Paranasal Sinuses: Septal/Lateral/Alar Crura + Frontal/Maxillary/Ethmoid/Sphenoid", f"{out}/{tag}_n03_hyaline_cartilages_and_4sinuses.png"),
           ("D. Sagittal Rhinitis Cutaway: Deviated Septum, Kiesselbach's Plexus, Erectile Conchae, Regio Olfactoria CN I & Fluid", f"{out}/{tag}_n04_sagittal_turbinates_kiesselbach_cn1.png")])

    sheet(f"{tag}_sheet10_sota_pharynx_larynx_glottis.png",
          f"Body Simulator {tag} — Stage 4.16 SOTA Pharynx, Larynx, Dynamic Vocal Folds (`Plicae vocales`), Tonsils & Laryngoscopy (2K)",
          [("A. Endoscopic Laryngoscopy (Deep Inspiration): Abducted Diamond Glottis, Pearlescent Vocal Ligaments & Arytenoids", f"{out}/{tag}_x01_laryngoscopy_deep_inspiration_glottis.png"),
           ("B. Modal Phonation + Bilateral Singer's Nodules: Adducted Midline Vocal Cords, Ant-Mid 1/3 Nodules & False Folds", f"{out}/{tag}_x02_laryngoscopy_phonation_singers_nodules.png"),
           ("C. Male 90 deg Adam's Apple & Swallowing Protective Seal: Retroflexed 76 deg Epiglottis, Cricoid, CT/PCA & Trachea", f"{out}/{tag}_x03_male_larynx_adams_apple_swallow_seal.png"),
           ("D. Sagittal Pharyngolaryngeal Cutaway: Torus Tubarius/Eustachian, Adenoid, Brodsky OSA Tonsils & Vocal Folds", f"{out}/{tag}_x04_sagittal_pharynx_torus_tonsils_trachea.png")])

    sheet(f"{tag}_sheet11_geriatric_90f_sota2.png",
          f"Body Simulator {tag} — Stage 4.25 Geriatric SOTA 2.0 (90y Female: Kyphosis, Bony Relief, Ptosis, Veins, Purpura & Nails, 2K)",
          [("A. 90F Anterior: Clavicles/Fossae, Ribs 3-8, Regnault III Ptosis, Abdominal/Knee Rolls & Sparse Silver Pubic Hair", f"{out}/{tag}_g01_90f_anterior_sarcopenia_ptosis.png"),
           ("B. 90F Sagittal Profile: +26 deg Thoracic Hyperkyphosis, T6-T10 Wedging, Forward Head, Triceps Drape & Genu Flexum", f"{out}/{tag}_g02_90f_sagittal_kyphosis_profile.png"),
           ("C. 90F Dorsal: C7-L5 Spinous Ridge, Scapular Borders, Subscapular Wings, Cuenca III Gluteal Descent & Achilles", f"{out}/{tag}_g03_90f_dorsal_scapulae_gluteal.png"),
           ("D. 90F Hand Macro: Intermetacarpal Gutters, 4 Extensor Tendons, Branching Veins, Purpura, Pseudoscars & Nails", f"{out}/{tag}_g04_90f_hand_tendons_purpura_nails.png")])

    sheet(f"{tag}_sheet12_internal_organ_micro_anatomy.png",
          f"Body Simulator {tag} — Stage 4.23 Internal Organ Micro-Anatomy Cutaways (Alveolar Acini, Kerckring Folds, Heart & Renal, 2K)",
          [("A. Lung Anterior Cutaway: Terminal Bronchioles, Grape-Like Alveolar Acini (Sacculi) & Pulmonary Capillary Loops", f"{out}/{tag}_o01_lungs_alveolar_acini_capillaries.png"),
           ("B. Gastric & Duodenal Cutaway: 7 Crescentic Kerckring Plicae Circulares Folds, Gastric Rugae & Pyloric Sphincter", f"{out}/{tag}_o02_duodenum_kerckring_rugae_cutaway.png"),
           ("C. Heart Coronal Cutaway + Conduction: 4 Chambers, Valves, Trabeculae Carneae, SA/AV Nodes & Purkinje Fibers", f"{out}/{tag}_o03_heart_valves_trabeculae_conduction.png"),
           ("D. Renal Coronal Cutaway: Cortex, Medullary Pyramids, Columns of Bertin, Calyces & Arcuate Vasculature", f"{out}/{tag}_o04_renal_pyramids_calyces_cutaway.png")])

    sheet(f"{tag}_sheet13_cinema_lighting_and_cloth3.png",
          f"Body Simulator {tag} — Stage 4.28 Natural Environmental IBL, Eye Photorealism 2.0 (Lash AO + Caustic) & Clothing 3.0 (2K)",
          [("A. #07 Hannah in Overcast Window Daylight: Multi-Pane Catchlight, Lash Comb AO & Deep Corneal Caustic", f"{out}/{tag}_k01_hannah_daylight_window_eye2.png"),
           ("B. #01 Lukas in Golden Hour (3800K): Low Sun + Azure Sky Fill, Topstitching & Tactile Wool Rim Fuzz", f"{out}/{tag}_k02_lukas_golden_hour_wool_fuzz.png"),
           ("C. #08 Doc in Baunatal Industrial Loft: Clerestory Skylight + Tungsten Practical Fill & Clear AR Lenses", f"{out}/{tag}_k03_doc_industrial_loft_ar_eyes.png"),
           ("D. #07 Hannah Contrapposto Clothing 3.0: Zero Moire Twill, Zero Leg Curtain, Parallel Steth & Lace-Up Boots", f"{out}/{tag}_k04_hannah_cloth3_boots_daylight.png")])

    sheet(f"{tag}_sheet14_clinical_disease_phenotypes.png",
          f"Body Simulator {tag} — Stage 4.31 Living-Body Clinical Disease Visual Phenotypes (55 ICD-11 -> Skin, Face, Eyes & Nails, 2K)",
          [("A. SLE Butterfly Malar Rash + Anemia Pallor: Nasolabial-Sparing Malar Erythema & Blanched Lips", f"{out}/{tag}_d01_sle_butterfly_rash_anemia.png"),
           ("B. Graves' Ophthalmopathy + Cirrhosis Jaundice: +3.8 mm 3D Proptosis, Dalrymple Lid Retraction & Icterus", f"{out}/{tag}_d02_graves_exophthalmos_jaundice.png"),
           ("C. Cushing's Syndrome + Psoriasis Vulgaris: 3D Moon Facies, Facial Plethora, Buffalo Hump & Hairline Plaques", f"{out}/{tag}_d03_cushing_moonface_hump_psoriasis.png"),
           ("D. Chronic Hypoxia (IPF/COPD): 3D Hippocratic Digital Clubbing, Watch-Glass Nails & Cyanotic Nailbeds", f"{out}/{tag}_d04_ipf_digital_clubbing_cyanosis.png")])

    def save_grid(filename: str, title: str, items: list, cols: int, cell_w: int, cell_h: int,
                  lbl_font, pad: int = 4) -> None:
        rows = (len(items) + cols - 1) // cols
        hdr_h = 56
        lbl_h = 36
        row_h = cell_h + lbl_h + pad * 2
        img = Image.new("RGB", (cols * cell_w, hdr_h + rows * row_h), (14, 18, 26))
        dr = ImageDraw.Draw(img)
        dr.text((20, 14), title, fill=(238, 244, 255), font=ft)
        for idx, (lbl, path) in enumerate(items):
            r, c = idx // cols, idx % cols
            x0, y0 = c * cell_w, hdr_h + r * row_h
            dr.rectangle([x0 + pad, y0, x0 + cell_w - pad, y0 + lbl_h], fill=(22, 29, 42))
            dr.text((x0 + pad + 10, y0 + 8), lbl, fill=(255, 224, 130), font=lbl_font)
            img.paste(Image.open(path).resize((cell_w - pad * 2, cell_h), Image.LANCZOS), (x0 + pad, y0 + lbl_h))
        img.save(os.path.join(out, filename), optimize=True)

    # Sheet 15 — 6-Panel Sub-Millimeter 3D Histological & Cellular Micro-Anatomy Atlas (3x2 landscape + 2x3 portrait)!
    hist_items = [
        ("1. Kidney Nephron (1800 um): Bowman's Cup, Glomerulus, PCT/Henle/DCT & Vasa Recta", f"{out}/{tag}_mi01_renal_nephron_glomerulus.png"),
        ("2. Hepatic Lobule (1200 um): Central Vein, 6 Portal Triads, Hepatocyte Plates & Bile", f"{out}/{tag}_mi02_hepatic_lobule_6triads.png"),
        ("3. Intestinal Villus (900 um): Enterocytes, Goblet Cells, Central Lacteal & Crypts", f"{out}/{tag}_mi03_intestinal_villus_lacteal.png"),
        ("4. Pancreatic Islet (450 um): Beta/Alpha/Delta Cells, Capillaries & Exocrine Acini", f"{out}/{tag}_mi04_pancreatic_islet_langerhans.png"),
        ("5. Sarcomere & NMJ (2.2 um): Myosin Cross-Bridges, Actin, Z-Discs, T-Tubules & Axon", f"{out}/{tag}_mi05_sarcomere_myosin_actin_nmj.png"),
        ("6. Clinical Pathology: Celiac Marsh 3 Total Villous Atrophy & Crypt Hyperplasia", f"{out}/{tag}_mi06_celiac_marsh3_villous_atrophy.png"),
    ]
    save_grid(f"{tag}_sheet15_histology_micro_specimens.png",
              f"Body Simulator {tag} — Stage 4.27 3D Sub-Millimeter Organ Histology & Cellular Micro-Anatomy Specimens",
              hist_items, cols=3, cell_w=800, cell_h=800, lbl_font=fs, pad=0)
    save_grid(f"{tag}_sheet15_histology_micro_portrait_2x3.png",
              f"Body Simulator {tag} — 3D Organ Histology Atlas (2:3 Vertical)",
              hist_items, cols=2, cell_w=800, cell_h=800, lbl_font=fs, pad=4)

    cast_labels = [
        ("#01 Lukas Weber (22) - Speaker", f"{out}/{tag}_c01_lukas.png"),
        ("#02 Artjom Reichert (22) - Spindle", f"{out}/{tag}_c02_artjom.png"),
        ("#03 Kemal Keller (23) - Wrench", f"{out}/{tag}_c03_kemal.png"),
        ("#04 Marek Schaefer (21) - Ledger", f"{out}/{tag}_c04_marek.png"),
        ("#05 Anna Hartmann (58) - Aunt Anna", f"{out}/{tag}_c05_anna.png"),
        ("#06 Timur Eckhardt (20) - Relay", f"{out}/{tag}_c06_timur.png"),
        ("#07 Hannah Moeller (22) - Stitch", f"{out}/{tag}_c07_hannah.png"),
        ("#08 Dr. H. Engelhardt (64) - Doc", f"{out}/{tag}_c08_doc.png"),
        ("#09 Jonas Schilling (23) - Frost", f"{out}/{tag}_c09_jonas.png"),
        ("#10 Maxim Walter (21) - Tracker", f"{out}/{tag}_c10_maxim.png"),
        ("#11 Nico Becker (21) - Spark", f"{out}/{tag}_c11_nico.png"),
        ("#12 Leon Dietrich (23) - Gray", f"{out}/{tag}_c12_leon.png"),
    ]
    save_grid(f"{tag}_sheet0_baunatal_cast_12_grid.png",
              f"BAUNATAL UNION KEY CHARACTERS — BODY SIMULATOR {tag} (OVERCAST DAYLIGHT IBL + EYE 2.0 + CLOTHING 3.5)",
              cast_labels, cols=4, cell_w=640, cell_h=638, lbl_font=fl, pad=4)
    save_grid(f"{tag}_sheet0_baunatal_cast_12_portrait_3x4.png",
              f"BAUNATAL UNION CAST 12 — BODY SIMULATOR {tag} (3x4 VERTICAL)",
              cast_labels, cols=3, cell_w=640, cell_h=638, lbl_font=fl, pad=4)
    save_grid(f"{tag}_sheet0a_baunatal_1_6_portrait_2x3.png",
              f"BAUNATAL UNION #01-#06 — BODY SIMULATOR {tag} (2:3 VERTICAL)",
              cast_labels[:6], cols=2, cell_w=800, cell_h=800, lbl_font=fl, pad=4)
    save_grid(f"{tag}_sheet0b_baunatal_7_12_portrait_2x3.png",
              f"BAUNATAL UNION #07-#12 — BODY SIMULATOR {tag} (2:3 VERTICAL)",
              cast_labels[6:], cols=2, cell_w=800, cell_h=800, lbl_font=fl, pad=4)

    # Sheet 16 — Akiem Technik (S2) 6-Character Cast Grid (3x2 landscape + 2x3 vertical)!
    s2_labels = [
        ("01 Katja Lindemann (26F) - Defib Trauma Surgeon",   f"{out}/{tag}_s2_01_katja.png"),
        ("02 Hannes Vogt (44M) - Isolator Electrician",       f"{out}/{tag}_s2_02_hannes.png"),
        ("03 Malik Oeztuerk (19M) - Optik FPV & Fiber",       f"{out}/{tag}_s2_03_malik.png"),
        ("04 Olaf Kramer (39M) - Bugor PvP Veteran",          f"{out}/{tag}_s2_04_olaf.png"),
        ("05 Sabine (23F) - Sova-2 Parapet Lookout",          f"{out}/{tag}_s2_05_sabine.png"),
        ("06 Jens (24M) - Sova-1 Roof & Gate Lookout",        f"{out}/{tag}_s2_06_jens.png"),
    ]
    save_grid(f"{tag}_sheet16_akiem_s2_cast_6_grid.png",
              f"AKIEM TECHNIK (S2) CAST — BODY SIMULATOR {tag} (PCSS + SSGI + HAIRSTYLES & PROPS, 2K)",
              s2_labels, cols=3, cell_w=800, cell_h=800, lbl_font=fl, pad=0)
    save_grid(f"{tag}_sheet16_akiem_s2_cast_6_portrait_2x3.png",
              f"AKIEM TECHNIK (S2) CAST — BODY SIMULATOR {tag} (2:3 VERTICAL)",
              s2_labels, cols=2, cell_w=800, cell_h=800, lbl_font=fl, pad=4)

    # Sheet 17 — Outer Zone, Kassel & Epochs (1910 / 1810) 8-Character Cast Grid (4x2 landscape + 2x4 vertical)!
    oz_labels = [
        ("01 Inga Richter (41F) - Schild Police",        f"{out}/{tag}_z_01_inga.png"),
        ("02 Viktor Kowalski (50M) - Tossol Cryobank",   f"{out}/{tag}_z_02_viktor.png"),
        ("03 Marta Vogel (34F) - Vydelka Hunter",        f"{out}/{tag}_z_03_marta.png"),
        ("04 Damir Kovac (35M) - Rezak Outcasts",        f"{out}/{tag}_z_04_damir.png"),
        ("05 Dr. Mei-Lin Chen (36F) - Skalpel Surgeon",  f"{out}/{tag}_z_05_meilin.png"),
        ("06 Karl-Heinz Brenner (67M) - Bunker Hermit",  f"{out}/{tag}_z_06_karlheinz.png"),
        ("07 Klara Bergmann (27F) - Watchmaker [1910]",  f"{out}/{tag}_z_07_klara.png"),
        ("08 Friedrich v. Lichtenberg (46M) [1810]",     f"{out}/{tag}_z_08_friedrich.png"),
    ]
    save_grid(f"{tag}_sheet17_outer_zone_cast_8_grid.png",
              f"OUTER ZONE, KASSEL & EPOCHS (1910 / 1810) — BODY SIMULATOR {tag} (FULL 26/26 CAST, 2K)",
              oz_labels, cols=4, cell_w=640, cell_h=632, lbl_font=fl, pad=4)
    save_grid(f"{tag}_sheet17_outer_zone_cast_8_portrait_2x4.png",
              f"OUTER ZONE, KASSEL & EPOCHS (1910 / 1810) — BODY SIMULATOR {tag} (2x4 VERTICAL)",
              oz_labels, cols=2, cell_w=800, cell_h=800, lbl_font=fl, pad=4)
    # Sheet 18 — Clothed 90-Year-Old Geriatric Clinical Study (Phases G1-G8: Face, Profile, Hand, Foot, Front & Side!)
    ger_study = [
        ("A. 90F Front-3/4 Portrait (2K): Cutis Rhomboidalis, Two-Zone Photoaging, Orbit Hollows, Platysma & Silver Hair", f"{out}/{tag}_m04_geriatric_90f_clinical_portrait.png"),
        ("B. 90F Side-3/4 Profile (2K): Kyphotic Neck Thrust, Edentulous Lip/Chin, Nasal Ptosis, Ear Flare & Jowl", f"{out}/{tag}_m05_geriatric_90f_profile_kyphosis.png"),
        ("C. 90F Dorsal Hand Macro: Interosseous Gutters, Tendons, 3D Veins, Knuckle Rings, Curl & Matte Taupe Nails", f"{out}/{tag}_g04_90f_hand_tendons_purpura_nails.png"),
        ("D. 90F Dorsal Foot & Ankle Macro: 5 Extensor Tendons, Talar Accordion Folds, Venous Stasis & Clawed Toes", f"{out}/{tag}_g05_90f_foot_tendons_stasis_toenails.png"),
        ("E. 90F Clothed Full-Body Front-3/4: Geriatric Kyphosis, Knee Flexion, Arm Crepe & Suprapatellar Micro-Pleats", f"{out}/{tag}_m06_geriatric_90f_clothed_standing.png"),
        ("F. 90F Clothed Side Profile: 34.5 deg Thoracic Kyphosis, Forward Arms, Genu Flexum & Two-Zone Contrast", f"{out}/{tag}_m07_geriatric_90f_clothed_side_kyphosis.png"),
    ]
    save_grid(f"{tag}_sheet18_geriatric_90f_clinical_study.png",
              f"Body Simulator {tag} — Phases G1-G8 Clothed 90-Year-Old Clinical Geriatric Study (6-Panel Daylight)",
              ger_study, cols=3, cell_w=800, cell_h=800, lbl_font=fs, pad=0)
    save_grid(f"{tag}_sheet18_geriatric_90f_study_portrait_2x3.png",
              f"90Y GERIATRIC CLINICAL STUDY — BODY SIMULATOR {tag} (2:3 VERTICAL)",
              ger_study, cols=2, cell_w=800, cell_h=800, lbl_font=fs, pad=4)

    # Sheet 19 — Automated 8-Angle Cavity, Seam & Defect-Hunter Atlas (4x2 landscape + 2x4 vertical portrait!)
    defect_items = [
        ("1. Submental Worm's-Eye: Nostrils, Septum & Chin-Neck Seam", f"{out}/{tag}_q01_worms_eye_nostrils_chin_neck.png"),
        ("2. Intraoral Direct Macro: Open Mouth, Teeth, Tongue & Palate", f"{out}/{tag}_q02_intraoral_open_mouth_teeth_palate.png"),
        ("3. Overhead Crown: Scalp Parting, Hairline & Behind-Ear Seam", f"{out}/{tag}_q03_crown_parting_behind_ear_seam.png"),
        ("4. Collar & Shoulder Layer Audit: Doc Jacket/Waistcoat/Shirt", f"{out}/{tag}_q04_collar_shoulder_layer_audit.png"),
        ("5. Raised Arm (Overhead): Axilla Torso-Limb Weld & Flank", f"{out}/{tag}_q05_overhead_axilla_flank_hip_seam.png"),
        ("6. Abducted Pelvis: Groin, Inguinal Fold & Medial Thigh Seam", f"{out}/{tag}_q06_abducted_groin_pelvis_thigh_seam.png"),
        ("7. Deep Squat Posterior: Popliteal Fossa, Glutes & Achilles", f"{out}/{tag}_q07_squat_popliteal_gluteal_achilles.png"),
        ("8. Low Foot & Ankle Cuff: Toes, Nails, Webspaces & Cuff Weld", f"{out}/{tag}_q08_low_foot_ankle_cuff_toes.png"),
    ]
    save_grid(f"{tag}_sheet19_cavity_seam_defect_hunter_4x2.png",
              f"AUTOMATED 360-DEG CAVITY, SEAM & DEFECT-HUNTER AUDIT — BODY SIMULATOR {tag}",
              defect_items, cols=4, cell_w=768, cell_h=768, lbl_font=fs, pad=4)
    save_grid(f"{tag}_sheet19_cavity_seam_defect_hunter_portrait_2x4.png",
              f"CAVITY & SEAM DEFECT-HUNTER — BODY SIMULATOR {tag} (2x4 VERTICAL)",
              defect_items, cols=2, cell_w=768, cell_h=768, lbl_font=fs, pad=4)

    # Sheet 20 — Phase C1+C2 Cloth XPBD & 25-Character Wardrobe Showcase (4x2 landscape + 2x4 vertical!)
    c2_labels = [
        ("1. #27 Lina Berger (24F): Tank, Climbing Harness & Trail Shoes",   f"{out}/{tag}_c01_lina_climber_harness.png"),
        ("2. #29 Kira (21F): Crop Top, Denim Shorts, Crew Socks & Skate",    f"{out}/{tag}_c02_kira_skater_black_carve.png"),
        ("3. #29 Kira (21F): Open Cropped Hoodie & Khaki Cargo Mini Skirt",  f"{out}/{tag}_c03_kira_cargo_miniskirt.png"),
        ("4. #29 Kira (21F): White Athletic Bikini & Barefoot (SUP Pose)",   f"{out}/{tag}_c04_kira_sup_bikini_barefoot.png"),
        ("5. #07 Hannah (22F): 20-Pleat White Summer Skirt (Trail Run)",     f"{out}/{tag}_c05_hannah_pleated_skirt.png"),
        ("6. #07 Klara [1910]: True Full-Length Flared Wool Skirt & Apron",  f"{out}/{tag}_c06_klara_1910_full_skirt.png"),
        ("7. #14 Bandit Enforcer: Full-Face Balaclava & Tactical Chest Rig", f"{out}/{tag}_c07_bandit_balaclava_rig.png"),
        ("8. #14 Bandit Stalker: Pulled-Up Hooded Duster & Knit Beanie",     f"{out}/{tag}_c08_bandit_hooded_duster.png"),
    ]
    save_grid(f"{tag}_sheet20_phase_c2_cloth_xpbd_wardrobe_4x2.png",
              f"PHASE C1+C2 XPBD CLOTH, SKIRTS, SNEAKERS, HARNESS & HEADWEAR — BODY SIMULATOR {tag}",
              c2_labels, cols=4, cell_w=640, cell_h=640, lbl_font=fs, pad=4)
    save_grid(f"{tag}_sheet20_phase_c2_cloth_xpbd_portrait_2x4.png",
              f"PHASE C1+C2 CLOTH XPBD & WARDROBE — BODY SIMULATOR {tag} (2x4 VERTICAL)",
              c2_labels, cols=2, cell_w=800, cell_h=800, lbl_font=fs, pad=4)

    # Sheet 21 — Phase RT1+RT2+RT3+M1+C3 Native C++26 CPU Path-Traced Photorealism Showcase (3x2 + 2x3 vertical!)
    pt_labels = [
        ("1. #07 Hannah (Studio Loft, 32spp): 3D RW-SSS, Snell Cornea, 4x Displaced Face & Bokeh", f"{out}/{tag}_pt01_hannah_loft_closeup.png"),
        ("2. 90F Geriatric Clinical (Overcast, 32spp): Thin-Skin RW-SSS & 3D Cutis Rhomboidalis",  f"{out}/{tag}_pt02_geriatric_90f_sss.png"),
        ("3. #08 Doc (Golden Hour, 28spp): Refractive Lenses IOR 1.50, Hem Thickness & Rim Light", f"{out}/{tag}_pt03_doc_64m_golden_lenses.png"),
        ("4. #27 Lina (Forest Canopy, 24spp): Dappled Sun, Harness Indentation & Tailored Seams",  f"{out}/{tag}_pt04_lina_forest_harness.png"),
        ("5. #29 Kira (Urban Overcast, 24spp): Denim Twill, Crew-Sock Indentation & Skate Carve",  f"{out}/{tag}_pt05_kira_urban_skater.png"),
        ("6. #07 Hannah (Golden Hour, 24spp): Charlie Microfiber Sheen on 20-Pleat Skirt & Hair",  f"{out}/{tag}_pt06_hannah_golden_skirt.png"),
    ]
    save_grid(f"{tag}_sheet21_pathtraced_photorealism_3x2.png",
              f"PHASE RT1-RT3 + M1 + C3 NATIVE C++26 MONTE CARLO PATH TRACER — BODY SIMULATOR {tag}",
              pt_labels, cols=3, cell_w=640, cell_h=640, lbl_font=fs, pad=4)
    save_grid(f"{tag}_sheet21_pathtraced_photorealism_portrait_2x3.png",
              f"PATH-TRACED PHOTOREALISM SHOWCASE — BODY SIMULATOR {tag} (2:3 VERTICAL)",
              pt_labels, cols=2, cell_w=768, cell_h=768, lbl_font=fs, pad=4)
    print(f"[render_audit_sheets] SUCCESS: Assembled all 22 landscape + 10 vertical portrait audit sheets in {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
