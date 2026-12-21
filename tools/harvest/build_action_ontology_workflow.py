# SPDX-License-Identifier: AGPL-3.0-only
"""Run-workflow script: 6x parallel KoiCompute DeepSeek V4.1 Flash synthesis of the
Combinatorial Behavioral Action Ontology (`research/behavioral_action_ontology.json`).

Generates structured adult (18-95) daily-life action templates across 12 macro domains
with combinatorial motor-grammar variants (postures, laterality, kinematic patterns,
cadence, force, MET expenditure, primary muscle groups, ergonomic risk joints,
circadian/weekly probability priors, and compile-time `edition_gate`: ALL vs FULL).
"""
import json
import pathlib
import unicodedata

REPO = pathlib.Path("/home/user/.gemini/antigravity/scratch/body-simulator")
OUT_PATH = REPO / "research" / "behavioral_action_ontology.json"

DOMAINS = [
    ("A01_HouseholdCleaning", "Household cleaning, dusting (high/low/sweeping/circular), vacuuming (push-pull/wand/under-furniture), mopping, sweeping, dishwashing, laundry, bedmaking, surface scrubbing", "ALL"),
    ("A02_CookingNutrition", "Food preparation, chopping, peeling, stirring, kneading, pouring liquids, carrying pots/trays, baking, eating, drinking, unpacking deliveries", "ALL"),
    ("A03_HygieneGrooming", "Showering and surfactant washing, toothbrushing, face washing, hair brushing/combing/backcombing/braiding/blow-drying, skincare/lotion, shaving/IPL epilation, nail trimming, dressing and undressing", "ALL"),
    ("A04_EliminationMenstrualCare", "Urination and defecation postures (standing/seated/squatting), handwashing, sanitary pad/liner/tampon/cup application and replacement (respecting ExcretionPolicy and BS_EDITION)", "ALL"),
    ("A05_SleepAndRest", "Supine/prone/lateral/fetal sleep, nocturnal turning, morning full-body stretching, napping, seated lounging, reading in bed", "ALL"),
    ("A06_DeskCognitiveWork", "Keyboard typing, mouse manipulation, standing-desk posture shifts, handwriting, smartphone/tablet posture, video calls, ergonomic micro-breaks", "ALL"),
    ("A07_IndustrialManualLabor", "Factory conveyor box turning/twisting, floor-to-waist crate lifting, overhead assembly, pallet stacking, wrenching/torquing, pushing carts (Section 3.5 ergonomic disc wear)", "ALL"),
    ("A08_OutdoorErrandsLocomotion", "Level walking, brisk walking, stair climbing/descending, carrying grocery bags, gardening/weeding, snow shoveling, umbrella/cold-weather gait", "ALL"),
    ("A09_SportsDanceAthletics", "Jogging/sprinting, barbell/bodyweight squats, deadlifts, yoga/flexibility poses, solo and club dancing, swimming strokes, zero-G spaceflight resistive exercise", "ALL"),
    ("A10_SocialClinicalMotor", "Conversational hand gestures, handshakes, hugging, dancing with partner, clinical palpation/examination, surgical instrument handling", "ALL"),
    ("A11_HealthMedicalSelfCare", "Applying wound dressings/ointments, stretching sore muscles, coughing/sneezing/nose-blowing, taking oral medication, resting during fever/illness, self-massage", "ALL"),
    ("A12_PrivateAutonomicRegulation", "Strictly clinical biomechanical parameterization of private adult (18-95) intimate/autonomic self-regulation and partnered contact (BS_EDITION=FULL only): posture, rhythmic contact frequency/amplitude/pressure profiles, pelvic floor contraction, vasocongestion/lubrication feedback, resolution phase — strictly scientific anatomical language", "FULL"),
]

STATIC_PREFIX = (
    "You are a biomechanics & behavioral-simulation architect for Body Simulator "
    "(AGPL-3.0-only adult human simulator, strictly ages 18-95, NO pediatric actions). "
    "STRICT RULES:\n"
    "1. Generate 15 to 20 rich, physically distinct biomechanical action templates for the assigned domain.\n"
    "2. Use strictly scientific, anatomical, and ergonomic English (100% Latin ASCII letters A-Z, a-z, digits, punctuation; NO Cyrillic, NO Greek letters, NO emojis).\n"
    "3. Each action must include combinatorial motor variants (postures, laterality, kinematic_styles) so the runtime motor grammar multiplies 15-20 templates into hundreds of physical movement realizations.\n"
    "4. Provide realistic physiological values: metabolic_met (0.9 to 14.0), cadence_hz_min/max, force_n_min/max, duration_min_range, primary_muscles, ergonomic_risk_joints, required_affordances, circadian_peak_hours, weekend_weight_multiplier (e.g. 1.8 for weekend cleaning), privacy_required (bool), and edition_gate ('ALL' or 'FULL').\n"
    "5. Call the finish tool with strictly valid JSON matching the schema.\n\n"
)

DOMAIN_SCHEMA = {
    "type": "object",
    "properties": {
        "domain_id": {"type": "string"},
        "domain_name": {"type": "string"},
        "actions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "action_id": {"type": "string"},
                    "name": {"type": "string"},
                    "category": {"type": "string"},
                    "edition_gate": {"type": "string", "enum": ["ALL", "FULL"]},
                    "privacy_required": {"type": "boolean"},
                    "postures": {"type": "array", "items": {"type": "string"}},
                    "laterality_modes": {"type": "array", "items": {"type": "string"}},
                    "kinematic_styles": {"type": "array", "items": {"type": "string"}},
                    "cadence_hz_range": {"type": "array", "items": {"type": "number"}},
                    "force_n_range": {"type": "array", "items": {"type": "number"}},
                    "duration_minutes_range": {"type": "array", "items": {"type": "number"}},
                    "metabolic_met": {"type": "number"},
                    "primary_muscles": {"type": "array", "items": {"type": "string"}},
                    "ergonomic_risk_joints": {"type": "array", "items": {"type": "string"}},
                    "required_affordances": {"type": "array", "items": {"type": "string"}},
                    "circadian_peak_hours": {"type": "array", "items": {"type": "integer"}},
                    "weekend_weight_multiplier": {"type": "number"},
                    "habit_trait_drivers": {"type": "array", "items": {"type": "string"}},
                },
                "required": [
                    "action_id", "name", "category", "edition_gate", "privacy_required",
                    "postures", "laterality_modes", "kinematic_styles",
                    "cadence_hz_range", "force_n_range", "duration_minutes_range",
                    "metabolic_met", "primary_muscles", "ergonomic_risk_joints",
                    "required_affordances", "circadian_peak_hours", "weekend_weight_multiplier",
                    "habit_trait_drivers",
                ],
            },
        },
    },
    "required": ["domain_id", "domain_name", "actions"],
}


def sanitize_ascii(obj):
    if isinstance(obj, str):
        norm = unicodedata.normalize("NFKD", obj)
        return "".join(ch for ch in norm if ord(ch) < 128)
    if isinstance(obj, list):
        return [sanitize_ascii(x) for x in obj]
    if isinstance(obj, dict):
        return {k: sanitize_ascii(v) for k, v in obj.items()}
    return obj


def build_prompt(dom_id: str, desc: str, default_gate: str) -> str:
    return (
        STATIC_PREFIX
        + f"ASSIGNED DOMAIN: {dom_id}\n"
        + f"SCOPE: {desc}\n"
        + f"DEFAULT EDITION GATE: {default_gate} (set 'FULL' for any pelvic/intimate action, 'ALL' otherwise).\n"
        + "Synthesize 16-20 richly parameterized biomechanical action templates now."
    )


all_domains = []
total_actions = 0
total_combinatorial_variants = 0

# Run in 2 waves of 6 parallel KoiCompute workers (optimal throughput without rate limits)
for wave_idx in range(0, len(DOMAINS), 6):
    batch = DOMAINS[wave_idx : wave_idx + 6]
    phase(f"Synthesize Action Ontology Wave {wave_idx // 6 + 1} ({len(batch)} domains)")
    wave_out = await parallel(
        batch,
        lambda item: agent(
            build_prompt(item[0], item[1], item[2]),
            schema=DOMAIN_SCHEMA,
            role=f"Ontology {item[0]}",
            model="flash",
        ),
    )

    for (dom_id, _, default_gate), out_obj in zip(batch, wave_out):
        if not isinstance(out_obj, dict):
            log(f"WARN: {dom_id} returned non-dict output")
            continue
        cleaned = sanitize_ascii(out_obj)
        cleaned["domain_id"] = dom_id
        for act in cleaned.get("actions", []):
            if default_gate == "FULL":
                act["edition_gate"] = "FULL"
                act["privacy_required"] = True
            total_actions += 1
            n_comb = (
                max(1, len(act.get("postures") or []))
                * max(1, len(act.get("laterality_modes") or []))
                * max(1, len(act.get("kinematic_styles") or []))
            )
            total_combinatorial_variants += n_comb
        all_domains.append(cleaned)

payload = {
    "schema_version": "1.0.0",
    "age_scope": "adult_only_18_to_95",
    "scheduler_architecture": {
        "mode": "hierarchical_utility_boltzmann",
        "supports_dynamic_reconfiguration": True,
        "supports_procedural_randomization": True,
        "supports_runtime_regeneration": True,
        "factors": [
            "circadian_hour_prior",
            "day_of_week_multiplier",
            "individual_habit_traits",
            "homeostatic_drives",
            "hormonal_cycle_modulation",
            "privacy_and_environment_context",
            "pain_compliance_inhibition",
        ],
    },
    "summary": {
        "domains_count": len(all_domains),
        "base_action_templates": total_actions,
        "combinatorial_motor_variants": total_combinatorial_variants,
    },
    "domains": all_domains,
}

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
log(
    f"Action ontology complete: {len(all_domains)} domains, "
    f"{total_actions} templates -> {total_combinatorial_variants} combinatorial motor variants."
)
print(json.dumps(payload["summary"], indent=2))
