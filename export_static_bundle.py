"""Export precomputed scikit-learn artifacts & 12 claim payloads for GitHub Pages (index.html)."""

from __future__ import annotations

import json
from pathlib import Path

from claims_engine import (
    ClaimsAIEngine,
    POLICY_CLAUSES,
    compute_gradient_descent_demo,
    parse_uploaded_claim,
)

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_DIR = BASE_DIR / "sample_data"
PARTICIPANT_DIR = BASE_DIR / "participant_sample_claims"

PRESET_ORDER = [
    ("dengue_fp", "1. Dengue + Diabetes (PED False Positive)", SAMPLE_DIR / "claim_01_dengue_ped_false_positive.txt"),
    ("cardiac_hitl", "2. Cardiac PTCA Rs 5.4L (IRDAI >5L + Room Cap)", SAMPLE_DIR / "claim_02_cardiac_ptca_5_4L.json"),
    ("hinglish_fraud", "3. Nashik Knee Pain (Hinglish + Upcoding)", SAMPLE_DIR / "claim_03_hinglish_ortho_upcoding.txt"),
    ("year1_ped", "4. Year-1 DKA (Genuine PED Exclusion)", SAMPLE_DIR / "claim_04_year1_ped_exclusion.txt"),
    ("split_billing", "5. Nagpur Split Billing (4 Claims in 90d)", SAMPLE_DIR / "claim_05_temporal_split_billing.json"),
    ("missing_docs", "6. Missing Angio CD & Stent Sticker", SAMPLE_DIR / "claim_06_missing_stent_docs.txt"),
    ("p_ectopic", "7. [Participant] Ectopic Emergency vs Maternity Wait", PARTICIPANT_DIR / "p01_ectopic_emergency_vs_maternity.json"),
    ("p_ayush", "8. [Participant] NABH AYUSH Inpatient Stay", PARTICIPANT_DIR / "p02_ayush_panchakarma_kottakkal.txt"),
    ("p_alcohol", "9. [Participant] Hinglish Trauma + Negated Alcohol", PARTICIPANT_DIR / "p03_hinglish_trauma_alcohol_negation.txt"),
    ("p_oncology", "10. [High Complexity] Daycare Oncology Rs 6.2L (LSTM False Alarm)", PARTICIPANT_DIR / "p04_oncology_immunotherapy_daycare_6_2L.json"),
    ("p_consumables", "11. [Extreme Complexity] AI-Synthesised Deepfake Note (All AI Blind Spot)", PARTICIPANT_DIR / "p05_consumables_padding_upcoded_mesh.txt"),
    ("p_cataract", "12. [Extreme Complexity] Conflicting Clauses: Cataract vs Vitrectomy", PARTICIPANT_DIR / "p06_cataract_sublimit_40k.json"),
]


def main() -> None:
    eng = ClaimsAIEngine()
    presets_out = []

    svm_surface_shared = None
    for key, title, path in PRESET_ORDER:
        raw_text = path.read_text(encoding="utf-8")
        claim = parse_uploaded_claim(path.name, raw_text)
        res = eng.evaluate_single_claim(claim)
        gt = eng.get_ground_truth(claim)
        brief = eng.get_case_brief(claim)
        ov = eng.get_executive_overview_lines(claim, res)
        rule_trace = eng.get_rule_trace(claim)
        ml = eng.get_classical_ml_deep_dive(claim)
        dl = eng.get_deep_learning_deep_dive(claim)
        genai = eng.get_genai_hallucination_comparison(claim)
        nlp6 = eng.get_nlp_6_generations(claim)

        if svm_surface_shared is None:
            svm_surface_shared = {
                "x_pct": ml["svm_surface"]["x_pct"],
                "y_room_pct": ml["svm_surface"]["y_room_pct"],
                "z_risk": ml["svm_surface"]["z_risk"],
                "sample_clean_x": ml["svm_surface"]["sample_clean_x"],
                "sample_clean_y": ml["svm_surface"]["sample_clean_y"],
                "sample_risk_x": ml["svm_surface"]["sample_risk_x"],
                "sample_risk_y": ml["svm_surface"]["sample_risk_y"],
            }

        ml_clean = {k: v for k, v in ml.items() if k != "svm_surface"}
        ml_clean["claim_x"] = ml["svm_surface"]["claim_x"]
        ml_clean["claim_y"] = ml["svm_surface"]["claim_y"]
        ml_clean["claim_prior"] = ml["svm_surface"]["claim_prior"]

        ov_clean = []
        for item in ov:
            r = item["res"]
            ov_clean.append(
                {
                    "era_id": item["era_id"],
                    "step": item["step"],
                    "title": item["title"],
                    "decision": r.decision,
                    "confidence": round(r.confidence * 100, 1),
                    "estimated_tat": r.estimated_tat,
                    "what_it_saw": item["what_it_saw"],
                    "impact": item["impact"],
                    "payout_label": item["payout_label"],
                    "error_eval": item["error_eval"],
                }
            )

        presets_out.append(
            {
                "key": key,
                "title": title,
                "filename": path.name,
                "claim": {
                    "claim_id": claim.claim_id,
                    "patient_name": claim.patient_name,
                    "patient_age": claim.patient_age,
                    "gender": claim.gender,
                    "hospital_name": claim.hospital_name,
                    "sum_insured_inr": claim.sum_insured_inr,
                    "policy_tenure_years": claim.policy_tenure_years,
                    "claimed_amount_inr": claim.claimed_amount_inr,
                    "room_rent_per_day": claim.room_rent_per_day,
                    "room_limit_per_day": claim.room_limit_per_day,
                    "length_of_stay": claim.length_of_stay,
                    "prior_claims_90d": claim.prior_claims_90d,
                    "icd_code_submitted": claim.icd_code_submitted,
                    "clinical_notes": claim.clinical_notes,
                    "missing_fields_count": claim.missing_fields_count,
                    "bill_tamper_score": claim.bill_tamper_score,
                    "expected_outcome": "",
                },
                "brief": brief,
                "gt": gt,
                "overview": ov_clean,
                "rule_trace": rule_trace,
                "ml": ml_clean,
                "dl": dl,
                "genai": genai,
                "nlp6": nlp6,
            }
        )

    gd_steps = {}
    for ep in range(26):
        gd = compute_gradient_descent_demo(ep)
        gd_steps[str(ep)] = {
            "x_clean_x": [round(float(v) * 100, 2) for v in gd["x_clean"][:, 0]],
            "x_clean_y": [round(float(v), 2) for v in gd["x_clean"][:, 1]],
            "x_risk_x": [round(float(v) * 100, 2) for v in gd["x_risk"][:, 0]],
            "x_risk_y": [round(float(v), 2) for v in gd["x_risk"][:, 1]],
            "x0_line": [round(float(v) * 100, 2) for v in gd["x0_line"]],
            "x1_line": [round(float(v), 2) for v in gd["x1_line"]],
            "accuracy": gd["accuracy"],
            "loss": gd["loss"],
        }

    bundle = {
        "presets": presets_out,
        "svm_surface_shared": svm_surface_shared,
        "gd_steps": gd_steps,
        "policy_clauses": POLICY_CLAUSES,
    }
    out_path = BASE_DIR / "static_bundle.json"
    out_path.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    print(f"Exported {len(presets_out)} presets to {out_path} ({out_path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
