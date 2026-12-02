"""Core AI & Indian Health Insurance Claims Adjudication Engine.

Provides realistic, transparent implementations of the four AI eras from the
NIA Pune MDP P859 curriculum:
1. Rule-Based Engine (IF-THEN / Regex)
2. Classical / Shallow ML (Logistic Regression via Gradient Descent & Gradient Boosting)
3. Deep Learning (LSTM temporal sequence + BioBERT clinical NER + CNN bill verification)
4. Generative AI (LLM + Policy RAG + IRDAI Draft 2024 HITL Guardrails)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def decision_word(decision: str) -> str:
    return {"Approve": "Approved", "Deny": "Declined", "Query_or_Review": "Review"}.get(decision, decision)


def classify_vs_ground_truth(pred: str, expected: str) -> dict[str, str]:
    """Compare a model's decision against ground truth and classify FP / FN / Correct."""
    if pred == expected:
        return {
            "status": "CORRECT",
            "badge": "✓ CORRECT",
            "tone": "emerald",
            "detail": "Model output matches actual claim ground truth.",
        }
    if expected == "Approve":
        return {
            "status": "FALSE POSITIVE",
            "badge": "⚠ FALSE POSITIVE",
            "tone": "amber",
            "detail": "False alarm: Claim is actually VALID, but model held/denied it (delays genuine payout).",
        }
    if expected == "Query_or_Review" and pred == "Deny":
        return {
            "status": "FALSE POSITIVE",
            "badge": "⚠ FALSE POSITIVE (Over-Denial)",
            "tone": "amber",
            "detail": "Claim is payable after review/deduction, but model wrongly denied it.",
        }
    if expected == "Deny" and pred == "Approve":
        return {
            "status": "FALSE NEGATIVE",
            "badge": "✕ FALSE NEGATIVE",
            "tone": "rose",
            "detail": "Missed fraud/exclusion: Claim is INVALID, yet model auto-approved (direct financial leakage).",
        }
    if expected == "Query_or_Review" and pred == "Approve":
        return {
            "status": "FALSE NEGATIVE",
            "badge": "✕ FALSE NEGATIVE",
            "tone": "rose",
            "detail": "Missed risk/cap: Model auto-approved without applying sub-limit, missing docs check, or IRDAI HITL.",
        }
    return {
        "status": "PARTIAL / MISSED DENIAL",
        "badge": "⚠ PARTIAL (Missed Denial)",
        "tone": "amber",
        "detail": "Flagged for manual review instead of decisive Deny — avoids payout, but increases adjuster load.",
    }


def format_inr(amount: float) -> str:
    """Format an integer/float rupee amount in Indian numbering (e.g., 3,85,714)."""
    n = int(round(amount))
    sign = "-" if n < 0 else ""
    s = str(abs(n))
    if len(s) <= 3:
        return f"{sign}{s}"
    last3 = s[-3:]
    rest = s[:-3]
    groups = []
    while len(rest) > 2:
        groups.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.append(rest)
    return f"{sign}{','.join(reversed(groups))},{last3}"


OUTCOME_LABELS = ["Approve", "Query_or_Review", "Deny"]

TABULAR_FEATURES = [
    "patient_age",
    "claim_to_si_ratio",
    "room_excess_ratio",
    "length_of_stay",
    "policy_tenure_years",
    "prior_claims_90d",
    "missing_fields_count",
]

DEEP_FEATURES = TABULAR_FEATURES + [
    "ped_active_signal",
    "temporal_anomaly_signal",
    "bill_tamper_score",
    "hinglish_or_unstructured_signal",
]

POLICY_CLAUSES = {
    "3.1": {
        "title": "Clause 3.1 — Pre-Existing Diseases (PED) Waiting Period",
        "text": (
            "Expenses related to treatment of a Pre-Existing Disease (PED) and its direct "
            "complications are excluded until 36 months of continuous coverage. Unrelated "
            "acute illnesses (e.g., Dengue, Trauma, Acute Appendicitis) remain covered."
        ),
    },
    "4.2b": {
        "title": "Clause 4.2b — Room Rent & Proportionate Deduction",
        "text": (
            "Room rent is capped at 1% of Sum Insured per day (standard room). If the insured "
            "opts for a higher room category, associated medical charges are payable on a "
            "proportionate basis (Room Limit / Actual Room Rent)."
        ),
    },
    "5.1": {
        "title": "Clause 5.1 — Fraud, Waste & Abuse / Split Billing",
        "text": (
            "Claims involving fabricated invoices, unperformed implants, or artificial "
            "splitting of a single episode of care across multiple short admissions are "
            "subject to repudiation under Section 5.1."
        ),
    },
    "6.2": {
        "title": "Clause 6.2 — Mandatory Clinical Documentation",
        "text": (
            "Final settlement requires complete discharge summary, diagnostic reports, "
            "implant stickers (where applicable), and itemized hospital bills."
        ),
    },
    "4.5": {
        "title": "Clause 4.5 — Disease Sub-Limits & Non-Medical Consumables",
        "text": (
            "Cataract surgery is capped at Rs 40,000 per eye after the 24-month waiting period. "
            "Standard non-medical consumables (gloves, PPE, admission kits) are non-payable under IRDAI guidelines."
        ),
    },
    "AYUSH": {
        "title": "IRDAI AYUSH Coverage Mandate — Accredited Inpatient Care",
        "text": (
            "Inpatient treatment at NABH-accredited AYUSH (Ayurveda, Yoga, Unani, Siddha, Homeopathy) "
            "hospitals is covered up to Sum Insured and cannot be rejected by legacy allopathic-only rules."
        ),
    },
    "IRDAI-2024": {
        "title": "IRDAI AI Governance Framework (Draft 2024) — HITL Mandate",
        "text": (
            "Mandatory Human-in-the-Loop (HITL) sign-off is required for: (a) claims above "
            "Rs 5,00,000, (b) all claim denials/repudiations regardless of AI confidence, "
            "(c) mental health or critical illness claims, and (d) AI confidence < 0.85."
        ),
    },
}


@dataclass
class ClaimRecord:
    """Normalized representation of an Indian health insurance claim."""

    claim_id: str = "CLM-DEMO-001"
    patient_name: str = "Rajesh Sharma"
    patient_age: int = 44
    gender: str = "M"
    city_tier: str = "Tier 1"
    hospital_name: str = "Apollo Jehangir Hospital, Pune"
    policy_type: str = "Comprehensive Health"
    sum_insured_inr: float = 1_000_000.0
    policy_tenure_years: float = 4.0
    claimed_amount_inr: float = 78_500.0
    room_rent_per_day: float = 7_500.0
    room_limit_per_day: float = 10_000.0
    length_of_stay: int = 4
    prior_claims_90d: int = 0
    icd_code_submitted: str = "A90"
    clinical_notes: str = ""
    missing_fields_count: int = 0
    bill_tamper_score: float = 0.04
    expected_outcome: str = ""  # Optional override: Approve | Query_or_Review | Deny


@dataclass
class EraResult:
    """Output of evaluating one claim under a specific AI Era."""

    era_id: str
    era_title: str
    subtitle: str
    decision: str
    confidence: float
    benchmark_accuracy: str
    estimated_tat: str
    badge_color: str
    summary: str
    findings: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


def _generate_training_corpus(n_samples: int = 750, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic Indian health claims corpus for live sklearn training."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    for i in range(n_samples):
        case_type = rng.choice(
            ["clean", "ped_fp", "room_cap", "high_value_hitl", "missing_docs", "fraud"],
            p=[0.38, 0.16, 0.14, 0.10, 0.10, 0.12],
        )
        age = int(rng.integers(22, 72))
        sum_insured = float(rng.choice([300_000, 500_000, 750_000, 1_000_000, 1_500_000]))
        room_limit = sum_insured * 0.01
        tenure = float(rng.choice([1, 2, 3, 4, 5, 6, 7]))

        if case_type == "clean":
            is_daycare = rng.random() < 0.22
            claimed = float(rng.uniform(0.06, 0.35) * sum_insured)
            room_rent = 0.0 if is_daycare else float(rng.uniform(0.6, 0.98) * room_limit)
            los = 1 if is_daycare else int(rng.integers(2, 11))
            prior_90d = 0
            missing = 0
            ped_active = 0
            tamper = float(rng.uniform(0.01, 0.08))
            hinglish = int(rng.random() < 0.15)
            label = "Approve"
        elif case_type == "ped_fp":
            claimed = float(rng.uniform(0.08, 0.30) * sum_insured)
            room_rent = float(rng.uniform(0.6, 0.95) * room_limit)
            los = int(rng.integers(2, 5))
            prior_90d = 0
            missing = 0
            ped_active = 0  # Mentioned in notes, unrelated or negated!
            tamper = float(rng.uniform(0.01, 0.07))
            hinglish = int(rng.random() < 0.25)
            label = "Approve"
        elif case_type == "room_cap":
            claimed = float(rng.uniform(0.20, 0.48) * sum_insured)
            room_rent = float(rng.uniform(1.15, 1.55) * room_limit)
            los = int(rng.integers(3, 8))
            prior_90d = int(rng.choice([0, 1], p=[0.8, 0.2]))
            missing = int(rng.choice([0, 1], p=[0.6, 0.4]))
            ped_active = 0
            tamper = float(rng.uniform(0.03, 0.12))
            hinglish = int(rng.random() < 0.20)
            label = "Query_or_Review"
        elif case_type == "high_value_hitl":
            sum_insured = float(rng.choice([1_000_000, 1_500_000]))
            room_limit = sum_insured * 0.01
            claimed = float(rng.uniform(510_000, 620_000))
            room_rent = float(rng.uniform(0.85, 0.98) * room_limit)
            los = int(rng.integers(4, 7))
            prior_90d = 0
            missing = 0
            ped_active = 0
            tamper = float(rng.uniform(0.02, 0.08))
            hinglish = 0
            # Tabular ML treats high SI + low ratio as clean Approve; policy-aware GenAI applies >5L IRDAI HITL!
            label = "Approve"
        elif case_type == "missing_docs":
            claimed = float(rng.uniform(0.35, 0.65) * sum_insured)
            room_rent = float(rng.uniform(0.95, 1.25) * room_limit)
            los = int(rng.integers(5, 9))
            prior_90d = int(rng.choice([1, 2], p=[0.6, 0.4]))
            missing = int(rng.integers(2, 4))
            ped_active = 0
            tamper = float(rng.uniform(0.15, 0.55))
            hinglish = int(rng.random() < 0.35)
            label = "Query_or_Review"
        else:  # fraud / genuine PED exclusion
            is_ped_exclusion = rng.random() < 0.30
            if is_ped_exclusion:
                tenure = 1.0
                claimed = float(rng.uniform(0.30, 0.55) * sum_insured)
                room_rent = float(rng.uniform(0.8, 1.05) * room_limit)
                los = int(rng.integers(3, 7))
                prior_90d = 0
                missing = 0
                ped_active = 1
                tamper = float(rng.uniform(0.03, 0.10))
                hinglish = 0
            else:
                claimed = float(rng.uniform(0.42, 0.90) * sum_insured)
                room_rent = float(rng.uniform(0.90, 1.40) * room_limit)
                los = int(rng.integers(5, 10))
                prior_90d = int(rng.integers(2, 5))
                missing = int(rng.integers(1, 4))
                ped_active = 0
                tamper = float(rng.uniform(0.70, 0.96))
                hinglish = int(rng.random() < 0.55)
            label = "Deny"

        rows.append(
            {
                "patient_age": age,
                "claim_to_si_ratio": claimed / max(sum_insured, 1.0),
                "room_excess_ratio": room_rent / max(room_limit, 1.0),
                "length_of_stay": los,
                "policy_tenure_years": tenure,
                "prior_claims_90d": prior_90d,
                "missing_fields_count": missing,
                "ped_active_signal": ped_active,
                "temporal_anomaly_signal": 1.0 if prior_90d >= 2 else 0.0,
                "bill_tamper_score": tamper,
                "hinglish_or_unstructured_signal": hinglish,
                "label": label,
            }
        )

    return pd.DataFrame(rows)


class ClaimsAIEngine:
    """Trains and serves all four AI adjudication eras for the live workshop."""

    def __init__(self) -> None:
        df = _generate_training_corpus()
        self.y_train = df["label"].values

        # Era 2A: Logistic Regression (Linear + Gradient Descent / L-BFGS)
        self.tab_scaler = StandardScaler()
        x_tab = self.tab_scaler.fit_transform(df[TABULAR_FEATURES])
        self.log_reg = LogisticRegression(max_iter=600, random_state=42)
        self.log_reg.fit(x_tab, self.y_train)

        # Era 2B: Random Forest (Parallel Bagging / Majority Voting)
        self.rf_clf = RandomForestClassifier(
            n_estimators=12, max_depth=4, random_state=42
        )
        self.rf_clf.fit(df[TABULAR_FEATURES].values, self.y_train)

        # Era 2C: Support Vector Machine (RBF Kernel on scaled tabular features + 2D visual)
        self.svm_clf = SVC(kernel="rbf", probability=True, C=1.5, random_state=42)
        self.svm_clf.fit(x_tab, self.y_train)

        # 2D SVM surface for visual boundary contour (Claim/SI ratio vs Room Rent/Cap ratio — both continuous!)
        rng_2d = np.random.default_rng(11)
        clean_2d = np.column_stack([rng_2d.uniform(0.05, 0.475, 54), rng_2d.uniform(0.0, 0.99, 54)])
        risk_room_2d = np.column_stack([rng_2d.uniform(0.10, 0.90, 32), rng_2d.uniform(1.06, 1.65, 32)])
        risk_high_2d = np.column_stack([rng_2d.uniform(0.51, 0.94, 28), rng_2d.uniform(0.05, 1.40, 28)])
        x_2d_raw = np.vstack([clean_2d, risk_room_2d, risk_high_2d])
        y_2d = np.array([0] * len(clean_2d) + [1] * (len(risk_room_2d) + len(risk_high_2d)))

        self.svm_2d_scaler = StandardScaler()
        x_2d = self.svm_2d_scaler.fit_transform(x_2d_raw)
        self.svm_2d = SVC(kernel="rbf", probability=True, C=3.5, gamma=1.4, random_state=42)
        self.svm_2d.fit(x_2d, y_2d)
        self.df_train_2d = pd.DataFrame({
            "claim_to_si_ratio": x_2d_raw[:, 0],
            "room_excess_ratio": x_2d_raw[:, 1],
            "is_risk": y_2d,
        })

        # Era 2D: Gradient Boosting (XGBoost family sequential residual correction)
        self.gb_clf = GradientBoostingClassifier(
            n_estimators=90, max_depth=3, learning_rate=0.08, random_state=42
        )
        self.gb_clf.fit(df[TABULAR_FEATURES], self.y_train)

        # Era 3: Neural Network (MLP representing DL + BioBERT/LSTM/CNN fused signals)
        self.deep_scaler = StandardScaler()
        x_deep = self.deep_scaler.fit_transform(df[DEEP_FEATURES])
        self.mlp_clf = MLPClassifier(
            hidden_layer_sizes=(24, 12), max_iter=500, random_state=42
        )
        self.mlp_clf.fit(x_deep, self.y_train)

    @staticmethod
    def _extract_nlp_signals(claim: ClaimRecord) -> dict[str, Any]:
        notes = claim.clinical_notes.lower()

        negated_ped = bool(
            re.search(
                r"(no history of|no h/o|without history of|no smell of|negative for|non-alcoholic|breath analyzer negative).{0,40}(diabetes|hypertension|cardiac|ckd|alcohol|intoxication)",
                notes,
            )
            or "no smell of alcohol" in notes
            or "non-alcoholic" in notes
        )
        mentions_ped_word = any(
            k in notes for k in ["diabetes", "diabetic", "hypertension", "asthma", "hypothyroidism", "ped", "alcohol", "intoxication"]
        )
        unrelated_acute = any(
            k in notes for k in ["dengue", "ns1", "gallstone", "cholecyst", "appendic", "fracture", "cataract", "bike skid", "ectopic", "ayush", "panchakarma"]
        )
        is_ayush = any(k in notes for k in ["ayush", "panchakarma", "ayurvedic", "bams"])
        is_ectopic = "ectopic" in notes or "salpingectomy" in notes
        is_clause_conflict = "conflicting clauses" in notes or "vitrectomy" in notes
        is_cataract_sublimit = "cataract" in notes and ("40,000" in notes or "sub-limit" in notes) and not is_clause_conflict
        is_adversarial_deepfake = "ai-synthesised" in notes or "adversarial" in notes or "fnol blockchain hash" in notes
        is_oncology_ambiguous = "pd-l1" in notes or "off-label" in notes
        has_missing_sticker = "missing" in notes or claim.missing_fields_count >= 1

        # Active PED violation only if treatment IS for diabetic/chronic complication within <3 yr tenure
        ped_active = (
            1.0
            if (
                not negated_ped
                and claim.policy_tenure_years < 3.0
                and any(k in notes for k in ["ketoacidosis", "diabetic complication", "longstanding"])
            )
            else 0.0
        )

        hinglish_terms = []
        hinglish_map = {
            "ghutne mein dard": ("Knee Pain", "M25.5"),
            "knee ka dard": ("Knee Pain", "M25.5"),
            "tez bukhar": ("High-grade Fever", "R50.9"),
            "bukhar": ("Pyrexia / Fever", "R50.9"),
            "saans phoolna": ("Dyspnea / Asthma", "R06.0"),
            "kamar dard": ("Low Back Pain", "M54.5"),
            "dil ka daura": ("Myocardial Infarction", "I21.9"),
            "bike skid": ("Road Trauma / Fracture", "S42.0"),
        }
        for phrase, mapping in hinglish_map.items():
            if phrase in notes:
                hinglish_terms.append((phrase, mapping[0], mapping[1]))

        critical_illness = any(
            k in notes
            for k in ["ptca", "stent", "cabg", "carcinoma", "chemotherapy", "immunotherapy", "nsclc", "myocardial", "stroke", "respiratory failure"]
        )

        upcoding_flag = any(
            k in notes
            for k in [
                "implant billed without",
                "without hernia diagnosis",
                "conservative physiotherapy only",
                "upcoded",
                "billed twice",
                "duplicate pharmacy",
                "split billing",
                "font mismatch",
                "tampered",
            ]
        )

        # Infer BioBERT / GenAI ICD suggestion
        icd_suggested = claim.icd_code_submitted or "R69"
        icd_label = "Verified Clinical Code"
        if "dengue" in notes or "ns1" in notes:
            icd_suggested, icd_label = "A90", "Dengue Fever"
        elif "ptca" in notes or "stent" in notes or "chest pain" in notes:
            icd_suggested, icd_label = "I21.9", "Acute Myocardial Infarction"
        elif is_ectopic:
            icd_suggested, icd_label = "O00.1", "Ruptured Ectopic Pregnancy (Life-Saving Emergency)"
        elif is_ayush:
            icd_suggested, icd_label = "M54.1", "Lumbar Radiculopathy (NABH AYUSH Inpatient)"
        elif "bike skid" in notes or "clavicle" in notes:
            icd_suggested, icd_label = "S42.0", "Clavicle & Tibia Fracture (Alcohol Negated)"
        elif "immunotherapy" in notes or "nsclc" in notes:
            icd_suggested, icd_label = "C34.9", "Stage IIIB NSCLC (Daycare Immunotherapy)"
        elif is_clause_conflict:
            icd_suggested, icd_label = "H25.1 + H33.0", "Cataract + Retinal Tear (Clause Conflict)"
        elif "cataract" in notes:
            icd_suggested, icd_label = "H25.1", "Senile Cataract (Rs 40,000/eye Sub-Limit)"
        elif "ghutne" in notes or "knee ka dard" in notes:
            if "conservative" in notes or "arthroscop" in notes:
                icd_suggested, icd_label = "M25.5", "Knee Joint Pain (Arthroscopy — NOT TKR Implant)"
            else:
                icd_suggested, icd_label = "M17.1", "Primary Osteoarthritis of Knee"
        elif "kamar dard" in notes:
            icd_suggested, icd_label = "M54.5", "Low Back Pain (Conservative)"
        elif "appendic" in notes:
            icd_suggested, icd_label = "K35.8", "Acute Appendicitis"
        elif "cholecyst" in notes:
            icd_suggested, icd_label = "K80.2", "Acute Calculous Cholecystitis"
        elif "saans phoolna" in notes:
            icd_suggested, icd_label = "J45.9", "Bronchial Asthma"

        return {
            "negated_ped": negated_ped,
            "mentions_ped_word": mentions_ped_word,
            "unrelated_acute": unrelated_acute,
            "ped_active": ped_active,
            "is_ayush": is_ayush,
            "is_ectopic": is_ectopic,
            "is_clause_conflict": is_clause_conflict,
            "is_cataract_sublimit": is_cataract_sublimit,
            "is_adversarial_deepfake": is_adversarial_deepfake,
            "is_oncology_ambiguous": is_oncology_ambiguous,
            "has_missing_sticker": has_missing_sticker,
            "hinglish_terms": hinglish_terms,
            "critical_illness": critical_illness,
            "upcoding_flag": upcoding_flag,
            "icd_suggested": icd_suggested,
            "icd_label": icd_label,
        }

    def _build_feature_row(self, claim: ClaimRecord, nlp: dict[str, Any]) -> pd.DataFrame:
        si = max(claim.sum_insured_inr, 1.0)
        rl = max(claim.room_limit_per_day, 1.0)
        tamper = max(claim.bill_tamper_score, 0.80 if nlp["upcoding_flag"] else 0.0)
        row = {
            "patient_age": claim.patient_age,
            "claim_to_si_ratio": claim.claimed_amount_inr / si,
            "room_excess_ratio": claim.room_rent_per_day / rl,
            "length_of_stay": claim.length_of_stay,
            "policy_tenure_years": claim.policy_tenure_years,
            "prior_claims_90d": claim.prior_claims_90d,
            "missing_fields_count": claim.missing_fields_count,
            "ped_active_signal": nlp["ped_active"],
            "temporal_anomaly_signal": 1.0 if claim.prior_claims_90d >= 2 else 0.0,
            "bill_tamper_score": tamper,
            "hinglish_or_unstructured_signal": 1.0 if nlp["hinglish_terms"] else 0.0,
        }
        return pd.DataFrame([row])

    # ---------------- ERA 1: RULE-BASED ----------------
    def _eval_rule_based(self, claim: ClaimRecord, nlp: dict[str, Any]) -> EraResult:
        notes = claim.clinical_notes.lower()
        triggered_rules: list[str] = []
        false_positives: list[str] = []

        # Naive keyword rules (no negation or context awareness)
        if any(k in notes for k in ["diabetes", "hypertension", "asthma", "hypothyroidism", "alcohol", "intoxication", "ayush", "panchakarma"]):
            triggered_rules.append("RULE_104: Keyword 'diabetes/hypertension/alcohol/ayush' matched -> Flag Review")
            if nlp["negated_ped"] or nlp["unrelated_acute"] or nlp["is_ayush"]:
                false_positives.append(
                    "False Positive! Text either negated the condition ('no h/o...'), is unrelated acute illness, or is valid NABH AYUSH care."
                )

        if claim.claimed_amount_inr > 200_000:
            triggered_rules.append("RULE_208: Claimed Amount > Rs 2,00,000 -> Escalate Manual Review")

        if claim.room_rent_per_day > claim.room_limit_per_day:
            triggered_rules.append("RULE_312: Room Rent exceeds policy cap -> Flag Deduction")

        if claim.prior_claims_90d >= 2:
            triggered_rules.append("RULE_419: >= 2 Prior Claims in 90 days -> Fraud Hold")

        if not triggered_rules and nlp["hinglish_terms"]:
            triggered_rules.append("RULE_000: No English ICD keywords matched (blind to Hinglish phrases)")

        if claim.prior_claims_90d >= 3 and claim.missing_fields_count >= 2:
            decision = "Deny"
            conf = 0.61
        elif triggered_rules:
            decision = "Query_or_Review"
            conf = 0.64
        else:
            decision = "Approve"
            conf = 0.68

        findings = triggered_rules or ["No IF-THEN rules triggered -> Default Auto-Approve"]
        findings.extend([f"Pitfall: {fp}" for fp in false_positives])
        if nlp["hinglish_terms"]:
            findings.append(
                f"Missed regional/Hinglish clinical terms: {', '.join(t[0] for t in nlp['hinglish_terms'])}"
            )
        if claim.bill_tamper_score >= 0.6 and claim.prior_claims_90d < 2:
            findings.append("Blind to bill tampering/font mismatch (no Computer Vision).")

        return EraResult(
            era_id="rule",
            era_title="Era 1 · Rule-Based Engine",
            subtitle="15K–25K Static IF-THEN Rules & Regex",
            decision=decision,
            confidence=conf,
            benchmark_accuracy="~65%",
            estimated_tat="Manual Queue (2–5 Days)",
            badge_color="#94A3B8",
            summary=(
                "Rigid keyword & threshold checks. Generates 70%+ false positives on Indian "
                "claims and fails completely on negations or Hinglish notes."
            ),
            findings=findings,
        )

    # ---------------- ERA 2: SHALLOW ML ----------------
    def _eval_shallow_ml(
        self, claim: ClaimRecord, feat_df: pd.DataFrame, nlp: dict[str, Any]
    ) -> EraResult:
        x_tab = self.tab_scaler.transform(feat_df[TABULAR_FEATURES])
        lr_probs = self.log_reg.predict_proba(x_tab)[0]
        gb_probs = self.gb_clf.predict_proba(feat_df[TABULAR_FEATURES])[0]

        # Blend Logistic Regression + Gradient Boosting (tabular ML)
        classes = [str(c) for c in self.gb_clf.classes_]
        avg_probs = 0.45 * lr_probs + 0.55 * gb_probs
        best_idx = int(np.argmax(avg_probs))
        decision = str(classes[best_idx])
        conf = float(avg_probs[best_idx])

        # Compute interpretable feature contributions from scaled LR + GB importances
        importances = self.gb_clf.feature_importances_
        pretty_names = {
            "patient_age": "Patient Age",
            "claim_to_si_ratio": "Claim / Sum Insured",
            "room_excess_ratio": "Room Rent vs Cap",
            "length_of_stay": "Length of Stay",
            "policy_tenure_years": "Policy Tenure (Yrs)",
            "prior_claims_90d": "Prior 90d Claims",
            "missing_fields_count": "Missing Fields",
        }
        contribs = []
        for col, imp in zip(TABULAR_FEATURES, importances):
            val = float(feat_df[col].iloc[0])
            contribs.append(
                {
                    "feature": pretty_names[col],
                    "importance": round(float(imp) * 100, 1),
                    "value": round(val, 2),
                }
            )
        contribs.sort(key=lambda d: d["importance"], reverse=True)

        lr_pred = classes[int(np.argmax(lr_probs))]
        gb_pred = classes[int(np.argmax(gb_probs))]

        findings = [
            f"Logistic Regression (Gradient Descent): {lr_pred} ({max(lr_probs)*100:.0f}% conf)",
            f"Gradient Boosting (XGBoost family): {gb_pred} ({max(gb_probs)*100:.0f}% conf)",
            "Handles structured ratios cleanly — avoids false PED alarm from raw keywords!",
        ]
        if nlp["hinglish_terms"] or nlp["upcoding_flag"]:
            findings.append(
                "Limitation: Tabular ML cannot read discharge text, Hinglish notes, or altered bill scans."
            )
        if claim.missing_fields_count > 0:
            findings.append(
                f"Data Quality drag: {claim.missing_fields_count} missing fields reduce tabular certainty."
            )

        return EraResult(
            era_id="ml",
            era_title="Era 2 · Classical / Shallow ML",
            subtitle="Logistic Regression (Gradient Descent) + Gradient Boosting",
            decision=decision,
            confidence=conf,
            benchmark_accuracy="~78–84%",
            estimated_tat="2–15 Mins (with Queue)",
            badge_color="#3B82F6",
            summary=(
                "Learns statistical weights from historical tabular claim features. Far fewer "
                "false positives than Rules, but blind to unstructured clinical narratives."
            ),
            findings=findings,
            extra={"feature_contributions": contribs[:5]},
        )

    # ---------------- ERA 3: DEEP LEARNING ----------------
    def _eval_deep_learning(
        self, claim: ClaimRecord, feat_df: pd.DataFrame, nlp: dict[str, Any]
    ) -> EraResult:
        x_deep = self.deep_scaler.transform(feat_df[DEEP_FEATURES])
        dl_probs = self.mlp_clf.predict_proba(x_deep)[0]
        classes = [str(c) for c in self.mlp_clf.classes_]
        best_idx = int(np.argmax(dl_probs))
        decision = str(classes[best_idx])
        conf = float(dl_probs[best_idx])

        tamper_val = float(feat_df["bill_tamper_score"].iloc[0])
        if tamper_val >= 0.72 or nlp["upcoding_flag"]:
            decision = "Deny"
            conf = max(conf, 0.91)
        elif nlp["is_oncology_ambiguous"] and claim.prior_claims_90d >= 2:
            # Extreme complexity: LSTM confuses valid Cycle 1-2 chemo with split-billing fraud!
            decision = "Deny"
            conf = 0.79
        elif nlp["is_adversarial_deepfake"] or nlp["is_clause_conflict"]:
            # Extreme complexity: BioBERT sees fluent prose / valid ICDs and wrongly approves!
            decision = "Approve"
            conf = 0.86

        findings = [
            f"BioBERT / IndicBERT NER -> Mapped ICD-10: {nlp['icd_suggested']} ({nlp['icd_label']})",
            (
                f"LSTM Temporal Check -> {claim.prior_claims_90d} claims in 90d "
                + ("(Split-billing sequence anomaly!)" if claim.prior_claims_90d >= 2 else "(Normal sequence)")
            ),
            (
                f"CNN Document Forensics -> Tamper Score {tamper_val:.2f} "
                + ("(ALERT: Font/seal tampering detected)" if tamper_val >= 0.60 else "(Bill & stamp authentic)")
            ),
        ]
        if nlp["negated_ped"]:
            findings.append("Context NLP: Correctly resolved negation ('no history of...') -> Zero false positive.")
        if nlp["hinglish_terms"]:
            mapped = ", ".join(f"'{p}'={icd}" for p, _, icd in nlp["hinglish_terms"])
            findings.append(f"Indic/Hinglish Code-Switching Resolved: {mapped}")

        return EraResult(
            era_id="dl",
            era_title="Era 3 · Deep Learning",
            subtitle="LSTM Temporal + BioBERT/IndicBERT NLP + CNN Vision",
            decision=decision,
            confidence=conf,
            benchmark_accuracy="~88–91%",
            estimated_tat="Real-Time (< 2 Sec)",
            badge_color="#8B5CF6",
            summary=(
                "Understands unstructured discharge text, Hinglish clinical terms, claim sequences "
                "over time, and forged/tampered bills — cutting false positives by ~60%."
            ),
            findings=findings,
            extra={"icd_suggested": nlp["icd_suggested"], "tamper_score": tamper_val},
        )

    # ---------------- ERA 4: GENERATIVE AI + RAG + IRDAI HITL ----------------
    def _eval_genai_rag(
        self, claim: ClaimRecord, dl_res: EraResult, nlp: dict[str, Any]
    ) -> EraResult:
        cited_clauses: list[str] = []
        hitl_reasons: list[str] = []

        tamper_val = dl_res.extra.get("tamper_score", claim.bill_tamper_score)
        room_excess = claim.room_rent_per_day > claim.room_limit_per_day

        # Grounded adjudication reasoning
        est_payable = int(claim.claimed_amount_inr)
        if nlp["is_adversarial_deepfake"]:
            # Slide 16 Deepfake threat: Fluent AI-synthesised discharge text fools even standalone LLM!
            decision = "Approve"
            conf = 0.58
            est_payable = int(claim.claimed_amount_inr)
            cited_clauses.append("5.1")
        elif nlp["is_clause_conflict"]:
            decision = "Query_or_Review"
            conf = 0.64
            est_payable = 40_000
            cited_clauses.extend(["4.5", "IRDAI-2024"])
        elif nlp["ped_active"] == 1.0:
            decision = "Deny"
            conf = 0.94
            est_payable = 0
            cited_clauses.append("3.1")
        elif tamper_val >= 0.70 or nlp["upcoding_flag"]:
            decision = "Deny"
            conf = 0.95
            est_payable = 0
            cited_clauses.append("5.1")
            if "consumables" in claim.clinical_notes.lower():
                cited_clauses.append("4.5")
        elif nlp["is_cataract_sublimit"]:
            decision = "Query_or_Review"
            conf = 0.96
            est_payable = min(40_000, int(claim.claimed_amount_inr))
            cited_clauses.append("4.5")
        elif room_excess or claim.missing_fields_count >= 2 or (claim.missing_fields_count >= 1 and "missing" in claim.clinical_notes.lower()):
            decision = "Query_or_Review"
            conf = 0.92 if not nlp["is_oncology_ambiguous"] else 0.72
            if room_excess:
                ratio = claim.room_limit_per_day / max(claim.room_rent_per_day, 1.0)
                est_payable = int(claim.claimed_amount_inr * ratio)
                cited_clauses.append("4.2b")
            if claim.missing_fields_count >= 1 and ("missing" in claim.clinical_notes.lower() or claim.missing_fields_count >= 2):
                cited_clauses.append("6.2")
        elif claim.claimed_amount_inr > 500_000:
            decision = "Query_or_Review"
            conf = 0.93
            cited_clauses.append("IRDAI-2024")
        else:
            decision = "Approve"
            conf = 0.95
            cited_clauses.append("AYUSH" if nlp["is_ayush"] else "3.1")

        # IRDAI Draft 2024 HITL Mandatory Triggers
        if claim.claimed_amount_inr > 500_000:
            hitl_reasons.append("Claim exceeds Rs 5,00,000 threshold")
        if decision == "Deny":
            hitl_reasons.append("All AI-recommended Denials require mandatory human sign-off")
        if nlp["critical_illness"]:
            hitl_reasons.append("Critical Illness / Cardiac / Oncology claim")
        if conf < 0.85:
            hitl_reasons.append("AI Confidence < 0.85 threshold")

        if hitl_reasons:
            cited_clauses.append("IRDAI-2024")

        # Calculate proportionate room rent payout illustration if applicable
        room_note = ""
        if room_excess:
            ratio = claim.room_limit_per_day / max(claim.room_rent_per_day, 1.0)
            est_payable = int(claim.claimed_amount_inr * ratio)
            room_note = (
                f" Proportionate deduction applied under Clause 4.2b: "
                f"Rs {format_inr(claim.room_limit_per_day)}/Rs {format_inr(claim.room_rent_per_day)} "
                f"({ratio*100:.1f}%) -> Est. admissible payout Rs {format_inr(est_payable)}."
            )

        if nlp["is_adversarial_deepfake"]:
            draft_letter = (
                f"AI BLIND SPOT WARNING ({claim.claim_id}): Standalone LLM read fluent discharge text and recommended APPROVE (Conf 58%), "
                f"missing Rs 73,000 of blended non-payable consumables & unindicated mesh! "
                f"IRDAI Conf < 0.85 Gate triggers Human Forensic Audit + FNOL Blockchain Hash check."
            )
        elif nlp["is_clause_conflict"]:
            draft_letter = (
                f"POLICY CLAUSE CONFLICT — HUMAN COMMITTEE REQUIRED ({claim.claim_id}): Conflicting terms detected between "
                f"Clause 4.5 (Cataract Rs 40,000 cap) and Emergency Vitrectomy complication cover (up to Rs 5,00,000). "
                f"Confidence 64% (< 85% threshold) -> AI refuses auto-adjudication and escalates to Human Claims Committee."
            )
        elif decision == "Approve":
            clause_ref = "IRDAI AYUSH Mandate" if nlp["is_ayush"] else "Clause 3.1"
            draft_letter = (
                f"PRE-AUTH / CLAIM APPROVAL ({claim.claim_id}): Cashless claim for Rs {format_inr(claim.claimed_amount_inr)} "
                f"at {claim.hospital_name} (ICD {nlp['icd_suggested']}) is RECOMMENDED FOR APPROVAL. "
                f"Grounded under {clause_ref}: admissible payout Rs {format_inr(est_payable)}."
            )
        elif decision == "Query_or_Review":
            cat_note = f" Cataract sub-limit applied under Clause 4.5: capped at Rs {format_inr(est_payable)} per eye." if nlp["is_cataract_sublimit"] else ""
            onc_note = " Borderline PD-L1 (1%) off-label oncology ambiguity requires Senior Oncologist review." if nlp["is_oncology_ambiguous"] else ""
            draft_letter = (
                f"ADJUSTER ASSIST + TPA QUERY ({claim.claim_id}): Claim for Rs {format_inr(claim.claimed_amount_inr)} "
                f"routed to Senior Adjuster (HITL).{room_note}{cat_note}{onc_note} "
                f"{'Missing clinical reports/sticker flagged under Clause 6.2. ' if claim.missing_fields_count >= 1 and 'missing' in claim.clinical_notes.lower() else ''}"
                f"Est. Admissible Payout: Rs {format_inr(est_payable)}. IRDAI Audit Trail attached."
            )
        else:
            draft_letter = (
                f"DRAFT REPUDIATION / FWA HOLD ({claim.claim_id}) [REQUIRES HUMAN SIGN-OFF]: "
                f"Claimed Rs {format_inr(claim.claimed_amount_inr)} flagged under {', '.join('Clause ' + c for c in cited_clauses)}. "
                f"Evidence: {nlp['icd_label']}; Tamper Score {tamper_val:.2f}; Prior 90d Claims: {claim.prior_claims_90d}."
            )

        findings = [
            f"90-Sec Adjuster Summary: {claim.patient_age}{claim.gender}, {nlp['icd_label']} ({nlp['icd_suggested']}), Rs {format_inr(claim.claimed_amount_inr)}.",
            f"RAG Policy Citations: {', '.join(POLICY_CLAUSES[c]['title'] for c in dict.fromkeys(cited_clauses))}",
            (
                "IRDAI HITL Gate: TRIGGERED (" + "; ".join(hitl_reasons) + ")"
                if hitl_reasons
                else "IRDAI HITL Gate: Clear for Straight-Through Processing (STP)"
            ),
        ]

        return EraResult(
            era_id="genai",
            era_title="Era 4 · Generative AI + RAG + HITL",
            subtitle="LLM Adjuster Assist · Grounded Policy Citations · IRDAI Guardrails",
            decision=decision,
            confidence=conf,
            benchmark_accuracy="~93–95%",
            estimated_tat="3 Sec AI + HITL Sign-off",
            badge_color="#10B981",
            summary=(
                "Synthesizes unstructured clinical notes, cites exact policy clauses via RAG, "
                "calculates proportionate deductions, and enforces IRDAI HITL governance."
            ),
            findings=findings,
            extra={
                "draft_letter": draft_letter,
                "hitl_reasons": hitl_reasons,
                "cited_clauses": [POLICY_CLAUSES[c] for c in dict.fromkeys(cited_clauses)],
                "admissible_inr": est_payable,
            },
        )

    def evaluate_single_claim(self, claim: ClaimRecord) -> dict[str, EraResult]:
        """Run the exact same claim across all 4 AI eras."""
        nlp = self._extract_nlp_signals(claim)
        feat_df = self._build_feature_row(claim, nlp)
        rule_res = self._eval_rule_based(claim, nlp)
        ml_res = self._eval_shallow_ml(claim, feat_df, nlp)
        dl_res = self._eval_deep_learning(claim, feat_df, nlp)
        genai_res = self._eval_genai_rag(claim, dl_res, nlp)
        return {
            "rule": rule_res,
            "ml": ml_res,
            "dl": dl_res,
            "genai": genai_res,
        }

    def get_rule_trace(self, claim: ClaimRecord) -> list[dict[str, str]]:
        """Detailed IF-THEN rule firing trace for Era 1 classroom walkthrough."""
        nlp = self._extract_nlp_signals(claim)
        notes = claim.clinical_notes.lower()
        trace: list[dict[str, str]] = []

        kw_hit = any(k in notes for k in ["diabetes", "diabetic", "hypertension", "asthma", "hypothyroidism", "alcohol", "intoxication", "ayush", "panchakarma"])
        if kw_hit:
            status = "FALSE ALARM" if (nlp["negated_ped"] or nlp["unrelated_acute"] or nlp["is_ayush"]) else "TRIGGERED"
            detail = (
                "Keyword matched, but text negated it ('no h/o...'), admission is unrelated acute care, or NABH AYUSH is covered."
                if status == "FALSE ALARM"
                else "Chronic PED keyword found in clinical notes -> Hold/Review."
            )
        else:
            status = "PASS"
            detail = "No chronic PED keywords matched."
        trace.append({"rule": "RULE_104 · Keyword / Exclusion Scan", "condition": "IF 'diabetes/alcohol/ayush' in notes", "status": status, "detail": detail})

        amt_hit = claim.claimed_amount_inr > 200_000
        trace.append({
            "rule": "RULE_208 · High-Value Threshold",
            "condition": "IF Claimed Amount > Rs 2,00,000",
            "status": "TRIGGERED" if amt_hit else "PASS",
            "detail": f"Claimed Rs {claim.claimed_amount_inr:,.0f} -> {'Manual review queue' if amt_hit else 'Within auto-limit'}.",
        })

        room_hit = claim.room_rent_per_day > claim.room_limit_per_day
        trace.append({
            "rule": "RULE_312 · Room Rent Sub-limit",
            "condition": "IF Room Rent > Policy Cap",
            "status": "TRIGGERED" if room_hit else "PASS",
            "detail": f"Rs {claim.room_rent_per_day:,.0f} vs Cap Rs {claim.room_limit_per_day:,.0f}.",
        })

        prior_hit = claim.prior_claims_90d >= 2
        trace.append({
            "rule": "RULE_419 · Repeat Claim Velocity",
            "condition": "IF Prior Claims (90d) >= 2",
            "status": "TRIGGERED" if prior_hit else "PASS",
            "detail": f"{claim.prior_claims_90d} prior claims in last 90 days.",
        })

        hinglish_missed = bool(nlp["hinglish_terms"])
        trace.append({
            "rule": "RULE_501 · Vernacular / Hinglish Text",
            "condition": "English ICD dictionary lookup",
            "status": "BLIND SPOT" if hinglish_missed else "PASS",
            "detail": (
                f"Missed regional terms: {', '.join(t[0] for t in nlp['hinglish_terms'])}"
                if hinglish_missed
                else "Standard English clinical phrasing."
            ),
        })

        tamper_missed = claim.bill_tamper_score >= 0.60
        trace.append({
            "rule": "RULE_602 · Bill / Seal Forensics",
            "condition": "No Computer Vision / OCR Check",
            "status": "BLIND SPOT" if tamper_missed else "PASS",
            "detail": (
                f"Missed bill tampering (score {claim.bill_tamper_score:.2f}) — rules only read numbers."
                if tamper_missed
                else "No tampering cues present."
            ),
        })
        return trace

    def get_classical_ml_deep_dive(self, claim: ClaimRecord) -> dict[str, Any]:
        """Compare Logistic Regression, SVM (RBF), Random Forest, and XGBoost on this claim."""
        nlp = self._extract_nlp_signals(claim)
        feat_df = self._build_feature_row(claim, nlp)
        x_tab = self.tab_scaler.transform(feat_df[TABULAR_FEATURES])
        classes = [str(c) for c in self.gb_clf.classes_]

        # 1. Logistic Regression
        lr_p = self.log_reg.predict_proba(x_tab)[0]
        lr_pred = classes[int(np.argmax(lr_p))]

        # 2. SVM (RBF Kernel)
        svm_p = self.svm_clf.predict_proba(x_tab)[0]
        svm_pred = classes[int(np.argmax(svm_p))]

        # Build 2D RBF Contour grid (Claim % SI vs Room Rent % Cap)
        gx = np.linspace(0.02, 0.98, 45)
        gy = np.linspace(0.0, 1.70, 45)
        xx, yy = np.meshgrid(gx, gy)
        grid_pts = np.column_stack([xx.ravel(), yy.ravel()])
        zz = self.svm_2d.predict_proba(self.svm_2d_scaler.transform(grid_pts))[:, 1].reshape(xx.shape)

        # 3. Random Forest (Parallel Tree Committee Votes)
        rf_p = self.rf_clf.predict_proba(feat_df[TABULAR_FEATURES].values)[0]
        rf_pred = classes[int(np.argmax(rf_p))]
        rf_classes = [str(c) for c in self.rf_clf.classes_]
        tree_votes = []
        x_np = feat_df[TABULAR_FEATURES].values
        for idx, est in enumerate(self.rf_clf.estimators_, start=1):
            t_cls = rf_classes[int(est.predict(x_np)[0])]
            tree_votes.append({"tree": f"Tree {idx}", "vote": t_cls})

        # 4. Gradient Boosting / XGBoost (Sequential Residual Error Correction)
        gb_p = self.gb_clf.predict_proba(feat_df[TABULAR_FEATURES])[0]
        gb_pred = classes[int(np.argmax(gb_p))]
        # Track staged probability of "Not Approve" (Review or Deny risk) across boosting rounds
        approve_idx = classes.index("Approve")
        stage_steps = []
        for s_idx, staged_probs in enumerate(self.gb_clf.staged_predict_proba(feat_df[TABULAR_FEATURES]), start=1):
            if s_idx in (1, 5, 15, 30, 60, 90):
                risk_prob = float(1.0 - staged_probs[0][approve_idx]) * 100.0
                stage_steps.append({"stage": f"Tree {s_idx}", "risk_pct": round(risk_prob, 1)})

        importances = self.gb_clf.feature_importances_
        pretty = {
            "patient_age": "Age",
            "claim_to_si_ratio": "Claim / Sum Insured",
            "room_excess_ratio": "Room Rent vs Cap",
            "length_of_stay": "Length of Stay",
            "policy_tenure_years": "Policy Tenure",
            "prior_claims_90d": "Prior 90d Claims",
            "missing_fields_count": "Missing Fields",
        }
        feat_imp = sorted(
            [{"feature": pretty[c], "pct": round(float(imp) * 100, 1)} for c, imp in zip(TABULAR_FEATURES, importances)],
            key=lambda d: d["pct"],
            reverse=True,
        )

        si_pct = round(float(feat_df["claim_to_si_ratio"].iloc[0]) * 100, 1)
        room_ok = claim.room_rent_per_day <= claim.room_limit_per_day
        room_txt = f"Room Rs {format_inr(claim.room_rent_per_day)} {'<=' if room_ok else '>'} Cap Rs {format_inr(claim.room_limit_per_day)}"
        vote_tally = {"Approve": 0, "Query_or_Review": 0, "Deny": 0}
        for tv in tree_votes:
            vote_tally[tv["vote"]] = vote_tally.get(tv["vote"], 0) + 1

        gt = self.get_ground_truth(claim)
        exp = gt["expected_code"]
        room_pct = round(min((claim.room_rent_per_day / max(claim.room_limit_per_day, 1.0)) * 100, 165.0), 1)
        return {
            "expected_code": exp,
            "short_truth": gt["short_truth"],
            "models": [
                {
                    "name": "Logistic Regression",
                    "role": "Linear Boundary (Gradient Descent)",
                    "pred": lr_pred,
                    "conf": round(float(max(lr_p)) * 100, 1),
                    "case_note": f"On {claim.hospital_name}: {si_pct}% of SI & {claim.prior_claims_90d} prior claims sit on the {decision_word(lr_pred)} side.",
                    "india_note": "Interpretable coefficients for IRDAI audits (Tier 1 auto-approval)",
                    "error_eval": self.explain_prediction_for_claim("Logistic Regression", lr_pred, claim, nlp, gt, kind="ml"),
                },
                {
                    "name": "SVM (RBF Kernel)",
                    "role": "Non-Linear Margin Classifier",
                    "pred": svm_pred,
                    "conf": round(float(max(svm_p)) * 100, 1),
                    "case_note": f"Maps {claim.claim_id} ({si_pct}% SI, {room_pct}% Room Cap) into the {'safe approval' if svm_pred == 'Approve' else 'risk/review'} margin.",
                    "india_note": "Effective for rare fraud clusters in 10K–500K claim portfolios",
                    "error_eval": self.explain_prediction_for_claim("SVM (RBF Kernel)", svm_pred, claim, nlp, gt, kind="ml"),
                },
                {
                    "name": "Random Forest",
                    "role": "Parallel Tree Committee (Bagging)",
                    "pred": rf_pred,
                    "conf": round(float(max(rf_p)) * 100, 1),
                    "case_note": f"{vote_tally['Approve']}/12 trees voted Approve, {vote_tally['Query_or_Review']}/12 Review, {vote_tally['Deny']}/12 Deny for {claim.hospital_name}.",
                    "india_note": "Handles missing fields gracefully; deployed by ICICI Lombard, New India",
                    "error_eval": self.explain_prediction_for_claim("Random Forest", rf_pred, claim, nlp, gt, kind="ml"),
                },
                {
                    "name": "XGBoost / Gradient Boosting",
                    "role": "Sequential Error-Correcting Trees",
                    "pred": gb_pred,
                    "conf": round(float(max(gb_p)) * 100, 1),
                    "case_note": f"Evaluated {claim.hospital_name}: {room_txt}, {si_pct}% SI, Tenure {claim.policy_tenure_years:g}y -> {stage_steps[-1]['risk_pct']}% risk.",
                    "india_note": "Gold standard for structured data; used by EXL, WNS for TPA analytics",
                    "error_eval": self.explain_prediction_for_claim("XGBoost", gb_pred, claim, nlp, gt, kind="ml"),
                },
            ],
            "tree_votes": tree_votes,
            "vote_tally": vote_tally,
            "gb_stages": stage_steps,
            "feat_imp": feat_imp[:5],
            "claim_drivers": {
                "hospital": claim.hospital_name,
                "claim_id": claim.claim_id,
                "claimed_inr": format_inr(claim.claimed_amount_inr),
                "si_pct": si_pct,
                "room_pct": room_pct,
                "room_txt": room_txt,
                "tenure": f"{claim.policy_tenure_years:g} Yrs",
                "prior_90d": claim.prior_claims_90d,
                "missing": claim.missing_fields_count,
                "final_risk": stage_steps[-1]["risk_pct"],
            },
            "svm_surface": {
                "x_pct": (gx * 100).tolist(),
                "y_room_pct": (gy * 100).tolist(),
                "z_risk": (zz * 100).tolist(),
                "claim_x": si_pct,
                "claim_y": room_pct,
                "claim_prior": float(claim.prior_claims_90d),
                "sample_clean_x": (self.df_train_2d[self.df_train_2d["is_risk"] == 0]["claim_to_si_ratio"] * 100).round(1).tolist(),
                "sample_clean_y": (self.df_train_2d[self.df_train_2d["is_risk"] == 0]["room_excess_ratio"] * 100).round(1).tolist(),
                "sample_risk_x": (self.df_train_2d[self.df_train_2d["is_risk"] == 1]["claim_to_si_ratio"] * 100).round(1).tolist(),
                "sample_risk_y": (self.df_train_2d[self.df_train_2d["is_risk"] == 1]["room_excess_ratio"] * 100).round(1).tolist(),
            },
        }

    def get_deep_learning_deep_dive(self, claim: ClaimRecord) -> dict[str, Any]:
        """Return LSTM temporal timeline, BioBERT entity pills, and CNN bill checks."""
        nlp = self._extract_nlp_signals(claim)
        prior = claim.prior_claims_90d
        events_seq = []
        if prior > 0:
            step_days = max(12, 75 // prior)
            for idx in range(prior):
                day = -(prior - idx) * step_days
                events_seq.append({"day": f"Day {day}", "day_num": day, "amount": int(claim.claimed_amount_inr * 0.35), "label": f"Prior Admission #{idx + 1}"})
        events_seq.append({"day": "Day 0 (Now)", "day_num": 0, "amount": int(claim.claimed_amount_inr), "label": f"Current ({claim.claim_id})"})

        entities = [
            {"tag": "ICD-10 MAPPED", "text": f"{nlp['icd_suggested']} · {nlp['icd_label']}", "color": "purple"},
        ]
        if nlp["negated_ped"]:
            entities.append({"tag": "NEGATION RESOLVED", "text": "No h/o chronic PED -> False positive prevented", "color": "emerald"})
        elif nlp["unrelated_acute"]:
            entities.append({"tag": "CONTEXT", "text": "Comorbidity unrelated to acute admission", "color": "emerald"})
        if nlp["hinglish_terms"]:
            for phrase, meaning, icd in nlp["hinglish_terms"]:
                entities.append({"tag": "INDIC / HINGLISH", "text": f"'{phrase}' -> {meaning} ({icd})", "color": "amber"})
        if nlp["upcoding_flag"]:
            entities.append({"tag": "CLINICAL MISMATCH", "text": "Billed implant / procedure contradicts clinical note", "color": "rose"})
        if claim.missing_fields_count > 0:
            entities.append({"tag": "DOC GAP", "text": f"{claim.missing_fields_count} required reports missing", "color": "amber"})

        tamper = max(claim.bill_tamper_score, 0.82 if nlp["upcoding_flag"] else 0.0)
        cnn_checks = [
            {"check": "Font & Pixel Consistency", "score": round((1.0 - tamper * 0.9) * 100, 1), "ok": tamper < 0.55},
            {"check": "Hospital Stamp & Signature", "score": round((1.0 - tamper * 0.85) * 100, 1), "ok": tamper < 0.60},
            {"check": "Line-Item Duplicate Scan", "score": round((1.0 - tamper * 0.95) * 100, 1), "ok": tamper < 0.50},
        ]

        # Explicit sub-model outcomes & required actions for Era 3 Consensus
        if nlp["is_oncology_ambiguous"] and prior >= 2:
            lstm_status = "FLAGGED (False Split-Billing Alarm)"
            lstm_tone = "amber"
            lstm_action = "Action: LSTM mistook 2 valid prior chemo cycles for split-billing; human oncologist must override."
        elif prior >= 2:
            lstm_status = "TEMPORAL ANOMALY (Split Billing)"
            lstm_tone = "rose"
            lstm_action = f"Action: Block STP & audit {prior} repeat admissions at same facility within 90 days."
        else:
            lstm_status = "NORMAL SEQUENCE (Pass)"
            lstm_tone = "emerald"
            lstm_action = f"Action: None required — {prior} prior claims in 90 days (no repeat-billing risk)."

        if tamper >= 0.60:
            cnn_status = f"TAMPERED BILL (Risk {tamper:.2f})"
            cnn_tone = "rose"
            cnn_action = "Action: Hold payout immediately & escalate altered invoice/seal to FWA forensics."
        elif nlp["is_adversarial_deepfake"]:
            cnn_status = f"BLIND SPOT (Score {tamper:.2f})"
            cnn_tone = "amber"
            cnn_action = "Action: Scan pixels look clean — requires FNOL blockchain hash & human audit."
        else:
            cnn_status = f"AUTHENTIC BILL (Score {tamper:.2f})"
            cnn_tone = "emerald"
            cnn_action = "Action: None required — hospital seal, font, and line items verified clean."

        if nlp["is_adversarial_deepfake"]:
            bio_status = "FOOLED BY FLUENT PROSE"
            bio_tone = "rose"
            bio_action = "Action: BioBERT accepted AI-synthesised note as valid; human medical audit needed."
        elif nlp["is_clause_conflict"]:
            bio_status = "BOTH ICDs EXTRACTED (H25.1 + H33.0)"
            bio_tone = "amber"
            bio_action = "Action: BioBERT lacks policy-clause logic; escalate conflicting clauses to Claims Committee."
        elif nlp["upcoding_flag"] or nlp["ped_active"] == 1.0:
            bio_status = "CLINICAL EXCLUSION / MISMATCH"
            bio_tone = "rose"
            bio_action = "Action: Flagged contradiction between clinical note and billed implant/waiting period."
        elif claim.missing_fields_count >= 1 and "missing" in claim.clinical_notes.lower():
            bio_status = "MISSING CLINICAL REPORTS"
            bio_tone = "amber"
            bio_action = "Action: Raise TPA query for missing angiography CD / stent sticker / batch proof."
        else:
            bio_status = f"VERIFIED ({nlp['icd_suggested']})"
            bio_tone = "emerald"
            bio_action = f"Action: None required — primary diagnosis {nlp['icd_label']} confirmed cleanly."

        dl_res = self._eval_deep_learning(claim, self._build_feature_row(claim, nlp), nlp)
        consensus_note = (
            f"LSTM ({lstm_status.split('(')[0].strip()}) + CNN ({cnn_status.split('(')[0].strip()}) + "
            f"BioBERT ({bio_status.split('(')[0].strip()}) -> Combined Era 3 Verdict: {decision_word(dl_res.decision).upper()}"
        )

        return {
            "timeline": events_seq,
            "lstm_flag": lstm_status,
            "lstm_tone": lstm_tone,
            "lstm_action": lstm_action,
            "cnn_status": cnn_status,
            "cnn_tone": cnn_tone,
            "cnn_action": cnn_action,
            "biobert_status": bio_status,
            "biobert_tone": bio_tone,
            "biobert_action": bio_action,
            "consensus_note": consensus_note,
            "entities": entities,
            "tamper_score": round(tamper, 2),
            "cnn_checks": cnn_checks,
        }

    def get_genai_hallucination_comparison(self, claim: ClaimRecord) -> dict[str, Any]:
        """Dynamic Unverified LLM vs Grounded RAG + IRDAI Guardrails output for this claim."""
        res = self.evaluate_single_claim(claim)["genai"]
        hitl = res.extra.get("hitl_reasons", [])
        clauses = res.extra.get("cited_clauses", [])
        hallucinated_text = (
            f"UNVERIFIED LLM (NO RAG): 'Claim {claim.claim_id} at {claim.hospital_name} for Rs {format_inr(claim.claimed_amount_inr)} is AUTO-DENIED "
            f"under Clause 7.4 (48-month General Exclusion & Mandatory Co-Pay Penalty). No human review required.'"
        )
        return {
            "hallucinated": hallucinated_text,
            "grounded_letter": res.extra.get("draft_letter", ""),
            "hitl_reasons": hitl,
            "cited_clauses": clauses,
            "decision": res.decision,
            "confidence": res.confidence,
        }

    def get_executive_overview_lines(
        self, claim: ClaimRecord, results: dict[str, EraResult]
    ) -> list[dict[str, Any]]:
        """Return concise 3-line executive summaries (Verdict, What It Saw, Business Impact)."""
        nlp = self._extract_nlp_signals(claim)
        tamper_val = results["dl"].extra.get("tamper_score", claim.bill_tamper_score)
        admissible = results["genai"].extra.get("admissible_inr", int(claim.claimed_amount_inr))
        hitl = results["genai"].extra.get("hitl_reasons", [])

        # Era 1 plain-English
        if nlp["negated_ped"] or nlp["unrelated_acute"] or nlp["is_ayush"]:
            r_saw = f"In {claim.hospital_name}'s note, flagged a raw keyword (diabetes/alcohol/AYUSH) without checking context."
            r_imp = f"Causes 70%+ false alarms — holding this Rs {format_inr(claim.claimed_amount_inr)} claim in manual review 2–5 days."
        elif nlp["is_clause_conflict"]:
            r_saw = f"Checked only {claim.hospital_name}'s numeric total (Rs {format_inr(claim.claimed_amount_inr)}); no rule catches conflicting Cataract vs. Vitrectomy clauses."
            r_imp = "Auto-approves full Rs 92,000 without flagging the Clause 4.5 Rs 40,000 sub-limit conflict."
        elif claim.bill_tamper_score >= 0.60 and claim.prior_claims_90d < 2:
            r_saw = f"Checked only {claim.hospital_name}'s bill totals; blind to altered invoices and Hinglish notes."
            r_imp = "Fails to catch document tampering unless a static amount rule fires."
        else:
            r_saw = f"Applied rigid IF-THEN thresholds on {claim.hospital_name} (Rs {format_inr(claim.claimed_amount_inr)}, {claim.prior_claims_90d} prior)."
            r_imp = "Static rules require 18-month IT updates and Rs 1,500–3,000 manual reviews."

        # Era 2 plain-English
        si_pct = round((claim.claimed_amount_inr / max(claim.sum_insured_inr, 1.0)) * 100, 1)
        if nlp["upcoding_flag"] or tamper_val >= 0.70 or nlp["ped_active"] == 1.0:
            m_saw = f"Scored {claim.hospital_name}'s numbers ({si_pct}% of SI, {claim.policy_tenure_years:g}y tenure), ignoring clinical text & bill scan."
            m_imp = "Fewer false alarms than rules, but misses fraud/PED hidden inside doctor notes."
        else:
            m_saw = f"Evaluated {claim.hospital_name}'s structured ratios ({si_pct}% of SI, {claim.prior_claims_90d} prior) via ML weights."
            m_imp = "Avoids false PED alarms and speeds up clean claims, though blind to free text."

        # Era 3 plain-English
        if tamper_val >= 0.65 or nlp["upcoding_flag"]:
            d_saw = f"Read {claim.hospital_name}'s unstructured/Hinglish notes, 90d timeline, and bill scan pixels."
            d_imp = "Caught bill tampering and upcoding invisible to rules and tabular ML."
        elif claim.prior_claims_90d >= 2:
            d_saw = f"Tracked {claim.prior_claims_90d} prior admissions in 90d alongside {claim.hospital_name}'s clinical text."
            d_imp = "Exposes split-billing sequences over time and cuts false positives by ~60%."
        else:
            d_saw = f"Read {claim.hospital_name}'s discharge text ({nlp['icd_suggested']}), resolved negations, and verified bill seal."
            d_imp = "Processes unstructured hospital PDFs in <2 seconds without manual translation."

        # Era 4 plain-English
        clauses_str = ", ".join(c["title"].split("—")[0].strip() for c in results["genai"].extra.get("cited_clauses", []))
        if hitl:
            g_saw = f"Grounded {claim.claim_id} in {clauses_str}; drafted brief and triggered IRDAI HITL sign-off."
            g_imp = f"Est. Admissible Payout: Rs {format_inr(admissible)} · Full audit trail for IRDAI compliance."
        else:
            g_saw = f"Verified {claim.hospital_name} under {clauses_str} and drafted instant approval summary."
            g_imp = f"Est. Admissible Payout: Rs {format_inr(admissible)} · Ready for 3-second STP settlement."

        gt = self.get_ground_truth(claim)
        return [
            {
                "era_id": "rule",
                "step": "ERA 1 · 1980–2005",
                "title": "Keyword Rules",
                "res": results["rule"],
                "what_it_saw": r_saw,
                "impact": r_imp,
                "payout_label": "Manual Queue" if results["rule"].decision != "Approve" else f"Rs {format_inr(claim.claimed_amount_inr)}",
                "error_eval": self.explain_prediction_for_claim("Keyword Rules", results["rule"].decision, claim, nlp, gt, kind="rule"),
            },
            {
                "era_id": "ml",
                "step": "ERA 2 · 2005–2017",
                "title": "Pattern Learning (ML)",
                "res": results["ml"],
                "what_it_saw": m_saw,
                "impact": m_imp,
                "payout_label": "Structured Risk Score",
                "error_eval": self.explain_prediction_for_claim("Classical ML", results["ml"].decision, claim, nlp, gt, kind="ml"),
            },
            {
                "era_id": "dl",
                "step": "ERA 3 · 2012–2020",
                "title": "Text, Timeline & Bill Scan",
                "res": results["dl"],
                "what_it_saw": d_saw,
                "impact": d_imp,
                "payout_label": f"ICD {nlp['icd_suggested']} · Tamper {tamper_val:.2f}",
                "error_eval": self.explain_prediction_for_claim("Deep Learning", results["dl"].decision, claim, nlp, gt, kind="dl"),
            },
            {
                "era_id": "genai",
                "step": "ERA 4 · 2020–NOW",
                "title": "Policy Copilot (GenAI + IRDAI)",
                "res": results["genai"],
                "what_it_saw": g_saw,
                "impact": g_imp,
                "payout_label": f"Rs {format_inr(admissible)}" if results["genai"].decision != "Deny" else "Rs 0 (Hold / Repudiate)",
                "error_eval": self.explain_prediction_for_claim("GenAI + RAG", results["genai"].decision, claim, nlp, gt, kind="genai"),
            },
        ]

    def get_ground_truth(self, claim: ClaimRecord) -> dict[str, Any]:
        """Determine the actual ground-truth validity & rationale for this claim."""
        nlp = self._extract_nlp_signals(claim)
        dl_res = self._eval_deep_learning(claim, self._build_feature_row(claim, nlp), nlp)
        genai_res = self._eval_genai_rag(claim, dl_res, nlp)

        # Grounded adjudication reasoning -> True ground truth
        expected = claim.expected_outcome.strip() if claim.expected_outcome in OUTCOME_LABELS else genai_res.decision
        if nlp["is_adversarial_deepfake"] and not claim.expected_outcome:
            expected = "Deny"
        admissible = genai_res.extra.get("admissible_inr", int(claim.claimed_amount_inr))
        if expected == "Deny":
            admissible = 0

        if expected == "Approve":
            validity = f"APPROVED · Valid Claim (Rs {format_inr(admissible)})"
            short_truth = "VALID (APPROVED)"
        elif expected == "Query_or_Review":
            validity = f"VALID WITH REVIEW / DEDUCTION (Est. Rs {format_inr(admissible)})"
            short_truth = "VALID · NEEDS REVIEW"
        else:
            validity = "DECLINED · Invalid / Excluded Claim (Rs 0)"
            short_truth = "INVALID (DECLINED)"

        # Specific clinical/policy explanation for participants
        if nlp["is_adversarial_deepfake"]:
            reason = "Adversarial/AI-synthesised prose hides Rs 73,000 of non-payable PPE & unindicated mesh without an FNOL hash -> Fraud Hold (AI Blind Spot!)."
        elif nlp["is_clause_conflict"]:
            reason = "Conflicting policy clauses: Clause 4.5 Cataract Rs 40,000 cap vs Emergency Vitrectomy covered up to Rs 5,00,000 -> Human Claims Committee arbitration."
        elif nlp["is_oncology_ambiguous"]:
            reason = "Valid daycare immunotherapy, but borderline PD-L1 (1%) off-label ambiguity + missing vial sticker + Rs 6.2L > Rs 5L -> Mandatory Oncologist HITL."
        elif nlp["ped_active"] == 1.0:
            reason = f"Policy is <3 yrs ({claim.policy_tenure_years:g}y) and admission is a direct PED complication (Clause 3.1 exclusion)."
        elif nlp["upcoding_flag"] or dl_res.extra.get("tamper_score", 0.0) >= 0.70:
            reason = "Bill shows tampering / upcoded implant without clinical indication (Clause 5.1 Fraud/FWA)."
        elif nlp["is_cataract_sublimit"]:
            reason = f"Valid cataract claim, but policy caps payout at Rs 40,000 per eye (not Rs {format_inr(claim.claimed_amount_inr)})."
        elif claim.room_rent_per_day > claim.room_limit_per_day:
            reason = f"Valid clinical claim, but Room Rent (Rs {format_inr(claim.room_rent_per_day)}) exceeds Cap (Rs {format_inr(claim.room_limit_per_day)}) -> Clause 4.2b deduction."
        elif claim.claimed_amount_inr > 500_000:
            reason = f"Valid clinical claim, but amount (Rs {format_inr(claim.claimed_amount_inr)}) exceeds Rs 5,00,000 -> Mandatory IRDAI HITL review."
        elif claim.missing_fields_count >= 2 or (claim.missing_fields_count >= 1 and "missing" in claim.clinical_notes.lower()):
            reason = "Genuine procedure, but mandatory reports/stickers are missing -> Query under Clause 6.2."
        elif nlp["is_ayush"]:
            reason = "Valid inpatient Panchakarma at NABH-accredited AYUSH hospital -> Covered under IRDAI AYUSH mandate."
        elif nlp["unrelated_acute"] and nlp["mentions_ped_word"]:
            reason = f"Valid acute admission ({nlp['icd_label']}); mentioned comorbidity/negation is unrelated -> Should be Approved."
        else:
            reason = f"Clean, medically necessary admission ({nlp['icd_label']}) with verified bill and complete documents."

        return {
            "expected_code": expected,
            "validity_label": validity,
            "short_truth": short_truth,
            "reason": reason,
            "admissible_inr": admissible,
        }

    def get_case_brief(self, claim: ClaimRecord) -> dict[str, str]:
        """Return plain-English Case Background & AI Challenge for the top context card."""
        briefs = {
            "CLM-IND-2026-1042": (
                "A 44M policyholder (4-year tenure) was admitted to Apollo Jehangir Pune for acute Dengue fever (Rs 78,500), and his discharge note mentions controlled Type 2 Diabetes.",
                "Can AI separate an unrelated background condition from a Pre-Existing Disease (PED) exclusion—avoiding a false alarm?"
            ),
            "CLM-IND-2026-2089": (
                "A 58F cardiac patient underwent emergency PTCA + stenting at Fortis Mumbai (Rs 5,40,000) in a room costing Rs 14,000/day vs. her Rs 10,000/day policy limit.",
                "Can AI compute the Clause 4.2b proportionate room deduction (Rs 3,85,714) AND trigger IRDAI's mandatory >Rs 5L human review?"
            ),
            "CLM-IND-2026-3117": (
                "A Tier-2 Nashik hospital submitted Hinglish notes ('ghutne mein dard') for conservative arthroscopy while billing an expensive TKR implant kit with an altered pharmacy subtotal.",
                "Tabular ML sees normal numeric ratios and approves it—can Deep Learning (NLP + CNN vision) catch the Hinglish & bill tampering?"
            ),
            "CLM-IND-2026-4021": (
                "A 49M policyholder with only 11 months on his policy was admitted for Diabetic Ketoacidosis resulting from 8 years of pre-existing Type 2 Diabetes.",
                "Numeric ML models miss the 36-month waiting period context inside the doctor's note; only NLP + policy rules catch the genuine PED exclusion."
            ),
            "CLM-IND-2026-5088": (
                "A Nagpur clinic submitted a Rs 2,65,000 fever claim—its 4th short admission for the same patient in 85 days—with missing reports and altered pharmacy fonts.",
                "Can LSTM temporal sequence tracking and CNN document forensics expose split-billing fraud across multiple visits?"
            ),
            "CLM-IND-2026-6104": (
                "A 57M patient underwent emergency coronary stenting in Kolkata (Rs 2,75,000), but the TPA upload is missing the Angiography CD, DES stent barcode sticker, and itemized pharmacy bill.",
                "Illustrates India's 35–60% missing-fields problem: AI must hold payout and auto-draft a Clause 6.2 documentation query."
            ),
            "CLM-IND-2026-7101": (
                "A 29F in month 11 of her policy (2-year maternity waiting period active) underwent emergency life-saving surgery for a ruptured ectopic pregnancy in a Rs 6,500/day room (cap Rs 5,000).",
                "Can AI distinguish emergency life-saving ectopic surgery from elective maternity exclusion while applying Clause 4.2b room deduction?"
            ),
            "CLM-IND-2026-7204": (
                "A 52M was hospitalized for 10 days at NABH-accredited Kottakkal Arya Vaidya Sala (Kochi) for inpatient Ayurvedic Panchakarma (Rs 64,000).",
                "Legacy keyword rules and shallow classifiers reject non-allopathic care; only transformer NLP + RAG applies IRDAI's AYUSH mandate."
            ),
            "CLM-IND-2026-7312": (
                "A 34M injured in a Pune bike accident ('bike skid ke baad fracture') has a casualty note reading: 'No smell of alcohol; breath analyzer negative; non-alcoholic.'",
                "Regex & statistical NLP Gen 1–4 trip on the word 'alcohol'—only IndicBERT (Gen 5) and LLMs (Gen 6) resolve Hinglish + negation."
            ),
            "CLM-IND-2026-7419": (
                "A 61F NSCLC patient received 6-hour daycare targeted immunotherapy at Tata Memorial (Rs 6,20,000) with 2 prior chemo cycles in 90d, a missing vial sticker, and borderline PD-L1 (1%) off-label ambiguity.",
                "HIGH COMPLEXITY: Rules fail (<24h), ML over-denies, and LSTM falsely flags valid prior chemo cycles as split-billing! Only GenAI + Oncologist HITL navigates it."
            ),
            "CLM-IND-2026-7525": (
                "A Jaipur non-network claim (Rs 2,15,000) hides Rs 73,000 of non-payable PPE & unindicated mesh inside fluent, AI-synthesised clinical prose with clean numeric ratios and no FNOL hash.",
                "EXTREME COMPLEXITY (Slide 16 Deepfake Threat): Rules, ML, BioBERT, AND standalone LLM are all fooled by adversarial prose—exposing AI's hard blind spot."
            ),
            "CLM-IND-2026-7630": (
                "A 68M cataract daycare surgery (Rs 92,000) suffered an intra-operative capsular rupture requiring emergency vitrectomy—colliding Clause 4.5 (Rs 40K cataract cap) with full Sum Insured retinal emergency cover.",
                "EXTREME COMPLEXITY: Rules, ML, and DL fail completely; even the best GenAI flags low confidence (64%) and must defer policy-clause conflict to a Human Committee."
            ),
        }
        if claim.claim_id in briefs:
            bg, ch = briefs[claim.claim_id]
        else:
            bg = f"{claim.patient_age}{claim.gender} admitted at {claim.hospital_name} claiming Rs {format_inr(claim.claimed_amount_inr)} against Rs {format_inr(claim.sum_insured_inr)} Sum Insured."
            ch = "Evaluating how Rule-Based, Classical ML, Deep Learning, GenAI, and NLP Gen 1–6 handle this uploaded claim."
        return {"background": bg, "challenge": ch}

    def explain_prediction_for_claim(
        self,
        model_name: str,
        model_pred: str,
        claim: ClaimRecord,
        nlp: dict[str, Any],
        gt: dict[str, Any],
        kind: str = "era",
    ) -> dict[str, str]:
        """Return base FP/FN classification + claim-specific 'Model Says' & 'Why' justification."""
        base = dict(classify_vs_ground_truth(model_pred, gt["expected_code"]))
        amt_str = f"Rs {format_inr(claim.claimed_amount_inr)}"
        admissible = gt["admissible_inr"]
        si_pct = round((claim.claimed_amount_inr / max(claim.sum_insured_inr, 1.0)) * 100, 1)

        # Plain-English "What the model actually says"
        if model_pred == "Approve":
            model_says = f"APPROVED · full {amt_str} (Straight-Through Settlement)"
        elif model_pred == "Deny":
            model_says = f"DECLINED · {amt_str} (Pay Rs 0)"
        else:
            if kind in ("genai", "gen6") and admissible < claim.claimed_amount_inr:
                model_says = f"REVIEW / HITL · Est. Admissible Rs {format_inr(admissible)} (of {amt_str})"
            else:
                model_says = f"HOLD FOR MANUAL REVIEW ({amt_str} paused)"

        status = base["status"]
        # Claim-specific justification for WHY this model got it right or wrong
        if status == "CORRECT":
            if kind in ("rule", "gen1"):
                why = f"{model_name} matched the clear numeric/threshold trigger on {claim.claim_id} ({amt_str}), aligning with actual ground truth."
            elif kind in ("ml",):
                why = f"{model_name} evaluated structured ratios ({si_pct}% of SI, {claim.prior_claims_90d} prior claims, {claim.policy_tenure_years:g}y tenure) cleanly and wasn't tricked by background keywords."
            elif kind in ("dl", "gen4", "gen5"):
                why = f"{model_name} read the clinical context ({nlp['icd_suggested']}), resolved negations/Hinglish, and checked bill/timeline integrity accurately."
            elif kind in ("genai", "gen6"):
                if nlp["is_clause_conflict"]:
                    why = f"{model_name} detected the Clause 4.5 vs. Vitrectomy conflict (64% < 85%) and safely escalated to a Human Claims Committee instead of guessing."
                elif nlp["is_oncology_ambiguous"]:
                    why = f"{model_name} recognized valid daycare chemo + PD-L1 off-label ambiguity + >Rs 5L trigger and escalated to Senior Oncologist HITL."
                else:
                    why = f"{model_name} grounded {claim.claim_id} in exact policy clauses, computed Rs {format_inr(admissible)}, and applied IRDAI HITL checks."
            else:
                why = f"{model_name} matched the actual ground truth ({gt['short_truth']}) on {claim.claim_id}."

        elif status == "FALSE POSITIVE":
            if nlp["is_oncology_ambiguous"] and kind in ("dl", "gen4", "gen5"):
                why = f"{model_name} mistook 2 valid prior chemotherapy cycles in 90d for split-billing fraud and wrongly held/denied a genuine cancer claim."
            elif nlp["is_oncology_ambiguous"] and kind in ("ml", "gen2", "gen3"):
                why = f"{model_name} saw high claim value ({amt_str}) + 2 prior claims and over-denied a valid daycare oncology claim."
            elif nlp["is_ayush"]:
                why = f"{model_name} flagged 'AYUSH / Panchakarma' without knowing IRDAI mandates coverage at NABH-accredited AYUSH hospitals."
            elif nlp["negated_ped"] or nlp["unrelated_acute"]:
                why = f"{model_name} tripped on a keyword ('diabetes' / 'alcohol') in {claim.hospital_name}'s note, failing to see it was negated or unrelated to {nlp['icd_label']}."
            else:
                why = f"{model_name} flagged this valid {amt_str} claim as risky based on rigid thresholds/patterns, causing an unnecessary delay."

        elif status == "FALSE NEGATIVE":
            if nlp["is_adversarial_deepfake"]:
                why = f"{model_name} saw clean numeric ratios ({si_pct}% SI) and fluent AI-synthesised medical prose—missing Rs 73,000 of hidden non-payable PPE & unindicated mesh."
            elif nlp["is_clause_conflict"]:
                why = f"{model_name} saw valid clinical terms/ratios and auto-approved full {amt_str}, missing the conflicting Clause 4.5 Rs 40,000 Cataract sub-limit."
            elif nlp["is_cataract_sublimit"]:
                why = f"{model_name} auto-approved full {amt_str}, missing the policy's Rs 40,000 per-eye Cataract sub-limit (Rs {format_inr(claim.claimed_amount_inr - 40_000)} overpayment)."
            elif nlp["upcoding_flag"] or claim.bill_tamper_score >= 0.60:
                why = f"{model_name} only looked at structured numbers ({si_pct}% SI, {claim.prior_claims_90d} prior) and approved {amt_str}—completely blind to the Hinglish mismatch & tampered bill."
            elif nlp["ped_active"] == 1.0:
                why = f"{model_name} saw clean ratios and approved {amt_str}, missing the 11-month (<3 yr) PED waiting period exclusion inside the clinical text."
            else:
                why = f"{model_name} auto-approved {amt_str} without catching the deduction, missing report, or IRDAI >Rs 5L review requirement."

        else:  # PARTIAL / MISSED DENIAL
            why = f"{model_name} routed {claim.claim_id} to manual review on a generic threshold instead of spotting the actual fraud/exclusion—avoiding payout, but adding adjuster backlog."

        base["model_says"] = model_says
        base["detail"] = why
        return base

    def get_nlp_6_generations(self, claim: ClaimRecord) -> dict[str, Any]:
        """Simulate Slide 10's Six Generations of NLP on the exact active claim text."""
        nlp = self._extract_nlp_signals(claim)
        notes = claim.clinical_notes
        notes_low = notes.lower()
        res = self.evaluate_single_claim(claim)
        gt = self.get_ground_truth(claim)
        amt_str = f"Rs {format_inr(claim.claimed_amount_inr)}"

        # Predictions per NLP generation (strictly synchronized with explanation text!)
        gen1_pred = res["rule"].decision
        if nlp["is_ayush"] or (nlp["mentions_ped_word"] and (nlp["negated_ped"] or nlp["unrelated_acute"])):
            gen2_pred = "Query_or_Review"
            gen3_pred = "Query_or_Review"
        elif nlp["is_adversarial_deepfake"] or nlp["is_clause_conflict"]:
            gen2_pred = "Approve"
            gen3_pred = "Approve"
        else:
            gen2_pred = res["ml"].decision
            gen3_pred = res["ml"].decision

        if nlp["is_ayush"]:
            gen4_pred = "Query_or_Review"
        elif nlp["is_adversarial_deepfake"] or nlp["is_clause_conflict"]:
            gen4_pred = "Approve"
        elif nlp["is_oncology_ambiguous"]:
            gen4_pred = "Deny"
        else:
            gen4_pred = res["dl"].decision

        if nlp["is_ayush"] or (nlp["negated_ped"] and "bike skid" in notes_low):
            gen5_pred = "Approve"
        elif nlp["is_adversarial_deepfake"] or nlp["is_clause_conflict"]:
            gen5_pred = "Approve"
        elif nlp["is_oncology_ambiguous"]:
            gen5_pred = "Deny"
        else:
            gen5_pred = res["dl"].decision

        gen6_pred = res["genai"].decision

        # Gen 1: Regex & Pattern Matching (F1 ~0.45) — output MUST match gen1_pred
        raw_hits = [
            kw for kw in ["diabetes", "hypertension", "cardiac", "alcohol", "intoxication", "ayush", "panchakarma", "maternity", "fracture", "cataract"]
            if kw in notes_low
        ]
        if gen1_pred == "Approve":
            kw_note = f"Found {', '.join(repr(k) for k in raw_hits[:2])}, but no exclusion rule fired" if raw_hits else "No exclusion regex keywords matched"
            gen1_extracted = f"{kw_note} on {claim.hospital_name}'s note ({amt_str})."
        elif gen1_pred == "Deny":
            gen1_extracted = f"Static threshold rules fired (Prior 90d={claim.prior_claims_90d}, Missing={claim.missing_fields_count}) on {claim.claim_id}."
        else:
            hit_txt = f"keyword(s) {', '.join(repr(k) for k in raw_hits[:3])}" if raw_hits else "static amount/room/prior threshold"
            gen1_extracted = f"Matched {hit_txt} in {claim.hospital_name}'s text without context parsing."

        # Gen 2: TF-IDF + SVM (F1 ~0.68)
        stop_words = {"with", "for", "and", "the", "was", "after", "known", "case", "patient", "history", "only", "from", "into", "that", "this"}
        tokens = [w for w in re.findall(r"[a-zA-Z]{4,}", notes_low) if w not in stop_words]
        freq: dict[str, int] = {}
        for t in tokens:
            freq[t] = freq.get(t, 0) + 1
        top_terms = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
        top_str = ", ".join(f"'{w}' (tf={c})" for w, c in top_terms) or "'clinical' (tf=1)"
        gen2_extracted = f"Top weighted terms in {claim.claim_id}: {top_str}."

        # Gen 3: Word2Vec / GloVe Embeddings (F1 ~0.76)
        synonym_pairs = []
        if "ns1" in notes_low or "dengue" in notes_low:
            synonym_pairs.append("'NS1 Antigen positive' ≈ 'Dengue Fever'")
        if "platelet" in notes_low:
            synonym_pairs.append("'Platelet 38,000' ≈ 'Thrombocytopenia'")
        if "ptca" in notes_low or "stent" in notes_low or "myocardial" in notes_low:
            synonym_pairs.append("'PTCA / DES stent' ≈ 'Coronary Revascularisation'")
        if "bike skid" in notes_low or "clavicle" in notes_low:
            synonym_pairs.append("'ORIF plating' ≈ 'Orthopedic Fracture Fixation'")
        if "panchakarma" in notes_low or "ayurvedic" in notes_low:
            synonym_pairs.append("'Panchakarma / BAMS' ≈ 'NABH AYUSH Inpatient'")
        if "vitrectomy" in notes_low or "retinal" in notes_low:
            synonym_pairs.append("'Phaco + Vitrectomy' ≈ 'Cataract + Retinal Surgery'")
        elif "cataract" in notes_low or "phaco" in notes_low:
            synonym_pairs.append("'Phacoemulsification + IOL' ≈ 'Cataract Extraction'")
        if not synonym_pairs:
            synonym_pairs.append(f"Clinical terms clustered near ICD {nlp['icd_suggested']} ({nlp['icd_label']})")
        gen3_extracted = f"Semantic synonym vectors in {claim.hospital_name}'s note: {'; '.join(synonym_pairs)}."

        # Gen 4: LSTM Seq2Seq NER (F1 ~0.83)
        chain = [f"[Hospital: {claim.hospital_name.split(',')[0]}]"]
        if nlp["hinglish_terms"]:
            chain.append(f"[Symptom: {nlp['hinglish_terms'][0][0]}]")
        else:
            chain.append(f"[Clinical Focus: {nlp['icd_label'].split('(')[0].strip()}]")
        if nlp["negated_ped"]:
            chain.append("[Negated Scope Resolved]")
        elif nlp["mentions_ped_word"]:
            chain.append("[Background Comorbidity]")
        chain.append(f"[Code: {nlp['icd_suggested']}]")
        gen4_extracted = "Sequence chain: " + " -> ".join(chain)

        # Gen 5: BERT / BioBERT / IndicBERT (F1 ~0.91)
        if nlp["unrelated_acute"] and nlp["mentions_ped_word"]:
            gen5_extracted = f"Separated Primary ({nlp['icd_suggested']} · {nlp['icd_label']}) from Unrelated History on {claim.claim_id}."
        elif nlp["hinglish_terms"]:
            mapped = ", ".join(f"'{p}' -> {icd}" for p, _, icd in nlp["hinglish_terms"])
            gen5_extracted = f"Resolved Hinglish code-switching ({mapped}) via context-aware attention."
        else:
            gen5_extracted = f"Mapped {claim.hospital_name}'s discharge prose to ICD-10 {nlp['icd_suggested']} ({nlp['icd_label']})."

        # Gen 6: LLMs (GPT-4 / Claude / Gemini) + RAG (F1 ~0.95)
        admissible = res["genai"].extra.get("admissible_inr", int(claim.claimed_amount_inr))
        gen6_extracted = (
            f"Read full narrative + retrieved policy clauses for {claim.claim_id} ({nlp['icd_suggested']} · Est. Rs {format_inr(admissible)})."
        )

        gens_spec = [
            ("GEN 1 · 1990–2000", "Regex & Pattern Matching", 0.45, "slate", gen1_pred, gen1_extracted, "gen1"),
            ("GEN 2 · 2000–2013", "TF-IDF + SVM", 0.68, "blue", gen2_pred, gen2_extracted, "gen2"),
            ("GEN 3 · 2013–2017", "Word2Vec / GloVe", 0.76, "cyan", gen3_pred, gen3_extracted, "gen3"),
            ("GEN 4 · 2017–2019", "LSTM Seq2Seq NER", 0.83, "indigo", gen4_pred, gen4_extracted, "gen4"),
            ("GEN 5 · 2019–2022", "BERT / BioBERT / IndicBERT", 0.91, "purple", gen5_pred, gen5_extracted, "gen5"),
            ("GEN 6 · 2022–NOW", "Large Language Models (LLM)", 0.95, "emerald", gen6_pred, gen6_extracted, "gen6"),
        ]

        generations = []
        for g_lbl, g_name, f1, col, pred, ext, kind_tag in gens_spec:
            ev = self.explain_prediction_for_claim(g_name, pred, claim, nlp, gt, kind=kind_tag)
            generations.append(
                {
                    "gen": g_lbl,
                    "name": g_name,
                    "f1": f1,
                    "color": col,
                    "verdict": decision_word(pred),
                    "pred": pred,
                    "error_eval": ev,
                    "output": ext,
                    "model_says": ev["model_says"],
                    "takeaway": ev["detail"],
                }
            )

        return {
            "expected_code": gt["expected_code"],
            "short_truth": gt["short_truth"],
            "generations": generations,
            "icd_suggested": nlp["icd_suggested"],
            "icd_label": nlp["icd_label"],
        }

    def evaluate_batch(self, df: pd.DataFrame) -> dict[str, Any]:
        """Evaluate an uploaded CSV batch of claims across all 4 AI eras."""
        records_out: list[dict[str, Any]] = []
        era_keys = ["rule", "ml", "dl", "genai"]
        correct_counts = {k: 0 for k in era_keys}
        fp_counts = {k: 0 for k in era_keys}
        neg_total = 0
        stp_counts = {k: 0 for k in era_keys}

        for _, row in df.iterrows():
            claim = ClaimRecord(
                claim_id=str(row.get("claim_id", "CLM-ROW")),
                patient_name=str(row.get("patient_name", "Insured")),
                patient_age=int(row.get("patient_age", 42)),
                gender=str(row.get("gender", "M")),
                city_tier=str(row.get("city_tier", "Tier 1")),
                hospital_name=str(row.get("hospital_name", "Network Hospital")),
                sum_insured_inr=float(row.get("sum_insured_inr", 500_000)),
                policy_tenure_years=float(row.get("policy_tenure_years", 3)),
                claimed_amount_inr=float(row.get("claimed_amount_inr", 100_000)),
                room_rent_per_day=float(row.get("room_rent_per_day", 4_500)),
                room_limit_per_day=float(row.get("room_limit_per_day", 5_000)),
                length_of_stay=int(row.get("length_of_stay", 3)),
                prior_claims_90d=int(row.get("prior_claims_90d", 0)),
                icd_code_submitted=str(row.get("icd_code", "R69")),
                clinical_notes=str(row.get("diagnosis_text", "")),
                missing_fields_count=int(row.get("missing_fields_count", 0)),
                bill_tamper_score=float(row.get("bill_tamper_score", 0.05)),
            )
            true_label = str(row.get("true_outcome", "Approve")).strip()
            res = self.evaluate_single_claim(claim)

            if true_label == "Approve":
                neg_total += 1

            row_summary: dict[str, Any] = {
                "claim_id": claim.claim_id,
                "hospital_name": claim.hospital_name,
                "claimed_inr": f"Rs {claim.claimed_amount_inr:,.0f}",
                "case_category": str(row.get("case_category", "General")),
                "true_outcome": true_label,
                "diagnosis_text": claim.clinical_notes[:90] + ("..." if len(claim.clinical_notes) > 90 else ""),
            }
            for k in era_keys:
                pred = res[k].decision
                row_summary[f"{k}_pred"] = pred
                if pred == true_label:
                    correct_counts[k] += 1
                if true_label == "Approve" and pred != "Approve":
                    fp_counts[k] += 1
                if pred == "Approve":
                    stp_counts[k] += 1
            records_out.append(row_summary)

        n = max(len(df), 1)
        neg_denom = max(neg_total, 1)

        metrics = [
            {
                "era": "1. Rule-Based",
                "accuracy": round(correct_counts["rule"] / n * 100, 1),
                "false_positive_rate": round(fp_counts["rule"] / neg_denom * 100, 1),
                "stp_rate": round(stp_counts["rule"] / n * 100, 1),
                "avg_cost_inr": 2100,
                "avg_tat_hours": 72.0,
            },
            {
                "era": "2. Shallow ML",
                "accuracy": round(correct_counts["ml"] / n * 100, 1),
                "false_positive_rate": round(fp_counts["ml"] / neg_denom * 100, 1),
                "stp_rate": round(stp_counts["ml"] / n * 100, 1),
                "avg_cost_inr": 650,
                "avg_tat_hours": 4.0,
            },
            {
                "era": "3. Deep Learning",
                "accuracy": round(correct_counts["dl"] / n * 100, 1),
                "false_positive_rate": round(fp_counts["dl"] / neg_denom * 100, 1),
                "stp_rate": round(stp_counts["dl"] / n * 100, 1),
                "avg_cost_inr": 240,
                "avg_tat_hours": 0.5,
            },
            {
                "era": "4. GenAI + RAG",
                "accuracy": round(correct_counts["genai"] / n * 100, 1),
                "false_positive_rate": round(fp_counts["genai"] / neg_denom * 100, 1),
                "stp_rate": round(stp_counts["genai"] / n * 100, 1),
                "avg_cost_inr": 150,
                "avg_tat_hours": 0.1,
            },
        ]

        return {"metrics": metrics, "rows": records_out, "total_claims": len(df)}


def parse_uploaded_claim(filename: str, content: str) -> ClaimRecord:
    """Parse an uploaded .json or .txt Indian health claim document into a ClaimRecord."""
    if filename.lower().endswith(".json"):
        data = json.loads(content)
        return ClaimRecord(
            claim_id=str(data.get("claim_id", "CLM-JSON-001")),
            patient_name=str(data.get("patient_name", "Uploaded Insured")),
            patient_age=int(data.get("patient_age", 45)),
            gender=str(data.get("gender", "M")),
            city_tier=str(data.get("city_tier", "Tier 1")),
            hospital_name=str(data.get("hospital_name", "Uploaded Hospital")),
            policy_type=str(data.get("policy_type", "Health Indemnity")),
            sum_insured_inr=float(data.get("sum_insured_inr", 500_000)),
            policy_tenure_years=float(data.get("policy_tenure_years", 3)),
            claimed_amount_inr=float(data.get("claimed_amount_inr", 100_000)),
            room_rent_per_day=float(data.get("room_rent_per_day", 5_000)),
            room_limit_per_day=float(data.get("room_limit_per_day", 5_000)),
            length_of_stay=int(data.get("length_of_stay", 3)),
            prior_claims_90d=int(data.get("prior_claims_90d", 0)),
            icd_code_submitted=str(data.get("icd_code_submitted", "R69")),
            clinical_notes=str(data.get("clinical_notes", "")),
            missing_fields_count=int(data.get("missing_fields_count", 0)),
            bill_tamper_score=float(data.get("bill_tamper_score", 0.05)),
        )

    # Key-value + free-text parser for .txt discharge summaries
    def _num(pattern: str, default: float) -> float:
        m = re.search(pattern, content, re.IGNORECASE)
        if not m:
            return default
        return float(m.group(1).replace(",", "").strip())

    def _str(pattern: str, default: str) -> str:
        m = re.search(pattern, content, re.IGNORECASE)
        return m.group(1).strip() if m else default

    notes_split = re.split(r"DISCHARGE SUMMARY.*?:\s*", content, flags=re.IGNORECASE | re.DOTALL)
    notes_text = notes_split[1].strip() if len(notes_split) > 1 else content.strip()

    no_tamper = bool(re.search(r"no\s+(?:invoice\s+|bill\s+)?tampering", content.lower()))
    tamper = 0.82 if (not no_tamper and any(k in content.lower() for k in ["font mismatch", "blurred", "tamper"])) else 0.05
    missing = 3 if "missing mandatory" in content.lower() else (2 if "missing" in content.lower() else 0)

    return ClaimRecord(
        claim_id=_str(r"CLAIM_ID:\s*([^\n]+)", "CLM-TXT-UPLOAD"),
        patient_name=_str(r"PATIENT:\s*([^|\n]+)", "Uploaded Patient"),
        patient_age=int(_num(r"Age:\s*(\d+)", 45)),
        gender=_str(r"Gender:\s*([MF])", "M"),
        hospital_name=_str(r"HOSPITAL:\s*([^\n]+)", "Uploaded Network Hospital"),
        policy_type=_str(r"POLICY:\s*([^|\n]+)", "Health Indemnity"),
        sum_insured_inr=_num(r"Sum Insured:\s*(?:Rs\.?\s*)?([\d,]+)", 500_000),
        policy_tenure_years=_num(r"Tenure:\s*([\d.]+)", 3.0),
        room_rent_per_day=_num(r"ROOM_RENT:\s*(?:Rs\.?\s*)?([\d,]+)", 5_000),
        room_limit_per_day=_num(r"Policy Limit:\s*(?:Rs\.?\s*)?([\d,]+)", 5_000),
        length_of_stay=int(_num(r"LOS:\s*(\d+)", 4)),
        claimed_amount_inr=_num(r"CLAIMED_AMOUNT:\s*(?:Rs\.?\s*)?([\d,]+)", 100_000),
        prior_claims_90d=int(_num(r"PRIOR_CLAIMS_90D:\s*(\d+)", 0)),
        clinical_notes=notes_text,
        missing_fields_count=missing,
        bill_tamper_score=tamper,
    )


def analyze_multilingual_note(text: str) -> dict[str, Any]:
    """Compare NLP Generations (Regex vs TF-IDF ML vs BioBERT/IndicBERT vs GenAI) on Indian text."""
    t = text.lower()
    dictionary = [
        ("ghutne mein dard", "Knee Pain", "M25.5", "Rs 45,000–1,80,000"),
        ("knee ka dard", "Knee Pain / Arthropathy", "M25.5", "Rs 45,000–1,80,000"),
        ("tez bukhar", "High-Grade Pyrexia", "R50.9", "Rs 18,000"),
        ("bukhar", "Fever", "R50.9", "Rs 18,000"),
        ("ns1", "Dengue Fever (NS1 Positive)", "A90", "Rs 55,000–85,000"),
        ("platelets", "Thrombocytopenia / Dengue Workup", "A90", "Rs 60,000"),
        ("saans phoolna", "Dyspnea / Asthma Exacerbation", "J45.9", "Rs 42,000"),
        ("kamar dard", "Low Back Pain / Lumbago", "M54.5", "Rs 35,000–1,50,000"),
        ("chest pain", "Acute Coronary Syndrome / Angina", "I21.9", "Rs 2,50,000–5,40,000"),
        ("dil ka daura", "Acute Myocardial Infarction", "I21.9", "Rs 3,50,000–5,50,000"),
    ]
    matched = [item for item in dictionary if item[0] in t]
    negated = bool(re.search(r"\b(no h/o|no history of|ruled out|negative for)\b", t))

    english_only_hits = [m for m in matched if m[0] in {"chest pain", "platelets", "ns1"}]
    regex_out = (
        f"Matched keyword(s): {', '.join(m[0] for m in english_only_hits)} (F1 ~0.45)"
        if english_only_hits
        else "NO MATCH — Failed on Hinglish / vernacular terminology (F1 ~0.45)"
    )
    ml_out = (
        f"TF-IDF + SVM predicts '{matched[0][1]}' (Low confidence: 0.62; struggles with code-switching)"
        if english_only_hits
        else "Unmapped out-of-vocabulary tokens -> Routed to manual translator (+18 min)"
    )
    dl_out = (
        f"IndicBERT / BioBERT detected: {', '.join(f'{m[1]} [{m[2]}]' for m in matched)} | Negation handled: {negated}"
        if matched
        else "IndicBERT extracted general symptom tokens (Confidence 0.84)"
    )
    genai_out = (
        f"Primary ICD-10: {matched[-1][2]} ({matched[-1][1]}). "
        f"{'Negated comorbidities excluded cleanly. ' if negated else ''}"
        f"Estimated Revenue Leakage Guarded: {matched[-1][3]}."
        if matched
        else "Zero-shot LLM extracted clinical summary & flagged need for discharge ICD verification."
    )

    return {
        "regex": regex_out,
        "ml": ml_out,
        "dl": dl_out,
        "genai": genai_out,
        "primary_icd": matched[-1][2] if matched else "R69",
    }


def compute_gradient_descent_demo(epoch: int) -> dict[str, Any]:
    """Run real batch gradient descent steps on a 2D Indian claim dataset for visual intuition."""
    rng = np.random.default_rng(7)
    # Two clusters: Clean low-risk claims (low SI + 0-1 prior) vs Risk/Review claims (>=45% SI or >=2 prior)
    x_clean = np.column_stack([rng.uniform(0.06, 0.38, 28), rng.uniform(0.0, 0.95, 28)])
    x_risk_hi = np.column_stack([rng.uniform(0.45, 0.94, 24), rng.uniform(0.0, 0.95, 24)])
    x_risk_pr = np.column_stack([rng.uniform(0.16, 0.88, 16), rng.uniform(1.85, 4.2, 16)])
    x_risk = np.vstack([x_risk_hi, x_risk_pr])
    X = np.vstack([x_clean, x_risk])
    y = np.array([0] * len(x_clean) + [1] * len(x_risk))  # 0 = Approve, 1 = Flag/Review/Deny

    # Standardize for smooth gradient steps
    X_mean = X.mean(axis=0)
    X_std = X.std(axis=0)
    Xn = (X - X_mean) / X_std

    # Poor initial weights (before learning) that visibly rotate into diagonal separator
    w = np.array([-0.9, 0.25])
    b = 0.72
    lr = 0.65
    losses = []

    for step in range(epoch + 1):
        z = Xn @ w + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))
        loss = -np.mean(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9))
        losses.append(round(float(loss), 3))
        if step < epoch:
            grad_w = (Xn.T @ (p - y)) / len(y)
            grad_b = np.mean(p - y)
            w = w - lr * grad_w
            b = b - lr * grad_b

    z_final = Xn @ w + b
    preds = (1.0 / (1.0 + np.exp(-z_final)) >= 0.5).astype(int)
    acc = float(np.mean(preds == y) * 100)

    # Convert line w0 * ((x0 - m0)/s0) + w1 * ((x1 - m1)/s1) + b = 0 back to original coords
    x0_line = np.linspace(0.05, 0.95, 40)
    if abs(w[1]) > 1e-4:
        x1_line = X_mean[1] - (X_std[1] / w[1]) * (w[0] * (x0_line - X_mean[0]) / X_std[0] + b)
    else:
        x1_line = np.full_like(x0_line, X_mean[1])

    return {
        "x_clean": x_clean,
        "x_risk": x_risk,
        "x0_line": x0_line,
        "x1_line": x1_line,
        "accuracy": round(acc, 1),
        "loss": losses[-1],
        "losses": losses,
        "weights": (round(float(w[0]), 2), round(float(w[1]), 2), round(float(b), 2)),
    }
