"""NIA Pune · MDP P859 — Single-Claim AI Evolution Studio (Consulting Edition).

Clean McKinsey/BCG-inspired executive layout for 30–35 minute MDP sessions:
  - Compact Top Control Bar (Dropdown + Prev/Next + Collapsible Q&A Editor + Optional Upload Modal)
  - 100% full-width analysis canvas (zero horizontal overflow)
  - Crisp 15–16px / 18–20px classroom typography on high-contrast light cards
  - 3-line executive Overview cards ("Verdict -> What It Saw -> Insurance Impact")
  - Full interactive drill-downs for Era 1 (Rules), Era 2 (GD, SVM, RF vs XGBoost),
    Era 3 (LSTM, BioBERT, CNN), and Era 4 (GenAI RAG, Hallucination Toggle & IRDAI HITL).

Run locally:
    .venv\\Scripts\\python.exe app.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from nicegui import events, ui
import plotly.graph_objects as go

from claims_engine import (
    ClaimsAIEngine,
    ClaimRecord,
    EraResult,
    classify_vs_ground_truth,
    compute_gradient_descent_demo,
    format_inr,
    parse_uploaded_claim,
)

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_DIR = BASE_DIR / "sample_data"
PARTICIPANT_DIR = BASE_DIR / "participant_sample_claims"

ENGINE = ClaimsAIEngine()

PRESET_CLAIMS: dict[str, tuple[str, Path]] = {
    "dengue_fp": (
        "1. Dengue + Diabetes (PED False Positive)",
        SAMPLE_DIR / "claim_01_dengue_ped_false_positive.txt",
    ),
    "cardiac_hitl": (
        "2. Cardiac PTCA Rs 5.4L (IRDAI >5L + Room Cap)",
        SAMPLE_DIR / "claim_02_cardiac_ptca_5_4L.json",
    ),
    "hinglish_fraud": (
        "3. Nashik Knee Pain (Hinglish + Upcoding)",
        SAMPLE_DIR / "claim_03_hinglish_ortho_upcoding.txt",
    ),
    "year1_ped": (
        "4. Year-1 DKA (Genuine PED Exclusion)",
        SAMPLE_DIR / "claim_04_year1_ped_exclusion.txt",
    ),
    "split_billing": (
        "5. Nagpur Split Billing (4 Claims in 90d)",
        SAMPLE_DIR / "claim_05_temporal_split_billing.json",
    ),
    "missing_docs": (
        "6. Missing Angio CD & Stent Sticker",
        SAMPLE_DIR / "claim_06_missing_stent_docs.txt",
    ),
    "p_ectopic": (
        "7. [Participant] Ectopic Emergency vs Maternity Wait",
        PARTICIPANT_DIR / "p01_ectopic_emergency_vs_maternity.json",
    ),
    "p_ayush": (
        "8. [Participant] NABH AYUSH Inpatient Stay",
        PARTICIPANT_DIR / "p02_ayush_panchakarma_kottakkal.txt",
    ),
    "p_alcohol": (
        "9. [Participant] Hinglish Trauma + Negated Alcohol",
        PARTICIPANT_DIR / "p03_hinglish_trauma_alcohol_negation.txt",
    ),
    "p_oncology": (
        "10. [High Complexity] Daycare Oncology Rs 6.2L (LSTM False Alarm)",
        PARTICIPANT_DIR / "p04_oncology_immunotherapy_daycare_6_2L.json",
    ),
    "p_consumables": (
        "11. [Extreme Complexity] AI-Synthesised Deepfake Note (All AI Blind Spot)",
        PARTICIPANT_DIR / "p05_consumables_padding_upcoded_mesh.txt",
    ),
    "p_cataract": (
        "12. [Extreme Complexity] Conflicting Clauses: Cataract vs Vitrectomy",
        PARTICIPANT_DIR / "p06_cataract_sublimit_40k.json",
    ),
}

PRESET_KEYS = list(PRESET_CLAIMS.keys())


def decision_pill_cls(decision: str) -> str:
    if decision == "Approve":
        return "bg-emerald-50 text-emerald-800 border border-emerald-300"
    if decision == "Deny":
        return "bg-rose-50 text-rose-800 border border-rose-300"
    return "bg-amber-50 text-amber-800 border border-amber-300"


def decision_label(decision: str) -> str:
    if decision == "Approve":
        return "APPROVED"
    if decision == "Deny":
        return "DECLINED"
    if decision == "Query_or_Review":
        return "REVIEW / HITL"
    return decision.upper()


def error_badge_cls(tone: str) -> str:
    if tone == "emerald":
        return "bg-emerald-50 text-emerald-800 border border-emerald-300"
    if tone == "rose":
        return "bg-rose-50 text-rose-800 border border-rose-300"
    return "bg-amber-50 text-amber-900 border border-amber-300"


def render_error_banner(title: str, short_truth: str, model_pred: str, error_eval: dict[str, str]) -> None:
    """Shared participant comparison strip: Actual vs Model Says & Why Correct/FP/FN."""
    bg = "bg-emerald-50/70 border-emerald-200" if error_eval["tone"] == "emerald" else (
        "bg-rose-50/80 border-rose-300" if error_eval["tone"] == "rose" else "bg-amber-50/80 border-amber-300"
    )
    model_says = error_eval.get("model_says", decision_label(model_pred))
    with ui.column().classes(f"w-full rounded-lg border px-3.5 py-2.5 gap-1 {bg}"):
        with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
            with ui.row().classes("items-center gap-2 flex-wrap"):
                ui.label(title).classes("text-xs font-bold uppercase tracking-wider text-slate-500")
                ui.label(f"Actual: {short_truth}").classes("text-sm font-bold text-slate-900")
                ui.label("|").classes("text-slate-400")
                ui.label(f"Model Says: {model_says}").classes("text-sm font-bold text-slate-900")
            ui.label(error_eval["badge"]).classes(
                f"px-2.5 py-0.5 rounded-full text-xs font-bold shrink-0 {error_badge_cls(error_eval['tone'])}"
            )
        ui.label(f"Why {error_eval['status']}: {error_eval['detail']}").classes("text-[13px] text-slate-700 leading-snug")


def _plotly_consulting_layout(**kwargs: Any) -> dict[str, Any]:
    base = dict(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(color="#0F172A", family="Inter, Segoe UI, sans-serif", size=12),
        margin=dict(l=48, r=20, t=40, b=40),
        autosize=True,
    )
    base.update(kwargs)
    return base


def inject_theme() -> None:
    ui.dark_mode(False)
    ui.add_head_html(
        """
        <style>
            html, body {
                background: #F4F6FA !important;
                color: #0F172A;
                font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
                overflow-x: hidden;
            }
            .exec-card {
                background: #FFFFFF;
                border: 1px solid #DCE3EC;
                border-radius: 12px;
                box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
                min-width: 0;
            }
            .exec-subcard {
                background: #F8FAFC;
                border: 1px solid #E2E8F0;
                border-radius: 8px;
                min-width: 0;
            }
            .q-tab {
                color: #475569 !important;
                font-weight: 600;
            }
            .q-tab--active {
                color: #0F1E36 !important;
                background: #EFF6FF !important;
                border-radius: 8px 8px 0 0;
            }
        </style>
        """
    )


@ui.page("/")
def main_page() -> None:
    inject_theme()

    default_path = PRESET_CLAIMS["dengue_fp"][1]
    initial_claim = parse_uploaded_claim(default_path.name, default_path.read_text(encoding="utf-8"))
    active_state: dict[str, Any] = {
        "preset": "dengue_fp",
        "guardrails": True,
        "editor_open": False,
        "custom_label": None,
        "change_source": None,
        "prev_snapshot": None,
    }

    # -------------------- HEADER BAR --------------------
    with ui.header().classes("bg-[#0F1E36] text-white px-6 py-3 items-center justify-between shadow-sm"):
        with ui.row().classes("items-center gap-3 min-w-0"):
            ui.icon("health_and_safety", size="34px").classes("text-sky-300 shrink-0")
            with ui.column().classes("gap-0.5 min-w-0"):
                ui.label("NIA PUNE · MDP P859 · EXECUTIVE CLAIMS AI STUDIO").classes(
                    "text-lg md:text-2xl font-extrabold tracking-wide text-white leading-tight truncate"
                )
                ui.label("One Claim Across Four AI Eras: Rules → Machine Learning → Deep Learning → GenAI").classes(
                    "text-xs md:text-sm font-medium text-sky-300 truncate"
                )

        with ui.row().classes("items-center gap-2 shrink-0"):
            txt_samples = [
                ("Case 01 · Dengue + Diabetes (.txt)", SAMPLE_DIR / "claim_01_dengue_ped_false_positive.txt"),
                ("Case 02 · Cardiac PTCA Rs 5.4L (.txt)", SAMPLE_DIR / "claim_02_cardiac_ptca_5_4L.txt"),
                ("Case 03 · Hinglish Ortho Upcoding (.txt)", SAMPLE_DIR / "claim_03_hinglish_ortho_upcoding.txt"),
                ("Case 04 · Year-1 DKA Exclusion (.txt)", SAMPLE_DIR / "claim_04_year1_ped_exclusion.txt"),
                ("Case 05 · Split Billing 4x90d (.txt)", SAMPLE_DIR / "claim_05_temporal_split_billing.txt"),
                ("Case 06 · Missing Stent Docs (.txt)", SAMPLE_DIR / "claim_06_missing_stent_docs.txt"),
                ("Case 07 · Ectopic vs Maternity (.txt)", PARTICIPANT_DIR / "p01_ectopic_emergency_vs_maternity.txt"),
                ("Case 08 · NABH AYUSH Panchakarma (.txt)", PARTICIPANT_DIR / "p02_ayush_panchakarma_kottakkal.txt"),
                ("Case 09 · Hinglish Alcohol Negated (.txt)", PARTICIPANT_DIR / "p03_hinglish_trauma_alcohol_negation.txt"),
                ("Case 10 · Daycare Oncology Rs 6.2L (.txt)", PARTICIPANT_DIR / "p04_oncology_immunotherapy_daycare_6_2L.txt"),
                ("Case 11 · AI Deepfake Consumables (.txt)", PARTICIPANT_DIR / "p05_consumables_padding_upcoded_mesh.txt"),
                ("Case 12 · Clause Conflict Cataract (.txt)", PARTICIPANT_DIR / "p06_cataract_sublimit_40k.txt"),
                ("Bonus 13 · Clean Appendicitis Tier-2 (.txt)", PARTICIPANT_DIR / "p07_appendicitis_clean_tier2.txt"),
                ("Bonus 14 · Hinglish Dil Ka Daura (.txt)", PARTICIPANT_DIR / "p08_cardiac_hinglish_dil_ka_daura.txt"),
                ("Bonus 15 · Blurred Seal + Dup Bill (.txt)", PARTICIPANT_DIR / "p09_blurred_bill_duplicate_pharmacy.txt"),
            ]
            with ui.button("Samples (.txt)", icon="folder_open").props("outline dense color=white no-caps").classes("text-xs px-3"):
                with ui.menu().classes("max-h-[72vh] overflow-y-auto w-72"):
                    ui.label("Download any .txt claim -> edit -> Upload").classes(
                        "px-4 py-1.5 text-[11px] font-bold text-slate-500 border-b border-slate-100"
                    )
                    for label, fpath in txt_samples:
                        ui.menu_item(label, on_click=lambda p=fpath: ui.download(p))
                    ui.separator()
                    ui.menu_item(
                        "Participant ChatGPT Guide (.md)",
                        on_click=lambda: ui.download(PARTICIPANT_DIR / "ChatGPT_Comparison_Guide.md"),
                    )

    # -------------------- OPTIONAL UPLOAD MODAL --------------------
    upload_dialog = ui.dialog()
    with upload_dialog, ui.card().classes("w-[460px] max-w-[92vw] p-5 bg-white text-slate-900"):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label("Upload a Single Claim Document").classes("text-lg font-bold text-slate-900")
            ui.button(icon="close", on_click=upload_dialog.close).props("flat round dense color=slate-6")
        ui.label("Accepts .txt discharge summaries or .json claim packets.").classes("text-sm text-slate-600 mb-2")

        async def handle_single_upload(e: events.UploadEventArguments) -> None:
            try:
                text = await e.file.text()
                parsed = parse_uploaded_claim(e.file.name, text)
                active_state["preset"] = "custom"
                active_state["custom_label"] = f"Uploaded: {e.file.name}"
                active_state["change_source"] = f"Uploaded {e.file.name}"
                apply_claim_to_inputs(parsed)
                upload_widget.reset()
                upload_dialog.close()
                refresh_all_views()
                ui.notify(f"Loaded claim from {e.file.name}", type="positive")
            except Exception as exc:
                ui.notify(f"Could not parse {e.file.name}: {exc}", type="negative")

        upload_widget = ui.upload(
            label="Drop or select .txt / .json file",
            auto_upload=True,
            on_upload=handle_single_upload,
        ).props("accept=.txt,.json flat bordered color=primary").classes("w-full")

    # -------------------- FULL-WIDTH CONTAINER --------------------
    with ui.column().classes("w-full max-w-[1380px] mx-auto px-4 md:px-6 py-4 gap-3.5"):
        # 1. TOP CONTROL BAR (Dropdown + Prev/Next + Edit Q&A + Optional Upload)
        with ui.column().classes("w-full exec-card p-3.5 gap-2.5"):
            with ui.row().classes("w-full items-center justify-between gap-3 flex-wrap"):
                with ui.row().classes("items-center gap-2 flex-1 min-w-[280px]"):
                    ui.label("Active Claim:").classes("text-sm font-bold text-slate-700 shrink-0")
                    dropdown_options = {k: title for k, (title, _) in PRESET_CLAIMS.items()}
                    claim_select = ui.select(
                        options=dropdown_options,
                        value="dengue_fp",
                        on_change=lambda e: on_dropdown_change(e.value),
                    ).props("dense outlined options-dense").classes("flex-1 min-w-[240px] max-w-[460px] text-sm font-medium")

                    ui.button(icon="chevron_left", on_click=lambda: step_preset(-1)).props(
                        "outline dense color=slate-8"
                    ).tooltip("Previous Claim")
                    ui.button(icon="chevron_right", on_click=lambda: step_preset(1)).props(
                        "outline dense color=slate-8"
                    ).tooltip("Next Claim")

                with ui.row().classes("items-center gap-2 shrink-0"):
                    edit_toggle_btn = ui.button(
                        "Edit Parameters (Q&A)",
                        icon="tune",
                        on_click=lambda: toggle_editor(),
                    ).props("outline dense no-caps color=slate-8").classes("text-sm px-3")

                    ui.button(
                        "Upload Claim",
                        icon="upload_file",
                        on_click=upload_dialog.open,
                    ).props("unelevated dense no-caps color=primary").classes("text-sm px-3")

            # Slim 1-line summary + live delta banner + plain-English Case Background & AI Challenge
            summary_line = ui.label("").classes("text-sm text-slate-700 bg-slate-50 border border-slate-200 rounded-lg px-3 py-1.5")
            delta_banner = ui.label("").classes(
                "w-full text-xs font-semibold text-emerald-950 bg-emerald-50 border border-emerald-300 rounded-lg px-3.5 py-2"
            )
            delta_banner.visible = False
            case_brief_box = ui.column().classes(
                "w-full bg-blue-50/60 border border-blue-200 rounded-lg px-3.5 py-2.5 gap-1"
            )

            # Collapsible Q&A Editor (collapsed by default!)
            editor_panel = ui.column().classes("w-full pt-2 border-t border-slate-200 gap-2.5")
            editor_panel.visible = False
            with editor_panel:
                with ui.row().classes("w-full grid grid-cols-2 md:grid-cols-4 lg:grid-cols-8 gap-2"):
                    in_id = ui.input("Claim ID", value=initial_claim.claim_id).props("dense outlined").classes("col-span-2")
                    in_hosp = ui.input("Hospital", value=initial_claim.hospital_name).props("dense outlined").classes("col-span-2")
                    in_amt = ui.number("Claimed (Rs)", value=initial_claim.claimed_amount_inr, step=10000).props("dense outlined")
                    in_si = ui.number("Sum Insured", value=initial_claim.sum_insured_inr, step=100000).props("dense outlined")
                    in_room = ui.number("Room/Day", value=initial_claim.room_rent_per_day, step=500).props("dense outlined")
                    in_limit = ui.number("Cap/Day", value=initial_claim.room_limit_per_day, step=500).props("dense outlined")

                with ui.row().classes("w-full grid grid-cols-1 md:grid-cols-12 gap-3 items-center"):
                    in_tenure = ui.number("Tenure (Yrs)", value=initial_claim.policy_tenure_years, min=0, max=20, step=0.5).props(
                        "dense outlined"
                    ).classes("md:col-span-2")
                    in_prior = ui.number("Prior 90d", value=initial_claim.prior_claims_90d, min=0, max=10).props(
                        "dense outlined"
                    ).classes("md:col-span-2")
                    in_missing = ui.number("Missing Docs", value=initial_claim.missing_fields_count, min=0, max=8).props(
                        "dense outlined"
                    ).classes("md:col-span-1")
                    in_expected = ui.select(
                        options={
                            "": "Auto Ground Truth",
                            "Approve": "Valid (Approved)",
                            "Query_or_Review": "Valid (Review/Cap)",
                            "Deny": "Invalid (Declined)",
                        },
                        value="",
                        label="Expected Outcome",
                    ).props("dense outlined").classes("md:col-span-2")
                    with ui.column().classes("md:col-span-3 gap-0"):
                        tamper_lbl = ui.label(f"CNN Bill Tamper Risk: {initial_claim.bill_tamper_score:.2f}").classes(
                            "text-xs font-semibold text-slate-700"
                        )
                        in_tamper = ui.slider(min=0.0, max=1.0, step=0.02, value=initial_claim.bill_tamper_score).props(
                            "label color=deep-purple"
                        )
                        in_tamper.on_value_change(
                            lambda e: tamper_lbl.set_text(f"CNN Bill Tamper Risk: {float(e.value or 0):.2f}")
                        )
                    ui.button(
                        "Apply & Re-Run",
                        icon="play_arrow",
                        on_click=lambda: apply_live_edit(),
                    ).props("unelevated color=primary no-caps").classes("md:col-span-2 h-10 font-semibold")

                in_notes = ui.textarea("Discharge Summary / Clinical Notes", value=initial_claim.clinical_notes).props(
                    "outlined rows=3"
                ).classes("w-full text-sm")

        # 2. ACTUAL GROUND TRUTH + 4-ERA VERDICT SCOREBOARD (Always Visible)
        ground_truth_banner = ui.row().classes(
            "w-full exec-card px-4 py-2.5 items-center justify-between flex-wrap gap-2 border-l-4 border-l-[#0F1E36]"
        )
        verdict_strip = ui.element("div").classes("w-full grid grid-cols-2 lg:grid-cols-4 gap-3")

        # 3. FULL-WIDTH STAGE TABS
        with ui.tabs().classes("w-full bg-white rounded-xl border border-slate-200 px-2 shadow-sm") as stage_tabs:
            st_overview = ui.tab("Overview · 4 Eras", icon="dashboard")
            st_rules = ui.tab("Era 1 · Rules Trace", icon="rule")
            st_ml = ui.tab("Era 2 · ML (GD, SVM, RF vs XGBoost)", icon="hub")
            st_dl = ui.tab("Era 3 · DL (LSTM, BioBERT, CNN)", icon="memory")
            st_genai = ui.tab("Era 4 · GenAI (RAG & IRDAI)", icon="auto_awesome")
            st_nlp = ui.tab("NLP · 6 Generations", icon="translate")

        with ui.tab_panels(stage_tabs, value=st_overview).classes("w-full bg-transparent"):
            panel_overview = ui.tab_panel(st_overview).classes("p-0 pt-1")
            panel_rules = ui.tab_panel(st_rules).classes("p-0 pt-1")
            panel_ml = ui.tab_panel(st_ml).classes("p-0 pt-1")
            panel_dl = ui.tab_panel(st_dl).classes("p-0 pt-1")
            panel_genai = ui.tab_panel(st_genai).classes("p-0 pt-1")
            panel_nlp = ui.tab_panel(st_nlp).classes("p-0 pt-1")

        with panel_overview:
            overview_box = ui.column().classes("w-full gap-3.5")
        with panel_rules:
            rules_box = ui.column().classes("w-full gap-3.5")
        with panel_ml:
            ml_box = ui.column().classes("w-full gap-3.5")
        with panel_dl:
            dl_box = ui.column().classes("w-full gap-3.5")
        with panel_genai:
            genai_box = ui.column().classes("w-full gap-3.5")
        with panel_nlp:
            nlp_box = ui.column().classes("w-full gap-3.5")

    # -------------------- HANDLERS & RENDERERS --------------------
    def toggle_editor() -> None:
        active_state["editor_open"] = not active_state["editor_open"]
        editor_panel.visible = active_state["editor_open"]
        edit_toggle_btn.props(
            "unelevated dense no-caps color=primary" if active_state["editor_open"] else "outline dense no-caps color=slate-8"
        )

    def on_dropdown_change(key: str) -> None:
        if key in PRESET_CLAIMS and key != active_state["preset"]:
            load_preset(key)

    def step_preset(delta: int) -> None:
        cur = active_state["preset"]
        idx = PRESET_KEYS.index(cur) if cur in PRESET_KEYS else 0
        nxt = PRESET_KEYS[(idx + delta) % len(PRESET_KEYS)]
        claim_select.value = nxt
        load_preset(nxt)

    def read_claim_from_inputs() -> ClaimRecord:
        return ClaimRecord(
            claim_id=str(in_id.value or "CLM-DEMO"),
            hospital_name=str(in_hosp.value or "Hospital"),
            claimed_amount_inr=float(0 if in_amt.value is None else in_amt.value),
            sum_insured_inr=float(500_000 if in_si.value is None else in_si.value),
            room_rent_per_day=float(5000 if in_room.value is None else in_room.value),
            room_limit_per_day=float(5000 if in_limit.value is None else in_limit.value),
            policy_tenure_years=float(1 if in_tenure.value is None else in_tenure.value),
            prior_claims_90d=int(0 if in_prior.value is None else in_prior.value),
            missing_fields_count=int(0 if in_missing.value is None else in_missing.value),
            bill_tamper_score=float(0.0 if in_tamper.value is None else in_tamper.value),
            clinical_notes=str(in_notes.value or ""),
            expected_outcome=str(in_expected.value or ""),
        )

    def apply_claim_to_inputs(c: ClaimRecord) -> None:
        in_id.value = c.claim_id
        in_hosp.value = c.hospital_name
        in_amt.value = c.claimed_amount_inr
        in_si.value = c.sum_insured_inr
        in_room.value = c.room_rent_per_day
        in_limit.value = c.room_limit_per_day
        in_tenure.value = c.policy_tenure_years
        in_prior.value = c.prior_claims_90d
        in_missing.value = c.missing_fields_count
        in_expected.value = c.expected_outcome
        in_tamper.value = c.bill_tamper_score
        tamper_lbl.set_text(f"CNN Bill Tamper Risk: {c.bill_tamper_score:.2f}")
        in_notes.value = c.clinical_notes

    def apply_live_edit() -> None:
        active_state["preset"] = "custom"
        active_state["custom_label"] = f"Live Edited: {in_id.value or 'Custom'}"
        active_state["change_source"] = "Q&A Parameter Edit"
        refresh_all_views()

    def load_preset(key: str) -> None:
        active_state["preset"] = key
        active_state["custom_label"] = None
        active_state["change_source"] = None
        _, path = PRESET_CLAIMS[key]
        parsed = parse_uploaded_claim(path.name, path.read_text(encoding="utf-8"))
        apply_claim_to_inputs(parsed)
        refresh_all_views()

    def render_verdict_strip(claim: ClaimRecord, results: dict[str, EraResult], gt: dict[str, Any]) -> None:
        ground_truth_banner.clear()
        with ground_truth_banner:
            with ui.row().classes("items-center gap-3 flex-wrap"):
                ui.label("ACTUAL GROUND TRUTH (EXPECTED):").classes("text-xs font-bold tracking-wider text-slate-500")
                ui.label(gt["validity_label"]).classes(
                    f"px-3 py-1 rounded-full text-xs font-bold {decision_pill_cls(gt['expected_code'])}"
                )
            ui.label(gt["reason"]).classes("text-sm text-slate-700 font-medium")

        verdict_strip.clear()
        meta = [
            ("rule", "ERA 1 · KEYWORD RULES", "border-t-4 border-t-slate-400"),
            ("ml", "ERA 2 · CLASSICAL ML", "border-t-4 border-t-blue-600"),
            ("dl", "ERA 3 · DEEP LEARNING", "border-t-4 border-t-purple-600"),
            ("genai", "ERA 4 · GENAI + IRDAI", "border-t-4 border-t-emerald-600"),
        ]
        with verdict_strip:
            for k, label, top_border in meta:
                r = results[k]
                ev = classify_vs_ground_truth(r.decision, gt["expected_code"])
                with ui.column().classes(f"exec-card px-4 py-3 gap-1.5 {top_border}"):
                    with ui.row().classes("w-full items-center justify-between gap-1"):
                        ui.label(label).classes("text-xs font-bold tracking-wide text-slate-500")
                        ui.label(ev["badge"]).classes(
                            f"px-2 py-0.5 rounded-full text-[10px] font-bold {error_badge_cls(ev['tone'])}"
                        )
                    with ui.row().classes("items-center justify-between w-full"):
                        ui.label(f"Model: {decision_label(r.decision)}").classes(
                            f"px-2.5 py-0.5 rounded-full text-xs font-bold {decision_pill_cls(r.decision)}"
                        )
                        ui.label(f"{r.confidence * 100:.0f}%").classes("text-lg font-bold text-slate-900")

    def render_overview(claim: ClaimRecord, results: dict[str, EraResult], gt: dict[str, Any]) -> None:
        overview_box.clear()
        cards = ENGINE.get_executive_overview_lines(claim, results)
        border_map = {
            "rule": "border-l-4 border-l-slate-400",
            "ml": "border-l-4 border-l-blue-600",
            "dl": "border-l-4 border-l-purple-600",
            "genai": "border-l-4 border-l-emerald-600",
        }
        with overview_box:
            # Strict 3-Line Consulting Cards (2x2 Grid, Full Width, 15-16px Body) + Expected vs Model Check
            with ui.element("div").classes("w-full grid grid-cols-1 lg:grid-cols-2 gap-4"):
                for item in cards:
                    res: EraResult = item["res"]
                    ev = item["error_eval"]
                    with ui.column().classes(f"exec-card p-5 gap-3 {border_map[item['era_id']]}"):
                        with ui.row().classes("w-full items-start justify-between gap-2"):
                            with ui.column().classes("gap-0"):
                                ui.label(item["step"]).classes("text-xs font-bold tracking-wider text-slate-400")
                                ui.label(item["title"]).classes("text-xl font-bold text-slate-900")
                            with ui.row().classes("items-center gap-2 shrink-0"):
                                ui.label(decision_label(res.decision)).classes(
                                    f"px-3 py-1 rounded-full text-xs font-bold {decision_pill_cls(res.decision)}"
                                )
                                ui.label(f"{res.confidence * 100:.0f}%").classes("text-xl font-bold text-slate-900")

                        render_error_banner("Expected vs Model", gt["short_truth"], res.decision, ev)

                        with ui.column().classes("w-full gap-1.5"):
                            with ui.row().classes("items-baseline gap-2 no-wrap"):
                                ui.label("What it saw:").classes("text-[15px] font-bold text-slate-800 shrink-0")
                                ui.label(item["what_it_saw"]).classes("text-[15px] text-slate-700 leading-relaxed")
                            with ui.row().classes("items-baseline gap-2 no-wrap"):
                                ui.label("Impact:").classes("text-[15px] font-bold text-slate-800 shrink-0")
                                ui.label(item["impact"]).classes("text-[15px] text-slate-700 leading-relaxed")

                        with ui.row().classes(
                            "w-full items-center justify-between bg-slate-50 border border-slate-200 rounded-lg px-3.5 py-2 text-sm"
                        ):
                            ui.label(f"Output: {item['payout_label']}").classes("font-semibold text-slate-800")
                            ui.label(f"TAT: {res.estimated_tat}").classes("font-medium text-slate-600")

            # Clean Executive Benchmark Chart
            with ui.column().classes("exec-card p-4"):
                eras = ["1. Keyword Rules", "2. Classical ML", "3. Deep Learning", "4. GenAI + IRDAI"]
                deck_acc = [65, 78, 88, 93]
                confs = [round(results[k].confidence * 100, 1) for k in ["rule", "ml", "dl", "genai"]]
                fig = go.Figure()
                fig.add_trace(
                    go.Bar(
                        name="Industry Benchmark Accuracy (%)",
                        x=eras,
                        y=deck_acc,
                        marker_color=["#94A3B8", "#2563EB", "#7C3AED", "#059669"],
                        text=[f"~{v}%" for v in deck_acc],
                        textposition="outside",
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        name="Active Claim Confidence (%)",
                        x=eras,
                        y=confs,
                        mode="lines+markers+text",
                        text=[f"{v:.0f}%" for v in confs],
                        textposition="top center",
                        line=dict(color="#D97706", width=3),
                        marker=dict(size=9),
                    )
                )
                fig.update_layout(
                    **_plotly_consulting_layout(
                        title=f"{claim.claim_id}: Industry Accuracy Benchmark vs. Model Confidence",
                        height=250,
                        yaxis=dict(range=[0, 118], title="%", gridcolor="#E2E8F0"),
                        legend=dict(orientation="h", y=-0.22),
                    )
                )
                ui.plotly(fig).classes("w-full")

    def render_rules_stage(claim: ClaimRecord, rule_res: EraResult, gt: dict[str, Any]) -> None:
        rules_box.clear()
        trace = ENGINE.get_rule_trace(claim)
        nlp = ENGINE._extract_nlp_signals(claim)
        ev_rule = ENGINE.explain_prediction_for_claim("Keyword Rules", rule_res.decision, claim, nlp, gt, kind="rule")
        with rules_box:
            with ui.column().classes("exec-card p-5 gap-3"):
                with ui.row().classes("w-full items-center justify-between"):
                    with ui.column().classes("gap-0"):
                        ui.label(f"Era 1 · Rule-Based Audit Trace on {claim.claim_id}").classes("text-xl font-bold text-slate-900")
                        ui.label(
                            f"Evaluating {claim.hospital_name} (Rs {format_inr(claim.claimed_amount_inr)}) with static IF-THEN rules."
                        ).classes("text-[15px] text-slate-600")
                    ui.label(decision_label(rule_res.decision)).classes(
                        f"px-3 py-1 rounded-full text-xs font-bold {decision_pill_cls(rule_res.decision)}"
                    )

                render_error_banner("Rule-Based Verdict", gt["short_truth"], rule_res.decision, ev_rule)

                for row in trace:
                    st = row["status"]
                    if st == "FALSE ALARM":
                        badge_cls = "bg-rose-50 text-rose-800 border border-rose-300"
                        border_cls = "border-l-rose-500"
                    elif st == "BLIND SPOT":
                        badge_cls = "bg-purple-50 text-purple-800 border border-purple-300"
                        border_cls = "border-l-purple-500"
                    elif st == "TRIGGERED":
                        badge_cls = "bg-amber-50 text-amber-800 border border-amber-300"
                        border_cls = "border-l-amber-500"
                    else:
                        badge_cls = "bg-emerald-50 text-emerald-800 border border-emerald-300"
                        border_cls = "border-l-emerald-500"

                    with ui.row().classes(
                        f"w-full items-center justify-between exec-subcard p-3.5 border-l-4 {border_cls} gap-3"
                    ):
                        with ui.column().classes("gap-0.5 flex-1 min-w-0"):
                            ui.label(row["rule"]).classes("text-[15px] font-bold text-slate-900")
                            ui.label(row["condition"]).classes("text-xs font-mono text-slate-500")
                            ui.label(row["detail"]).classes("text-[15px] text-slate-700")
                        ui.label(st).classes(f"px-3 py-1 rounded-full text-xs font-bold shrink-0 {badge_cls}")

    def render_ml_stage(claim: ClaimRecord, ml_res: EraResult, gt: dict[str, Any]) -> None:
        ml_box.clear()
        ml_data = ENGINE.get_classical_ml_deep_dive(claim)
        nlp = ENGINE._extract_nlp_signals(claim)
        ev_ml = ENGINE.explain_prediction_for_claim("Classical ML", ml_res.decision, claim, nlp, gt, kind="ml")
        with ml_box:
            with ui.column().classes("exec-card p-4 gap-2"):
                render_error_banner(f"Era 2 Classical ML ({claim.claim_id})", gt["short_truth"], ml_res.decision, ev_ml)

            # 4 Classical ML Models Side-by-Side (each with Model Says + Why Correct/FP/FN!)
            with ui.element("div").classes("w-full grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-3"):
                for m in ml_data["models"]:
                    mev = m["error_eval"]
                    with ui.column().classes("exec-card p-4 gap-1.5 border-t-4 border-t-blue-600"):
                        with ui.row().classes("w-full items-start justify-between gap-1"):
                            ui.label(m["name"]).classes("text-base font-bold text-slate-900")
                            ui.label(mev["badge"]).classes(
                                f"px-2 py-0.5 rounded-full text-[10px] font-bold shrink-0 {error_badge_cls(mev['tone'])}"
                            )
                        ui.label(m["role"]).classes("text-xs font-semibold text-blue-700")
                        with ui.row().classes("items-center justify-between w-full mt-1"):
                            ui.label(f"Model: {decision_label(m['pred'])}").classes(
                                f"px-2.5 py-0.5 rounded-full text-xs font-bold {decision_pill_cls(m['pred'])}"
                            )
                            ui.label(f"{m['conf']}%").classes("text-lg font-bold text-slate-900")
                        with ui.column().classes("w-full bg-slate-50 border border-slate-200 rounded p-2 gap-0.5"):
                            ui.label(f"Model Says: {mev['model_says']}").classes("text-xs font-bold text-slate-900")
                            ui.label(f"Why {mev['status']}: {mev['detail']}").classes("text-xs text-slate-700 leading-snug")
                        ui.label(m["case_note"]).classes("text-xs text-slate-700 font-medium leading-snug")
                        ui.label(m["india_note"]).classes("text-[11px] text-slate-500 leading-snug")

            # Random Forest (Parallel) vs XGBoost (Sequential)
            tally = ml_data["vote_tally"]
            drv = ml_data["claim_drivers"]
            with ui.element("div").classes("w-full grid grid-cols-1 xl:grid-cols-2 gap-3.5"):
                with ui.column().classes("exec-card p-5 gap-3"):
                    with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                        ui.label("Random Forest · Parallel Tree Voting").classes("text-lg font-bold text-slate-900")
                        ui.label(
                            f"Tally: {tally['Approve']} Approved · {tally['Query_or_Review']} Review · {tally['Deny']} Declined"
                        ).classes("px-2.5 py-0.5 rounded-full bg-blue-50 text-blue-800 border border-blue-200 text-xs font-bold")
                    ui.label(
                        f"12 independent trees inspect {drv['hospital']} (Claim {drv['si_pct']}% of SI, {drv['room_txt']}, {drv['prior_90d']} prior) simultaneously and take a majority vote."
                    ).classes("text-[15px] text-slate-600")
                    with ui.element("div").classes("w-full grid grid-cols-3 sm:grid-cols-4 gap-2"):
                        for tv in ml_data["tree_votes"]:
                            with ui.column().classes("exec-subcard p-2 items-center gap-1"):
                                ui.label(tv["tree"]).classes("text-xs font-semibold text-slate-500")
                                ui.label(decision_label(tv["vote"]).split("/")[0].strip()).classes(
                                    f"px-2 py-0.5 rounded-full text-[11px] font-bold {decision_pill_cls(tv['vote'])}"
                                )

                with ui.column().classes("exec-card p-5 gap-2.5"):
                    ui.label("XGBoost / Gradient Boosting · Sequential Error Correction").classes(
                        "text-lg font-bold text-slate-900"
                    )
                    ui.label(
                        f"How XGBoost scored {drv['claim_id']} ({drv['hospital']}, Rs {drv['claimed_inr']}): each tree sequentially refines the risk score."
                    ).classes("text-[15px] text-slate-600")
                    ui.label(
                        f"Inputs: Claim {drv['si_pct']}% of SI · {drv['room_txt']} · Tenure {drv['tenure']} · Prior 90d: {drv['prior_90d']} · Missing: {drv['missing']} -> Final Risk: {drv['final_risk']}%"
                    ).classes("text-xs font-semibold text-blue-900 bg-blue-50 border border-blue-200 rounded-lg px-3 py-1.5")
                    stages = ml_data["gb_stages"]
                    fig_gb = go.Figure(
                        go.Scatter(
                            x=[s["stage"] for s in stages],
                            y=[s["risk_pct"] for s in stages],
                            mode="lines+markers+text",
                            text=[f"{s['risk_pct']}%" for s in stages],
                            textposition="top center",
                            line=dict(color="#2563EB", width=3),
                            marker=dict(size=8, color="#1D4ED8"),
                        )
                    )
                    fig_gb.update_layout(
                        **_plotly_consulting_layout(
                            title=dict(text=f"{drv['claim_id']}: Risk Refinement Across Boosting Rounds", font=dict(size=13)),
                            height=210,
                            yaxis=dict(range=[0, 115], title="Review / Fraud Risk (%)", gridcolor="#E2E8F0"),
                        )
                    )
                    ui.plotly(fig_gb).classes("w-full")

            # SVM RBF Contour + Gradient Descent Stepper
            with ui.element("div").classes("w-full grid grid-cols-1 xl:grid-cols-2 gap-3.5"):
                with ui.column().classes("exec-card p-5 gap-2"):
                    ui.label("SVM (RBF Kernel) · Non-Linear Fraud Boundary").classes("text-lg font-bold text-slate-900")
                    ui.label(
                        f"Gold star = {drv['hospital']} ({drv['claim_id']}: {drv['si_pct']}% SI, {drv['room_pct']}% Room Cap) vs. curved SVM RBF boundary & margin."
                    ).classes("text-[15px] text-slate-600")
                    surf = ml_data["svm_surface"]
                    fig_svm = go.Figure()
                    fig_svm.add_trace(
                        go.Contour(
                            x=surf["x_pct"],
                            y=surf["y_room_pct"],
                            z=surf["z_risk"],
                            colorscale=[[0, "#DBEAFE"], [0.5, "#F8FAFC"], [1, "#FEE2E2"]],
                            opacity=0.9,
                            showscale=False,
                            hoverinfo="skip",
                            contours=dict(coloring="heatmap", showlines=False),
                        )
                    )
                    fig_svm.add_trace(
                        go.Contour(
                            x=surf["x_pct"],
                            y=surf["y_room_pct"],
                            z=surf["z_risk"],
                            showscale=False,
                            hoverinfo="skip",
                            contours=dict(coloring="none", start=35, end=65, size=30),
                            line=dict(color="#64748B", width=1.2, dash="dot"),
                            name="SVM Margin",
                        )
                    )
                    fig_svm.add_trace(
                        go.Contour(
                            x=surf["x_pct"],
                            y=surf["y_room_pct"],
                            z=surf["z_risk"],
                            showscale=False,
                            hoverinfo="skip",
                            contours=dict(coloring="none", start=50, end=50, size=10),
                            line=dict(color="#1E3A8A", width=2.5),
                            name="RBF Decision Boundary",
                        )
                    )
                    fig_svm.add_trace(
                        go.Scatter(
                            x=surf["sample_clean_x"],
                            y=surf["sample_clean_y"],
                            mode="markers",
                            name="Approved (Clean)",
                            marker=dict(color="#059669", size=7),
                        )
                    )
                    fig_svm.add_trace(
                        go.Scatter(
                            x=surf["sample_risk_x"],
                            y=surf["sample_risk_y"],
                            mode="markers",
                            name="Declined / Review",
                            marker=dict(color="#DC2626", size=7, symbol="x"),
                        )
                    )
                    star_pos_svm = "top right" if surf["claim_x"] < 24 else ("top left" if surf["claim_x"] > 76 else "top center")
                    fig_svm.add_trace(
                        go.Scatter(
                            x=[surf["claim_x"]],
                            y=[surf["claim_y"]],
                            mode="markers+text",
                            name="THIS CLAIM",
                            text=["THIS CLAIM"],
                            textposition=star_pos_svm,
                            marker=dict(color="#F59E0B", size=16, symbol="star", line=dict(color="#0F172A", width=1.5)),
                        )
                    )
                    fig_svm.update_layout(
                        **_plotly_consulting_layout(
                            height=305,
                            margin=dict(l=54, r=20, t=58, b=46),
                            xaxis=dict(title="Claim Amount (% of Sum Insured)", range=[0, 100], gridcolor="#E2E8F0"),
                            yaxis=dict(title="Room Rent (% of Policy Cap)", range=[-6, 172], gridcolor="#E2E8F0"),
                            legend=dict(orientation="h", y=1.04, yanchor="bottom", x=0.5, xanchor="center", font=dict(size=10.5)),
                        )
                    )
                    ui.plotly(fig_svm).classes("w-full")

                with ui.column().classes("exec-card p-5 gap-2"):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label("Logistic Regression · Gradient Descent").classes("text-lg font-bold text-slate-900")
                        gd_badge = ui.label("Epoch 15 · Acc --%").classes(
                            "px-3 py-0.5 rounded-full bg-blue-50 text-blue-800 border border-blue-200 text-xs font-bold"
                        )
                    ui.label(
                        f"Drag the training step slider to watch Logistic Regression rotate its line around {drv['hospital']} ({drv['si_pct']}% SI, {drv['prior_90d']} prior)."
                    ).classes("text-[15px] text-slate-600")

                    with ui.row().classes("w-full items-center gap-2"):
                        ep_slider = ui.slider(min=0, max=25, step=1, value=15).props("label color=primary").classes("flex-1")
                        ui.button("Epoch 0", on_click=lambda: ep_slider.set_value(0)).props("dense outline color=slate-7 text-xs")
                        ui.button("Train (25)", on_click=lambda: ep_slider.set_value(25)).props("dense outline color=positive text-xs")

                    gd_plot_box = ui.column().classes("w-full")

                    def draw_gd() -> None:
                        ep = int(ep_slider.value or 0)
                        gd = compute_gradient_descent_demo(ep)
                        gd_badge.set_text(f"Epoch {ep} · Acc: {gd['accuracy']}% · Loss: {gd['loss']}")
                        fig_gd = go.Figure()
                        fig_gd.add_trace(
                            go.Scatter(
                                x=gd["x_clean"][:, 0] * 100,
                                y=gd["x_clean"][:, 1],
                                mode="markers",
                                name="Approved",
                                marker=dict(color="#059669", size=8),
                            )
                        )
                        fig_gd.add_trace(
                            go.Scatter(
                                x=gd["x_risk"][:, 0] * 100,
                                y=gd["x_risk"][:, 1],
                                mode="markers",
                                name="Declined / Review",
                                marker=dict(color="#DC2626", size=8, symbol="x"),
                            )
                        )
                        fig_gd.add_trace(
                            go.Scatter(
                                x=gd["x0_line"] * 100,
                                y=gd["x1_line"],
                                mode="lines",
                                name="Linear Boundary",
                                line=dict(color="#2563EB", width=3),
                            )
                        )
                        star_pos_gd = "top left" if surf["claim_x"] > 76 else "top right"
                        fig_gd.add_trace(
                            go.Scatter(
                                x=[surf["claim_x"]],
                                y=[surf["claim_prior"]],
                                mode="markers+text",
                                name="THIS CLAIM",
                                text=["THIS CLAIM"],
                                textposition=star_pos_gd,
                                marker=dict(color="#F59E0B", size=15, symbol="star", line=dict(color="#0F172A", width=1.5)),
                            )
                        )
                        fig_gd.update_layout(
                            **_plotly_consulting_layout(
                                height=265,
                                margin=dict(l=50, r=20, t=58, b=46),
                                xaxis=dict(title="Claim (% of Sum Insured)", range=[0, 100], gridcolor="#E2E8F0"),
                                yaxis=dict(title="Prior Claims (90d)", range=[-0.3, 4.5], gridcolor="#E2E8F0"),
                                legend=dict(orientation="h", y=1.04, yanchor="bottom", x=0.5, xanchor="center", font=dict(size=10.5)),
                                annotations=[
                                    dict(x=15, y=1.45, text="← Approved Zone", showarrow=False, font=dict(size=10, color="#047857")),
                                    dict(x=81, y=4.25, text="Declined / Review Zone →", showarrow=False, font=dict(size=10, color="#B91C1C")),
                                ],
                            )
                        )
                        gd_plot_box.clear()
                        with gd_plot_box:
                            ui.plotly(fig_gd).classes("w-full")

                    ep_slider.on_value_change(lambda _: draw_gd())
                    draw_gd()

    def render_dl_stage(claim: ClaimRecord, dl_res: EraResult, gt: dict[str, Any]) -> None:
        dl_box.clear()
        dl_data = ENGINE.get_deep_learning_deep_dive(claim)
        nlp = ENGINE._extract_nlp_signals(claim)
        ev_dl = ENGINE.explain_prediction_for_claim("Deep Learning (LSTM+CNN+BioBERT)", dl_res.decision, claim, nlp, gt, kind="dl")
        with dl_box:
            # Top Era 3 Expected vs Model + 3-Signal Consensus Box
            with ui.column().classes("exec-card p-4 gap-2.5"):
                render_error_banner(f"Era 3 Deep Learning ({claim.claim_id})", gt["short_truth"], dl_res.decision, ev_dl)
                ui.label(f"Deep Learning Consensus: {dl_data['consensus_note']}").classes(
                    "text-sm font-bold text-purple-900 bg-purple-50 border border-purple-200 rounded-lg px-3 py-1.5"
                )
                with ui.element("div").classes("w-full grid grid-cols-1 md:grid-cols-3 gap-2.5"):
                    for net_name, st_lbl, act_lbl, tone in [
                        ("1. LSTM (Sequence)", dl_data["lstm_flag"], dl_data["lstm_action"], dl_data["lstm_tone"]),
                        ("2. CNN (Bill Forensics)", dl_data["cnn_status"], dl_data["cnn_action"], dl_data["cnn_tone"]),
                        ("3. BioBERT (Clinical NLP)", dl_data["biobert_status"], dl_data["biobert_action"], dl_data["biobert_tone"]),
                    ]:
                        with ui.column().classes("exec-subcard p-3 gap-1"):
                            with ui.row().classes("w-full items-center justify-between gap-1"):
                                ui.label(net_name).classes("text-xs font-bold text-slate-500 uppercase")
                                ui.label(st_lbl).classes(
                                    f"px-2 py-0.5 rounded-full text-[10px] font-bold {error_badge_cls(tone)}"
                                )
                            ui.label(act_lbl).classes("text-xs text-slate-700 font-medium leading-snug")

            with ui.element("div").classes("w-full grid grid-cols-1 xl:grid-cols-2 gap-3.5"):
                with ui.column().classes("exec-card p-5 gap-2"):
                    with ui.row().classes("w-full items-center justify-between gap-2"):
                        ui.label("LSTM · 90-Day Claim Sequence Timeline").classes("text-lg font-bold text-slate-900")
                        ui.label(dl_data["lstm_flag"]).classes(
                            f"px-2.5 py-0.5 rounded-full text-xs font-bold {error_badge_cls(dl_data['lstm_tone'])}"
                        )
                    ui.label(
                        f"90-day visit timeline for {claim.claim_id} ({claim.hospital_name}, Rs {format_inr(claim.claimed_amount_inr)}): detects split billing and recurrence."
                    ).classes("text-[15px] text-slate-600")
                    tl = dl_data["timeline"]
                    fig_lstm = go.Figure(
                        go.Bar(
                            x=[t["day"] for t in tl],
                            y=[t["amount"] for t in tl],
                            marker_color=["#D97706" if "Prior" in t["label"] else "#7C3AED" for t in tl],
                            text=[f"Rs {format_inr(t['amount'])}" for t in tl],
                            textposition="outside",
                        )
                    )
                    max_amt = max((t["amount"] for t in tl), default=100_000)
                    fig_lstm.update_layout(
                        **_plotly_consulting_layout(
                            height=225,
                            yaxis=dict(range=[0, max_amt * 1.28], title="Claim Amount (Rs)", gridcolor="#E2E8F0"),
                        )
                    )
                    ui.plotly(fig_lstm).classes("w-full")
                    ui.label(dl_data["lstm_action"]).classes(
                        "text-xs font-semibold text-slate-800 bg-slate-50 border border-slate-200 rounded px-3 py-1.5"
                    )

                with ui.column().classes("exec-card p-5 gap-3"):
                    with ui.row().classes("w-full items-center justify-between gap-2"):
                        ui.label("CNN · Hospital Bill & Seal Forensics").classes("text-lg font-bold text-slate-900")
                        ui.label(dl_data["cnn_status"]).classes(
                            f"px-2.5 py-0.5 rounded-full text-xs font-bold {error_badge_cls(dl_data['cnn_tone'])}"
                        )
                    ui.label(
                        f"Scanned bill & hospital seal check for {claim.hospital_name} (Rs {format_inr(claim.claimed_amount_inr)}): detects altered fonts and duplicate lines."
                    ).classes("text-[15px] text-slate-600")
                    for chk in dl_data["cnn_checks"]:
                        with ui.column().classes("exec-subcard p-3 gap-1.5"):
                            with ui.row().classes("w-full justify-between text-sm"):
                                ui.label(chk["check"]).classes("text-slate-800 font-semibold")
                                ui.label(f"{chk['score']}% Authentic").classes(
                                    "text-emerald-700 font-bold" if chk["ok"] else "text-rose-700 font-bold"
                                )
                            ui.linear_progress(value=chk["score"] / 100.0, show_value=False).props(
                                f"color={'green' if chk['ok'] else 'red'}"
                            )
                    ui.label(dl_data["cnn_action"]).classes(
                        "text-xs font-semibold text-slate-800 bg-slate-50 border border-slate-200 rounded px-3 py-1.5"
                    )

            with ui.column().classes("exec-card p-5 gap-2.5"):
                with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                    ui.label(f"BioBERT / IndicBERT · Clinical Text Read on {claim.claim_id} ({claim.hospital_name})").classes(
                        "text-lg font-bold text-slate-900"
                    )
                    ui.label(dl_data["biobert_status"]).classes(
                        f"px-2.5 py-0.5 rounded-full text-xs font-bold {error_badge_cls(dl_data['biobert_tone'])}"
                    )
                ui.label(claim.clinical_notes).classes(
                    "text-[15px] text-slate-800 bg-slate-50 border border-slate-200 p-3.5 rounded-lg leading-relaxed"
                )
                with ui.row().classes("w-full gap-2 flex-wrap"):
                    for ent in dl_data["entities"]:
                        c = ent["color"]
                        cls_map = {
                            "purple": "bg-purple-50 text-purple-800 border-purple-300",
                            "emerald": "bg-emerald-50 text-emerald-800 border-emerald-300",
                            "amber": "bg-amber-50 text-amber-800 border-amber-300",
                            "rose": "bg-rose-50 text-rose-800 border-rose-300",
                        }
                        ui.label(f"[{ent['tag']}] {ent['text']}").classes(
                            f"px-3 py-1 rounded-full text-xs font-bold border {cls_map.get(c, cls_map['purple'])}"
                        )
                ui.label(dl_data["biobert_action"]).classes(
                    "text-xs font-semibold text-slate-800 bg-slate-50 border border-slate-200 rounded px-3 py-1.5"
                )

    def render_genai_stage(claim: ClaimRecord, gt: dict[str, Any]) -> None:
        genai_box.clear()
        gdata = ENGINE.get_genai_hallucination_comparison(claim)
        nlp = ENGINE._extract_nlp_signals(claim)
        ev_unverified = ENGINE.explain_prediction_for_claim("Unverified LLM (No RAG)", "Deny", claim, nlp, gt, kind="rule")
        ev_grounded = ENGINE.explain_prediction_for_claim("Grounded GenAI + RAG", gdata["decision"], claim, nlp, gt, kind="genai")
        with genai_box:
            with ui.column().classes("exec-card p-5 gap-3.5"):
                with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                    with ui.column().classes("gap-0"):
                        ui.label(f"Era 4 · Generative AI on {claim.claim_id}: Policy RAG vs. Hallucination Risk").classes(
                            "text-xl font-bold text-slate-900"
                        )
                        ui.label(
                            f"Toggle Guardrails ON/OFF for {claim.hospital_name} (Rs {format_inr(claim.claimed_amount_inr)}) to compare unverified LLM vs. IRDAI-compliant output."
                        ).classes("text-[15px] text-slate-600")

                    sw = ui.switch(
                        "Enable RAG Grounding + IRDAI Guardrails",
                        value=active_state["guardrails"],
                    ).props("color=green")

                guardrail_view = ui.column().classes("w-full gap-3")

                def draw_guardrail() -> None:
                    active_state["guardrails"] = bool(sw.value)
                    guardrail_view.clear()
                    with guardrail_view:
                        if not active_state["guardrails"]:
                            render_error_banner("Unverified LLM (No RAG)", gt["short_truth"], "Deny", ev_unverified)
                            with ui.column().classes(
                                "w-full bg-rose-50 border border-rose-300 rounded-xl p-4 gap-2"
                            ):
                                with ui.row().classes("items-center gap-2"):
                                    ui.icon("dangerous", size="24px").classes("text-rose-700")
                                    ui.label("UNVERIFIED LLM (NO RAG · NO HITL CHECKPOINT)").classes(
                                        "text-base font-bold text-rose-900"
                                    )
                                ui.label(gdata["hallucinated"]).classes(
                                    "text-[15px] font-mono text-rose-900 bg-white border border-rose-200 p-3.5 rounded-lg"
                                )
                                ui.label(
                                    "COMPLIANCE FAILURE: Invented 'Clause 7.4' does not exist in policy wording, and auto-denial without human sign-off violates IRDAI Draft 2024."
                                ).classes("text-[15px] text-rose-800 font-semibold")
                        else:
                            render_error_banner("Grounded GenAI + IRDAI", gt["short_truth"], gdata["decision"], ev_grounded)
                            with ui.column().classes(
                                "w-full bg-emerald-50/70 border border-emerald-300 rounded-xl p-4 gap-2.5"
                            ):
                                with ui.row().classes("items-center justify-between w-full"):
                                    with ui.row().classes("items-center gap-2"):
                                        ui.icon("verified_user", size="24px").classes("text-emerald-700")
                                        ui.label("GROUNDED POLICY RAG + IRDAI DRAFT 2024 GUARDRAILS").classes(
                                            "text-base font-bold text-emerald-950"
                                        )
                                    ui.label(decision_label(gdata["decision"])).classes(
                                        f"px-3 py-1 rounded-full text-xs font-bold {decision_pill_cls(gdata['decision'])}"
                                    )

                                ui.label(gdata["grounded_letter"]).classes(
                                    "text-[15px] text-slate-900 bg-white border border-emerald-200 p-3.5 rounded-lg leading-relaxed"
                                )

                                if gdata["hitl_reasons"]:
                                    with ui.row().classes(
                                        "w-full items-center gap-2 bg-amber-50 border border-amber-300 rounded-lg p-3"
                                    ):
                                        ui.icon("gavel", size="20px").classes("text-amber-700 shrink-0")
                                        ui.label(
                                            "MANDATORY HITL ESCALATION: " + " · ".join(gdata["hitl_reasons"])
                                        ).classes("text-sm font-bold text-amber-900")

                            ui.label("Retrieved Policy Clauses (RAG Sources):").classes(
                                "text-sm font-bold text-slate-800 mt-1"
                            )
                            with ui.element("div").classes("w-full grid grid-cols-1 md:grid-cols-2 gap-3"):
                                for cl in gdata["cited_clauses"]:
                                    with ui.column().classes("exec-subcard p-3.5 gap-1 border-l-4 border-l-emerald-600"):
                                        ui.label(cl["title"]).classes("text-sm font-bold text-emerald-900")
                                        ui.label(cl["text"]).classes("text-[15px] text-slate-700 leading-snug")

                sw.on_value_change(lambda _: draw_guardrail())
                draw_guardrail()

    def render_nlp_stage(claim: ClaimRecord, gt: dict[str, Any]) -> None:
        nlp_box.clear()
        nlp_data = ENGINE.get_nlp_6_generations(claim)
        with nlp_box:
            # Active Claim Clinical Text Anchor + Ground Truth
            with ui.column().classes("exec-card p-5 gap-2.5"):
                with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                    ui.label(
                        f"Six Generations of NLP on {claim.claim_id} · {claim.hospital_name} (Rs {format_inr(claim.claimed_amount_inr)})"
                    ).classes("text-xl font-bold text-slate-900")
                    with ui.row().classes("items-center gap-2"):
                        ui.label(f"Actual: {gt['short_truth']}").classes(
                            f"px-3 py-1 rounded-full text-xs font-bold {decision_pill_cls(gt['expected_code'])}"
                        )
                        ui.label(
                            f"Target ICD-10: {nlp_data['icd_suggested']} · {nlp_data['icd_label']}"
                        ).classes("px-3 py-1 rounded-full bg-purple-50 text-purple-800 border border-purple-300 text-xs font-bold")
                ui.label(
                    "Same discharge summary passed through Gen 1 (Regex) -> Gen 2 (TF-IDF) -> Gen 3 (Word2Vec) -> Gen 4 (LSTM Seq2Seq) -> Gen 5 (BERT/BioBERT) -> Gen 6 (LLMs):"
                ).classes("text-[15px] text-slate-600")
                ui.label(claim.clinical_notes).classes(
                    "text-[15px] text-slate-800 bg-slate-50 border border-slate-200 p-3.5 rounded-lg leading-relaxed"
                )

            # 6-Generation Grid (2 columns x 3 rows)
            color_border = {
                "slate": "border-l-slate-400",
                "blue": "border-l-blue-600",
                "cyan": "border-l-cyan-600",
                "indigo": "border-l-indigo-600",
                "purple": "border-l-purple-600",
                "emerald": "border-l-emerald-600",
            }
            pill_cls = {
                "slate": "bg-slate-100 text-slate-800 border-slate-300",
                "blue": "bg-blue-50 text-blue-800 border-blue-300",
                "cyan": "bg-cyan-50 text-cyan-800 border-cyan-300",
                "indigo": "bg-indigo-50 text-indigo-800 border-indigo-300",
                "purple": "bg-purple-50 text-purple-800 border-purple-300",
                "emerald": "bg-emerald-50 text-emerald-800 border-emerald-300",
            }
            with ui.element("div").classes("w-full grid grid-cols-1 lg:grid-cols-2 gap-3.5"):
                for g in nlp_data["generations"]:
                    c = g["color"]
                    gev = g["error_eval"]
                    with ui.column().classes(f"exec-card p-5 gap-2.5 border-l-4 {color_border[c]}"):
                        with ui.row().classes("w-full items-start justify-between gap-2"):
                            with ui.column().classes("gap-0"):
                                ui.label(g["gen"]).classes("text-xs font-bold tracking-wider text-slate-400")
                                ui.label(g["name"]).classes("text-lg font-bold text-slate-900")
                            with ui.row().classes("items-center gap-1.5 shrink-0"):
                                ui.label(gev["badge"]).classes(
                                    f"px-2.5 py-0.5 rounded-full text-xs font-bold {error_badge_cls(gev['tone'])}"
                                )
                                ui.label(f"F1 ~{g['f1']:.2f}").classes("text-sm font-bold text-slate-700")

                        ui.label(
                            f"Actual: {gt['short_truth']}  |  Model Says: {g['model_says']}"
                        ).classes("text-xs font-bold text-slate-800 bg-slate-50 border border-slate-200 rounded px-2.5 py-1.5")

                        with ui.row().classes("items-baseline gap-2 no-wrap"):
                            ui.label("Extracted:").classes("text-[15px] font-bold text-slate-800 shrink-0")
                            ui.label(g["output"]).classes("text-[15px] text-slate-700 leading-relaxed")
                        with ui.row().classes("items-baseline gap-2 no-wrap"):
                            ui.label(f"Why {gev['status']}:").classes("text-[15px] font-bold text-slate-800 shrink-0")
                            ui.label(g["takeaway"]).classes("text-[15px] text-slate-700 leading-relaxed")

            # Slide 10 F1-Score Trajectory Chart
            with ui.column().classes("exec-card p-4"):
                gens = [f"Gen {i+1}: {g['name']}" for i, g in enumerate(nlp_data["generations"])]
                f1s = [g["f1"] for g in nlp_data["generations"]]
                fig_nlp = go.Figure(
                    go.Bar(
                        x=gens,
                        y=f1s,
                        marker_color=["#94A3B8", "#2563EB", "#0891B2", "#4F46E5", "#7C3AED", "#059669"],
                        text=[f"F1: {v:.2f}" for v in f1s],
                        textposition="outside",
                    )
                )
                fig_nlp.update_layout(
                    **_plotly_consulting_layout(
                        title=f"NLP Accuracy Evolution on {claim.claim_id} ({claim.hospital_name})",
                        height=240,
                        yaxis=dict(range=[0, 1.15], title="F1 Score", gridcolor="#E2E8F0"),
                    )
                )
                ui.plotly(fig_nlp).classes("w-full")

    def refresh_all_views() -> None:
        claim = read_claim_from_inputs()
        # Keep Active Claim dropdown in sync with Upload / Q&A custom edits
        if active_state["custom_label"]:
            opts = {k: title for k, (title, _) in PRESET_CLAIMS.items()}
            opts["custom"] = f"Custom · {active_state['custom_label']}"
            claim_select.options = opts
            claim_select.value = "custom"
            claim_select.update()
        elif "custom" in claim_select.options:
            claim_select.options = {k: title for k, (title, _) in PRESET_CLAIMS.items()}
            claim_select.value = active_state["preset"]
            claim_select.update()

        prefix = f"[{active_state['custom_label']}] · " if active_state["custom_label"] else ""
        summary_line.set_text(
            f"{prefix}{claim.claim_id}  |  {claim.hospital_name}  |  "
            f"Claimed: Rs {format_inr(claim.claimed_amount_inr)}  |  "
            f"Sum Insured: Rs {format_inr(claim.sum_insured_inr)}  |  "
            f"Room: Rs {format_inr(claim.room_rent_per_day)} / Cap Rs {format_inr(claim.room_limit_per_day)}  |  "
            f"Tenure: {claim.policy_tenure_years:g} Yrs  |  Prior 90d: {claim.prior_claims_90d}"
        )
        brief = ENGINE.get_case_brief(claim)
        case_brief_box.clear()
        with case_brief_box:
            with ui.row().classes("items-baseline gap-2 no-wrap"):
                ui.label("Case Background:").classes("text-sm font-bold text-[#0F1E36] shrink-0")
                ui.label(brief["background"]).classes("text-[15px] text-slate-800 leading-snug")
            with ui.row().classes("items-baseline gap-2 no-wrap"):
                ui.label("AI Challenge:").classes("text-sm font-bold text-blue-800 shrink-0")
                ui.label(brief["challenge"]).classes("text-[15px] text-blue-950 font-medium leading-snug")
        results = ENGINE.evaluate_single_claim(claim)
        gt = ENGINE.get_ground_truth(claim)

        prev = active_state.get("prev_snapshot")
        src = active_state.get("change_source")
        if src and prev:
            diffs = []
            if prev["claim_id"] != claim.claim_id:
                diffs.append(f"Claim: {prev['claim_id']} -> {claim.claim_id}")
            if prev["short_truth"] != gt["short_truth"]:
                diffs.append(f"Ground Truth: {prev['short_truth']} -> {gt['short_truth']}")
            if prev["admissible_inr"] != gt["admissible_inr"]:
                diffs.append(f"Est. Payout: Rs {format_inr(prev['admissible_inr'])} -> Rs {format_inr(gt['admissible_inr'])}")
            era_names = [("rule", "Era 1 Rules"), ("ml", "Era 2 ML"), ("dl", "Era 3 DL"), ("genai", "Era 4 GenAI")]
            for ek, ename in era_names:
                old_d = prev["decisions"].get(ek)
                new_d = results[ek].decision
                if old_d != new_d:
                    diffs.append(f"{ename}: {decision_label(old_d)} -> {decision_label(new_d)}")
            if diffs:
                delta_banner.set_text(f"{src} Applied -> " + "  |  ".join(diffs))
            else:
                delta_banner.set_text(
                    f"{src} Applied -> Recalculated {claim.claim_id}; no decision boundary crossed yet "
                    "(thresholds fire at Tamper >= 0.70, Room > Cap, Prior 90d >= 2, Missing >= 2, or Claimed > Rs 5,00,000)."
                )
            delta_banner.visible = True
            active_state["change_source"] = None
        elif not active_state["custom_label"]:
            delta_banner.visible = False

        active_state["prev_snapshot"] = {
            "claim_id": claim.claim_id,
            "short_truth": gt["short_truth"],
            "admissible_inr": gt["admissible_inr"],
            "decisions": {k: results[k].decision for k in ("rule", "ml", "dl", "genai")},
        }

        render_verdict_strip(claim, results, gt)
        render_overview(claim, results, gt)
        render_rules_stage(claim, results["rule"], gt)
        render_ml_stage(claim, results["ml"], gt)
        render_dl_stage(claim, results["dl"], gt)
        render_genai_stage(claim, gt)
        render_nlp_stage(claim, gt)

    refresh_all_views()


if __name__ in {"__main__", "__mp_main__"}:
    ui.run(
        title="NIA Pune MDP P859 · Executive Claims AI Studio",
        port=8085,
        reload=False,
        show=False,
    )
