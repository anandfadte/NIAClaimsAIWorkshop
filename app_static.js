/* NIA Pune · MDP P859 — Client-Side Executive Claims AI Studio for GitHub Pages */
(function () {
  "use strict";

  let BUNDLE = null;
  let ACTIVE_DATA = null;
  let ACTIVE_TAB = "overview";
  let GUARDRAILS_ON = true;
  let GD_EPOCH = 15;
  let CUSTOM_LABEL = null;
  let CHANGE_SOURCE = null;
  let PREV_SNAPSHOT = null;

  const numOr = (v, def) => (v === null || v === undefined || v === "" ? def : Number(v));

  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  function formatINR(val) {
    const n = Math.round(Number(val) || 0);
    const sign = n < 0 ? "-" : "";
    const s = String(Math.abs(n));
    if (s.length <= 3) return sign + s;
    const last3 = s.slice(-3);
    let rest = s.slice(0, -3);
    const groups = [];
    while (rest.length > 2) {
      groups.unshift(rest.slice(-2));
      rest = rest.slice(0, -2);
    }
    if (rest) groups.unshift(rest);
    return sign + groups.join(",") + "," + last3;
  }

  function decisionLabel(d) {
    if (d === "Approve") return "APPROVED";
    if (d === "Deny") return "DECLINED";
    if (d === "Query_or_Review") return "REVIEW / HITL";
    return String(d || "APPROVED").toUpperCase();
  }

  function decisionPillCls(d) {
    if (d === "Approve") return "bg-emerald-50 text-emerald-800 border border-emerald-300";
    if (d === "Deny") return "bg-rose-50 text-rose-800 border border-rose-300";
    return "bg-amber-50 text-amber-800 border border-amber-300";
  }

  function errorBadgeCls(tone) {
    if (tone === "emerald") return "bg-emerald-50 text-emerald-800 border border-emerald-300";
    if (tone === "rose") return "bg-rose-50 text-rose-800 border border-rose-300";
    return "bg-amber-50 text-amber-900 border border-amber-300";
  }

  function renderErrorBannerHtml(title, shortTruth, errorEval) {
    const bg =
      errorEval.tone === "emerald"
        ? "bg-emerald-50/70 border-emerald-200"
        : errorEval.tone === "rose"
        ? "bg-rose-50/80 border-rose-300"
        : "bg-amber-50/80 border-amber-300";
    return `
      <div class="w-full rounded-lg border px-3.5 py-2.5 space-y-1 ${bg}">
        <div class="flex items-center justify-between flex-wrap gap-2">
          <div class="flex items-center gap-2 flex-wrap">
            <span class="text-xs font-bold uppercase tracking-wider text-slate-500">${esc(title)}</span>
            <span class="text-sm font-bold text-slate-900">Actual: ${esc(shortTruth)}</span>
            <span class="text-slate-400">|</span>
            <span class="text-sm font-bold text-slate-900">Model Says: ${esc(errorEval.model_says)}</span>
          </div>
          <span class="px-2.5 py-0.5 rounded-full text-xs font-bold shrink-0 ${errorBadgeCls(errorEval.tone)}">${esc(errorEval.badge)}</span>
        </div>
        <div class="text-[13px] text-slate-700 leading-snug">Why ${esc(errorEval.status)}: ${esc(errorEval.detail)}</div>
      </div>`;
  }

  // ---------------- CLIENT-SIDE PARSER & EVALUATOR (FOR UPLOADS & Q&A EDITS) ----------------
  function parseClaimFile(filename, content) {
    if (filename.toLowerCase().endsWith(".json")) {
      const d = JSON.parse(content);
      return {
        claim_id: String(d.claim_id || "CLM-JSON-UPLOAD"),
        patient_name: String(d.patient_name || "Uploaded Insured"),
        patient_age: numOr(d.patient_age, 45),
        gender: String(d.gender || "M"),
        hospital_name: String(d.hospital_name || "Uploaded Network Hospital"),
        sum_insured_inr: numOr(d.sum_insured_inr, 500000),
        policy_tenure_years: numOr(d.policy_tenure_years, 3),
        claimed_amount_inr: numOr(d.claimed_amount_inr, 100000),
        room_rent_per_day: numOr(d.room_rent_per_day, 5000),
        room_limit_per_day: numOr(d.room_limit_per_day, 5000),
        length_of_stay: numOr(d.length_of_stay, 3),
        prior_claims_90d: numOr(d.prior_claims_90d, 0),
        icd_code_submitted: String(d.icd_code_submitted || "R69"),
        clinical_notes: String(d.clinical_notes || ""),
        missing_fields_count: numOr(d.missing_fields_count, 0),
        bill_tamper_score: numOr(d.bill_tamper_score, 0.05),
        expected_outcome: String(d.expected_outcome || ""),
      };
    }
    const num = (re, def) => {
      const m = content.match(re);
      return m ? Number(m[1].replace(/,/g, "").trim()) : def;
    };
    const str = (re, def) => {
      const m = content.match(re);
      return m ? m[1].trim() : def;
    };
    const split = content.split(/DISCHARGE SUMMARY.*?:\s*/i);
    const notesText = split.length > 1 ? split[1].trim() : content.trim();
    const low = content.toLowerCase();
    const noTamper = /no\s+(?:invoice\s+|bill\s+)?tampering/i.test(low);
    const tamper = !noTamper && (low.includes("font mismatch") || low.includes("blurred") || low.includes("tamper")) ? 0.82 : 0.05;
    const missing = low.includes("missing mandatory") ? 3 : low.includes("missing") ? 2 : 0;
    return {
      claim_id: str(/CLAIM_ID:\s*([^\n]+)/i, "CLM-TXT-UPLOAD"),
      patient_name: str(/PATIENT:\s*([^|\n]+)/i, "Uploaded Patient"),
      patient_age: num(/Age:\s*(\d+)/i, 45),
      gender: str(/Gender:\s*([MF])/i, "M"),
      hospital_name: str(/HOSPITAL:\s*([^\n]+)/i, "Uploaded Network Hospital"),
      sum_insured_inr: num(/Sum Insured:\s*(?:Rs\.?\s*)?([\d,]+)/i, 500000),
      policy_tenure_years: num(/Tenure:\s*([\d.]+)/i, 3),
      room_rent_per_day: num(/ROOM_RENT:\s*(?:Rs\.?\s*)?([\d,]+)/i, 5000),
      room_limit_per_day: num(/Policy Limit:\s*(?:Rs\.?\s*)?([\d,]+)/i, 5000),
      length_of_stay: num(/LOS:\s*(\d+)/i, 4),
      claimed_amount_inr: num(/CLAIMED_AMOUNT:\s*(?:Rs\.?\s*)?([\d,]+)/i, 100000),
      prior_claims_90d: num(/PRIOR_CLAIMS_90D:\s*(\d+)/i, 0),
      icd_code_submitted: "R69",
      clinical_notes: notesText,
      missing_fields_count: missing,
      bill_tamper_score: tamper,
      expected_outcome: "",
    };
  }

  function classifyError(pred, expected, claim, admissible, kind) {
    const amtStr = "Rs " + formatINR(claim.claimed_amount_inr);
    let modelSays = "";
    if (pred === "Approve") modelSays = `APPROVED · full ${amtStr} (Straight-Through Settlement)`;
    else if (pred === "Deny") modelSays = `DECLINED · ${amtStr} (Pay Rs 0)`;
    else if ((kind === "genai" || kind === "gen6") && admissible < claim.claimed_amount_inr) {
      modelSays = `REVIEW / HITL · Est. Admissible Rs ${formatINR(admissible)} (of ${amtStr})`;
    } else {
      modelSays = `HOLD FOR MANUAL REVIEW (${amtStr} paused)`;
    }

    if (pred === expected) {
      return {
        status: "CORRECT",
        badge: "✓ CORRECT",
        tone: "emerald",
        model_says: modelSays,
        detail: `Model decision matches the actual ground truth on ${claim.claim_id}.`,
      };
    }
    if (expected === "Approve") {
      return {
        status: "FALSE POSITIVE",
        badge: "⚠ FALSE POSITIVE",
        tone: "amber",
        model_says: modelSays,
        detail: `False alarm: ${claim.claim_id} is valid, yet the model held/denied ${amtStr}.`,
      };
    }
    if (expected === "Query_or_Review" && pred === "Deny") {
      return {
        status: "FALSE POSITIVE",
        badge: "⚠ FALSE POSITIVE (Over-Denial)",
        tone: "amber",
        model_says: modelSays,
        detail: `Claim is valid subject to review/cap, yet the model over-denied ${amtStr}.`,
      };
    }
    if (expected === "Deny" && pred === "Approve") {
      return {
        status: "FALSE NEGATIVE",
        badge: "✕ FALSE NEGATIVE",
        tone: "rose",
        model_says: modelSays,
        detail: `Missed fraud/exclusion: Claim is invalid, yet the model auto-approved ${amtStr}.`,
      };
    }
    if (expected === "Query_or_Review" && pred === "Approve") {
      return {
        status: "FALSE NEGATIVE",
        badge: "✕ FALSE NEGATIVE",
        tone: "rose",
        model_says: modelSays,
        detail: `Missed cap/review/HITL: Auto-approved ${amtStr} without flagging deduction or >Rs 5L check.`,
      };
    }
    return {
      status: "PARTIAL / MISSED DENIAL",
      badge: "⚠ PARTIAL (Missed Denial)",
      tone: "amber",
      model_says: modelSays,
      detail: `Held for manual review instead of a decisive Deny — avoids payout, adds backlog.`,
    };
  }

  function evaluateCustomClaim(c) {
    const notes = (c.clinical_notes || "").toLowerCase();
    const negated = /(no history of|no h\/o|without history of|no smell of|negative for|non-alcoholic|breath analyzer negative)/i.test(notes);
    const hasKw = /(diabetes|hypertension|asthma|hypothyroidism|alcohol|intoxication|ayush|panchakarma)/i.test(notes);
    const isAyush = /(ayush|panchakarma|ayurvedic|bams)/i.test(notes);
    const isConflict = /(conflicting clauses|vitrectomy)/i.test(notes);
    const isDeepfake = /(ai-synthesised|adversarial|fnol blockchain hash)/i.test(notes);
    const isOncAmb = /(pd-l1|off-label)/i.test(notes);
    const isCataract = notes.includes("cataract") && (notes.includes("40,000") || notes.includes("sub-limit")) && !isConflict;
    const pedActive = !negated && c.policy_tenure_years < 3 && /(ketoacidosis|diabetic complication|longstanding)/i.test(notes);
    const upcoding = /(implant billed without|without hernia diagnosis|conservative physiotherapy only|upcoded|billed twice|duplicate pharmacy|split billing|font mismatch|tampered)/i.test(notes);

    let icd = c.icd_code_submitted || "R69";
    let icdLabel = "Verified Clinical Diagnosis";
    if (notes.includes("dengue") || notes.includes("ns1")) { icd = "A90"; icdLabel = "Dengue Fever"; }
    else if (notes.includes("ptca") || notes.includes("stent") || notes.includes("chest pain") || notes.includes("dil ka daura")) { icd = "I21.9"; icdLabel = "Acute Myocardial Infarction"; }
    else if (notes.includes("ectopic") || notes.includes("salpingectomy")) { icd = "O00.1"; icdLabel = "Ruptured Ectopic Pregnancy (Emergency)"; }
    else if (isAyush) { icd = "M54.1"; icdLabel = "Lumbar Radiculopathy (NABH AYUSH Inpatient)"; }
    else if (notes.includes("bike skid") || notes.includes("clavicle")) { icd = "S42.0"; icdLabel = "Clavicle & Tibia Fracture (Alcohol Negated)"; }
    else if (notes.includes("ghutne") || notes.includes("knee ka dard")) { icd = "M25.5"; icdLabel = "Knee Joint Pain (Arthroscopy — NOT TKR)"; }
    else if (notes.includes("appendic")) { icd = "K35.8"; icdLabel = "Acute Appendicitis"; }
    else if (isConflict) { icd = "H25.1 + H33.0"; icdLabel = "Cataract + Retinal Tear (Clause Conflict)"; }
    else if (notes.includes("cataract")) { icd = "H25.1"; icdLabel = "Senile Cataract (Rs 40,000/eye Sub-Limit)"; }
    else if (notes.includes("cholecyst")) { icd = "K80.2"; icdLabel = "Acute Calculous Cholecystitis"; }
    else if (notes.includes("immunotherapy") || notes.includes("nsclc")) { icd = "C34.9"; icdLabel = "Stage IIIB NSCLC (Daycare Immunotherapy)"; }
    else if (notes.includes("viral fever")) { icd = "R50.9"; icdLabel = "Acute Viral Fever & Dehydration"; }

    // Era 1 Rule-Based
    const roomExcess = c.room_rent_per_day > c.room_limit_per_day;
    const ruleTriggers = hasKw || c.claimed_amount_inr > 200000 || roomExcess || c.prior_claims_90d >= 2;
    const rulePred = c.prior_claims_90d >= 3 && c.missing_fields_count >= 2 ? "Deny" : ruleTriggers ? "Query_or_Review" : "Approve";

    // Era 2 Tabular ML
    const siPct = Number(((c.claimed_amount_inr / Math.max(c.sum_insured_inr, 1)) * 100).toFixed(1));
    let mlPred = "Approve";
    if (c.prior_claims_90d >= 3 && c.missing_fields_count >= 2) mlPred = "Deny";
    else if (isOncAmb || (c.prior_claims_90d >= 2 && c.claimed_amount_inr > 500000)) mlPred = "Deny";
    else if (roomExcess || c.missing_fields_count >= 2) mlPred = "Query_or_Review";

    // Era 3 Deep Learning
    const tamper = Math.max(c.bill_tamper_score, upcoding ? 0.82 : 0);
    let dlPred = mlPred;
    if (tamper >= 0.7 || upcoding || pedActive) dlPred = "Deny";
    else if (isDeepfake || isConflict) dlPred = "Approve";
    else if (isOncAmb && c.prior_claims_90d >= 2) dlPred = "Deny";
    else if (c.missing_fields_count >= 2 || (c.missing_fields_count >= 1 && notes.includes("missing"))) dlPred = "Query_or_Review";
    else if (roomExcess) dlPred = "Query_or_Review";
    else dlPred = "Approve";

    // Era 4 GenAI + RAG
    let genaiPred = "Approve";
    let admissible = Math.round(c.claimed_amount_inr);
    let genaiConf = 95;
    const clauses = [];
    if (isDeepfake) { genaiPred = "Approve"; genaiConf = 58; clauses.push(BUNDLE.policy_clauses["5.1"]); }
    else if (isConflict) { genaiPred = "Query_or_Review"; genaiConf = 64; admissible = 40000; clauses.push(BUNDLE.policy_clauses["4.5"], BUNDLE.policy_clauses["IRDAI-2024"]); }
    else if (pedActive) { genaiPred = "Deny"; admissible = 0; clauses.push(BUNDLE.policy_clauses["3.1"]); }
    else if (tamper >= 0.7 || upcoding) { genaiPred = "Deny"; admissible = 0; clauses.push(BUNDLE.policy_clauses["5.1"]); }
    else if (isCataract) { genaiPred = "Query_or_Review"; admissible = Math.min(40000, admissible); clauses.push(BUNDLE.policy_clauses["4.5"]); }
    else if (roomExcess || c.missing_fields_count >= 2 || (c.missing_fields_count >= 1 && notes.includes("missing"))) {
      genaiPred = "Query_or_Review";
      genaiConf = isOncAmb ? 72 : 92;
      if (roomExcess) { admissible = Math.round(c.claimed_amount_inr * (c.room_limit_per_day / Math.max(c.room_rent_per_day, 1))); clauses.push(BUNDLE.policy_clauses["4.2b"]); }
      if (notes.includes("missing") || c.missing_fields_count >= 2) clauses.push(BUNDLE.policy_clauses["6.2"]);
    } else if (c.claimed_amount_inr > 500000) {
      genaiPred = "Query_or_Review"; genaiConf = 93; clauses.push(BUNDLE.policy_clauses["IRDAI-2024"]);
    } else {
      clauses.push(isAyush ? BUNDLE.policy_clauses["AYUSH"] : BUNDLE.policy_clauses["3.1"]);
    }

    const hitl = [];
    if (c.claimed_amount_inr > 500000) hitl.push("Claim exceeds Rs 5,00,000 threshold");
    if (genaiPred === "Deny") hitl.push("All AI-recommended Denials require mandatory human sign-off");
    if (/(ptca|stent|cabg|carcinoma|chemotherapy|immunotherapy|nsclc|myocardial|stroke)/i.test(notes)) hitl.push("Critical Illness / Cardiac / Oncology claim");
    if (genaiConf < 85) hitl.push("AI Confidence < 0.85 threshold");
    if (hitl.length && !clauses.includes(BUNDLE.policy_clauses["IRDAI-2024"])) clauses.push(BUNDLE.policy_clauses["IRDAI-2024"]);

    const expected = ["Approve", "Query_or_Review", "Deny"].includes(c.expected_outcome)
      ? c.expected_outcome
      : isDeepfake
      ? "Deny"
      : genaiPred;
    const gtAdmissible = expected === "Deny" ? 0 : admissible;
    const shortTruth = expected === "Approve" ? "VALID (APPROVED)" : expected === "Query_or_Review" ? "VALID · NEEDS REVIEW" : "INVALID (DECLINED)";
    const validityLabel =
      expected === "Approve"
        ? `APPROVED · Valid Claim (Rs ${formatINR(gtAdmissible)})`
        : expected === "Query_or_Review"
        ? `VALID WITH REVIEW / DEDUCTION (Est. Rs ${formatINR(gtAdmissible)})`
        : "DECLINED · Invalid / Excluded Claim (Rs 0)";

    const gt = {
      expected_code: expected,
      short_truth: shortTruth,
      validity_label: validityLabel,
      reason: `Evaluated live from edited/uploaded parameters for ${c.claim_id} (${c.hospital_name}).`,
      admissible_inr: gtAdmissible,
    };

    const roomTxt = `Room Rs ${formatINR(c.room_rent_per_day)} ${roomExcess ? ">" : "<="} Cap Rs ${formatINR(c.room_limit_per_day)}`;
    const ov = [
      { era_id: "rule", step: "ERA 1 · 1980–2005", title: "Keyword Rules", decision: rulePred, confidence: 64, estimated_tat: "Manual Queue (2–5 Days)", what_it_saw: `Applied static keyword and amount rules on ${c.hospital_name}.`, impact: "Rigid thresholds cause high false alarms and miss clinical nuance.", payout_label: rulePred === "Approve" ? `Rs ${formatINR(c.claimed_amount_inr)}` : "Manual Queue", error_eval: classifyError(rulePred, expected, c, gtAdmissible, "rule") },
      { era_id: "ml", step: "ERA 2 · 2005–2017", title: "Pattern Learning (ML)", decision: mlPred, confidence: 84, estimated_tat: "2–15 Mins (with Queue)", what_it_saw: `Scored ${siPct}% of Sum Insured, ${c.policy_tenure_years}y tenure, and ${c.prior_claims_90d} prior claims.`, impact: "Avoids raw keyword false alarms but cannot read clinical prose.", payout_label: "Structured Risk Score", error_eval: classifyError(mlPred, expected, c, gtAdmissible, "ml") },
      { era_id: "dl", step: "ERA 3 · 2012–2020", title: "Text, Timeline & Bill Scan", decision: dlPred, confidence: 90, estimated_tat: "Real-Time (< 2 Sec)", what_it_saw: `Extracted ICD ${icd} (${icdLabel}), checked ${c.prior_claims_90d} prior claims, tamper ${tamper.toFixed(2)}.`, impact: "Handles unstructured notes, Hinglish, and bill tampering in real time.", payout_label: `ICD ${icd} · Tamper ${tamper.toFixed(2)}`, error_eval: classifyError(dlPred, expected, c, gtAdmissible, "dl") },
      { era_id: "genai", step: "ERA 4 · 2020–NOW", title: "Policy Copilot (GenAI + IRDAI)", decision: genaiPred, confidence: genaiConf, estimated_tat: "3 Sec AI + HITL Sign-off", what_it_saw: `Synthesized clinical note & policy clauses for ${c.claim_id}.`, impact: `Est. Admissible Payout: Rs ${formatINR(admissible)} · IRDAI HITL check applied.`, payout_label: genaiPred === "Deny" ? "Rs 0 (Hold / Repudiate)" : `Rs ${formatINR(admissible)}`, error_eval: classifyError(genaiPred, expected, c, gtAdmissible, "genai") },
    ];

    const ruleTrace = [
      { rule: "RULE_104 · Keyword / Exclusion Scan", condition: "IF 'diabetes/alcohol/ayush' in notes", status: hasKw ? (negated || isAyush ? "FALSE ALARM" : "TRIGGERED") : "PASS", detail: hasKw ? "Keyword matched in clinical note." : "No exclusion keyword matched." },
      { rule: "RULE_208 · High-Value Threshold", condition: "IF Claimed Amount > Rs 2,00,000", status: c.claimed_amount_inr > 200000 ? "TRIGGERED" : "PASS", detail: `Claimed Rs ${formatINR(c.claimed_amount_inr)}.` },
      { rule: "RULE_312 · Room Rent Sub-limit", condition: "IF Room Rent > Policy Cap", status: roomExcess ? "TRIGGERED" : "PASS", detail: roomTxt },
      { rule: "RULE_419 · Repeat Claim Velocity", condition: "IF Prior Claims (90d) >= 2", status: c.prior_claims_90d >= 2 ? "TRIGGERED" : "PASS", detail: `${c.prior_claims_90d} prior claims in 90d.` },
      { rule: "RULE_501 · Vernacular / Hinglish Text", condition: "English ICD dictionary lookup", status: /(ghutne|bukhar|saans|kamar|bike skid)/i.test(notes) ? "BLIND SPOT" : "PASS", detail: "Checks only English keywords." },
      { rule: "RULE_602 · Bill / Seal Forensics", condition: "No Computer Vision check", status: tamper >= 0.6 ? "BLIND SPOT" : "PASS", detail: tamper >= 0.6 ? `Missed tamper risk ${tamper.toFixed(2)}.` : "No tampering cues." },
    ];

    const votes = Array.from({ length: 12 }, (_, i) => ({
      tree: `Tree ${i + 1}`,
      vote: mlPred === "Approve" && i === 10 && c.claimed_amount_inr > 150000 ? "Query_or_Review" : mlPred,
    }));
    const tally = { Approve: 0, Query_or_Review: 0, Deny: 0 };
    votes.forEach((v) => tally[v.vote]++);

    const mlObj = {
      expected_code: expected,
      short_truth: shortTruth,
      models: [
        { name: "Logistic Regression", role: "Linear Boundary (Gradient Descent)", pred: mlPred, conf: 82, case_note: `On ${c.hospital_name}: ${siPct}% SI & ${c.prior_claims_90d} prior claims.`, india_note: "Interpretable coefficients for IRDAI audits", error_eval: classifyError(mlPred, expected, c, gtAdmissible, "ml") },
        { name: "SVM (RBF Kernel)", role: "Non-Linear Margin Classifier", pred: mlPred, conf: 85, case_note: `Maps ${c.claim_id} (${siPct}% SI, ${c.prior_claims_90d} prior) on RBF surface.`, india_note: "Effective for rare fraud clusters", error_eval: classifyError(mlPred, expected, c, gtAdmissible, "ml") },
        { name: "Random Forest", role: "Parallel Tree Committee (Bagging)", pred: mlPred, conf: 84, case_note: `${tally.Approve}/12 Approve, ${tally.Query_or_Review}/12 Review, ${tally.Deny}/12 Deny.`, india_note: "Resilient to missing fields", error_eval: classifyError(mlPred, expected, c, gtAdmissible, "ml") },
        { name: "XGBoost / Gradient Boosting", role: "Sequential Error-Correcting Trees", pred: mlPred, conf: 89, case_note: `Evaluated ${c.hospital_name}: ${roomTxt}, ${siPct}% SI.`, india_note: "Gold standard for structured TPA analytics", error_eval: classifyError(mlPred, expected, c, gtAdmissible, "ml") },
      ],
      tree_votes: votes,
      vote_tally: tally,
      gb_stages: [
        { stage: "Tree 1", risk_pct: mlPred === "Approve" ? 28 : 55 },
        { stage: "Tree 5", risk_pct: mlPred === "Approve" ? 21 : 66 },
        { stage: "Tree 15", risk_pct: mlPred === "Approve" ? 14 : 78 },
        { stage: "Tree 30", risk_pct: mlPred === "Approve" ? 8 : 85 },
        { stage: "Tree 60", risk_pct: mlPred === "Approve" ? 4 : 90 },
        { stage: "Tree 90", risk_pct: mlPred === "Approve" ? 2 : 93 },
      ],
      claim_drivers: {
        hospital: c.hospital_name,
        claim_id: c.claim_id,
        claimed_inr: formatINR(c.claimed_amount_inr),
        si_pct: siPct,
        room_pct: Number(Math.min((c.room_rent_per_day / Math.max(c.room_limit_per_day, 1)) * 100, 165).toFixed(1)),
        room_txt: roomTxt,
        tenure: `${c.policy_tenure_years} Yrs`,
        prior_90d: c.prior_claims_90d,
        missing: c.missing_fields_count,
        final_risk: mlPred === "Approve" ? 2 : 93,
      },
      claim_x: siPct,
      claim_y: Number(Math.min((c.room_rent_per_day / Math.max(c.room_limit_per_day, 1)) * 100, 165).toFixed(1)),
      claim_prior: c.prior_claims_90d,
    };

    const tl = [];
    for (let i = 0; i < c.prior_claims_90d; i++) {
      const day = -(c.prior_claims_90d - i) * Math.max(12, Math.floor(75 / Math.max(c.prior_claims_90d, 1)));
      tl.push({ day: `Day ${day}`, amount: Math.round(c.claimed_amount_inr * 0.35), label: `Prior Admission #${i + 1}` });
    }
    tl.push({ day: "Day 0 (Now)", amount: Math.round(c.claimed_amount_inr), label: `Current (${c.claim_id})` });

    const dlObj = {
      timeline: tl,
      lstm_flag: c.prior_claims_90d >= 2 ? "TEMPORAL ANOMALY (Split Billing)" : "NORMAL SEQUENCE (Pass)",
      lstm_tone: c.prior_claims_90d >= 2 ? "rose" : "emerald",
      lstm_action: c.prior_claims_90d >= 2 ? `Action: Audit ${c.prior_claims_90d} repeat admissions in 90d.` : "Action: None required — normal patient visit history.",
      cnn_status: tamper >= 0.6 ? `TAMPERED BILL (Risk ${tamper.toFixed(2)})` : `AUTHENTIC BILL (Score ${tamper.toFixed(2)})`,
      cnn_tone: tamper >= 0.6 ? "rose" : "emerald",
      cnn_action: tamper >= 0.6 ? "Action: Hold payout and escalate to FWA forensics." : "Action: None required — seal & line items verified clean.",
      biobert_status: `VERIFIED (${icd})`,
      biobert_tone: dlPred === "Deny" ? "rose" : dlPred === "Query_or_Review" ? "amber" : "emerald",
      biobert_action: `Action: Mapped primary clinical diagnosis ${icd} (${icdLabel}).`,
      consensus_note: `LSTM + CNN + BioBERT -> Combined Era 3 Verdict: ${decisionLabel(dlPred)}`,
      entities: [{ tag: "ICD-10 MAPPED", text: `${icd} · ${icdLabel}`, color: "purple" }],
      tamper_score: Number(tamper.toFixed(2)),
      cnn_checks: [
        { check: "Font & Pixel Consistency", score: Number(((1 - tamper * 0.9) * 100).toFixed(1)), ok: tamper < 0.55 },
        { check: "Hospital Stamp & Signature", score: Number(((1 - tamper * 0.85) * 100).toFixed(1)), ok: tamper < 0.6 },
        { check: "Line-Item Duplicate Scan", score: Number(((1 - tamper * 0.95) * 100).toFixed(1)), ok: tamper < 0.5 },
      ],
    };

    const genaiObj = {
      hallucinated: `UNVERIFIED LLM (NO RAG): 'Claim ${c.claim_id} at ${c.hospital_name} for Rs ${formatINR(c.claimed_amount_inr)} is AUTO-DENIED under Clause 7.4 (48-month Exclusion). No human review required.'`,
      grounded_letter: `GENAI ADJUSTER BRIEF (${c.claim_id}): ${c.hospital_name}, Claimed Rs ${formatINR(c.claimed_amount_inr)} -> ${decisionLabel(genaiPred)}. Est. Admissible Payout: Rs ${formatINR(admissible)}.`,
      hitl_reasons: hitl,
      cited_clauses: clauses,
      decision: genaiPred,
      confidence: genaiConf / 100,
    };

    const nlp6 = {
      expected_code: expected,
      short_truth: shortTruth,
      icd_suggested: icd,
      icd_label: icdLabel,
      generations: [
        ["GEN 1 · 1990–2000", "Regex & Pattern Matching", 0.45, "slate", rulePred, `Keyword / threshold scan on ${c.claim_id}.`, "gen1"],
        ["GEN 2 · 2000–2013", "TF-IDF + SVM", 0.68, "blue", mlPred, `Statistical word weighting on ${c.hospital_name}'s text.`, "gen2"],
        ["GEN 3 · 2013–2017", "Word2Vec / GloVe", 0.76, "cyan", mlPred, `Clinical synonym vectors near ${icd} (${icdLabel}).`, "gen3"],
        ["GEN 4 · 2017–2019", "LSTM Seq2Seq NER", 0.83, "indigo", dlPred, `Sequence chain -> [${icd}].`, "gen4"],
        ["GEN 5 · 2019–2022", "BERT / BioBERT / IndicBERT", 0.91, "purple", dlPred, `Contextual NER mapped ${icd} (${icdLabel}).`, "gen5"],
        ["GEN 6 · 2022–NOW", "Large Language Models (LLM)", 0.95, "emerald", genaiPred, `Policy-grounded reasoning -> Est. Rs ${formatINR(admissible)}.`, "gen6"],
      ].map(([gen, name, f1, color, pred, output, kind]) => {
        const ev = classifyError(pred, expected, c, gtAdmissible, kind);
        return { gen, name, f1, color, pred, error_eval: ev, output, model_says: ev.model_says, takeaway: ev.detail };
      }),
    };

    return {
      key: "custom",
      title: `Custom: ${c.claim_id}`,
      claim: c,
      brief: {
        background: `${c.patient_age}${c.gender} at ${c.hospital_name} claiming Rs ${formatINR(c.claimed_amount_inr)} against Rs ${formatINR(c.sum_insured_inr)} Sum Insured.`,
        challenge: "Live evaluation across Rules, Classical ML, Deep Learning, GenAI + IRDAI, and NLP Gen 1–6.",
      },
      gt,
      overview: ov,
      rule_trace: ruleTrace,
      ml: mlObj,
      dl: dlObj,
      genai: genaiObj,
      nlp6,
    };
  }

  // ---------------- RENDERERS ----------------
  function syncEditorFromClaim(c) {
    document.getElementById("inId").value = c.claim_id;
    document.getElementById("inHosp").value = c.hospital_name;
    document.getElementById("inAmt").value = c.claimed_amount_inr;
    document.getElementById("inSi").value = c.sum_insured_inr;
    document.getElementById("inRoom").value = c.room_rent_per_day;
    document.getElementById("inLimit").value = c.room_limit_per_day;
    document.getElementById("inTenure").value = c.policy_tenure_years;
    document.getElementById("inPrior").value = c.prior_claims_90d;
    document.getElementById("inMissing").value = c.missing_fields_count;
    document.getElementById("inExpected").value = c.expected_outcome || "";
    document.getElementById("inTamper").value = c.bill_tamper_score;
    document.getElementById("tamperLbl").textContent = `CNN Bill Tamper Risk: ${Number(c.bill_tamper_score).toFixed(2)}`;
    document.getElementById("inNotes").value = c.clinical_notes;
  }

  function readEditorToClaim() {
    return {
      claim_id: document.getElementById("inId").value || "CLM-CUSTOM",
      patient_name: ACTIVE_DATA.claim.patient_name || "Insured",
      patient_age: ACTIVE_DATA.claim.patient_age || 45,
      gender: ACTIVE_DATA.claim.gender || "M",
      hospital_name: document.getElementById("inHosp").value || "Network Hospital",
      claimed_amount_inr: numOr(document.getElementById("inAmt").value, 0),
      sum_insured_inr: numOr(document.getElementById("inSi").value, 500000),
      room_rent_per_day: numOr(document.getElementById("inRoom").value, 5000),
      room_limit_per_day: numOr(document.getElementById("inLimit").value, 5000),
      policy_tenure_years: numOr(document.getElementById("inTenure").value, 1),
      prior_claims_90d: numOr(document.getElementById("inPrior").value, 0),
      missing_fields_count: numOr(document.getElementById("inMissing").value, 0),
      expected_outcome: document.getElementById("inExpected").value || "",
      bill_tamper_score: numOr(document.getElementById("inTamper").value, 0),
      clinical_notes: document.getElementById("inNotes").value || "",
      length_of_stay: ACTIVE_DATA.claim.length_of_stay || 4,
      icd_code_submitted: ACTIVE_DATA.claim.icd_code_submitted || "R69",
    };
  }

  function renderHeaderAndTopBanners() {
    const sel = document.getElementById("claimSelect");
    const existingCustom = sel.querySelector('option[value="__custom__"]');
    if (CUSTOM_LABEL) {
      const opt = existingCustom || document.createElement("option");
      opt.value = "__custom__";
      opt.textContent = `Custom · ${CUSTOM_LABEL}`;
      if (!existingCustom) sel.appendChild(opt);
      sel.value = "__custom__";
    } else if (existingCustom) {
      existingCustom.remove();
    }

    const c = ACTIVE_DATA.claim;
    const prefix = CUSTOM_LABEL ? `[${CUSTOM_LABEL}] · ` : "";
    document.getElementById("summaryLine").textContent =
      `${prefix}${c.claim_id}  |  ${c.hospital_name}  |  Claimed: Rs ${formatINR(c.claimed_amount_inr)}  |  ` +
      `Sum Insured: Rs ${formatINR(c.sum_insured_inr)}  |  Room: Rs ${formatINR(c.room_rent_per_day)} / Cap Rs ${formatINR(c.room_limit_per_day)}  |  ` +
      `Tenure: ${c.policy_tenure_years} Yrs  |  Prior 90d: ${c.prior_claims_90d}`;

    const gt = ACTIVE_DATA.gt;
    const deltaEl = document.getElementById("deltaBanner");
    if (CHANGE_SOURCE && PREV_SNAPSHOT) {
      const diffs = [];
      if (PREV_SNAPSHOT.claim_id !== c.claim_id) diffs.push(`Claim: ${PREV_SNAPSHOT.claim_id} → ${c.claim_id}`);
      if (PREV_SNAPSHOT.short_truth !== gt.short_truth) diffs.push(`Ground Truth: ${PREV_SNAPSHOT.short_truth} → ${gt.short_truth}`);
      if (PREV_SNAPSHOT.admissible_inr !== gt.admissible_inr) diffs.push(`Est. Payout: Rs ${formatINR(PREV_SNAPSHOT.admissible_inr)} → Rs ${formatINR(gt.admissible_inr)}`);
      const eraNames = { rule: "Era 1 Rules", ml: "Era 2 ML", dl: "Era 3 DL", genai: "Era 4 GenAI" };
      ACTIVE_DATA.overview.forEach((o) => {
        const oldD = PREV_SNAPSHOT.decisions[o.era_id];
        if (oldD && oldD !== o.decision) diffs.push(`${eraNames[o.era_id]}: ${decisionLabel(oldD)} → ${decisionLabel(o.decision)}`);
      });
      deltaEl.textContent = diffs.length
        ? `${CHANGE_SOURCE} Applied → ${diffs.join("  |  ")}`
        : `${CHANGE_SOURCE} Applied → Recalculated ${c.claim_id}; no decision boundary crossed yet (thresholds: Tamper >= 0.70, Room > Cap, Prior 90d >= 2, Missing >= 2, or Claimed > Rs 5,00,000).`;
      deltaEl.classList.remove("hidden");
      CHANGE_SOURCE = null;
    } else if (!CUSTOM_LABEL) {
      deltaEl.classList.add("hidden");
    }

    const decMap = {};
    ACTIVE_DATA.overview.forEach((o) => { decMap[o.era_id] = o.decision; });
    PREV_SNAPSHOT = { claim_id: c.claim_id, short_truth: gt.short_truth, admissible_inr: gt.admissible_inr, decisions: decMap };

    document.getElementById("caseBriefBox").innerHTML = `
      <div class="flex items-baseline gap-2"><span class="text-sm font-bold text-[#0F1E36] shrink-0">Case Background:</span><span class="text-[15px] text-slate-800 leading-snug">${esc(ACTIVE_DATA.brief.background)}</span></div>
      <div class="flex items-baseline gap-2"><span class="text-sm font-bold text-blue-800 shrink-0">AI Challenge:</span><span class="text-[15px] text-blue-950 font-medium leading-snug">${esc(ACTIVE_DATA.brief.challenge)}</span></div>
    `;

    const gt2 = ACTIVE_DATA.gt;
    document.getElementById("groundTruthBanner").innerHTML = `
      <div class="flex items-center gap-3 flex-wrap">
        <span class="text-xs font-bold tracking-wider text-slate-500">ACTUAL GROUND TRUTH (EXPECTED):</span>
        <span class="px-3 py-1 rounded-full text-xs font-bold ${decisionPillCls(gt2.expected_code)}">${esc(gt2.validity_label)}</span>
      </div>
      <span class="text-sm text-slate-700 font-medium">${esc(gt2.reason)}</span>
    `;

    const topBorders = {
      rule: "border-t-4 border-t-slate-400",
      ml: "border-t-4 border-t-blue-600",
      dl: "border-t-4 border-t-purple-600",
      genai: "border-t-4 border-t-emerald-600",
    };
    const shortEra = {
      rule: "ERA 1 · KEYWORD RULES",
      ml: "ERA 2 · CLASSICAL ML",
      dl: "ERA 3 · DEEP LEARNING",
      genai: "ERA 4 · GENAI + IRDAI",
    };
    document.getElementById("verdictStrip").innerHTML = ACTIVE_DATA.overview
      .map((item) => {
        const ev = item.error_eval;
        return `
          <div class="exec-card px-4 py-3 space-y-1.5 ${topBorders[item.era_id]}">
            <div class="flex items-center justify-between gap-1">
              <span class="text-xs font-bold tracking-wide text-slate-500">${shortEra[item.era_id]}</span>
              <span class="px-2 py-0.5 rounded-full text-[10px] font-bold ${errorBadgeCls(ev.tone)}">${esc(ev.badge)}</span>
            </div>
            <div class="flex items-center justify-between">
              <span class="px-2.5 py-0.5 rounded-full text-xs font-bold ${decisionPillCls(item.decision)}">Model: ${decisionLabel(item.decision)}</span>
              <span class="text-lg font-bold text-slate-900">${item.confidence.toFixed(0)}%</span>
            </div>
          </div>`;
      })
      .join("");
  }

  function renderActiveTab() {
    const box = document.getElementById("tabContent");
    const c = ACTIVE_DATA.claim;
    const gt = ACTIVE_DATA.gt;

    if (ACTIVE_TAB === "overview") {
      const bMap = { rule: "border-l-slate-400", ml: "border-l-blue-600", dl: "border-l-purple-600", genai: "border-l-emerald-600" };
      box.innerHTML = `
        <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
          ${ACTIVE_DATA.overview
            .map(
              (item) => `
            <div class="exec-card p-5 space-y-3 border-l-4 ${bMap[item.era_id]}">
              <div class="flex items-start justify-between gap-2">
                <div>
                  <div class="text-xs font-bold tracking-wider text-slate-400">${esc(item.step)}</div>
                  <div class="text-xl font-bold text-slate-900">${esc(item.title)}</div>
                </div>
                <div class="flex items-center gap-2 shrink-0">
                  <span class="px-3 py-1 rounded-full text-xs font-bold ${decisionPillCls(item.decision)}">${decisionLabel(item.decision)}</span>
                  <span class="text-xl font-bold text-slate-900">${item.confidence.toFixed(0)}%</span>
                </div>
              </div>
              ${renderErrorBannerHtml("Expected vs Model", gt.short_truth, item.error_eval)}
              <div class="space-y-1.5 text-[15px] text-slate-700 leading-relaxed">
                <div><strong class="text-slate-900">What it saw:</strong> ${esc(item.what_it_saw)}</div>
                <div><strong class="text-slate-900">Impact:</strong> ${esc(item.impact)}</div>
              </div>
              <div class="flex items-center justify-between bg-slate-50 border border-slate-200 rounded-lg px-3.5 py-2 text-sm">
                <span class="font-semibold text-slate-800">Output: ${esc(item.payout_label)}</span>
                <span class="font-medium text-slate-600">TAT: ${esc(item.estimated_tat)}</span>
              </div>
            </div>`
            )
            .join("")}
        </div>
        <div class="exec-card p-4"><div id="overviewPlot" class="w-full h-[250px]"></div></div>
      `;
      Plotly.newPlot(
        "overviewPlot",
        [
          { name: "Industry Benchmark Accuracy (%)", type: "bar", x: ["1. Keyword Rules", "2. Classical ML", "3. Deep Learning", "4. GenAI + IRDAI"], y: [65, 78, 88, 93], marker: { color: ["#94A3B8", "#2563EB", "#7C3AED", "#059669"] }, text: ["~65%", "~78%", "~88%", "~93%"], textposition: "outside" },
          { name: "Active Claim Confidence (%)", type: "scatter", mode: "lines+markers+text", x: ["1. Keyword Rules", "2. Classical ML", "3. Deep Learning", "4. GenAI + IRDAI"], y: ACTIVE_DATA.overview.map((x) => x.confidence), text: ACTIVE_DATA.overview.map((x) => x.confidence.toFixed(0) + "%"), textposition: "top center", line: { color: "#D97706", width: 3 }, marker: { size: 9 } },
        ],
        { title: `${c.claim_id}: Industry Accuracy Benchmark vs. Model Confidence`, paper_bgcolor: "#FFFFFF", plot_bgcolor: "#F8FAFC", font: { color: "#0F172A" }, margin: { l: 48, r: 20, t: 40, b: 40 }, yaxis: { range: [0, 118], title: "%", gridcolor: "#E2E8F0" }, legend: { orientation: "h", y: -0.25 } },
        { responsive: true, displayModeBar: false }
      );
      return;
    }

    if (ACTIVE_TAB === "rules") {
      const ruleOv = ACTIVE_DATA.overview[0];
      box.innerHTML = `
        <div class="exec-card p-5 space-y-3">
          <div class="flex items-center justify-between flex-wrap gap-2">
            <div>
              <h2 class="text-xl font-bold text-slate-900">Era 1 · Rule-Based Audit Trace on ${esc(c.claim_id)}</h2>
              <p class="text-[15px] text-slate-600">Evaluating ${esc(c.hospital_name)} (Rs ${formatINR(c.claimed_amount_inr)}) with static IF-THEN rules.</p>
            </div>
            <span class="px-3 py-1 rounded-full text-xs font-bold ${decisionPillCls(ruleOv.decision)}">${decisionLabel(ruleOv.decision)}</span>
          </div>
          ${renderErrorBannerHtml("Rule-Based Verdict", gt.short_truth, ruleOv.error_eval)}
          <div class="space-y-2">
            ${ACTIVE_DATA.rule_trace
              .map((r) => {
                const map = {
                  "FALSE ALARM": ["bg-rose-50 text-rose-800 border-rose-300", "border-l-rose-500"],
                  "BLIND SPOT": ["bg-purple-50 text-purple-800 border-purple-300", "border-l-purple-500"],
                  TRIGGERED: ["bg-amber-50 text-amber-800 border-amber-300", "border-l-amber-500"],
                  PASS: ["bg-emerald-50 text-emerald-800 border-emerald-300", "border-l-emerald-500"],
                }[r.status] || ["bg-slate-50 text-slate-800 border-slate-300", "border-l-slate-400"];
                return `
                  <div class="exec-subcard p-3.5 border-l-4 ${map[1]} flex items-center justify-between gap-3">
                    <div class="min-w-0">
                      <div class="text-[15px] font-bold text-slate-900">${esc(r.rule)}</div>
                      <div class="text-xs font-mono text-slate-500">${esc(r.condition)}</div>
                      <div class="text-[15px] text-slate-700">${esc(r.detail)}</div>
                    </div>
                    <span class="px-3 py-1 rounded-full text-xs font-bold border shrink-0 ${map[0]}">${esc(r.status)}</span>
                  </div>`;
              })
              .join("")}
          </div>
        </div>`;
      return;
    }

    if (ACTIVE_TAB === "ml") {
      const ml = ACTIVE_DATA.ml;
      const mlOv = ACTIVE_DATA.overview[1];
      const drv = ml.claim_drivers;
      box.innerHTML = `
        <div class="exec-card p-4">${renderErrorBannerHtml(`Era 2 Classical ML (${c.claim_id})`, gt.short_truth, mlOv.error_eval)}</div>
        <div class="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-3">
          ${ml.models
            .map((m) => {
              const ev = m.error_eval;
              return `
                <div class="exec-card p-4 space-y-2 border-t-4 border-t-blue-600">
                  <div class="flex items-start justify-between gap-1">
                    <span class="text-base font-bold text-slate-900">${esc(m.name)}</span>
                    <span class="px-2 py-0.5 rounded-full text-[10px] font-bold shrink-0 ${errorBadgeCls(ev.tone)}">${esc(ev.badge)}</span>
                  </div>
                  <div class="text-xs font-semibold text-blue-700">${esc(m.role)}</div>
                  <div class="flex items-center justify-between">
                    <span class="px-2.5 py-0.5 rounded-full text-xs font-bold ${decisionPillCls(m.pred)}">Model: ${decisionLabel(m.pred)}</span>
                    <span class="text-lg font-bold text-slate-900">${m.conf}%</span>
                  </div>
                  <div class="bg-slate-50 border border-slate-200 rounded p-2 space-y-0.5 text-xs">
                    <div class="font-bold text-slate-900">Model Says: ${esc(ev.model_says)}</div>
                    <div class="text-slate-700 leading-snug">Why ${esc(ev.status)}: ${esc(ev.detail)}</div>
                  </div>
                  <div class="text-xs text-slate-700 font-medium">${esc(m.case_note)}</div>
                  <div class="text-[11px] text-slate-500">${esc(m.india_note)}</div>
                </div>`;
            })
            .join("")}
        </div>
        <div class="grid grid-cols-1 xl:grid-cols-2 gap-3.5">
          <div class="exec-card p-5 space-y-3">
            <div class="flex items-center justify-between flex-wrap gap-2">
              <h3 class="text-lg font-bold text-slate-900">Random Forest · Parallel Tree Voting</h3>
              <span class="px-2.5 py-0.5 rounded-full bg-blue-50 text-blue-800 border border-blue-200 text-xs font-bold">
                Tally: ${ml.vote_tally.Approve} Approved · ${ml.vote_tally.Query_or_Review} Review · ${ml.vote_tally.Deny} Declined
              </span>
            </div>
            <p class="text-[15px] text-slate-600">12 independent trees inspect ${esc(drv.hospital)} (Claim ${drv.si_pct}% of SI, ${esc(drv.room_txt)}, ${drv.prior_90d} prior) simultaneously.</p>
            <div class="grid grid-cols-3 sm:grid-cols-4 gap-2">
              ${ml.tree_votes
                .map(
                  (tv) => `
                <div class="exec-subcard p-2 flex flex-col items-center gap-1">
                  <span class="text-xs font-semibold text-slate-500">${esc(tv.tree)}</span>
                  <span class="px-2 py-0.5 rounded-full text-[11px] font-bold ${decisionPillCls(tv.vote)}">${decisionLabel(tv.vote).split("/")[0].trim()}</span>
                </div>`
                )
                .join("")}
            </div>
          </div>
          <div class="exec-card p-5 space-y-2.5">
            <h3 class="text-lg font-bold text-slate-900">XGBoost / Gradient Boosting · Sequential Error Correction</h3>
            <p class="text-[15px] text-slate-600">How XGBoost scored ${esc(drv.claim_id)} (${esc(drv.hospital)}, Rs ${esc(drv.claimed_inr)}): each tree sequentially refines the risk score.</p>
            <div class="text-xs font-semibold text-blue-900 bg-blue-50 border border-blue-200 rounded-lg px-3 py-1.5">
              Inputs: Claim ${drv.si_pct}% of SI · ${esc(drv.room_txt)} · Tenure ${esc(drv.tenure)} · Prior 90d: ${drv.prior_90d} · Missing: ${drv.missing} → Final Risk: ${drv.final_risk}%
            </div>
            <div id="gbPlot" class="w-full h-[210px]"></div>
          </div>
        </div>
        <div class="grid grid-cols-1 xl:grid-cols-2 gap-3.5">
          <div class="exec-card p-5 space-y-2">
            <h3 class="text-lg font-bold text-slate-900">SVM (RBF Kernel) · Non-Linear Fraud Boundary</h3>
            <p class="text-[15px] text-slate-600">Gold star = ${esc(drv.hospital)} (${esc(drv.claim_id)}: ${drv.si_pct}% SI, ${drv.room_pct}% Room Cap) vs. curved SVM RBF boundary &amp; margin.</p>
            <div id="svmPlot" class="w-full h-[305px]"></div>
          </div>
          <div class="exec-card p-5 space-y-2">
            <div class="flex items-center justify-between flex-wrap gap-2">
              <h3 class="text-lg font-bold text-slate-900">Logistic Regression · Gradient Descent</h3>
              <span id="gdBadge" class="px-3 py-0.5 rounded-full bg-blue-50 text-blue-800 border border-blue-200 text-xs font-bold"></span>
            </div>
            <p class="text-[15px] text-slate-600">Drag the training step slider to watch Logistic Regression rotate its line around ${esc(drv.hospital)} (${drv.si_pct}% SI, ${drv.prior_90d} prior).</p>
            <div class="flex items-center gap-2">
              <input id="gdSlider" type="range" min="0" max="25" value="${GD_EPOCH}" class="flex-1 accent-blue-600" />
              <button id="gdZeroBtn" class="px-2.5 py-1 border border-slate-300 rounded text-xs font-semibold">Epoch 0</button>
              <button id="gdTrainBtn" class="px-2.5 py-1 border border-emerald-400 text-emerald-700 rounded text-xs font-semibold">Train (25)</button>
            </div>
            <div id="gdPlot" class="w-full h-[265px]"></div>
          </div>
        </div>`;

      Plotly.newPlot(
        "gbPlot",
        [{ x: ml.gb_stages.map((s) => s.stage), y: ml.gb_stages.map((s) => s.risk_pct), mode: "lines+markers+text", text: ml.gb_stages.map((s) => s.risk_pct + "%"), textposition: "top center", line: { color: "#2563EB", width: 3 }, marker: { size: 8, color: "#1D4ED8" } }],
        { title: { text: `${drv.claim_id}: Risk Refinement Across Boosting Rounds`, font: { size: 13 } }, paper_bgcolor: "#FFFFFF", plot_bgcolor: "#F8FAFC", font: { color: "#0F172A" }, margin: { l: 48, r: 20, t: 38, b: 32 }, yaxis: { range: [0, 115], title: "Review / Fraud Risk (%)", gridcolor: "#E2E8F0" } },
        { responsive: true, displayModeBar: false }
      );

      const surf = BUNDLE.svm_surface_shared;
      const starPosSvm = ml.claim_x < 24 ? "top right" : ml.claim_x > 76 ? "top left" : "top center";
      const starPosGd = ml.claim_x > 76 ? "top left" : "top right";
      Plotly.newPlot(
        "svmPlot",
        [
          { type: "contour", x: surf.x_pct, y: surf.y_room_pct, z: surf.z_risk, colorscale: [[0, "#DBEAFE"], [0.5, "#F8FAFC"], [1, "#FEE2E2"]], opacity: 0.9, showscale: false, hoverinfo: "skip", contours: { coloring: "heatmap", showlines: false } },
          { type: "contour", x: surf.x_pct, y: surf.y_room_pct, z: surf.z_risk, showscale: false, hoverinfo: "skip", contours: { coloring: "none", start: 35, end: 65, size: 30 }, line: { color: "#64748B", width: 1.2, dash: "dot" }, name: "SVM Margin" },
          { type: "contour", x: surf.x_pct, y: surf.y_room_pct, z: surf.z_risk, showscale: false, hoverinfo: "skip", contours: { coloring: "none", start: 50, end: 50, size: 10 }, line: { color: "#1E3A8A", width: 2.5 }, name: "RBF Boundary" },
          { type: "scatter", mode: "markers", name: "Approved (Clean)", x: surf.sample_clean_x, y: surf.sample_clean_y, marker: { color: "#059669", size: 7 } },
          { type: "scatter", mode: "markers", name: "Declined / Review", x: surf.sample_risk_x, y: surf.sample_risk_y, marker: { color: "#DC2626", size: 7, symbol: "x" } },
          { type: "scatter", mode: "markers+text", name: "THIS CLAIM", x: [ml.claim_x], y: [ml.claim_y], text: ["THIS CLAIM"], textposition: starPosSvm, marker: { color: "#F59E0B", size: 16, symbol: "star", line: { color: "#0F172A", width: 1.5 } } },
        ],
        { paper_bgcolor: "#FFFFFF", plot_bgcolor: "#F8FAFC", font: { color: "#0F172A" }, margin: { l: 54, r: 20, t: 58, b: 46 }, xaxis: { title: "Claim Amount (% of Sum Insured)", range: [0, 100], gridcolor: "#E2E8F0" }, yaxis: { title: "Room Rent (% of Policy Cap)", range: [-6, 172], gridcolor: "#E2E8F0" }, legend: { orientation: "h", y: 1.04, yanchor: "bottom", x: 0.5, xanchor: "center", font: { size: 10.5 } } },
        { responsive: true, displayModeBar: false }
      );

      const drawGD = () => {
        const gd = BUNDLE.gd_steps[String(GD_EPOCH)];
        document.getElementById("gdBadge").textContent = `Epoch ${GD_EPOCH} · Acc: ${gd.accuracy}% · Loss: ${gd.loss}`;
        Plotly.newPlot(
          "gdPlot",
          [
            { type: "scatter", mode: "markers", name: "Approved", x: gd.x_clean_x, y: gd.x_clean_y, marker: { color: "#059669", size: 8 } },
            { type: "scatter", mode: "markers", name: "Declined / Review", x: gd.x_risk_x, y: gd.x_risk_y, marker: { color: "#DC2626", size: 8, symbol: "x" } },
            { type: "scatter", mode: "lines", name: "Linear Boundary", x: gd.x0_line, y: gd.x1_line, line: { color: "#2563EB", width: 3 } },
            { type: "scatter", mode: "markers+text", name: "THIS CLAIM", x: [ml.claim_x], y: [ml.claim_prior], text: ["THIS CLAIM"], textposition: starPosGd, marker: { color: "#F59E0B", size: 15, symbol: "star", line: { color: "#0F172A", width: 1.5 } } },
          ],
          { paper_bgcolor: "#FFFFFF", plot_bgcolor: "#F8FAFC", font: { color: "#0F172A" }, margin: { l: 50, r: 20, t: 58, b: 46 }, xaxis: { title: "Claim (% of Sum Insured)", range: [0, 100], gridcolor: "#E2E8F0" }, yaxis: { title: "Prior Claims (90d)", range: [-0.3, 4.5], gridcolor: "#E2E8F0" }, legend: { orientation: "h", y: 1.04, yanchor: "bottom", x: 0.5, xanchor: "center", font: { size: 10.5 } }, annotations: [{ x: 15, y: 1.45, text: "← Approved Zone", showarrow: false, font: { size: 10, color: "#047857" } }, { x: 81, y: 4.25, text: "Declined / Review Zone →", showarrow: false, font: { size: 10, color: "#B91C1C" } }] },
          { responsive: true, displayModeBar: false }
        );
      };
      document.getElementById("gdSlider").oninput = (e) => { GD_EPOCH = Number(e.target.value); drawGD(); };
      document.getElementById("gdZeroBtn").onclick = () => { GD_EPOCH = 0; document.getElementById("gdSlider").value = 0; drawGD(); };
      document.getElementById("gdTrainBtn").onclick = () => { GD_EPOCH = 25; document.getElementById("gdSlider").value = 25; drawGD(); };
      drawGD();
      return;
    }

    if (ACTIVE_TAB === "dl") {
      const dl = ACTIVE_DATA.dl;
      const dlOv = ACTIVE_DATA.overview[2];
      box.innerHTML = `
        <div class="exec-card p-4 space-y-2.5">
          ${renderErrorBannerHtml(`Era 3 Deep Learning (${c.claim_id})`, gt.short_truth, dlOv.error_eval)}
          <div class="text-sm font-bold text-purple-900 bg-purple-50 border border-purple-200 rounded-lg px-3 py-1.5">
            Deep Learning Consensus: ${esc(dl.consensus_note)}
          </div>
          <div class="grid grid-cols-1 md:grid-cols-3 gap-2.5">
            ${[
              ["1. LSTM (Sequence)", dl.lstm_flag, dl.lstm_action, dl.lstm_tone],
              ["2. CNN (Bill Forensics)", dl.cnn_status, dl.cnn_action, dl.cnn_tone],
              ["3. BioBERT (Clinical NLP)", dl.biobert_status, dl.biobert_action, dl.biobert_tone],
            ]
              .map(
                ([n, st, act, tone]) => `
              <div class="exec-subcard p-3 space-y-1">
                <div class="flex items-center justify-between gap-1">
                  <span class="text-xs font-bold text-slate-500 uppercase">${n}</span>
                  <span class="px-2 py-0.5 rounded-full text-[10px] font-bold ${errorBadgeCls(tone)}">${esc(st)}</span>
                </div>
                <div class="text-xs text-slate-700 font-medium leading-snug">${esc(act)}</div>
              </div>`
              )
              .join("")}
          </div>
        </div>
        <div class="grid grid-cols-1 xl:grid-cols-2 gap-3.5">
          <div class="exec-card p-5 space-y-2">
            <div class="flex items-center justify-between gap-2">
              <h3 class="text-lg font-bold text-slate-900">LSTM · 90-Day Claim Sequence Timeline</h3>
              <span class="px-2.5 py-0.5 rounded-full text-xs font-bold ${errorBadgeCls(dl.lstm_tone)}">${esc(dl.lstm_flag)}</span>
            </div>
            <p class="text-[15px] text-slate-600">90-day visit timeline for ${esc(c.claim_id)} (${esc(c.hospital_name)}, Rs ${formatINR(c.claimed_amount_inr)}).</p>
            <div id="lstmPlot" class="w-full h-[225px]"></div>
            <div class="text-xs font-semibold text-slate-800 bg-slate-50 border border-slate-200 rounded px-3 py-1.5">${esc(dl.lstm_action)}</div>
          </div>
          <div class="exec-card p-5 space-y-3">
            <div class="flex items-center justify-between gap-2">
              <h3 class="text-lg font-bold text-slate-900">CNN · Hospital Bill &amp; Seal Forensics</h3>
              <span class="px-2.5 py-0.5 rounded-full text-xs font-bold ${errorBadgeCls(dl.cnn_tone)}">${esc(dl.cnn_status)}</span>
            </div>
            <p class="text-[15px] text-slate-600">Scanned bill &amp; hospital seal check for ${esc(c.hospital_name)} (Rs ${formatINR(c.claimed_amount_inr)}).</p>
            ${dl.cnn_checks
              .map(
                (chk) => `
              <div class="exec-subcard p-3 space-y-1.5">
                <div class="flex justify-between text-sm">
                  <span class="text-slate-800 font-semibold">${esc(chk.check)}</span>
                  <span class="${chk.ok ? "text-emerald-700" : "text-rose-700"} font-bold">${chk.score}% Authentic</span>
                </div>
                <div class="w-full h-2 rounded bg-slate-200 overflow-hidden">
                  <div class="h-full ${chk.ok ? "bg-emerald-600" : "bg-rose-600"}" style="width:${chk.score}%"></div>
                </div>
              </div>`
              )
              .join("")}
            <div class="text-xs font-semibold text-slate-800 bg-slate-50 border border-slate-200 rounded px-3 py-1.5">${esc(dl.cnn_action)}</div>
          </div>
        </div>
        <div class="exec-card p-5 space-y-2.5">
          <div class="flex items-center justify-between flex-wrap gap-2">
            <h3 class="text-lg font-bold text-slate-900">BioBERT / IndicBERT · Clinical Text Read on ${esc(c.claim_id)} (${esc(c.hospital_name)})</h3>
            <span class="px-2.5 py-0.5 rounded-full text-xs font-bold ${errorBadgeCls(dl.biobert_tone)}">${esc(dl.biobert_status)}</span>
          </div>
          <div class="text-[15px] text-slate-800 bg-slate-50 border border-slate-200 p-3.5 rounded-lg leading-relaxed">${esc(c.clinical_notes)}</div>
          <div class="flex gap-2 flex-wrap">
            ${dl.entities
              .map((e) => {
                const cls = { purple: "bg-purple-50 text-purple-800 border-purple-300", emerald: "bg-emerald-50 text-emerald-800 border-emerald-300", amber: "bg-amber-50 text-amber-800 border-amber-300", rose: "bg-rose-50 text-rose-800 border-rose-300" }[e.color] || "bg-purple-50 text-purple-800 border-purple-300";
                return `<span class="px-3 py-1 rounded-full text-xs font-bold border ${cls}">[${esc(e.tag)}] ${esc(e.text)}</span>`;
              })
              .join("")}
          </div>
          <div class="text-xs font-semibold text-slate-800 bg-slate-50 border border-slate-200 rounded px-3 py-1.5">${esc(dl.biobert_action)}</div>
        </div>`;

      const maxAmt = Math.max(...dl.timeline.map((t) => t.amount), 100000);
      Plotly.newPlot(
        "lstmPlot",
        [{ type: "bar", x: dl.timeline.map((t) => t.day), y: dl.timeline.map((t) => t.amount), marker: { color: dl.timeline.map((t) => (t.label.includes("Prior") ? "#D97706" : "#7C3AED")) }, text: dl.timeline.map((t) => "Rs " + formatINR(t.amount)), textposition: "outside" }],
        { paper_bgcolor: "#FFFFFF", plot_bgcolor: "#F8FAFC", font: { color: "#0F172A" }, margin: { l: 52, r: 20, t: 18, b: 32 }, yaxis: { range: [0, maxAmt * 1.28], title: "Claim Amount (Rs)", gridcolor: "#E2E8F0" } },
        { responsive: true, displayModeBar: false }
      );
      return;
    }

    if (ACTIVE_TAB === "genai") {
      const g = ACTIVE_DATA.genai;
      const gOv = ACTIVE_DATA.overview[3];
      const unverifiedEv = classifyError("Deny", gt.expected_code, c, gt.admissible_inr, "rule");
      box.innerHTML = `
        <div class="exec-card p-5 space-y-3.5">
          <div class="flex items-center justify-between flex-wrap gap-2">
            <div>
              <h2 class="text-xl font-bold text-slate-900">Era 4 · Generative AI on ${esc(c.claim_id)}: Policy RAG vs. Hallucination Risk</h2>
              <p class="text-[15px] text-slate-600">Toggle Guardrails ON/OFF for ${esc(c.hospital_name)} (Rs ${formatINR(c.claimed_amount_inr)}).</p>
            </div>
            <label class="flex items-center gap-2 cursor-pointer text-sm font-semibold text-slate-800">
              <input id="guardSwitch" type="checkbox" ${GUARDRAILS_ON ? "checked" : ""} class="w-4 h-4 accent-emerald-600" />
              Enable RAG Grounding + IRDAI Guardrails
            </label>
          </div>
          ${
            !GUARDRAILS_ON
              ? `
            ${renderErrorBannerHtml("Unverified LLM (No RAG)", gt.short_truth, unverifiedEv)}
            <div class="bg-rose-50 border border-rose-300 rounded-xl p-4 space-y-2">
              <div class="text-base font-bold text-rose-900">UNVERIFIED LLM (NO RAG · NO HITL CHECKPOINT)</div>
              <div class="text-[15px] font-mono text-rose-900 bg-white border border-rose-200 p-3.5 rounded-lg">${esc(g.hallucinated)}</div>
              <div class="text-[15px] text-rose-800 font-semibold">COMPLIANCE FAILURE: Invented 'Clause 7.4' does not exist in policy wording, and auto-denial without human sign-off violates IRDAI Draft 2024.</div>
            </div>`
              : `
            ${renderErrorBannerHtml("Grounded GenAI + IRDAI", gt.short_truth, gOv.error_eval)}
            <div class="bg-emerald-50/70 border border-emerald-300 rounded-xl p-4 space-y-2.5">
              <div class="flex items-center justify-between">
                <span class="text-base font-bold text-emerald-950">GROUNDED POLICY RAG + IRDAI DRAFT 2024 GUARDRAILS</span>
                <span class="px-3 py-1 rounded-full text-xs font-bold ${decisionPillCls(g.decision)}">${decisionLabel(g.decision)}</span>
              </div>
              <div class="text-[15px] text-slate-900 bg-white border border-emerald-200 p-3.5 rounded-lg leading-relaxed">${esc(g.grounded_letter)}</div>
              ${
                g.hitl_reasons.length
                  ? `<div class="bg-amber-50 border border-amber-300 rounded-lg p-3 text-sm font-bold text-amber-900">MANDATORY HITL ESCALATION: ${esc(g.hitl_reasons.join(" · "))}</div>`
                  : ""
              }
            </div>
            <div class="text-sm font-bold text-slate-800">Retrieved Policy Clauses (RAG Sources):</div>
            <div class="grid grid-cols-1 md:grid-cols-2 gap-3">
              ${g.cited_clauses
                .map(
                  (cl) => `
                <div class="exec-subcard p-3.5 space-y-1 border-l-4 border-l-emerald-600">
                  <div class="text-sm font-bold text-emerald-900">${esc(cl.title)}</div>
                  <div class="text-[15px] text-slate-700 leading-snug">${esc(cl.text)}</div>
                </div>`
                )
                .join("")}
            </div>`
          }
        </div>`;
      document.getElementById("guardSwitch").onchange = (e) => {
        GUARDRAILS_ON = e.target.checked;
        renderActiveTab();
      };
      return;
    }

    if (ACTIVE_TAB === "nlp") {
      const n = ACTIVE_DATA.nlp6;
      const bMap = { slate: "border-l-slate-400", blue: "border-l-blue-600", cyan: "border-l-cyan-600", indigo: "border-l-indigo-600", purple: "border-l-purple-600", emerald: "border-l-emerald-600" };
      box.innerHTML = `
        <div class="exec-card p-5 space-y-2.5">
          <div class="flex items-center justify-between flex-wrap gap-2">
            <h2 class="text-xl font-bold text-slate-900">Six Generations of NLP on ${esc(c.claim_id)} · ${esc(c.hospital_name)} (Rs ${formatINR(c.claimed_amount_inr)})</h2>
            <div class="flex items-center gap-2 flex-wrap">
              <span class="px-3 py-1 rounded-full text-xs font-bold ${decisionPillCls(gt.expected_code)}">Actual: ${esc(gt.short_truth)}</span>
              <span class="px-3 py-1 rounded-full bg-purple-50 text-purple-800 border border-purple-300 text-xs font-bold">Target ICD-10: ${esc(n.icd_suggested)} · ${esc(n.icd_label)}</span>
            </div>
          </div>
          <p class="text-[15px] text-slate-600">Same discharge summary passed through Gen 1 (Regex) → Gen 2 (TF-IDF) → Gen 3 (Word2Vec) → Gen 4 (LSTM Seq2Seq) → Gen 5 (BERT/BioBERT) → Gen 6 (LLMs):</p>
          <div class="text-[15px] text-slate-800 bg-slate-50 border border-slate-200 p-3.5 rounded-lg leading-relaxed">${esc(c.clinical_notes)}</div>
        </div>
        <div class="grid grid-cols-1 lg:grid-cols-2 gap-3.5">
          ${n.generations
            .map((g) => {
              const ev = g.error_eval;
              return `
                <div class="exec-card p-5 space-y-2.5 border-l-4 ${bMap[g.color]}">
                  <div class="flex items-start justify-between gap-2">
                    <div>
                      <div class="text-xs font-bold tracking-wider text-slate-400">${esc(g.gen)}</div>
                      <div class="text-lg font-bold text-slate-900">${esc(g.name)}</div>
                    </div>
                    <div class="flex items-center gap-1.5 shrink-0">
                      <span class="px-2.5 py-0.5 rounded-full text-xs font-bold ${errorBadgeCls(ev.tone)}">${esc(ev.badge)}</span>
                      <span class="text-sm font-bold text-slate-700">F1 ~${Number(g.f1).toFixed(2)}</span>
                    </div>
                  </div>
                  <div class="text-xs font-bold text-slate-800 bg-slate-50 border border-slate-200 rounded px-2.5 py-1.5">
                    Actual: ${esc(gt.short_truth)} &nbsp;|&nbsp; Model Says: ${esc(g.model_says)}
                  </div>
                  <div class="text-[15px] text-slate-700 leading-relaxed"><strong class="text-slate-900">Extracted:</strong> ${esc(g.output)}</div>
                  <div class="text-[15px] text-slate-700 leading-relaxed"><strong class="text-slate-900">Why ${esc(ev.status)}:</strong> ${esc(g.takeaway)}</div>
                </div>`;
            })
            .join("")}
        </div>
        <div class="exec-card p-4"><div id="nlpPlot" class="w-full h-[240px]"></div></div>`;

      Plotly.newPlot(
        "nlpPlot",
        [{ type: "bar", x: n.generations.map((g, i) => `Gen ${i + 1}: ${g.name}`), y: n.generations.map((g) => g.f1), marker: { color: ["#94A3B8", "#2563EB", "#0891B2", "#4F46E5", "#7C3AED", "#059669"] }, text: n.generations.map((g) => "F1: " + Number(g.f1).toFixed(2)), textposition: "outside" }],
        { title: `NLP Accuracy Evolution on ${c.claim_id} (${c.hospital_name})`, paper_bgcolor: "#FFFFFF", plot_bgcolor: "#F8FAFC", font: { color: "#0F172A" }, margin: { l: 48, r: 20, t: 40, b: 48 }, yaxis: { range: [0, 1.15], title: "F1 Score", gridcolor: "#E2E8F0" } },
        { responsive: true, displayModeBar: false }
      );
    }
  }

  function selectPreset(index) {
    const p = BUNDLE.presets[index];
    ACTIVE_DATA = p;
    CUSTOM_LABEL = null;
    CHANGE_SOURCE = null;
    document.getElementById("claimSelect").value = p.key;
    syncEditorFromClaim(p.claim);
    renderHeaderAndTopBanners();
    renderActiveTab();
  }

  async function init() {
    const resp = await fetch("./static_bundle.json");
    BUNDLE = await resp.json();

    const sel = document.getElementById("claimSelect");
    BUNDLE.presets.forEach((p, idx) => {
      const opt = document.createElement("option");
      opt.value = p.key;
      opt.textContent = p.title;
      sel.appendChild(opt);
      if (idx === 0) opt.selected = true;
    });

    sel.onchange = () => {
      const idx = BUNDLE.presets.findIndex((p) => p.key === sel.value);
      if (idx >= 0) selectPreset(idx);
    };
    document.getElementById("prevBtn").onclick = () => {
      const cur = BUNDLE.presets.findIndex((p) => p.key === sel.value);
      const idx = ((cur >= 0 ? cur : 0) - 1 + BUNDLE.presets.length) % BUNDLE.presets.length;
      selectPreset(idx);
    };
    document.getElementById("nextBtn").onclick = () => {
      const cur = BUNDLE.presets.findIndex((p) => p.key === sel.value);
      const idx = ((cur >= 0 ? cur : 0) + 1) % BUNDLE.presets.length;
      selectPreset(idx);
    };

    document.getElementById("toggleEditBtn").onclick = () => {
      document.getElementById("editorPanel").classList.toggle("hidden");
    };
    document.getElementById("inTamper").oninput = (e) => {
      document.getElementById("tamperLbl").textContent = `CNN Bill Tamper Risk: ${Number(e.target.value).toFixed(2)}`;
    };
    document.getElementById("applyEditBtn").onclick = () => {
      const edited = readEditorToClaim();
      CUSTOM_LABEL = `Live Edited (${edited.claim_id})`;
      CHANGE_SOURCE = "Q&A Parameter Edit";
      ACTIVE_DATA = evaluateCustomClaim(edited);
      renderHeaderAndTopBanners();
      renderActiveTab();
    };

    const modal = document.getElementById("uploadModal");
    document.getElementById("openUploadBtn").onclick = () => modal.classList.remove("hidden");
    document.getElementById("closeUploadBtn").onclick = () => modal.classList.add("hidden");
    document.getElementById("fileInput").onchange = async (e) => {
      const file = e.target.files[0];
      if (!file) return;
      const text = await file.text();
      const parsed = parseClaimFile(file.name, text);
      CUSTOM_LABEL = `Uploaded: ${file.name}`;
      CHANGE_SOURCE = `Upload (${file.name})`;
      ACTIVE_DATA = evaluateCustomClaim(parsed);
      syncEditorFromClaim(parsed);
      modal.classList.add("hidden");
      e.target.value = "";
      renderHeaderAndTopBanners();
      renderActiveTab();
    };

    document.getElementById("samplesBtn").onclick = () => {
      document.getElementById("samplesMenu").classList.toggle("hidden");
    };
    document.addEventListener("click", (ev) => {
      if (!ev.target.closest("#samplesBtn") && !ev.target.closest("#samplesMenu")) {
        document.getElementById("samplesMenu").classList.add("hidden");
      }
    });

    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.onclick = () => {
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        ACTIVE_TAB = btn.dataset.tab;
        renderActiveTab();
      };
    });

    selectPreset(0);
  }

  init();
})();
