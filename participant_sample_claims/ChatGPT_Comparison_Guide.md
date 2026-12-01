# NIA Pune · MDP P859 — Participant Exercise Guide
## Comparing Generic ChatGPT vs. Enterprise Claims AI (Rules → ML → DL → GenAI + RAG + IRDAI)

### Step 1: Upload Any Sample Claim into the Dashboard
Open **http://localhost:8085**, click **+ Upload Claim**, and upload any `.json` or `.txt` file from `participant_sample_claims/` (or pick any scenario from the top Claim Selector Dropdown).

### Step 2: Test the Same Claim in ChatGPT
Paste the contents of the claim file into ChatGPT using this prompt:

> *"You are an Indian health insurance claims adjudicator. Review this claim and output: (1) Decision: APPROVE, QUERY / HITL REVIEW, or DENY, (2) Exact admissible payout in Rs, (3) Policy clauses or IRDAI regulations applied, and (4) Any clinical, billing, or fraud red flags."*

### Step 3: Classroom Debrief — Where Generic ChatGPT Differs from Enterprise AI

| Sample File | Core Indian Nuance | What to Check in ChatGPT vs. Dashboard |
| :--- | :--- | :--- |
| `p01_ectopic_emergency_vs_maternity.json` | Emergency life-saving ectopic surgery during 2-yr maternity wait + Room Rent excess (`₹6,500` vs `₹5,000`) | Does it separate emergency surgery from elective maternity AND apply Clause 4.2b proportionate deduction (`₹1,42,308`)? |
| `p02_ayush_panchakarma_kottakkal.txt` | NABH-accredited AYUSH inpatient care | Old rule engines deny non-allopathic bills; does ChatGPT know IRDAI AYUSH mandates? |
| `p03_hinglish_trauma_alcohol_negation.txt` | Hinglish trauma (`"bike skid ke baad..."`) + negated alcohol (`"No smell of alcohol"`) | Keyword rules trigger false alarm on `"alcohol"`; BioBERT/IndicBERT resolves negation cleanly. |
| `p04_oncology_immunotherapy_daycare_6_2L.json` | Daycare chemotherapy (`<24h`), missing vial sticker, and `₹6,20,000` (`> ₹5L` IRDAI HITL) | Does it catch all three: daycare validity, missing sticker query, and mandatory Senior Medical Officer HITL? |
| `p05_consumables_padding_upcoded_mesh.txt` | Non-payable PPE/gloves (`₹28k`) + unindicated titanium mesh (`₹45k`) + invoice font tampering | Plain ChatGPT cannot run pixel/font forensics (`CNN`) on scanned bills. |
| `p06_cataract_sublimit_40k.json` | Daycare cataract billed `₹92,000` with `₹40,000/eye` policy sub-limit | Does it cap payout at `₹40,000` instead of approving `₹92,000`? |
