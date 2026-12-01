# NIA Pune · MDP P859 — Executive Health Claims AI Studio

Interactive classroom workshop tool built for **NIA Pune MDP P859: AI for Health Insurance Management**, demonstrating how a single Indian health insurance claim progresses across:

- **Era 1 · Rule-Based (`IF-THEN` / Regex)**
- **Era 2 · Classical ML (`Logistic Regression / Gradient Descent`, `SVM RBF`, `Random Forest` vs. `XGBoost`)**
- **Era 3 · Deep Learning (`LSTM` Temporal Sequence, `CNN` Bill Forensics, `BioBERT / IndicBERT` NLP)**
- **Era 4 · Generative AI (`Policy RAG`, Hallucination Toggle & `IRDAI Draft 2024 HITL` Guardrails)**
- **NLP Deep Dive · Six Generations (`Gen 1` Regex → `Gen 6` LLMs)**

Includes **12 curated Indian health claim scenarios** (from routine Dengue PED false positives to high-complexity Deepfake & Policy-Clause Conflict cases), live `.txt`/`.json` upload, and explicit **`✓ CORRECT` / `⚠ FALSE POSITIVE` / `✕ FALSE NEGATIVE`** evaluations with plain-English justifications.

---

### Option 1: Live Web Version (GitHub Pages)
Open `index.html` via GitHub Pages (zero installation required):
`https://anandfadte.github.io/NIAClaimsAIWorkshop/`

### Option 2: Run the Python + NiceGUI Studio Locally
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```
Then open **http://localhost:8085** in your browser.
