# 🛡️ ClaimGuard — Agentic Insurance Claims Triage & Policy-Grounded Verification

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-5--Node_Stateful_Workflow-1C3C3C)
![Pydantic](https://img.shields.io/badge/Pydantic-v2_Contracts-E92063)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Clause--Cited_RAG-FF6F00)
![SQLite](https://img.shields.io/badge/SQLite-3_Tables_%7C_7_Indexes-003B57?logo=sqlite&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-3--Tab_HITL_Console-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/Pytest-9%2F9_Passing-10B981)
![Eval](https://img.shields.io/badge/Eval_Benchmark-100%25_Accuracy_(Mock)-059669)

**ClaimGuard** is an end-to-end agentic insurance claims adjudication pipeline for **Motor** and **Health** policies. It converts unstructured First Notice of Loss (FNOL) narratives into strict Pydantic contracts, executes deterministic SQLite eligibility and deductible math, retrieves verbatim-verified policy clauses from ChromaDB, enforces a hard anti-hallucination guardrail, and routes every claim across **Straight-Through Processing (`STP`)**, **Missing-Info Follow-Up**, or **Human-in-the-Loop (`HITL`) Adjuster Escalation** with an immutable SQLite audit trail and 3-tab Streamlit workbench.

---

## Table of Contents
- [Why ClaimGuard?](#why-claimguard)
- [5-Node LangGraph Architecture](#5-node-langgraph-architecture)
- [Working UI Snapshots](#working-ui-snapshots)
- [SQLite Relational Schema & Deterministic Rules](#sqlite-relational-schema--deterministic-rules)
- [Clause-Aware RAG & Zero-Hallucination Guardrail](#clause-aware-rag--zero-hallucination-guardrail)
- [Evaluation Suite & Benchmark Results](#evaluation-suite--benchmark-results)
- [Repository Structure](#repository-structure)
- [Quickstart & Usage](#quickstart--usage)
- [Seeded Demo Policies Reference](#seeded-demo-policies-reference)
- [Adding Real Public Policy PDFs](#adding-real-public-policy-pdfs)

---

## Why ClaimGuard?

Single-prompt LLM claim processors fail in regulated insurance operations for three predictable reasons:
1. **Arithmetic & Date Drift:** LLMs miscompute deductibles, remaining sum insured, and waiting-period windows (`30-day`, `24-month`, `36-month`, `365-day` claim frequency).
2. **Clause & Quote Hallucination:** Unconstrained LLMs invent plausible-sounding exclusion codes or paraphrase policy language inaccurately.
3. **Unsafe Automation:** Without hard precedence guardrails, models can auto-approve high-value losses, repeat claimants, or incomplete claims.

**ClaimGuard solves all three** by separating **deterministic SQLite truth** (`sql_verification_node`) from **retrieval-grounded interpretation** (`policy_rag_node` + `verify_verbatim_quote`), wrapped in a 5-node stateful **LangGraph** pipeline with full per-node latency tracing and SQLite audit persistence.

---

## 5-Node LangGraph Architecture

```mermaid
flowchart LR
    A[Raw FNOL Text<br/>RawClaimInput] --> B[1. intake_node<br/>ClaimExtraction]
    B --> C[2. sql_verification_node<br/>SQLite Rules &amp; Deductible Math]
    C --> D[3. policy_rag_node<br/>ChromaDB + Verbatim Guardrail]
    D --> E{4. triage_node<br/>Deterministic + RAG Routing}
    E -->|Active + Covered + Complete Docs + &le; &#8377;50,000 + &lt;3 Claims| F[STRAIGHT_THROUGH_PROCESSING<br/>Status: APPROVED]
    E -->|Active + Covered + Missing Docs| G[MISSING_INFO_FOLLOWUP<br/>Polite Customer Email Draft]
    E -->|Expired / Excluded / &ge;3 Claims / &gt; &#8377;50,000 / Insufficient Evidence| H[HITL_ESCALATION<br/>Adjuster Brief &amp; Red Flags]
    F --> I[5. audit_logger_node<br/>SQLite claims + audit_logs]
    G --> I
    H --> I
```

### Node-by-Node Contract

| Node | Module | Core Responsibility | Output Schema |
| :--- | :--- | :--- | :--- |
| **`intake_node`** | [src/graph.py](src/graph.py) | Parses unstructured FNOL narratives (via structured LLM output or deterministic regex fallback), canonicalizes documents (`Police FIR`, `Garage Repair Estimate`, `Driving License`, `Itemized Hospital Bill`, `Discharge Summary`), and identifies `missing_docs`. | `ClaimExtraction` |
| **`sql_verification_node`** | [src/db.py](src/db.py) | **Zero LLM math.** Queries SQLite `policies` and `claims` to verify existence, `ACTIVE` status, `start_date <= incident_date <= end_date`, `payable_amount = max(0, claim_amount - deductible)`, remaining coverage, waiting-period tenures, and `prior_claims_12m >= 3`. | `SQLVerificationResult` |
| **`policy_rag_node`** | [src/rag.py](src/rag.py) | Executes dual-query ChromaDB retrieval (`narrative` + `SQL flags`) across indexed PDF/TXT clauses. Outputs `coverage_decision` (`COVERED`, `EXCLUDED`, or `INSUFFICIENT_POLICY_EVIDENCE`), `clause_id`, and `verbatim_quote`. Enforces hard substring verification against retrieved chunks. | `PolicyRAGResult` |
| **`triage_node`** | [src/graph.py](src/graph.py) | Applies red-flag precedence rules to route into `STRAIGHT_THROUGH_PROCESSING`, `MISSING_INFO_FOLLOWUP` (auto-drafting a customer email listing missing docs), or `HITL_ESCALATION` (auto-drafting a structured adjuster brief). | `TriageResult` |
| **`audit_logger_node`** | [src/db.py](src/db.py) | Validates citation faithfulness and zero-hallucination flags, records per-node timings and end-to-end `latency_ms`, and persists atomically to `claims` and `audit_logs`. | `AuditLogRecord` |

---

## Working UI Snapshots

### 1. Tab 1 — Straight-Through Processing (`STRAIGHT_THROUGH_PROCESSING`)
Clean motor collision (`MOT-1001`, ₹18,500 claim − ₹2,000 deductible = **₹16,500 payable**) verified across all 7 green SQL badges, grounded verbatim in **Clause M-1.1**, and traced end-to-end in **59.5 ms**.

![Straight-Through Processing Trace](assets/screenshots/01_stp_trace.png)

---

### 2. Tab 1 — Missing Documentation & Automated Customer Follow-Up (`MISSING_INFO_FOLLOWUP`)
Active motor theft claim (`MOT-1001`, ₹42,000) passes coverage under **Clause M-1.1**, detects missing `Police FIR`, and auto-generates a polite, ready-to-send customer email listing the exact missing document.

![Missing Info Follow-Up Email](assets/screenshots/02_missing_info_email.png)

---

### 3. Tab 1 — Hard Anti-Hallucination Guardrail & Adjuster Brief (`HITL_ESCALATION`)
On an ambiguous/unsupported peril (solar-flare EMP damaging an aftermarket cryptocurrency mining rig + traffic delay business loss), `policy_rag_node` triggers the **Hard Guardrail**, forces `INSUFFICIENT_POLICY_EVIDENCE` (`Clause ID: NONE`), combines it with the SQL repeat-claimant flag (`3 prior claims`), and generates a structured **HITL Adjuster Brief**.

![Hard Guardrail and Adjuster Brief](assets/screenshots/03_guardrail_hitl_brief.png)

---

### 4. Tab 2 — Interactive HITL Adjuster Queue (`Approve` / `Reject` / `Request Info`)
Reads escalated claims directly from SQLite `audit_logs`, surfaces red flags, verbatim quotes, and adjuster briefs, and persists human decisions (`HITL_APPROVED`, `HITL_REJECTED`, `HITL_REQUESTED_INFO`) plus reviewer notes back into SQLite in real time.

![HITL Adjuster Queue](assets/screenshots/04_hitl_adjuster_queue.png)

---

### 5. Tab 3 — Live Audit Telemetry & SQLite `audit_logs` Ledger
Tracks operational counts by triage lane, average pipeline latency, Plotly lane/status distributions, and the complete auditable ledger stored in SQLite.

![Audit Telemetry and Charts](assets/screenshots/05_audit_dashboard_charts.png)

---

### 6. Tab 3 — 25-Claim Evaluation Suite & Confusion Matrix
Executes all 25 synthetic edge-case claims in isolated temporary SQLite + ChromaDB stores and renders live accuracy, citation faithfulness, zero-hallucination guardrail rate, latency, and the 3x3 confusion matrix heatmap.

![Benchmark Metrics and Confusion Matrix](assets/screenshots/06_benchmark_confusion_matrix.png)

---

## SQLite Relational Schema & Deterministic Rules

Defined in [src/db.py](src/db.py) with `PRAGMA foreign_keys = ON`:

| Table | Key Columns | Indexes |
| :--- | :--- | :--- |
| **`policies`** | `policy_id` (PK), `holder_id`, `policy_type`, `status` (`ACTIVE`/`EXPIRED`/`LAPSED`/`CANCELLED`), `start_date`, `end_date`, `continuous_start_date`, `deductible`, `coverage_limit`, `utilized_amount`, `add_ons_json` | `idx_policies_holder`, `idx_policies_type` |
| **`claims`** | `claim_id` (PK), `policy_id`, `holder_id`, `incident_date`, `incident_type`, `claim_amount`, `payable_amount`, `triage_lane`, `status`, `submitted_docs_json`, `missing_docs_json` | `idx_claims_policy`, `idx_claims_incident_date` |
| **`audit_logs`** | `audit_id` (PK), `claim_id`, `policy_id`, `triage_lane`, `status`, `coverage_decision`, `cited_clause_id`, `verbatim_quote`, `payable_amount`, `latency_ms`, `citation_faithful`, `zero_hallucination_passed`, `node_outputs_json`, `retrieved_clauses_json`, `red_flags_json`, `customer_email`, `adjuster_brief`, `reviewer_notes`, `reviewed_at` | `idx_audit_claim`, `idx_audit_lane`, `idx_audit_status` |

### Triage Precedence Logic
1. **HITL Escalation (`HITL_ESCALATION`)** triggers first whenever any red flag exists: missing/inactive/expired policy, incident outside `[start_date, end_date]`, product-line mismatch, coverage limit exceeded, `prior_claims_12m >= 3`, `payable_amount > ₹50,000`, `coverage_decision == "EXCLUDED"`, or `coverage_decision == "INSUFFICIENT_POLICY_EVIDENCE"`.
2. **Missing Info Follow-Up (`MISSING_INFO_FOLLOWUP`)** triggers only when the policy is active and covered with zero red flags, but `missing_docs` is non-empty.
3. **Straight-Through Processing (`STRAIGHT_THROUGH_PROCESSING`)** triggers when all SQL checks pass, coverage is confirmed, zero documents are missing, `prior_claims_12m < 3`, and `payable_amount <= ₹50,000`.

---

## Clause-Aware RAG & Zero-Hallucination Guardrail

1. **Clause-Level Chunking ([src/rag.py](src/rag.py)):** Parses `.pdf` (via `pymupdf` with `pypdf` fallback) and `.txt`/`.md` documents by `[CLAUSE X-Y.Z]` boundaries, preserving `clause_id`, `policy_doc`, `section_title`, `policy_line`, and `source_file` metadata across **17 unique policy clauses** (`M-1.1`–`M-5.1`, `H-1.1`–`H-5.1`, `E-1.1`–`E-1.2`).
2. **Embedding Backends & Dimension Guard:** Defaults to `LocalHashEmbeddingFunction` (512-dim L2-normalized 1–2 ngram `HashingVectorizer` with insurance synonym expansion) for zero-network deterministic CI, while supporting `gemini`, `openai`, and `onnx` embeddings cleanly via `.env`. Collection metadata tracks `embedding_provider` to prevent vector dimension mismatches.
3. **Hard Verbatim Verification (`verify_verbatim_quote`):** Every candidate `clause_id` and `verbatim_quote` returned by the LLM (or offline selector) must pass whitespace-normalized substring verification inside the retrieved ChromaDB chunks, plus relevance-floor and unsupported-peril checks—otherwise the system forces `INSUFFICIENT_POLICY_EVIDENCE` (`clause_id="NONE"`) and escalates to HITL.

---

## Evaluation Suite & Benchmark Results

[eval/test_claims.json](eval/test_claims.json) contains **25 diverse synthetic test claims** covering:
- Clean low-value Motor & Health claims (`<= ₹50,000` → `STRAIGHT_THROUGH_PROCESSING`)
- 30-day accident waiver (`CG-05` STP) vs. 30-day non-accidental illness exclusion (`CG-14` HITL)
- 24-month cataract & hernia waiting-period exclusions (`CG-15`, `CG-16`) and 36-month Pre-Existing Disease exclusion (`CG-17`) vs. `PED_WAIVER` (`CG-06`)
- Non-medical consumables (`CG-18`), drunk driving `BAC >= 0.03%` (`CG-19`), unlicensed driver (`CG-20`), and flood hydrostatic lock without `ENGINE_PROTECT` (`CG-21`)
- Missing Police FIR, Driving License, Hospital Bill, and Discharge Summary (`CG-07`–`CG-10` → `MISSING_INFO_FOLLOWUP`)
- Expired/lapsed/missing policies (`CG-11`–`CG-13`), high-value claims `> ₹50,000` (`CG-22`, `CG-23`), repeat-claimant fraud flag `>= 3` claims (`CG-24`), and ambiguous unsupported EMP/crypto peril (`CG-25` → `INSUFFICIENT_POLICY_EVIDENCE`)

### Observed Metrics (`python eval/run_eval.py --mock`)

> Evaluated in isolated temporary SQLite and ChromaDB stores using offline `--mock` mode (live Gemini/OpenAI API mode is ready when `GOOGLE_API_KEY` or `OPENAI_API_KEY` is configured in `.env`).

| Metric | Observed Result |
| :--- | ---: |
| **Cases Evaluated** | `25` |
| **Triage Accuracy (%)** | `100.00%` (25 / 25) |
| **Citation Faithfulness (%)** | `100.00%` |
| **Zero-Hallucination Guardrail Rate (%)** | `100.00%` |
| **Average Pipeline Latency (s)** | `0.0345s` |
| **Automated Test Suite (`pytest -v`)** | `9 passed in 8.29s` |

---

## Repository Structure

```text
claimguard/
├── .env.example                        # Configurable LLM, embedding, and threshold settings
├── .gitignore                          # Excludes .env, .venv/, __pycache__/, chroma_db/, *.db
├── pytest.ini                          # Uses --capture=sys for clean Windows Python 3.14 runs
├── requirements.txt                    # Project dependencies
├── README.md
├── ClaimGuard_User_Manual.pdf          # Detailed 5-page PDF user & developer manual
├── app.py                              # 3-tab Streamlit UI (Trace, HITL Queue, Audit & Eval)
├── config.py                           # Pydantic Settings & Gemini/OpenAI/Ollama/Mock factory
├── assets/
│   └── screenshots/                    # Working UI screenshots (Tabs 1, 2, 3 & Confusion Matrix)
├── data/
│   └── policies/
│       ├── motor_comprehensive_2026.pdf
│       ├── health_shield_2026.pdf
│       └── endorsements_2026.txt
├── src/
│   ├── __init__.py
│   ├── schemas.py                      # Pydantic v2 models (ClaimExtraction -> AuditLogRecord)
│   ├── db.py                           # SQLite schema, SQL verification, HITL & audit_logs
│   ├── rag.py                          # Clause chunking, ChromaDB indexing & verbatim checker
│   ├── graph.py                        # 5-node stateful LangGraph workflow
│   └── prompts.py                      # Grounding & anti-hallucination system prompts
├── scripts/
│   ├── seed_db.py                      # Generates policy docs & seeds 10 policies + 5 claims
│   └── ingest_policies.py              # Indexes data/policies/ into persistent ChromaDB
├── tests/
│   └── test_claimguard.py              # 9 unit, integration, guardrail & HITL tests
└── eval/
    ├── __init__.py
    ├── test_claims.json                # 25 labeled synthetic edge-case claims
    └── run_eval.py                     # Offline (--mock) & live benchmark runner
```

---

## Quickstart & Usage

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/ashishpatel1908/ClaimGuard.git
cd ClaimGuard
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment (`.env`)
```bash
cp .env.example .env
# Default: LLM_PROVIDER=gemini (add GOOGLE_API_KEY in .env)
# Or set LLM_PROVIDER=auto to fall back cleanly across Gemini -> OpenAI -> Ollama -> mock
```

### 3. Seed SQLite Database & Index Policies into ChromaDB
```bash
python scripts/seed_db.py
python scripts/ingest_policies.py
```

### 4. Launch the 3-Tab Streamlit Dashboard
```bash
streamlit run app.py
```

### 5. Run Tests & Evaluation Benchmark
```bash
pytest -v
python eval/run_eval.py --mock   # Fast offline mode (0 API tokens)
python eval/run_eval.py          # Live LLM mode using .env provider
```

### 6. Python API Usage
```python
from src.graph import run_claim_pipeline

res = run_claim_pipeline(
    {
        "policy_id": "MOT-1001",
        "fnol_text": (
            "On 2026-12-20 my car hit a parking pillar. Repair estimate is Rs. 18,500. "
            "Uploaded garage repair estimate and driving license."
        ),
    },
    llm_provider="auto",
    persist_to_db=True,
)
print(res.triage.triage_lane, res.triage.payable_amount, res.policy_rag.clause_id)
```

---

## Seeded Demo Policies Reference

| Policy ID | Holder | Type & Status | Deductible / Limit | Add-Ons / Scenario Focus |
| :--- | :--- | :--- | :--- | :--- |
| `MOT-1001` | Aarav Mehta | `MOTOR` (`ACTIVE`) | ₹2,000 / ₹8,00,000 | `ZERO_DEP` — Clean STP, Missing FIR, DUI, > ₹50k, Ambiguous Peril |
| `MOT-1002` | Sneha Nair | `MOTOR` (`ACTIVE`) | ₹2,000 / ₹6,50,000 | No `ENGINE_PROTECT` — Windshield STP, Unlicensed, Hydrostatic Lock |
| `MOT-1003` | Kabir Verma | `MOTOR` (`ACTIVE`) | ₹2,500 / ₹14,00,000 | `ZERO_DEP`, `ENGINE_PROTECT`, `EV_BATTERY_SHIELD` — Covered EV Surge |
| `MOT-1004` | Priya Deshmukh | `MOTOR` (`EXPIRED`) | ₹2,000 / ₹5,00,000 | Expired policy (`2025-12-31`) → `HITL_ESCALATION` |
| `MOT-1005` | Vikram Malhotra | `MOTOR` (`ACTIVE`) | ₹2,000 / ₹7,00,000 | 3 prior claims in 12m → `high_frequency_flag` → `HITL_ESCALATION` |
| `HLT-2001` | Neha Sharma | `HEALTH` (`ACTIVE`) | ₹2,000 / ₹10,00,000 | 60+ mo tenure — Clean STP, Missing Docs, Consumables, > ₹50k |
| `HLT-2002` | Rohan Iyer | `HEALTH` (`ACTIVE`) | ₹2,000 / ₹5,00,000 | <30d policy — Accident Waiver (STP) vs. Illness Wait Exclusion (HITL) |
| `HLT-2003` | Ananya Chatterjee | `HEALTH` (`ACTIVE`) | ₹2,500 / ₹5,00,000 | 15 mo continuous — 24m Cataract/Hernia & 36m PED Exclusions |
| `HLT-2004` | Suresh Menon | `HEALTH` (`ACTIVE`) | ₹3,000 / ₹5,00,000 | `PED_WAIVER`, ₹30k remaining balance — Covered PED vs. Limit Check |
| `HLT-2005` | Karan Joshi | `HEALTH` (`LAPSED`) | ₹2,000 / ₹5,00,000 | Lapsed policy → `HITL_ESCALATION` |

---

## Adding Real Public Policy PDFs

Drop any public Indian Motor or Health insurance wording PDFs (for example, HDFC ERGO policy wordings) into `data/policies/`, re-index ChromaDB, and run the live evaluation benchmark:

```bash
python scripts/ingest_policies.py
python eval/run_eval.py
```

For full documentation, see [ClaimGuard_User_Manual.pdf](ClaimGuard_User_Manual.pdf).
