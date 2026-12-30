"""ClaimGuard Streamlit Dashboard — 3-Tab Insurance Claims Triage, HITL Queue & Audit/Benchmark UI."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import get_settings, resolve_chat_model
from eval.run_eval import run_benchmark
from scripts.ingest_policies import ingest_policies
from scripts.seed_db import seed_all
from src.db import (
    get_audit_metrics,
    list_audit_logs,
    list_hitl_queue,
    list_policies,
    update_hitl_decision,
)
from src.graph import get_compiled_graph, run_claim_pipeline
from src.rag import PolicyRAG


st.set_page_config(
    page_title="ClaimGuard | Agentic Insurance Claims Triage",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

LANE_STYLES = {
    "STRAIGHT_THROUGH_PROCESSING": {
        "bg": "#0f5132",
        "border": "#198754",
        "text": "#d1e7dd",
        "title": "STRAIGHT_THROUGH_PROCESSING (Auto-Approved)",
    },
    "MISSING_INFO_FOLLOWUP": {
        "bg": "#084298",
        "border": "#0d6efd",
        "text": "#cfe2ff",
        "title": "MISSING_INFO_FOLLOWUP (Awaiting Documents)",
    },
    "HITL_ESCALATION": {
        "bg": "#842029",
        "border": "#dc3545",
        "text": "#f8d7da",
        "title": "HITL_ESCALATION (Human Adjuster Review)",
    },
}

SAMPLE_CLAIMS = {
    "1. Motor Collision STP (MOT-1001 | ₹18,500 -> Auto-Approve)": {
        "policy_id": "MOT-1001",
        "claimant_name": "Aarav Mehta",
        "incident_date": "2026-12-20",
        "policy_line": "MOTOR",
        "claim_amount": 18500.0,
        "submitted_docs": ["Garage Repair Estimate", "Driving License"],
        "fnol_text": (
            "On 2026-12-20 my insured car under MOT-1001 hit a concrete parking pillar causing front bumper damage. "
            "Claiming ₹18,500. Uploaded garage repair estimate and driving license."
        ),
        "metadata": {"is_accidental": True},
    },
    "2. Health Accident 30-Day Waiver STP (HLT-2002 | ₹28,000 -> Auto-Approve)": {
        "policy_id": "HLT-2002",
        "claimant_name": "Rohan Iyer",
        "incident_date": "2026-12-22",
        "policy_line": "HEALTH",
        "claim_amount": 28000.0,
        "submitted_docs": ["Itemized Hospital Bill", "Discharge Summary"],
        "fnol_text": (
            "Sudden accidental staircase fall on 2026-12-22 (12 days after policy inception) caused wrist fracture "
            "requiring emergency inpatient fixation under HLT-2002. Claiming ₹28,000 with itemized hospital bill "
            "and discharge summary."
        ),
        "metadata": {"is_accidental": True},
    },
    "3. Motor Theft Missing FIR (MOT-1001 | ₹42,000 -> Missing Info Email)": {
        "policy_id": "MOT-1001",
        "claimant_name": "Aarav Mehta",
        "incident_date": "2026-12-21",
        "policy_line": "MOTOR",
        "claim_amount": 42000.0,
        "submitted_docs": [],
        "fnol_text": (
            "Parked vehicle infotainment unit and wheels were stolen overnight on 2026-12-21 under MOT-1001. "
            "Loss estimated at ₹42,000. Haven't filed police FIR yet."
        ),
        "metadata": {"is_accidental": True},
    },
    "4. Health Missing Discharge Summary (HLT-2001 | ₹31,000 -> Missing Info Email)": {
        "policy_id": "HLT-2001",
        "claimant_name": "Neha Sharma",
        "incident_date": "2026-12-20",
        "policy_line": "HEALTH",
        "claim_amount": 31000.0,
        "submitted_docs": ["Itemized Hospital Bill"],
        "fnol_text": (
            "Inpatient admission for acute dengue fever on 2026-12-20 under HLT-2001. Claiming ₹31,000; "
            "itemized hospital bill uploaded, yet to receive discharge summary."
        ),
        "metadata": {"is_accidental": False},
    },
    "5. Expired Motor Policy (MOT-1004 | ₹22,000 -> HITL Escalation)": {
        "policy_id": "MOT-1004",
        "claimant_name": "Priya Deshmukh",
        "incident_date": "2026-12-10",
        "policy_line": "MOTOR",
        "claim_amount": 22000.0,
        "submitted_docs": ["Garage Repair Estimate", "Driving License"],
        "fnol_text": (
            "Rear collision damage on 2026-12-10 under policy MOT-1004 for ₹22,000 with garage repair estimate "
            "and driving license."
        ),
        "metadata": {"is_accidental": True},
    },
    "6. Drunk Driving Exclusion (MOT-1001 | BAC 0.09% -> HITL Escalation)": {
        "policy_id": "MOT-1001",
        "claimant_name": "Aarav Mehta",
        "incident_date": "2026-12-19",
        "policy_line": "MOTOR",
        "claim_amount": 36000.0,
        "submitted_docs": ["Garage Repair Estimate", "Driving License"],
        "fnol_text": (
            "Guardrail crash on 2026-12-19 under MOT-1001 for ₹36,000. Police breathalyzer detected driver alcohol "
            "intoxication BAC 0.09% and issued DUI charge."
        ),
        "metadata": {"alcohol_or_dui_involved": True},
    },
    "7. Health 24-Month Cataract Wait Violation (HLT-2003 -> HITL Escalation)": {
        "policy_id": "HLT-2003",
        "claimant_name": "Ananya Chatterjee",
        "incident_date": "2026-12-19",
        "policy_line": "HEALTH",
        "claim_amount": 35000.0,
        "submitted_docs": ["Itemized Hospital Bill", "Discharge Summary"],
        "fnol_text": (
            "Right-eye cataract surgery on 2026-12-19 under HLT-2003 (15 months continuous tenure). "
            "Claiming ₹35,000 with itemized hospital bill and discharge summary."
        ),
        "metadata": {"is_accidental": False},
    },
    "8. High-Value Motor Claim > ₹50,000 (MOT-1001 | ₹92,000 -> HITL Escalation)": {
        "policy_id": "MOT-1001",
        "claimant_name": "Aarav Mehta",
        "incident_date": "2026-12-20",
        "policy_line": "MOTOR",
        "claim_amount": 92000.0,
        "submitted_docs": ["Garage Repair Estimate", "Driving License"],
        "fnol_text": (
            "Highway collision damaged front axle, radiator, and airbags on 2026-12-20 under MOT-1001. "
            "Garage repair estimate ₹92,000 and driving license attached."
        ),
        "metadata": {"is_accidental": True},
    },
    "9. Repeat-Claimant Fraud Flag >= 3 Claims (MOT-1005 -> HITL Escalation)": {
        "policy_id": "MOT-1005",
        "claimant_name": "Vikram Malhotra",
        "incident_date": "2026-12-21",
        "policy_line": "MOTOR",
        "claim_amount": 16000.0,
        "submitted_docs": ["Garage Repair Estimate", "Driving License"],
        "fnol_text": (
            "Quarter-panel dent in mall parking on 2026-12-21 under MOT-1005 (fourth claim in 12 months). "
            "Claiming ₹16,000 with garage repair estimate and driving license."
        ),
        "metadata": {"is_accidental": True},
    },
    "10. Ambiguous Peril Guardrail Test (MOT-1001 -> INSUFFICIENT_POLICY_EVIDENCE)": {
        "policy_id": "MOT-1001",
        "claimant_name": "Aarav Mehta",
        "incident_date": "2026-12-21",
        "policy_line": "MOTOR",
        "claim_amount": 35000.0,
        "submitted_docs": [],
        "fnol_text": (
            "Claiming ₹35,000 on 2026-12-21 under MOT-1001 after a solar flare EMP fried an aftermarket "
            "cryptocurrency mining rig stored inside the car trunk plus loss of business income from traffic delay."
        ),
        "metadata": {},
    },
    "Custom FNOL Text": {
        "policy_id": "",
        "claimant_name": "",
        "incident_date": "",
        "policy_line": None,
        "claim_amount": None,
        "submitted_docs": [],
        "fnol_text": (
            "On 2026-12-22, my vehicle under policy MOT-1001 sustained bumper damage in a parking collision. "
            "Estimated repair is ₹24,000. Attached garage repair estimate and driving license."
        ),
        "metadata": {},
    },
}


def _bootstrap_stores() -> None:
    cfg = get_settings()
    if not cfg.sqlite_db_path.exists():
        seed_all(reset=True)
    rag = PolicyRAG()
    if rag.count_chunks() == 0:
        ingest_policies(reset=True)


def _render_sql_badges(badges: dict[str, bool]) -> None:
    cols = st.columns(len(badges))
    for col, (label, passed) in zip(cols, badges.items()):
        color = "#198754" if passed else "#dc3545"
        icon = "PASS" if passed else "FAIL"
        col.markdown(
            f"""
            <div style="
                border:1px solid {color};
                background-color:{color}22;
                border-radius:8px;
                padding:7px 4px;
                text-align:center;
                font-size:11px;
                line-height:1.25;">
                <div style="font-weight:700;color:{color};margin-bottom:2px;">{icon}</div>
                <div>{label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    _bootstrap_stores()
    cfg = get_settings()

    with st.sidebar:
        st.title("🛡️ ClaimGuard")
        st.caption("5-Node LangGraph Claims Triage & Policy Grounding")

        llm_choice = st.selectbox(
            "LLM Engine",
            options=["auto", "gemini", "openai", "ollama", "mock"],
            index=0,
            help="Uses .env Gemini/OpenAI/Ollama when configured; falls back cleanly to offline mock engine.",
        )
        _, resolved_label, _ = resolve_chat_model(preferred_provider=llm_choice)
        st.info(f"Resolved Engine: `{resolved_label}`")

        audit_kpis = get_audit_metrics()
        rag_chunks = PolicyRAG().count_chunks()
        c1, c2 = st.columns(2)
        c1.metric("Policies", audit_kpis["total_policies"])
        c2.metric("Chroma Clauses", rag_chunks)

        st.divider()
        st.markdown("**5-Node ClaimState Flow**")
        st.markdown(
            "1. `intake_node`\n"
            "2. `sql_verification_node`\n"
            "3. `policy_rag_node`\n"
            "4. `triage_node`\n"
            "5. `audit_logger_node`"
        )
        st.divider()
        if st.button("Reset & Seed Demo DB", width="stretch"):
            seed_all(reset=True)
            st.success("Reset SQLite policies & claim histories.")
            st.rerun()
        if st.button("Re-Index Policy PDFs", width="stretch"):
            info = ingest_policies(reset=True)
            st.success(f"Indexed {info['unique_clauses']} clauses into ChromaDB.")
            st.rerun()

    tab1, tab2, tab3 = st.tabs(
        [
            "⚡ Submit & Trace Claim",
            "🧑‍⚖️ HITL Adjuster Queue",
            "📊 Audit & Benchmark Metrics",
        ]
    )

    # ==================================================================
    # TAB 1: SUBMIT & TRACE CLAIM
    # ==================================================================
    with tab1:
        st.subheader("Submit FNOL Claim & Inspect 5-Node Execution Trace")

        sample_key = st.selectbox("Sample Claims & Edge Cases", options=list(SAMPLE_CLAIMS.keys()))
        preset = SAMPLE_CLAIMS[sample_key]
        is_custom = sample_key == "Custom FNOL Text"

        with st.form("submit_claim_form"):
            fnol_text = st.text_area(
                "Unstructured FNOL Claim Description",
                value=preset["fnol_text"],
                height=110,
            )
            with st.expander("Optional Structured Overrides (Leave blank to extract purely from FNOL text)", expanded=not is_custom):
                col1, col2, col3, col4 = st.columns(4)
                policy_id_in = col1.text_input("Policy ID", value=preset.get("policy_id") or "")
                claimant_in = col2.text_input("Claimant Name", value=preset.get("claimant_name") or "")
                inc_date_in = col3.text_input("Incident Date (YYYY-MM-DD)", value=preset.get("incident_date") or "")
                amt_in = col4.text_input(
                    "Claim Amount (INR)",
                    value=str(int(preset["claim_amount"])) if preset.get("claim_amount") is not None else "",
                )
                docs_in = st.multiselect(
                    "Submitted Documents",
                    options=[
                        "Garage Repair Estimate",
                        "Driving License",
                        "Police FIR",
                        "Itemized Hospital Bill",
                        "Discharge Summary",
                    ],
                    default=preset.get("submitted_docs") or [],
                )
            persist_flag = st.checkbox("Log execution trace to SQLite `audit_logs`", value=True)
            submitted = st.form_submit_button("Run 5-Node ClaimGuard Triage", type="primary", width="stretch")

        if submitted:
            payload: dict = {"fnol_text": fnol_text.strip(), "metadata": dict(preset.get("metadata") or {})}
            if policy_id_in.strip():
                payload["policy_id"] = policy_id_in.strip().upper()
            if claimant_in.strip():
                payload["claimant_name"] = claimant_in.strip()
            if inc_date_in.strip():
                payload["incident_date"] = inc_date_in.strip()
            if amt_in.strip():
                payload["claim_amount"] = float(amt_in.replace(",", "").strip())
            if docs_in:
                payload["submitted_docs"] = docs_in
            if preset.get("policy_line"):
                payload["policy_line"] = preset["policy_line"]

            with st.spinner("Executing 5-node LangGraph pipeline..."):
                result = run_claim_pipeline(payload, llm_provider=llm_choice, persist_to_db=persist_flag)
            st.session_state["last_pipeline_result"] = result

        res = st.session_state.get("last_pipeline_result")
        if res is not None:
            lane = res.triage.triage_lane
            style = LANE_STYLES[lane]
            st.markdown(
                f"""
                <div style="
                    background-color:{style['bg']};
                    border:2px solid {style['border']};
                    color:{style['text']};
                    padding:16px 20px;
                    border-radius:10px;
                    margin:12px 0;">
                    <div style="font-size:13px;opacity:0.9;">
                        Claim <strong>{res.extraction.claim_id}</strong> &bull;
                        Policy <strong>{res.extraction.policy_id}</strong> &bull;
                        Status <strong>{res.triage.status}</strong> &bull;
                        Latency <strong>{res.audit.latency_ms:.1f} ms</strong>
                    </div>
                    <div style="font-size:24px;font-weight:700;margin:4px 0;">
                        {style['title']}
                    </div>
                    <div style="font-size:14px;">
                        Coverage Decision: <strong>{res.policy_rag.coverage_decision}</strong> &bull;
                        Cited Clause: <strong>{res.policy_rag.clause_id}</strong> &bull;
                        Payable Amount: <strong>₹{res.triage.payable_amount:,.2f}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("#### Deterministic SQL Verification Badges (No LLM Math)")
            _render_sql_badges(res.sql_verification.check_badges)
            st.caption(
                f"Formula: `payable_amount = max(0, claim_amount ₹{res.extraction.claim_amount:,.0f} - "
                f"deductible ₹{res.sql_verification.deductible:,.0f}) = ₹{res.sql_verification.payable_amount:,.0f}` | "
                f"Prior Claims (12m): `{res.sql_verification.prior_claims_12m}` | "
                f"Available Coverage: `₹{res.sql_verification.available_coverage:,.0f}`"
            )

            col_left, col_right = st.columns([1.1, 0.9])
            with col_left:
                st.markdown("#### Policy RAG Citation & Guardrail Status")
                if res.policy_rag.guardrail_triggered:
                    st.warning(f"Hard Guardrail Triggered: {res.policy_rag.guardrail_reason}")
                st.info(
                    f"**Coverage:** `{res.policy_rag.coverage_decision}` | "
                    f"**Clause ID:** `{res.policy_rag.clause_id}` | "
                    f"**Verbatim Verified:** `{res.policy_rag.quote_verified_in_chunks}`"
                )
                if res.policy_rag.verbatim_quote:
                    st.markdown(f"> **Verbatim Policy Quote ({res.policy_rag.clause_id}):** \"{res.policy_rag.verbatim_quote}\"")
                st.write(f"**RAG Reasoning:** {res.policy_rag.reasoning}")

                if res.triage.customer_email:
                    st.markdown("#### Auto-Generated Customer Follow-Up Email")
                    st.code(res.triage.customer_email, language="text")

                if res.triage.adjuster_brief:
                    st.markdown("#### Structured HITL Adjuster Brief")
                    st.code(res.triage.adjuster_brief, language="text")

                with st.expander("Retrieved ChromaDB Policy Chunks", expanded=False):
                    for ch in res.policy_rag.retrieved_clauses:
                        st.markdown(f"**[{ch.clause_id}] {ch.section_title}** (score={ch.relevance_score:.3f} | `{ch.source_file}`)")
                        st.write(ch.text)
                        st.divider()

            with col_right:
                st.markdown("#### Step-by-Step 5-Node Execution Trace")
                trace_df = pd.DataFrame([t.model_dump() for t in res.audit.node_traces])
                st.dataframe(trace_df, hide_index=True, width="stretch")

                with st.expander("Node 1 (`intake_node`) ClaimExtraction JSON", expanded=True):
                    st.json(res.extraction.model_dump())

                with st.expander("Node 2 (`sql_verification_node`) Details", expanded=False):
                    st.json(res.sql_verification.model_dump(exclude={"prior_claims"}))

    # ==================================================================
    # TAB 2: HITL ADJUSTER QUEUE
    # ==================================================================
    with tab2:
        st.subheader("Human-in-the-Loop (HITL) Adjuster Escalation Queue")
        show_resolved = st.checkbox("Show already reviewed HITL claims", value=True)
        queue_items = list_hitl_queue(include_resolved=show_resolved)

        if not queue_items:
            st.info("No HITL escalated claims found in `audit_logs` yet. Submit an escalated claim in Tab 1 to inspect it here.")
        else:
            pending_count = sum(1 for item in queue_items if item["status"] == "PENDING_HITL")
            st.metric("Pending Adjuster Review", pending_count)

            for item in queue_items:
                header = (
                    f"{item['claim_id']} | Policy {item['policy_id']} | "
                    f"Status: {item['status']} | Claimed: ₹{float(item.get('claim_amount') or 0):,.0f} | "
                    f"Clause: {item['cited_clause_id']}"
                )
                with st.expander(header, expanded=(item["status"] == "PENDING_HITL")):
                    q1, q2 = st.columns([1.2, 0.8])
                    with q1:
                        st.write(f"**Incident:** {item.get('description') or 'N/A'}")
                        st.write(f"**Coverage Decision:** `{item['coverage_decision']}` | **Clause:** `{item['cited_clause_id']}`")
                        if item.get("verbatim_quote"):
                            st.markdown(f"> \"{item['verbatim_quote']}\"")
                        if item.get("red_flags"):
                            st.markdown("**Red Flags:**")
                            for rf in item["red_flags"]:
                                st.markdown(f"- {rf}")
                        if item.get("adjuster_brief"):
                            st.code(item["adjuster_brief"], language="text")
                    with q2:
                        st.write(f"**Audit ID:** `{item['audit_id']}`")
                        st.write(f"**Payable Estimate:** ₹{float(item.get('payable_amount') or 0):,.2f}")
                        st.write(f"**Created:** `{item['created_at']}`")
                        if item.get("reviewed_at"):
                            st.success(f"Reviewed at {item['reviewed_at']}: {item.get('reviewer_notes') or ''}")

                        note_key = f"note_{item['audit_id']}"
                        reviewer_note = st.text_input("Adjuster Notes", value=item.get("reviewer_notes") or "", key=note_key)
                        b1, b2, b3 = st.columns(3)
                        if b1.button("Approve", key=f"app_{item['audit_id']}", type="primary", width="stretch"):
                            update_hitl_decision(item["audit_id"], item["claim_id"], "Approve", reviewer_note)
                            st.success(f"Approved {item['claim_id']}.")
                            st.rerun()
                        if b2.button("Reject", key=f"rej_{item['audit_id']}", width="stretch"):
                            update_hitl_decision(item["audit_id"], item["claim_id"], "Reject", reviewer_note)
                            st.warning(f"Rejected {item['claim_id']}.")
                            st.rerun()
                        if b3.button("Request Info", key=f"req_{item['audit_id']}", width="stretch"):
                            update_hitl_decision(item["audit_id"], item["claim_id"], "Request Info", reviewer_note)
                            st.info(f"Requested info for {item['claim_id']}.")
                            st.rerun()

    # ==================================================================
    # TAB 3: AUDIT & BENCHMARK METRICS
    # ==================================================================
    with tab3:
        st.subheader("Audit Ledger & Evaluation Benchmark Metrics")

        metrics = get_audit_metrics()
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Audited Claims", metrics["total_audits"])
        k2.metric("STP Count", metrics["lane_counts"].get("STRAIGHT_THROUGH_PROCESSING", 0))
        k3.metric("Missing Info Count", metrics["lane_counts"].get("MISSING_INFO_FOLLOWUP", 0))
        k4.metric("HITL Escalated", metrics["lane_counts"].get("HITL_ESCALATION", 0))
        k5.metric("Avg Latency", f"{metrics['avg_latency_ms']:.1f} ms")

        audits = list_audit_logs(limit=100)
        if audits:
            df_aud = pd.DataFrame(audits)
            c_left, c_right = st.columns(2)
            with c_left:
                lane_df = df_aud["triage_lane"].value_counts().reset_index()
                lane_df.columns = ["Triage Lane", "Claims"]
                st.plotly_chart(px.bar(lane_df, x="Triage Lane", y="Claims", color="Triage Lane", title="Logged Claims by Triage Lane"), width="stretch")
            with c_right:
                status_df = df_aud["status"].value_counts().reset_index()
                status_df.columns = ["Status", "Count"]
                st.plotly_chart(px.pie(status_df, names="Status", values="Count", title="Current Workflow Status Distribution"), width="stretch")

            st.markdown("#### SQLite `audit_logs` Ledger")
            cols_show = [
                "audit_id",
                "claim_id",
                "policy_id",
                "triage_lane",
                "status",
                "coverage_decision",
                "cited_clause_id",
                "payable_amount",
                "citation_faithful",
                "latency_ms",
                "llm_provider_used",
                "created_at",
            ]
            st.dataframe(df_aud[[c for c in cols_show if c in df_aud.columns]], width="stretch")
        else:
            st.info("No runtime claims audited yet in `audit_logs`. Submit a claim in Tab 1 to populate live metrics.")

        st.divider()
        st.markdown("#### 25-Claim Evaluation Suite (`eval/run_eval.py`)")
        report_path = PROJECT_ROOT / "eval" / "results" / "latest_eval_report.json"

        b_col1, b_col2 = st.columns([1.2, 2.8])
        eval_mode = b_col1.selectbox("Benchmark Mode", options=["--mock (Offline)", "Live LLM (.env)"], index=0)
        if b_col2.button("Run 25-Claim Benchmark", type="primary"):
            use_mock = eval_mode.startswith("--mock")
            with st.spinner("Running 25 synthetic test claims in isolated SQLite + ChromaDB..."):
                report = run_benchmark(mock=use_mock, save_report=True)
            st.success("Benchmark completed!")
        elif report_path.exists():
            report = json.loads(report_path.read_text(encoding="utf-8"))
        else:
            report = None

        if report:
            m = report["metrics"]
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Triage Accuracy (%)", f"{m['triage_accuracy_pct']:.2f}%")
            e2.metric("Citation Faithfulness (%)", f"{m['citation_faithfulness_pct']:.2f}%")
            e3.metric("Zero-Hallucination Rate (%)", f"{m['zero_hallucination_rate_pct']:.2f}%")
            e4.metric("Average Latency (s)", f"{m['avg_latency_s']:.4f}s")

            cm = report["confusion_matrix"]
            lanes = list(cm.keys())
            z_vals = [[cm[r][c] for c in lanes] for r in lanes]
            fig_cm = go.Figure(
                data=go.Heatmap(z=z_vals, x=lanes, y=lanes, colorscale="Blues", text=z_vals, texttemplate="%{text}")
            )
            fig_cm.update_layout(title="Triage Lane Confusion Matrix", xaxis_title="Predicted", yaxis_title="Expected")
            st.plotly_chart(fig_cm, width="stretch")

            with st.expander("View All 25 Benchmark Cases", expanded=False):
                st.dataframe(pd.DataFrame(report["case_results"]), width="stretch")

        with st.expander("Policy Master & Compiled 5-Node LangGraph Mermaid", expanded=False):
            pols = [p.model_dump() for p in list_policies()]
            if pols:
                st.dataframe(pd.DataFrame(pols), width="stretch")
            st.code(get_compiled_graph().get_graph().draw_mermaid(), language="mermaid")


if __name__ == "__main__":
    main()
