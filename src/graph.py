"""5-node stateful LangGraph workflow for ClaimGuard claims triage & policy-grounded verification."""

from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import re
import time
from typing import Any, Optional, TypedDict
import uuid

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from config import Settings, get_settings, resolve_chat_model
from src.db import persist_audit_trace, verify_claim_sql
from src.prompts import (
    INTAKE_NODE_SYSTEM_PROMPT,
    POLICY_RAG_SYSTEM_PROMPT,
    TRIAGE_COMMUNICATION_PROMPT,
)
from src.rag import FLAG_CLAUSE_AFFINITY, PolicyRAG, verify_verbatim_quote
from src.schemas import (
    AuditLogRecord,
    ClaimExtraction,
    ClaimPipelineResponse,
    CoverageDecision,
    LLMPolicyEvaluation,
    LLMTriageText,
    NodeTrace,
    PolicyRAGResult,
    RawClaimInput,
    RetrievedClause,
    SQLVerificationResult,
    TriageLane,
    TriageResult,
)


POLICY_ID_RE = re.compile(r"\b((?:MOT|HLT)-\d{3,6})\b", re.IGNORECASE)
DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
INR_AMOUNT_RE = re.compile(r"(?:₹|INR|Rs\.?)\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)", re.IGNORECASE)
BAC_RE = re.compile(r"\bBAC\s*(?:=|of|at|:)?\s*([0-9]+(?:\.[0-9]+)?)\s*%?", re.IGNORECASE)

AMBIGUOUS_PERIL_KEYWORDS = (
    "cryptocurrency",
    "crypto mining",
    "bitcoin",
    "emp",
    "solar flare",
    "meteorite",
    "alien",
    "loss of business income",
    "traffic delay",
    "ayurvedic luxury spa",
    "cryotherapy spa",
    "wellness retreat",
    "astrology",
)


class ClaimState(TypedDict, total=False):
    """Typed state flowing across the 5 ClaimGuard LangGraph nodes."""

    raw_input: dict[str, Any]
    db_path: Optional[str]
    chroma_dir: Optional[str]
    llm_provider: Optional[str]
    persist_to_db: bool
    extraction: Optional[dict[str, Any]]
    sql_verification: Optional[dict[str, Any]]
    policy_rag: Optional[dict[str, Any]]
    triage: Optional[dict[str, Any]]
    audit: Optional[dict[str, Any]]
    node_traces: list[dict[str, Any]]
    pipeline_start_perf: float


def _today_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _normalize_doc_name(raw_doc: str) -> str:
    low = raw_doc.strip().lower().replace("-", " ").replace("_", " ")
    if "fir" in low or "police" in low:
        return "Police FIR"
    if "repair" in low or "estimate" in low or "quote" in low:
        return "Garage Repair Estimate"
    if "license" in low or "licence" in low or "dl" == low:
        return "Driving License"
    if "bill" in low or "invoice" in low:
        return "Itemized Hospital Bill"
    if "discharge" in low:
        return "Discharge Summary"
    return raw_doc.strip()


def _infer_required_docs(policy_line: str, incident_type: str) -> list[str]:
    inc = incident_type.upper()
    if "AMBIGUOUS" in inc:
        return []
    if policy_line == "MOTOR":
        if "THEFT" in inc:
            return ["Police FIR"]
        if any(k in inc for k in ("COLLISION", "WINDSHIELD", "FLOOD", "EV_BATTERY")):
            return ["Garage Repair Estimate", "Driving License"]
        return ["Garage Repair Estimate"]
    # HEALTH
    if "CONSUMABLES" in inc or "COSMETIC" in inc:
        return ["Itemized Hospital Bill"]
    return ["Itemized Hospital Bill", "Discharge Summary"]


def _infer_incident_type(text: str, policy_line: str, meta: dict[str, Any]) -> str:
    if meta.get("incident_type"):
        return str(meta["incident_type"]).strip().upper()
    low = text.lower()
    if any(k in low for k in AMBIGUOUS_PERIL_KEYWORDS):
        return "AMBIGUOUS_UNSUPPORTED"
    if policy_line == "MOTOR":
        if any(k in low for k in ("dui", "bac", "drunk", "intoxicated", "alcohol")):
            return "MOTOR_DUI"
        if any(k in low for k in ("unlicensed", "without a license", "expired license", "suspended license")):
            return "MOTOR_UNLICENSED"
        if any(k in low for k in ("hydrostatic", "crank", "cranked", "flooded engine", "submerged engine")):
            return "MOTOR_FLOOD_HYDROSTATIC"
        if any(k in low for k in ("ev battery", "traction battery", "ev ", "electric vehicle")):
            return "MOTOR_EV_BATTERY"
        if any(k in low for k in ("stolen", "theft", "burglary")):
            return "MOTOR_THEFT"
        if "windshield" in low:
            return "MOTOR_WINDSHIELD"
        return "MOTOR_COLLISION"

    if any(k in low for k in ("consumable", "gloves", "admission kit", "toiletries", "cosmetic", "aesthetic")):
        return "HEALTH_CONSUMABLES"
    if "cataract" in low:
        return "HEALTH_CATARACT"
    if "hernia" in low:
        return "HEALTH_HERNIA"
    if any(k in low for k in ("pre-existing", "preexisting", "ped", "diagnosed 2 years", "chronic diabetes", "coronary")):
        return "HEALTH_PED"
    if any(k in low for k in ("accident", "accidental", "fall", "fracture", "trauma")):
        return "HEALTH_ACCIDENT"
    return "HEALTH_HOSPITALIZATION"


def _deterministic_intake(raw: RawClaimInput) -> ClaimExtraction:
    text = raw.fnol_text
    low = text.lower()
    meta = raw.metadata or {}

    policy_id = raw.policy_id or ""
    if not policy_id:
        m = POLICY_ID_RE.search(text)
        policy_id = m.group(1).upper() if m else "UNKNOWN"
    else:
        policy_id = policy_id.upper()

    if raw.policy_line:
        policy_line = raw.policy_line
    elif policy_id.startswith("HLT") or any(
        k in low for k in ("hospital", "surgery", "discharge", "cataract", "hernia", "pneumonia", "consumable", "fracture", "spa")
    ):
        policy_line = "HEALTH"
    else:
        policy_line = "MOTOR"

    incident_type = raw.incident_type or _infer_incident_type(text, policy_line, meta)
    dates = DATE_RE.findall(text)
    incident_date = raw.incident_date or (dates[0] if dates else _today_iso())

    claim_amount = raw.claim_amount
    if claim_amount is None:
        m_amt = INR_AMOUNT_RE.search(text)
        claim_amount = float(m_amt.group(1).replace(",", "")) if m_amt else 0.0

    # Parse submitted docs from explicit list + narrative cues
    submitted: list[str] = []
    for d in raw.submitted_docs:
        norm = _normalize_doc_name(d)
        if norm not in submitted:
            submitted.append(norm)

    if not raw.submitted_docs and "submitted_docs" not in meta:
        if ("fir" in low or "police report" in low) and not any(
            neg in low for neg in ("missing fir", "no fir", "haven't filed", "not filed", "without fir", "pending fir")
        ):
            submitted.append("Police FIR")
        if any(k in low for k in ("repair estimate", "garage estimate", "workshop quote")) and "missing" not in low:
            submitted.append("Garage Repair Estimate")
        if ("driving license" in low or "valid license" in low) and not any(
            neg in low for neg in ("without a license", "expired license", "suspended license", "missing driving license")
        ):
            submitted.append("Driving License")
        if any(k in low for k in ("hospital bill", "itemized bill")) and not any(
            neg in low for neg in ("missing hospital bill", "no hospital bill", "not uploaded")
        ):
            submitted.append("Itemized Hospital Bill")
        if "discharge summary" in low and not any(
            neg in low for neg in ("missing discharge", "no discharge summary", "yet to receive discharge")
        ):
            submitted.append("Discharge Summary")

    if "missing_docs" in meta:
        missing = [_normalize_doc_name(x) for x in meta["missing_docs"]]
    else:
        required = _infer_required_docs(policy_line, incident_type)
        missing = [req for req in required if req not in submitted]

    bac_m = BAC_RE.search(text)
    alcohol = bool(
        meta.get("alcohol_or_dui_involved")
        or any(k in low for k in ("dui", "drunk", "intoxicated", "alcohol"))
        or (bac_m and float(bac_m.group(1)) >= 0.03)
    )

    return ClaimExtraction(
        claim_id=raw.claim_id or f"CLM-{uuid.uuid4().hex[:8].upper()}",
        policy_id=policy_id,
        claimant_name=raw.claimant_name or "Policyholder",
        incident_date=incident_date,
        incident_type=incident_type,
        policy_line=policy_line,
        claim_amount=float(claim_amount),
        description=re.sub(r"\s+", " ", text).strip(),
        submitted_docs=submitted,
        missing_docs=missing,
        is_accidental=bool(
            meta.get("is_accidental")
            if "is_accidental" in meta
            else any(k in low for k in ("accident", "accidental", "collision", "fall", "fracture", "flood"))
        ),
        alcohol_or_dui_involved=alcohol,
        unlicensed_driver=bool(
            meta.get("unlicensed_driver")
            or any(k in low for k in ("unlicensed", "without a license", "expired license", "suspended license"))
        ),
        consumables_only=bool(
            meta.get("consumables_only")
            or any(k in low for k in ("consumables only", "non-medical consumables", "cosmetic", "aesthetic"))
        ),
        hydrostatic_cranking=bool(
            meta.get("hydrostatic_cranking")
            or ("hydrostatic" in low or ("crank" in low and "flood" in low))
        ),
        pre_existing_condition=bool(
            meta.get("pre_existing_condition")
            or any(k in low for k in ("pre-existing", "preexisting", "ped", "chronic"))
        ),
    )


def _reconcile_extraction(extracted: ClaimExtraction, raw: RawClaimInput, fallback: ClaimExtraction) -> ClaimExtraction:
    meta = raw.metadata or {}
    updates: dict[str, Any] = {}
    if raw.claim_id:
        updates["claim_id"] = raw.claim_id
    if raw.policy_id:
        updates["policy_id"] = raw.policy_id.upper()
    if raw.claimant_name:
        updates["claimant_name"] = raw.claimant_name
    if raw.incident_date:
        updates["incident_date"] = raw.incident_date
    if raw.incident_type:
        updates["incident_type"] = raw.incident_type
    if raw.policy_line:
        updates["policy_line"] = raw.policy_line
    if raw.claim_amount is not None:
        updates["claim_amount"] = float(raw.claim_amount)
    if raw.submitted_docs:
        updates["submitted_docs"] = fallback.submitted_docs
        updates["missing_docs"] = fallback.missing_docs
    for k in (
        "is_accidental",
        "alcohol_or_dui_involved",
        "unlicensed_driver",
        "consumables_only",
        "hydrostatic_cranking",
        "pre_existing_condition",
        "missing_docs",
    ):
        if k in meta:
            updates[k] = meta[k]
    return extracted.model_copy(update=updates)


def intake_node(state: ClaimState) -> dict[str, Any]:
    """Node 1: Extract unstructured FNOL text into strict Pydantic ClaimExtraction."""
    t0 = time.perf_counter()
    raw = RawClaimInput.model_validate(state["raw_input"])
    fallback_ext = _deterministic_intake(raw)
    ext = fallback_ext
    status = "OK"
    summary = f"Extracted {ext.policy_line}/{ext.incident_type} for {ext.policy_id} (INR {ext.claim_amount:,.0f})."

    chat_model, provider_label, _ = resolve_chat_model(preferred_provider=state.get("llm_provider"))
    if chat_model is not None:
        try:
            structured = chat_model.with_structured_output(ClaimExtraction)
            res = structured.invoke(
                [
                    SystemMessage(content=INTAKE_NODE_SYSTEM_PROMPT),
                    HumanMessage(content=raw.model_dump_json(indent=2)),
                ]
            )
            if isinstance(res, ClaimExtraction):
                ext = _reconcile_extraction(res, raw, fallback_ext)
                summary = f"LLM intake via {provider_label}: {ext.policy_line}/{ext.incident_type}."
        except Exception as exc:
            status = "FALLBACK"
            ext.extraction_warnings.append(f"LLM intake fallback: {exc}")

    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    traces = list(state.get("node_traces") or [])
    traces.append(NodeTrace(node="intake_node", duration_ms=ms, status=status, summary=summary).model_dump())
    return {"extraction": ext.model_dump(), "node_traces": traces}


def sql_verification_node(state: ClaimState) -> dict[str, Any]:
    """Node 2: Deterministic SQLite policy verification & deductible calculation (no LLM math)."""
    t0 = time.perf_counter()
    ext = ClaimExtraction.model_validate(state["extraction"])
    ver = verify_claim_sql(ext, db_path=state.get("db_path"))

    status = "WARNING" if (not ver.is_active or not ver.within_policy_dates or ver.high_frequency_flag or ver.high_value_flag) else "OK"
    summary = (
        f"exists={ver.policy_exists}, active={ver.is_active}, in_dates={ver.within_policy_dates}, "
        f"payable=INR {ver.payable_amount:,.0f}, prior_12m={ver.prior_claims_12m}."
    )
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    traces = list(state.get("node_traces") or [])
    traces.append(NodeTrace(node="sql_verification_node", duration_ms=ms, status=status, summary=summary).model_dump())
    return {"sql_verification": ver.model_dump(), "node_traces": traces}


def _pick_verbatim_sentence(chunk_text: str) -> str:
    """Select a clean, exact verbatim sentence directly from the retrieved chunk text."""
    body_lines = [
        ln.strip()
        for ln in chunk_text.splitlines()
        if ln.strip() and not ln.strip().startswith("[CLAUSE") and not ln.strip().startswith("Policy Doc:")
    ]
    joined = re.sub(r"\s+", " ", " ".join(body_lines)).strip()
    if not joined:
        joined = re.sub(r"\s+", " ", chunk_text).strip()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", joined) if len(s.strip()) >= 20]
    if sentences:
        # Pick the most informative sentence (preferring exclusion/coverage sentences)
        for s in sentences:
            if any(w in s.lower() for w in ("excluded", "shall not", "waived", "indemnify", "waiting period", "qualify")):
                return s
        return sentences[0]
    return joined[:220]


def _deterministic_rag_evaluation(
    ext: ClaimExtraction,
    ver: SQLVerificationResult,
    chunks: list[RetrievedClause],
    min_relevance: float,
) -> LLMPolicyEvaluation:
    """Evaluate retrieved ChromaDB chunks deterministically for --mock / offline fallback."""
    if not chunks:
        return LLMPolicyEvaluation(
            coverage_decision="INSUFFICIENT_POLICY_EVIDENCE",
            clause_id="NONE",
            verbatim_quote="",
            reasoning="No chunks retrieved from ChromaDB.",
        )

    # Ambiguous/unaddressed perils fail supporting clause guardrail cleanly
    if "AMBIGUOUS" in ext.incident_type.upper() or any(k in ext.description.lower() for k in AMBIGUOUS_PERIL_KEYWORDS):
        return LLMPolicyEvaluation(
            coverage_decision="INSUFFICIENT_POLICY_EVIDENCE",
            clause_id="NONE",
            verbatim_quote="",
            reasoning="Retrieved policy wording clauses do not address the claimed peril; forcing INSUFFICIENT_POLICY_EVIDENCE.",
        )

    if max(c.relevance_score for c in chunks) < min_relevance:
        return LLMPolicyEvaluation(
            coverage_decision="INSUFFICIENT_POLICY_EVIDENCE",
            clause_id="NONE",
            verbatim_quote="",
            reasoning="Top retrieved chunk relevance score fell below minimum grounding threshold.",
        )

    by_id = {c.clause_id: c for c in chunks}
    flags = set(ver.deterministic_flags)

    # Check explicit exclusion rules grounded in retrieved clauses
    exclusion_priority = [
        ("DUI_INTOXICATION_EXCLUDED", "M-3.1", "Claim excluded under alcohol/intoxication clause M-3.1."),
        ("UNLICENSED_DRIVER_EXCLUDED", "M-3.2", "Claim excluded under unlicensed driver clause M-3.2."),
        ("HYDROSTATIC_NO_ENGINE_PROTECT", "M-2.2", "Hydrostatic engine damage excluded without ENGINE_PROTECT rider (M-2.2)."),
        ("INITIAL_30D_WAITING_PERIOD", "H-2.1", "Non-accidental illness within initial 30-day waiting period (H-2.1)."),
        ("SPECIFIED_24M_WAITING_PERIOD", "H-2.2", "Specified procedure within 24-month waiting period (H-2.2)."),
        ("PED_36M_WAITING_PERIOD", "H-2.3", "Pre-existing disease within 36-month waiting period (H-2.3)."),
        ("CONSUMABLES_OR_COSMETIC_EXCLUDED", "H-3.1", "Non-medical consumables or elective cosmetic claim excluded (H-3.1)."),
    ]
    for flag, target_cid, reason in exclusion_priority:
        if flag in flags and target_cid in by_id:
            chunk = by_id[target_cid]
            return LLMPolicyEvaluation(
                coverage_decision="EXCLUDED",
                clause_id=chunk.clause_id,
                verbatim_quote=_pick_verbatim_sentence(chunk.text),
                reasoning=reason,
            )

    # Otherwise select the best matching coverage clause from retrieved chunks
    preferred_cids: list[str] = []
    if "ACCIDENT_30D_WAIT_WAIVED" in flags:
        preferred_cids.append("H-2.1")
    if "EV_BATTERY" in ext.incident_type.upper():
        preferred_cids.append("E-1.1")
    if "WINDSHIELD" in ext.incident_type.upper():
        preferred_cids.append("M-2.1")
    for f in ver.deterministic_flags:
        preferred_cids.extend(FLAG_CLAUSE_AFFINITY.get(f, []))
    preferred_cids.extend(["M-1.1", "M-1.2", "M-5.1"] if ext.policy_line == "MOTOR" else ["H-1.1", "H-5.1"])

    chosen = next((by_id[cid] for cid in preferred_cids if cid in by_id), chunks[0])
    return LLMPolicyEvaluation(
        coverage_decision="COVERED",
        clause_id=chosen.clause_id,
        verbatim_quote=_pick_verbatim_sentence(chosen.text),
        reasoning=f"Incident aligns with policy coverage under retrieved clause {chosen.clause_id}.",
    )


def policy_rag_node(state: ClaimState) -> dict[str, Any]:
    """Node 3: Query ChromaDB and verify coverage + verbatim quote with zero-hallucination guardrail."""
    t0 = time.perf_counter()
    cfg = get_settings()
    ext = ClaimExtraction.model_validate(state["extraction"])
    ver = SQLVerificationResult.model_validate(state["sql_verification"])

    rag_client = PolicyRAG(persist_dir=state.get("chroma_dir"))
    chunks, queries, _ = rag_client.retrieve_for_extraction(ext, ver)

    baseline_eval = _deterministic_rag_evaluation(ext, ver, chunks, cfg.rag_min_relevance_score)
    chosen_eval = baseline_eval
    node_status = "OK"

    chat_model, provider_label, _ = resolve_chat_model(preferred_provider=state.get("llm_provider"))
    if chat_model is not None and baseline_eval.coverage_decision != "INSUFFICIENT_POLICY_EVIDENCE":
        try:
            structured = chat_model.with_structured_output(LLMPolicyEvaluation)
            clauses_txt = "\n\n".join(f"[{c.clause_id}] {c.section_title}\n{c.text}" for c in chunks)
            prompt = (
                f"CLAIM EXTRACTION:\n{ext.model_dump_json(indent=2)}\n\n"
                f"SQL VERIFICATION SUMMARY:\n"
                f"policy_exists={ver.policy_exists}, is_active={ver.is_active}, "
                f"within_policy_dates={ver.within_policy_dates}, tenure_days={ver.policy_tenure_days}, "
                f"continuous_tenure_months={ver.continuous_tenure_months}, "
                f"add_ons={ver.policy_record.add_ons if ver.policy_record else []}, "
                f"flags={ver.deterministic_flags}\n\n"
                f"RETRIEVED POLICY CHUNKS:\n{clauses_txt}\n"
            )
            llm_out = structured.invoke(
                [
                    SystemMessage(content=POLICY_RAG_SYSTEM_PROMPT),
                    HumanMessage(content=prompt),
                ]
            )
            if isinstance(llm_out, LLMPolicyEvaluation):
                chosen_eval = llm_out
        except Exception as exc:
            node_status = "FALLBACK"
            chosen_eval = baseline_eval.model_copy(
                update={"reasoning": f"{baseline_eval.reasoning} (RAG LLM fallback: {exc})"}
            )

    # HARD GUARDRAIL: Verify quote and clause_id strictly exist in retrieved ChromaDB chunks
    guardrail_triggered = False
    guardrail_reason: Optional[str] = None
    quote_verified = False

    if chosen_eval.coverage_decision == "INSUFFICIENT_POLICY_EVIDENCE":
        guardrail_triggered = True
        guardrail_reason = chosen_eval.reasoning
        final_decision: CoverageDecision = "INSUFFICIENT_POLICY_EVIDENCE"
        final_clause_id = "NONE"
        final_quote = ""
        node_status = "GUARDRAIL"
    else:
        quote_verified = verify_verbatim_quote(chosen_eval.clause_id, chosen_eval.verbatim_quote, chunks)
        is_ambiguous = "AMBIGUOUS" in ext.incident_type.upper() or any(
            k in ext.description.lower() for k in AMBIGUOUS_PERIL_KEYWORDS
        )
        if not quote_verified or is_ambiguous:
            guardrail_triggered = True
            guardrail_reason = (
                "Hard Guardrail forced INSUFFICIENT_POLICY_EVIDENCE: "
                + (
                    "peril not supported by policy wording."
                    if is_ambiguous
                    else f"quoted text or clause '{chosen_eval.clause_id}' failed verbatim verification against retrieved chunks."
                )
            )
            final_decision = "INSUFFICIENT_POLICY_EVIDENCE"
            final_clause_id = "NONE"
            final_quote = ""
            quote_verified = False
            node_status = "GUARDRAIL"
        else:
            final_decision = chosen_eval.coverage_decision
            final_clause_id = chosen_eval.clause_id
            final_quote = chosen_eval.verbatim_quote

    rag_result = PolicyRAGResult(
        coverage_decision=final_decision,
        clause_id=final_clause_id,
        verbatim_quote=final_quote,
        quote_verified_in_chunks=quote_verified,
        guardrail_triggered=guardrail_triggered,
        guardrail_reason=guardrail_reason,
        reasoning=chosen_eval.reasoning,
        retrieved_clauses=chunks,
        retrieval_queries=queries,
    )

    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    traces = list(state.get("node_traces") or [])
    traces.append(
        NodeTrace(
            node="policy_rag_node",
            duration_ms=ms,
            status=node_status,
            summary=f"coverage={final_decision}, clause={final_clause_id}, quote_verified={quote_verified}.",
        ).model_dump()
    )
    return {"policy_rag": rag_result.model_dump(), "node_traces": traces}


def _draft_customer_email(ext: ClaimExtraction, rag: PolicyRAGResult) -> str:
    docs_bullets = "\n".join(f"  - {doc}" for doc in ext.missing_docs)
    return (
        f"Subject: Action Required: Supporting Documents Needed for Claim {ext.claim_id} ({ext.policy_id})\n\n"
        f"Dear {ext.claimant_name},\n\n"
        f"Thank you for submitting your claim ({ext.claim_id}) under policy {ext.policy_id} for the "
        f"incident on {ext.incident_date}. Preliminary coverage verification under Clause {rag.clause_id} "
        f"is complete, and we can continue processing your claim as soon as you upload the following "
        f"required document(s):\n"
        f"{docs_bullets}\n\n"
        f"Please reply to this email or upload the documents in the ClaimGuard portal within 7 days.\n\n"
        f"Warm regards,\nClaimGuard Automated Claims Desk"
    )


def _draft_adjuster_brief(
    ext: ClaimExtraction,
    ver: SQLVerificationResult,
    rag: PolicyRAGResult,
    red_flags: list[str],
) -> str:
    flags_txt = "\n".join(f"  - {f}" for f in red_flags) if red_flags else "  - Escalated for manual check"
    quote_line = f'"{rag.verbatim_quote}"' if rag.verbatim_quote else "N/A (Insufficient Policy Evidence)"
    return (
        f"HITL ADJUSTER BRIEF | Claim {ext.claim_id} | Policy {ext.policy_id}\n"
        f"Claimant: {ext.claimant_name} | Line: {ext.policy_line} | Incident Date: {ext.incident_date}\n"
        f"Claimed Amount: INR {ext.claim_amount:,.2f} | Deductible: INR {ver.deductible:,.2f} | "
        f"Net Payable: INR {ver.payable_amount:,.2f}\n"
        f"Prior Claims (12m): {ver.prior_claims_12m} | Coverage Decision: {rag.coverage_decision} "
        f"(Clause {rag.clause_id})\n"
        f"Red Flags:\n{flags_txt}\n"
        f"Grounded Policy Quote: {quote_line}"
    )


def triage_node(state: ClaimState) -> dict[str, Any]:
    """Node 4: Route claim to STRAIGHT_THROUGH_PROCESSING, MISSING_INFO_FOLLOWUP, or HITL_ESCALATION."""
    t0 = time.perf_counter()
    ext = ClaimExtraction.model_validate(state["extraction"])
    ver = SQLVerificationResult.model_validate(state["sql_verification"])
    rag = PolicyRAGResult.model_validate(state["policy_rag"])
    cfg = get_settings()

    red_flags: list[str] = []
    if not ver.policy_exists:
        red_flags.append(f"Policy {ext.policy_id} does not exist in SQLite registry.")
    if ver.policy_exists and not ver.is_active:
        red_flags.append(f"Policy status is {ver.policy_status} (not ACTIVE).")
    if ver.policy_exists and not ver.within_policy_dates:
        red_flags.append(f"Incident date {ext.incident_date} falls outside policy coverage dates.")
    if ver.policy_exists and not ver.policy_line_matches:
        red_flags.append(f"Policy product line mismatch ({ext.policy_line} claim on {ver.policy_record.policy_type} policy).")
    if ver.policy_exists and not ver.within_coverage_limit:
        red_flags.append(f"Payable INR {ver.payable_amount:,.0f} exceeds available coverage INR {ver.available_coverage:,.0f}.")
    if ver.high_frequency_flag:
        red_flags.append(f"High claim frequency: {ver.prior_claims_12m} prior claims in last 12 months (>= {cfg.high_frequency_claim_threshold}).")
    if ver.high_value_flag:
        red_flags.append(f"High-value claim: payable INR {ver.payable_amount:,.0f} exceeds STP limit INR {cfg.stp_payable_limit_inr:,.0f}.")
    if rag.coverage_decision == "EXCLUDED":
        red_flags.append(f"Policy exclusion triggered under Clause {rag.clause_id}: {rag.reasoning}")
    if rag.coverage_decision == "INSUFFICIENT_POLICY_EVIDENCE":
        red_flags.append(rag.guardrail_reason or "No supporting policy clause found in ChromaDB.")

    if red_flags:
        lane: TriageLane = "HITL_ESCALATION"
        status = "PENDING_HITL"
        reasons = list(red_flags)
    elif ext.missing_docs:
        lane = "MISSING_INFO_FOLLOWUP"
        status = "AWAITING_INFO"
        reasons = [f"Active covered claim missing required documentation: {', '.join(ext.missing_docs)}."]
    else:
        lane = "STRAIGHT_THROUGH_PROCESSING"
        status = "APPROVED"
        reasons = [
            f"Active policy, covered under Clause {rag.clause_id}, complete docs, low frequency ({ver.prior_claims_12m} prior claims), "
            f"and payable INR {ver.payable_amount:,.0f} <= INR {cfg.stp_payable_limit_inr:,.0f}."
        ]

    customer_email = _draft_customer_email(ext, rag) if lane == "MISSING_INFO_FOLLOWUP" else None
    adjuster_brief = _draft_adjuster_brief(ext, ver, rag, red_flags) if lane == "HITL_ESCALATION" else None

    chat_model, provider_label, _ = resolve_chat_model(preferred_provider=state.get("llm_provider"))
    node_status = "OK"
    if chat_model is not None and lane in ("MISSING_INFO_FOLLOWUP", "HITL_ESCALATION"):
        try:
            structured = chat_model.with_structured_output(LLMTriageText)
            prompt = (
                f"TRIAGE_LANE={lane}\nCLAIM={ext.model_dump_json()}\n"
                f"SQL_FLAGS={ver.deterministic_flags}\nRED_FLAGS={red_flags}\n"
                f"CITED_CLAUSE={rag.clause_id}\nQUOTE={rag.verbatim_quote}\n"
                f"PAYABLE=INR {ver.payable_amount:,.2f}\nMISSING_DOCS={ext.missing_docs}"
            )
            drafted = structured.invoke(
                [
                    SystemMessage(content=TRIAGE_COMMUNICATION_PROMPT),
                    HumanMessage(content=prompt),
                ]
            )
            if isinstance(drafted, LLMTriageText):
                if lane == "MISSING_INFO_FOLLOWUP" and drafted.customer_email:
                    customer_email = drafted.customer_email.strip()
                if lane == "HITL_ESCALATION" and drafted.adjuster_brief:
                    adjuster_brief = drafted.adjuster_brief.strip()
        except Exception:
            node_status = "FALLBACK"

    triage_out = TriageResult(
        triage_lane=lane,
        status=status,
        payable_amount=0.0 if rag.coverage_decision == "EXCLUDED" else ver.payable_amount,
        red_flags=red_flags,
        reasons=reasons,
        customer_email=customer_email,
        adjuster_brief=adjuster_brief,
        llm_provider_used=provider_label,
    )

    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    traces = list(state.get("node_traces") or [])
    traces.append(
        NodeTrace(
            node="triage_node",
            duration_ms=ms,
            status=node_status,
            summary=f"lane={lane}, status={status}, payable=INR {triage_out.payable_amount:,.0f}.",
        ).model_dump()
    )
    return {"triage": triage_out.model_dump(), "node_traces": traces}


def audit_logger_node(state: ClaimState) -> dict[str, Any]:
    """Node 5: Persist full trace, clauses, lane, latency_ms, and status into SQLite audit_logs."""
    t0 = time.perf_counter()
    ext = ClaimExtraction.model_validate(state["extraction"])
    ver = SQLVerificationResult.model_validate(state["sql_verification"])
    rag = PolicyRAGResult.model_validate(state["policy_rag"])
    triage = TriageResult.model_validate(state["triage"])

    citation_faithful = (
        rag.coverage_decision == "INSUFFICIENT_POLICY_EVIDENCE"
        or rag.quote_verified_in_chunks
    )
    zero_hallucination = (
        rag.coverage_decision == "INSUFFICIENT_POLICY_EVIDENCE"
        or verify_verbatim_quote(rag.clause_id, rag.verbatim_quote, rag.retrieved_clauses)
    )

    prior_traces = [NodeTrace.model_validate(t) for t in (state.get("node_traces") or [])]
    node_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    start_perf = state.get("pipeline_start_perf")
    total_ms = (
        round((time.perf_counter() - float(start_perf)) * 1000.0, 2)
        if start_perf
        else round(sum(t.duration_ms for t in prior_traces) + node_ms, 2)
    )

    persist = bool(state.get("persist_to_db", True))
    all_traces = prior_traces + [
        NodeTrace(
            node="audit_logger_node",
            duration_ms=node_ms,
            status="OK",
            summary=f"lane={triage.triage_lane}, faithful={citation_faithful}, persisted={persist}.",
        )
    ]

    audit = AuditLogRecord(
        audit_id=f"AUD-{uuid.uuid4().hex[:10].upper()}",
        claim_id=ext.claim_id,
        policy_id=ext.policy_id,
        triage_lane=triage.triage_lane,
        status=triage.status,
        coverage_decision=rag.coverage_decision,
        cited_clause_id=rag.clause_id,
        verbatim_quote=rag.verbatim_quote,
        payable_amount=triage.payable_amount,
        latency_ms=total_ms,
        llm_provider_used=triage.llm_provider_used,
        citation_faithful=citation_faithful,
        zero_hallucination_passed=zero_hallucination,
        node_traces=all_traces,
        persisted_to_db=persist,
        created_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )

    if persist:
        persist_audit_trace(ext, ver, rag, triage, audit, db_path=state.get("db_path"))

    return {"audit": audit.model_dump(), "node_traces": [t.model_dump() for t in all_traces]}


def build_claim_graph():
    """Build and compile the 5-node ClaimGuard LangGraph StateGraph."""
    builder = StateGraph(ClaimState)
    builder.add_node("intake_node", intake_node)
    builder.add_node("sql_verification_node", sql_verification_node)
    builder.add_node("policy_rag_node", policy_rag_node)
    builder.add_node("triage_node", triage_node)
    builder.add_node("audit_logger_node", audit_logger_node)

    builder.add_edge(START, "intake_node")
    builder.add_edge("intake_node", "sql_verification_node")
    builder.add_edge("sql_verification_node", "policy_rag_node")
    builder.add_edge("policy_rag_node", "triage_node")
    builder.add_edge("triage_node", "audit_logger_node")
    builder.add_edge("audit_logger_node", END)
    return builder.compile()


@lru_cache(maxsize=1)
def get_compiled_graph():
    """Cached compiled LangGraph instance."""
    return build_claim_graph()


def run_claim_pipeline(
    submission: RawClaimInput | dict[str, Any],
    *,
    db_path: Path | str | None = None,
    chroma_dir: Path | str | None = None,
    llm_provider: Optional[str] = None,
    persist_to_db: bool = True,
    settings: Optional[Settings] = None,
) -> ClaimPipelineResponse:
    """Run an inbound claim submission through the 5-node ClaimGuard LangGraph workflow."""
    cfg = settings or get_settings()
    raw = submission if isinstance(submission, RawClaimInput) else RawClaimInput.model_validate(submission)

    init_state: ClaimState = {
        "raw_input": raw.model_dump(),
        "db_path": str(db_path or cfg.sqlite_db_path),
        "chroma_dir": str(chroma_dir or cfg.chroma_persist_dir),
        "llm_provider": llm_provider,
        "persist_to_db": persist_to_db,
        "node_traces": [],
        "pipeline_start_perf": time.perf_counter(),
    }

    final_state = get_compiled_graph().invoke(init_state)
    return ClaimPipelineResponse(
        extraction=ClaimExtraction.model_validate(final_state["extraction"]),
        sql_verification=SQLVerificationResult.model_validate(final_state["sql_verification"]),
        policy_rag=PolicyRAGResult.model_validate(final_state["policy_rag"]),
        triage=TriageResult.model_validate(final_state["triage"]),
        audit=AuditLogRecord.model_validate(final_state["audit"]),
    )
