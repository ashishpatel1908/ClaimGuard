"""Pydantic v2 data schemas for ClaimGuard's 5-node LangGraph workflow and SQLite audit ledger."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


PolicyLine = Literal["MOTOR", "HEALTH"]
CoverageDecision = Literal["COVERED", "EXCLUDED", "INSUFFICIENT_POLICY_EVIDENCE"]
TriageLane = Literal["STRAIGHT_THROUGH_PROCESSING", "MISSING_INFO_FOLLOWUP", "HITL_ESCALATION"]


class RawClaimInput(BaseModel):
    """Inbound raw FNOL payload from Streamlit UI, CLI, or eval benchmark."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    claim_id: Optional[str] = None
    policy_id: Optional[str] = None
    claimant_name: Optional[str] = None
    incident_date: Optional[str] = None
    incident_type: Optional[str] = None
    policy_line: Optional[PolicyLine] = None
    claim_amount: Optional[float] = Field(default=None, ge=0.0)
    submitted_docs: list[str] = Field(default_factory=list)
    fnol_text: str = Field(..., min_length=10, description="Unstructured FNOL description.")
    metadata: dict[str, Any] = Field(default_factory=dict)


class ClaimExtraction(BaseModel):
    """Strict FNOL extraction schema produced by Node 1 (intake_node)."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    claim_id: str
    policy_id: str
    claimant_name: str = "Unknown Claimant"
    incident_date: str
    incident_type: str
    policy_line: PolicyLine
    claim_amount: float = Field(ge=0.0)
    description: str
    submitted_docs: list[str] = Field(default_factory=list)
    missing_docs: list[str] = Field(default_factory=list)
    is_accidental: bool = False
    alcohol_or_dui_involved: bool = False
    unlicensed_driver: bool = False
    consumables_only: bool = False
    hydrostatic_cranking: bool = False
    pre_existing_condition: bool = False
    extraction_warnings: list[str] = Field(default_factory=list)


class PolicyRecord(BaseModel):
    """Authoritative policy record stored in SQLite."""

    model_config = ConfigDict(extra="ignore")

    policy_id: str
    holder_id: str
    holder_name: str
    policy_type: PolicyLine
    plan_name: str
    status: Literal["ACTIVE", "EXPIRED", "LAPSED", "CANCELLED"]
    start_date: str
    end_date: str
    continuous_start_date: str
    deductible: float = Field(ge=0.0)
    coverage_limit: float = Field(ge=0.0)
    utilized_amount: float = Field(default=0.0, ge=0.0)
    available_coverage: float = Field(default=0.0, ge=0.0)
    add_ons: list[str] = Field(default_factory=list)
    notes: str = ""


class PriorClaimSummary(BaseModel):
    """Prior claim history entry fetched from SQLite."""

    model_config = ConfigDict(extra="ignore")

    claim_id: str
    incident_date: str
    incident_type: str
    claim_amount: float
    payable_amount: float
    triage_lane: str
    status: str


class SQLVerificationResult(BaseModel):
    """Deterministic SQLite verification output from Node 2 (sql_verification_node)."""

    model_config = ConfigDict(extra="ignore")

    policy_exists: bool
    policy_record: Optional[PolicyRecord] = None
    policy_status: Optional[str] = None
    is_active: bool = False
    within_policy_dates: bool = False
    policy_line_matches: bool = False
    policy_tenure_days: Optional[int] = None
    continuous_tenure_months: Optional[float] = None
    deductible: float = 0.0
    coverage_limit: float = 0.0
    available_coverage: float = 0.0
    payable_amount: float = 0.0
    within_coverage_limit: bool = False
    prior_claims_12m: int = 0
    high_frequency_flag: bool = False
    high_value_flag: bool = False
    prior_claims: list[PriorClaimSummary] = Field(default_factory=list)
    deterministic_flags: list[str] = Field(default_factory=list)
    check_badges: dict[str, bool] = Field(default_factory=dict)


class RetrievedClause(BaseModel):
    """Policy clause chunk retrieved directly from ChromaDB."""

    model_config = ConfigDict(extra="ignore")

    clause_id: str
    policy_doc: str
    section_title: str
    policy_line: str
    text: str
    relevance_score: float = Field(ge=0.0, le=1.0)
    source_file: str = ""
    chunk_id: str = ""


class LLMPolicyEvaluation(BaseModel):
    """Structured RAG evaluation output requested from LLM in Node 3 (policy_rag_node)."""

    model_config = ConfigDict(extra="ignore")

    coverage_decision: CoverageDecision
    clause_id: str
    verbatim_quote: str = ""
    reasoning: str = Field(min_length=10)

    @field_validator("clause_id", mode="before")
    @classmethod
    def _clean_clause_id(cls, value: Any) -> str:
        return str(value or "NONE").strip().strip("[]").upper() or "NONE"


class PolicyRAGResult(BaseModel):
    """Verified RAG retrieval and grounding decision emitted by Node 3 (policy_rag_node)."""

    model_config = ConfigDict(extra="ignore")

    coverage_decision: CoverageDecision
    clause_id: str
    verbatim_quote: str
    quote_verified_in_chunks: bool
    guardrail_triggered: bool = False
    guardrail_reason: Optional[str] = None
    reasoning: str
    retrieved_clauses: list[RetrievedClause] = Field(default_factory=list)
    retrieval_queries: list[str] = Field(default_factory=list)


class LLMTriageText(BaseModel):
    """Optional structured customer email / adjuster brief drafted by LLM in Node 4."""

    model_config = ConfigDict(extra="ignore")

    customer_email: Optional[str] = None
    adjuster_brief: Optional[str] = None
    summary_rationale: str = ""


class TriageResult(BaseModel):
    """Routing decision emitted by Node 4 (triage_node)."""

    model_config = ConfigDict(extra="ignore")

    triage_lane: TriageLane
    status: str
    payable_amount: float = Field(ge=0.0)
    red_flags: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    customer_email: Optional[str] = None
    adjuster_brief: Optional[str] = None
    llm_provider_used: str


class NodeTrace(BaseModel):
    """Execution trace entry for a single LangGraph node."""

    model_config = ConfigDict(extra="ignore")

    node: str
    duration_ms: float = Field(ge=0.0)
    status: Literal["OK", "WARNING", "FALLBACK", "GUARDRAIL"] = "OK"
    summary: str = ""


class AuditLogRecord(BaseModel):
    """Audit ledger record persisted to SQLite by Node 5 (audit_logger_node)."""

    model_config = ConfigDict(extra="ignore")

    audit_id: str
    claim_id: str
    policy_id: str
    triage_lane: TriageLane
    status: str
    coverage_decision: CoverageDecision
    cited_clause_id: str
    verbatim_quote: str
    payable_amount: float = Field(ge=0.0)
    latency_ms: float = Field(ge=0.0)
    llm_provider_used: str
    citation_faithful: bool
    zero_hallucination_passed: bool
    node_traces: list[NodeTrace] = Field(default_factory=list)
    persisted_to_db: bool = False
    created_at: str


class ClaimPipelineResponse(BaseModel):
    """Complete end-to-end 5-node pipeline output."""

    model_config = ConfigDict(extra="ignore")

    extraction: ClaimExtraction
    sql_verification: SQLVerificationResult
    policy_rag: PolicyRAGResult
    triage: TriageResult
    audit: AuditLogRecord
