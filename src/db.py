"""SQLite schema management, deterministic SQL verification, HITL updates, and audit persistence."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import date, datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterator, Optional

from config import get_settings
from src.schemas import (
    AuditLogRecord,
    ClaimExtraction,
    PolicyRecord,
    PolicyRAGResult,
    PriorClaimSummary,
    SQLVerificationResult,
    TriageResult,
)


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS policies (
    policy_id TEXT PRIMARY KEY,
    holder_id TEXT NOT NULL,
    holder_name TEXT NOT NULL,
    policy_type TEXT NOT NULL CHECK (policy_type IN ('MOTOR', 'HEALTH')),
    plan_name TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('ACTIVE', 'EXPIRED', 'LAPSED', 'CANCELLED')),
    start_date TEXT NOT NULL,
    end_date TEXT NOT NULL,
    continuous_start_date TEXT NOT NULL,
    deductible REAL NOT NULL DEFAULT 0.0,
    coverage_limit REAL NOT NULL,
    utilized_amount REAL NOT NULL DEFAULT 0.0,
    add_ons_json TEXT NOT NULL DEFAULT '[]',
    notes TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_policies_holder ON policies(holder_id);
CREATE INDEX IF NOT EXISTS idx_policies_type ON policies(policy_type);

CREATE TABLE IF NOT EXISTS claims (
    claim_id TEXT PRIMARY KEY,
    policy_id TEXT NOT NULL,
    holder_id TEXT,
    claimant_name TEXT NOT NULL,
    policy_type TEXT NOT NULL CHECK (policy_type IN ('MOTOR', 'HEALTH')),
    incident_date TEXT NOT NULL,
    incident_type TEXT NOT NULL,
    claim_amount REAL NOT NULL,
    payable_amount REAL NOT NULL DEFAULT 0.0,
    triage_lane TEXT NOT NULL,
    status TEXT NOT NULL,
    description TEXT NOT NULL,
    submitted_docs_json TEXT NOT NULL DEFAULT '[]',
    missing_docs_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_claims_policy ON claims(policy_id);
CREATE INDEX IF NOT EXISTS idx_claims_incident_date ON claims(incident_date);

CREATE TABLE IF NOT EXISTS audit_logs (
    audit_id TEXT PRIMARY KEY,
    claim_id TEXT NOT NULL,
    policy_id TEXT NOT NULL,
    triage_lane TEXT NOT NULL,
    status TEXT NOT NULL,
    coverage_decision TEXT NOT NULL,
    cited_clause_id TEXT NOT NULL,
    verbatim_quote TEXT NOT NULL,
    payable_amount REAL NOT NULL DEFAULT 0.0,
    latency_ms REAL NOT NULL DEFAULT 0.0,
    llm_provider_used TEXT NOT NULL,
    citation_faithful INTEGER NOT NULL DEFAULT 1,
    zero_hallucination_passed INTEGER NOT NULL DEFAULT 1,
    node_outputs_json TEXT NOT NULL DEFAULT '{}',
    retrieved_clauses_json TEXT NOT NULL DEFAULT '[]',
    red_flags_json TEXT NOT NULL DEFAULT '[]',
    customer_email TEXT,
    adjuster_brief TEXT,
    reviewer_notes TEXT DEFAULT '',
    reviewed_at TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_audit_claim ON audit_logs(claim_id);
CREATE INDEX IF NOT EXISTS idx_audit_lane ON audit_logs(triage_lane);
CREATE INDEX IF NOT EXISTS idx_audit_status ON audit_logs(status);
"""


def _resolve_db_path(db_path: Path | str | None = None) -> Path:
    return Path(db_path) if db_path is not None else get_settings().sqlite_db_path


@contextmanager
def get_connection(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    """Open SQLite connection with Row factory and foreign-key enforcement."""
    target = _resolve_db_path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str | None = None) -> Path:
    """Create tables and indexes if absent."""
    target = _resolve_db_path(db_path)
    with get_connection(target) as conn:
        conn.executescript(SCHEMA_SQL)
    return target


def _row_to_policy(row: sqlite3.Row) -> PolicyRecord:
    add_ons = json.loads(row["add_ons_json"] or "[]")
    cov_limit = float(row["coverage_limit"])
    utilized = float(row["utilized_amount"])
    return PolicyRecord(
        policy_id=row["policy_id"],
        holder_id=row["holder_id"],
        holder_name=row["holder_name"],
        policy_type=row["policy_type"],
        plan_name=row["plan_name"],
        status=row["status"],
        start_date=row["start_date"],
        end_date=row["end_date"],
        continuous_start_date=row["continuous_start_date"],
        deductible=float(row["deductible"]),
        coverage_limit=cov_limit,
        utilized_amount=utilized,
        available_coverage=round(max(0.0, cov_limit - utilized), 2),
        add_ons=[str(x) for x in add_ons],
        notes=row["notes"] or "",
    )


def get_policy_by_id(policy_id: str, db_path: Path | str | None = None) -> Optional[PolicyRecord]:
    """Query a policy record deterministically by policy_id."""
    if not policy_id:
        return None
    target = _resolve_db_path(db_path)
    if not target.exists():
        return None
    with get_connection(target) as conn:
        row = conn.execute(
            "SELECT * FROM policies WHERE UPPER(policy_id) = UPPER(?)",
            (policy_id.strip(),),
        ).fetchone()
    return _row_to_policy(row) if row else None


def list_policies(db_path: Path | str | None = None) -> list[PolicyRecord]:
    """Return all seeded policy records."""
    target = _resolve_db_path(db_path)
    if not target.exists():
        return []
    with get_connection(target) as conn:
        rows = conn.execute("SELECT * FROM policies ORDER BY policy_id ASC").fetchall()
    return [_row_to_policy(r) for r in rows]


def get_claims_for_policy(policy_id: str, db_path: Path | str | None = None) -> list[PriorClaimSummary]:
    """Return historical claims recorded under a policy."""
    target = _resolve_db_path(db_path)
    if not target.exists():
        return []
    with get_connection(target) as conn:
        rows = conn.execute(
            """
            SELECT claim_id, incident_date, incident_type, claim_amount,
                   payable_amount, triage_lane, status
            FROM claims
            WHERE UPPER(policy_id) = UPPER(?)
            ORDER BY incident_date DESC, created_at DESC
            """,
            (policy_id.strip(),),
        ).fetchall()
    return [
        PriorClaimSummary(
            claim_id=r["claim_id"],
            incident_date=r["incident_date"],
            incident_type=r["incident_type"],
            claim_amount=float(r["claim_amount"]),
            payable_amount=float(r["payable_amount"]),
            triage_lane=r["triage_lane"],
            status=r["status"],
        )
        for r in rows
    ]


def _parse_iso(raw: str) -> Optional[date]:
    try:
        return datetime.strptime(raw.strip()[:10], "%Y-%m-%d").date()
    except Exception:
        return None


def verify_claim_sql(
    extraction: ClaimExtraction,
    db_path: Path | str | None = None,
) -> SQLVerificationResult:
    """Node 2 deterministic SQL verification (zero LLM math)."""
    cfg = get_settings()
    policy = get_policy_by_id(extraction.policy_id, db_path=db_path)

    if policy is None:
        return SQLVerificationResult(
            policy_exists=False,
            deterministic_flags=["POLICY_NOT_FOUND"],
            check_badges={
                "Policy Exists": False,
                "Policy ACTIVE": False,
                "Within Dates": False,
                "Line Match": False,
                "Within Coverage": False,
                "Low Frequency (<3)": False,
                "Payable <= ₹50,000": False,
            },
        )

    flags: list[str] = []
    is_active = policy.status == "ACTIVE"
    if not is_active:
        flags.append(f"POLICY_STATUS_{policy.status}")

    line_matches = policy.policy_type == extraction.policy_line
    if not line_matches:
        flags.append("POLICY_LINE_MISMATCH")

    inc_dt = _parse_iso(extraction.incident_date)
    start_dt = _parse_iso(policy.start_date)
    end_dt = _parse_iso(policy.end_date)
    cont_dt = _parse_iso(policy.continuous_start_date)

    within_dates = False
    tenure_days: Optional[int] = None
    cont_months: Optional[float] = None
    if inc_dt and start_dt and end_dt:
        within_dates = start_dt <= inc_dt <= end_dt
        tenure_days = (inc_dt - start_dt).days
        if not within_dates:
            flags.append("OUTSIDE_POLICY_DATES")
        if cont_dt:
            cont_months = round((inc_dt - cont_dt).days / 30.4375, 2)
    else:
        flags.append("INVALID_INCIDENT_DATE")

    # Exact deterministic deductible math specified in Section 3:
    # payable_amount = max(0, claim_amount - deductible)
    payable_amount = round(max(0.0, extraction.claim_amount - policy.deductible), 2)
    within_cov = policy.available_coverage > 0.0 and payable_amount <= policy.available_coverage
    if not within_cov:
        flags.append("EXCEEDS_COVERAGE_LIMIT")

    # Prior claims in the last 12 months (relative to incident_date, excluding current claim_id)
    all_prior = [c for c in get_claims_for_policy(policy.policy_id, db_path=db_path) if c.claim_id != extraction.claim_id]
    prior_12m = 0
    for c in all_prior:
        c_dt = _parse_iso(c.incident_date)
        if inc_dt and c_dt and 0 <= (inc_dt - c_dt).days <= 365 and c.status != "WITHDRAWN":
            prior_12m += 1

    high_freq = prior_12m >= cfg.high_frequency_claim_threshold
    if high_freq:
        flags.append("HIGH_FREQUENCY_CLAIMS")

    high_val = payable_amount > cfg.stp_payable_limit_inr
    if high_val:
        flags.append("HIGH_VALUE_GT_50K")

    # Deterministic policy-tenure / exclusion context flags
    inc_upper = extraction.incident_type.upper()
    if extraction.policy_line == "HEALTH":
        if tenure_days is not None and 0 <= tenure_days < 30:
            if extraction.is_accidental or "ACCIDENT" in inc_upper:
                flags.append("ACCIDENT_30D_WAIT_WAIVED")
            else:
                flags.append("INITIAL_30D_WAITING_PERIOD")
        if any(k in inc_upper for k in ("CATARACT", "HERNIA", "JOINT")) and not extraction.is_accidental:
            if cont_months is not None and cont_months < 24.0:
                flags.append("SPECIFIED_24M_WAITING_PERIOD")
        if (extraction.pre_existing_condition or "PED" in inc_upper or "PRE_EXISTING" in inc_upper) and "PED_WAIVER" not in policy.add_ons:
            if cont_months is not None and cont_months < 36.0:
                flags.append("PED_36M_WAITING_PERIOD")
        if extraction.consumables_only or "CONSUMABLE" in inc_upper or "COSMETIC" in inc_upper:
            flags.append("CONSUMABLES_OR_COSMETIC_EXCLUDED")
    else:
        if extraction.alcohol_or_dui_involved or "DUI" in inc_upper:
            flags.append("DUI_INTOXICATION_EXCLUDED")
        if extraction.unlicensed_driver or "UNLICENSED" in inc_upper:
            flags.append("UNLICENSED_DRIVER_EXCLUDED")
        if (extraction.hydrostatic_cranking or "HYDROSTATIC" in inc_upper) and "ENGINE_PROTECT" not in policy.add_ons:
            flags.append("HYDROSTATIC_NO_ENGINE_PROTECT")

    badges = {
        "Policy Exists": True,
        "Policy ACTIVE": is_active,
        "Within Dates": within_dates,
        "Line Match": line_matches,
        "Within Coverage": within_cov,
        "Low Frequency (<3)": not high_freq,
        "Payable <= ₹50,000": not high_val,
    }

    return SQLVerificationResult(
        policy_exists=True,
        policy_record=policy,
        policy_status=policy.status,
        is_active=is_active,
        within_policy_dates=within_dates,
        policy_line_matches=line_matches,
        policy_tenure_days=tenure_days,
        continuous_tenure_months=cont_months,
        deductible=policy.deductible,
        coverage_limit=policy.coverage_limit,
        available_coverage=policy.available_coverage,
        payable_amount=payable_amount,
        within_coverage_limit=within_cov,
        prior_claims_12m=prior_12m,
        high_frequency_flag=high_freq,
        high_value_flag=high_val,
        prior_claims=all_prior,
        deterministic_flags=flags,
        check_badges=badges,
    )


def persist_audit_trace(
    extraction: ClaimExtraction,
    verification: SQLVerificationResult,
    rag: PolicyRAGResult,
    triage: TriageResult,
    audit: AuditLogRecord,
    db_path: Path | str | None = None,
) -> None:
    """Persist claim record and complete node trace into SQLite `claims` and `audit_logs`."""
    target = init_db(db_path)
    holder_id = verification.policy_record.holder_id if verification.policy_record else None
    node_outputs = {
        "intake_node": extraction.model_dump(),
        "sql_verification_node": verification.model_dump(exclude={"policy_record", "prior_claims"}),
        "policy_rag_node": rag.model_dump(exclude={"retrieved_clauses"}),
        "triage_node": triage.model_dump(),
        "node_traces": [t.model_dump() for t in audit.node_traces],
    }
    retrieved_payload = [c.model_dump() for c in rag.retrieved_clauses]

    with get_connection(target) as conn:
        conn.execute(
            """
            INSERT INTO claims (
                claim_id, policy_id, holder_id, claimant_name, policy_type,
                incident_date, incident_type, claim_amount, payable_amount,
                triage_lane, status, description, submitted_docs_json,
                missing_docs_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(claim_id) DO UPDATE SET
                payable_amount=excluded.payable_amount,
                triage_lane=excluded.triage_lane,
                status=excluded.status,
                submitted_docs_json=excluded.submitted_docs_json,
                missing_docs_json=excluded.missing_docs_json,
                created_at=excluded.created_at
            """,
            (
                extraction.claim_id,
                extraction.policy_id,
                holder_id,
                extraction.claimant_name,
                extraction.policy_line,
                extraction.incident_date,
                extraction.incident_type,
                extraction.claim_amount,
                triage.payable_amount,
                triage.triage_lane,
                triage.status,
                extraction.description,
                json.dumps(extraction.submitted_docs),
                json.dumps(extraction.missing_docs),
                audit.created_at,
            ),
        )
        conn.execute(
            """
            INSERT INTO audit_logs (
                audit_id, claim_id, policy_id, triage_lane, status,
                coverage_decision, cited_clause_id, verbatim_quote, payable_amount,
                latency_ms, llm_provider_used, citation_faithful,
                zero_hallucination_passed, node_outputs_json, retrieved_clauses_json,
                red_flags_json, customer_email, adjuster_brief, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                audit.audit_id,
                audit.claim_id,
                audit.policy_id,
                audit.triage_lane,
                audit.status,
                audit.coverage_decision,
                audit.cited_clause_id,
                audit.verbatim_quote,
                audit.payable_amount,
                audit.latency_ms,
                audit.llm_provider_used,
                int(audit.citation_faithful),
                int(audit.zero_hallucination_passed),
                json.dumps(node_outputs),
                json.dumps(retrieved_payload),
                json.dumps(triage.red_flags),
                triage.customer_email,
                triage.adjuster_brief,
                audit.created_at,
            ),
        )


def list_audit_logs(db_path: Path | str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    """Fetch recent audit_logs rows joined with claim amounts."""
    target = _resolve_db_path(db_path)
    if not target.exists():
        return []
    with get_connection(target) as conn:
        rows = conn.execute(
            """
            SELECT a.*, c.claimant_name, c.policy_type, c.incident_date,
                   c.incident_type, c.claim_amount, c.description
            FROM audit_logs a
            LEFT JOIN claims c ON c.claim_id = a.claim_id
            ORDER BY a.created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        item["red_flags"] = json.loads(item.get("red_flags_json") or "[]")
        item["retrieved_clauses"] = json.loads(item.get("retrieved_clauses_json") or "[]")
        item["node_outputs"] = json.loads(item.get("node_outputs_json") or "{}")
        out.append(item)
    return out


def list_hitl_queue(db_path: Path | str | None = None, include_resolved: bool = True) -> list[dict[str, Any]]:
    """Return escalated HITL claims from audit_logs for Tab 2 adjuster actions."""
    target = _resolve_db_path(db_path)
    if not target.exists():
        return []
    where_clause = "a.triage_lane = 'HITL_ESCALATION'"
    if not include_resolved:
        where_clause += " AND a.status = 'PENDING_HITL'"
    with get_connection(target) as conn:
        rows = conn.execute(
            f"""
            SELECT a.*, c.claimant_name, c.policy_type, c.incident_date,
                   c.incident_type, c.claim_amount, c.description
            FROM audit_logs a
            LEFT JOIN claims c ON c.claim_id = a.claim_id
            WHERE {where_clause}
            ORDER BY CASE WHEN a.status = 'PENDING_HITL' THEN 0 ELSE 1 END, a.created_at DESC
            """
        ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        item["red_flags"] = json.loads(item.get("red_flags_json") or "[]")
        out.append(item)
    return out


def update_hitl_decision(
    audit_id: str,
    claim_id: str,
    action: str,
    reviewer_notes: str = "",
    db_path: Path | str | None = None,
) -> None:
    """Apply Approve / Reject / Request Info adjuster action to SQLite audit_logs & claims."""
    status_map = {
        "Approve": "HITL_APPROVED",
        "Reject": "HITL_REJECTED",
        "Request Info": "HITL_REQUESTED_INFO",
    }
    new_status = status_map.get(action, action)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    target = _resolve_db_path(db_path)
    with get_connection(target) as conn:
        conn.execute(
            """
            UPDATE audit_logs
            SET status = ?, reviewer_notes = ?, reviewed_at = ?
            WHERE audit_id = ?
            """,
            (new_status, reviewer_notes, now_utc, audit_id),
        )
        conn.execute(
            "UPDATE claims SET status = ? WHERE claim_id = ?",
            (new_status, claim_id),
        )


def get_audit_metrics(db_path: Path | str | None = None) -> dict[str, Any]:
    """Compute operational summary metrics across policies and audit_logs."""
    target = _resolve_db_path(db_path)
    if not target.exists():
        return {
            "total_policies": 0,
            "total_audits": 0,
            "lane_counts": {},
            "status_counts": {},
            "avg_latency_ms": 0.0,
            "citation_faithfulness_pct": 0.0,
            "total_payable_inr": 0.0,
        }
    with get_connection(target) as conn:
        pol_cnt = conn.execute("SELECT COUNT(*) FROM policies").fetchone()[0]
        aud_cnt = conn.execute("SELECT COUNT(*) FROM audit_logs").fetchone()[0]
        lane_rows = conn.execute(
            "SELECT triage_lane, COUNT(*) AS cnt FROM audit_logs GROUP BY triage_lane"
        ).fetchall()
        status_rows = conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM audit_logs GROUP BY status"
        ).fetchall()
        agg = conn.execute(
            "SELECT COALESCE(AVG(latency_ms), 0), COALESCE(AVG(citation_faithful), 0), COALESCE(SUM(payable_amount), 0) FROM audit_logs"
        ).fetchone()
    return {
        "total_policies": int(pol_cnt),
        "total_audits": int(aud_cnt),
        "lane_counts": {r["triage_lane"]: int(r["cnt"]) for r in lane_rows},
        "status_counts": {r["status"]: int(r["cnt"]) for r in status_rows},
        "avg_latency_ms": round(float(agg[0]), 2) if aud_cnt else 0.0,
        "citation_faithfulness_pct": round(float(agg[1]) * 100.0, 1) if aud_cnt else 0.0,
        "total_payable_inr": round(float(agg[2]), 2),
    }
