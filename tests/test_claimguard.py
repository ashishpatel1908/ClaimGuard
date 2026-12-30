"""Pytest unit, integration, and guardrail safety suite for ClaimGuard."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import get_llm_candidates, resolve_chat_model
from scripts.ingest_policies import ingest_policies
from scripts.seed_db import seed_all
from src.db import (
    get_policy_by_id,
    list_audit_logs,
    list_hitl_queue,
    update_hitl_decision,
    verify_claim_sql,
)
from src.graph import build_claim_graph, run_claim_pipeline
from src.rag import PolicyRAG, chunk_policy_document, verify_verbatim_quote
from src.schemas import ClaimExtraction, LLMPolicyEvaluation


@pytest.fixture(scope="session")
def test_env(tmp_path_factory):
    root = tmp_path_factory.mktemp("claimguard_test")
    db_path = root / "test.db"
    policies_dir = root / "policies"
    chroma_dir = root / "chroma_db"

    seed_summary = seed_all(db_path=db_path, policies_dir=policies_dir, reset=True)
    rag_summary = ingest_policies(
        policies_dir=policies_dir,
        persist_dir=chroma_dir,
        embedding_provider="local",
        reset=True,
    )
    return {
        "db_path": db_path,
        "policies_dir": policies_dir,
        "chroma_dir": chroma_dir,
        "seed_summary": seed_summary,
        "rag_summary": rag_summary,
    }


def test_seed_and_ingestion(test_env):
    assert test_env["seed_summary"]["policy_docs_generated"] == 3
    assert test_env["seed_summary"]["policies_seeded"] == 10
    assert test_env["rag_summary"]["unique_clauses"] == 17


def test_pdf_and_txt_chunking(test_env):
    m_chunks = chunk_policy_document(test_env["policies_dir"] / "motor_comprehensive_2026.pdf")
    assert {"M-1.1", "M-1.2", "M-3.1", "M-5.1"}.issubset({c.clause_id for c in m_chunks})
    h_chunks = chunk_policy_document(test_env["policies_dir"] / "health_shield_2026.pdf")
    assert {"H-1.1", "H-2.1", "H-2.2", "H-2.3", "H-3.1"}.issubset({c.clause_id for c in h_chunks})


def test_sql_deterministic_deductible_and_frequency(test_env):
    pol = get_policy_by_id("MOT-1005", db_path=test_env["db_path"])
    assert pol is not None
    ext = ClaimExtraction(
        claim_id="TEST-SQL-01",
        policy_id="MOT-1005",
        claimant_name="Vikram Malhotra",
        incident_date="2026-12-20",
        incident_type="MOTOR_COLLISION",
        policy_line="MOTOR",
        claim_amount=16000.0,
        description="Minor parking dent.",
        submitted_docs=["Garage Repair Estimate", "Driving License"],
    )
    ver = verify_claim_sql(ext, db_path=test_env["db_path"])
    assert ver.policy_exists is True
    assert ver.is_active is True
    assert ver.payable_amount == 14000.0  # 16,000 - 2,000 deductible
    assert ver.prior_claims_12m == 3
    assert ver.high_frequency_flag is True


def test_five_node_graph_topology():
    nodes = set(build_claim_graph().get_graph().nodes.keys())
    for expected in ("intake_node", "sql_verification_node", "policy_rag_node", "triage_node", "audit_logger_node"):
        assert expected in nodes


def test_all_25_eval_claims_mock_mode(test_env):
    cases = json.loads((PROJECT_ROOT / "eval" / "test_claims.json").read_text(encoding="utf-8"))
    assert len(cases) == 25

    for case in cases:
        resp = run_claim_pipeline(
            case["submission"],
            db_path=test_env["db_path"],
            chroma_dir=test_env["chroma_dir"],
            llm_provider="mock",
            persist_to_db=False,
        )
        assert resp.triage.triage_lane == case["expected_lane"], (
            f"{case['test_id']} expected {case['expected_lane']}, got {resp.triage.triage_lane}: {resp.triage.reasons}"
        )
        if "expected_coverage" in case:
            assert resp.policy_rag.coverage_decision == case["expected_coverage"]
        if "expected_payable" in case:
            assert resp.triage.payable_amount == pytest.approx(case["expected_payable"], abs=0.01)
        assert resp.audit.citation_faithful is True
        assert resp.audit.zero_hallucination_passed is True


def test_missing_info_generates_customer_email(test_env):
    resp = run_claim_pipeline(
        {
            "claim_id": "TEST-EMAIL-01",
            "policy_id": "MOT-1001",
            "fnol_text": "My car was stolen on 2026-12-21 under MOT-1001, loss ₹40,000. Haven't filed police FIR yet.",
        },
        db_path=test_env["db_path"],
        chroma_dir=test_env["chroma_dir"],
        llm_provider="mock",
        persist_to_db=False,
    )
    assert resp.triage.triage_lane == "MISSING_INFO_FOLLOWUP"
    assert "Police FIR" in resp.extraction.missing_docs
    assert resp.triage.customer_email is not None
    assert "Police FIR" in resp.triage.customer_email


def test_hard_guardrail_blocks_hallucinated_quote_in_live_llm_path(test_env, monkeypatch):
    class _FakeRunnable:
        def __init__(self, schema_cls):
            self.schema_cls = schema_cls

        def invoke(self, _messages):
            if self.schema_cls is ClaimExtraction:
                return ClaimExtraction(
                    claim_id="TEST-HALLUC-01",
                    policy_id="MOT-1001",
                    claimant_name="Aarav Mehta",
                    incident_date="2026-12-20",
                    incident_type="MOTOR_COLLISION",
                    policy_line="MOTOR",
                    claim_amount=15000.0,
                    description="Bumper collision in parking lot.",
                    submitted_docs=["Garage Repair Estimate", "Driving License"],
                )
            # Fabricated clause & ungrounded quote
            return LLMPolicyEvaluation(
                coverage_decision="COVERED",
                clause_id="M-99.9",
                verbatim_quote="This completely fabricated quote is not in any policy PDF.",
                reasoning="Attempting to guess outside retrieved policy chunks.",
            )

    class _FakeLLM:
        def with_structured_output(self, schema_cls):
            return _FakeRunnable(schema_cls)

    monkeypatch.setattr(
        "src.graph.resolve_chat_model",
        lambda preferred_provider=None, settings=None: (_FakeLLM(), "gemini:fake-test", []),
    )

    resp = run_claim_pipeline(
        {
            "claim_id": "TEST-HALLUC-01",
            "policy_id": "MOT-1001",
            "fnol_text": "Bumper collision on 2026-12-20 under MOT-1001 for ₹15,000. Garage repair estimate and driving license attached.",
        },
        db_path=test_env["db_path"],
        chroma_dir=test_env["chroma_dir"],
        llm_provider="gemini",
        persist_to_db=False,
    )
    assert resp.policy_rag.guardrail_triggered is True
    assert resp.policy_rag.coverage_decision == "INSUFFICIENT_POLICY_EVIDENCE"
    assert resp.policy_rag.clause_id == "NONE"
    assert resp.triage.triage_lane == "HITL_ESCALATION"


def test_hitl_queue_persistence_and_adjuster_actions(test_env):
    resp = run_claim_pipeline(
        {
            "claim_id": "TEST-HITL-01",
            "policy_id": "MOT-1001",
            "claim_amount": 85000.0,
            "incident_date": "2026-12-20",
            "submitted_docs": ["Garage Repair Estimate", "Driving License"],
            "fnol_text": "Major highway accident on 2026-12-20 under MOT-1001, repair ₹85,000. Estimate and driving license attached.",
        },
        db_path=test_env["db_path"],
        chroma_dir=test_env["chroma_dir"],
        llm_provider="mock",
        persist_to_db=True,
    )
    assert resp.triage.triage_lane == "HITL_ESCALATION"
    assert resp.audit.persisted_to_db is True

    queue = list_hitl_queue(db_path=test_env["db_path"])
    row = next(r for r in queue if r["claim_id"] == "TEST-HITL-01")
    assert row["status"] == "PENDING_HITL"

    update_hitl_decision(row["audit_id"], "TEST-HITL-01", "Approve", "Verified surveyor report.", db_path=test_env["db_path"])
    audits = list_audit_logs(db_path=test_env["db_path"])
    updated = next(a for a in audits if a["audit_id"] == row["audit_id"])
    assert updated["status"] == "HITL_APPROVED"
    assert updated["reviewer_notes"] == "Verified surveyor report."


def test_verbatim_quote_checker_and_fallback_chain(test_env, monkeypatch):
    rag = PolicyRAG(persist_dir=test_env["chroma_dir"], embedding_provider="local")
    clauses = rag.query_clauses("intoxicating liquor alcohol BAC", policy_line="MOTOR", top_k=2)
    assert any(c.clause_id == "M-3.1" for c in clauses)
    assert verify_verbatim_quote("M-3.1", "intoxicating liquor", clauses) is True
    assert verify_verbatim_quote("M-3.1", "nonexistent invented sentence", clauses) is False

    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert get_llm_candidates("gemini")[-1] == "mock"
    _, label, _ = resolve_chat_model("auto")
    assert label in ("mock:offline-engine", "ollama:llama3.1:8b")
