"""Evaluation benchmark script for ClaimGuard (`--mock` offline or live LLM mode)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import statistics
import sys
import tempfile
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import get_settings
from scripts.ingest_policies import ingest_policies
from scripts.seed_db import seed_all
from src.graph import run_claim_pipeline


LANES = ["STRAIGHT_THROUGH_PROCESSING", "MISSING_INFO_FOLLOWUP", "HITL_ESCALATION"]


def run_benchmark(
    dataset_path: Path | str | None = None,
    mock: bool = False,
    llm_provider: Optional[str] = None,
    save_report: bool = True,
) -> dict[str, Any]:
    """Run all 25 labeled claims in isolated SQLite + ChromaDB stores and report core KPIs."""
    cfg = get_settings()
    test_file = Path(dataset_path) if dataset_path else (PROJECT_ROOT / "eval" / "test_claims.json")
    cases = json.loads(test_file.read_text(encoding="utf-8"))
    chosen_provider = "mock" if mock else (llm_provider or cfg.llm_provider)

    with tempfile.TemporaryDirectory(prefix="claimguard_eval_", ignore_cleanup_errors=True) as tmp_dir:
        tmp_root = Path(tmp_dir)
        eval_db = tmp_root / "eval.db"
        eval_policies = tmp_root / "policies"
        eval_chroma = tmp_root / "chroma_db"

        seed_all(db_path=eval_db, policies_dir=eval_policies, reset=True)
        ingest_policies(policies_dir=eval_policies, persist_dir=eval_chroma, reset=True)

        results: list[dict[str, Any]] = []
        latencies_sec: list[float] = []
        confusion: dict[str, dict[str, int]] = {lane: {p: 0 for p in LANES} for lane in LANES}

        correct_lanes = 0
        faithful_citations = 0
        zero_hallucinations = 0
        payout_checks = 0
        payout_matches = 0

        for case in cases:
            expected_lane = case["expected_lane"]
            expected_cov = case.get("expected_coverage")
            resp = run_claim_pipeline(
                case["submission"],
                db_path=eval_db,
                chroma_dir=eval_chroma,
                llm_provider=chosen_provider,
                persist_to_db=False,
                settings=cfg,
            )

            predicted_lane = resp.triage.triage_lane
            lane_ok = predicted_lane == expected_lane
            cov_ok = (resp.policy_rag.coverage_decision == expected_cov) if expected_cov else True
            faithful = resp.audit.citation_faithful
            zero_hal = resp.audit.zero_hallucination_passed

            if lane_ok:
                correct_lanes += 1
            if faithful:
                faithful_citations += 1
            if zero_hal:
                zero_hallucinations += 1

            exp_pay = case.get("expected_payable")
            pay_ok = None
            if exp_pay is not None:
                payout_checks += 1
                pay_ok = abs(resp.triage.payable_amount - float(exp_pay)) <= 0.01
                if pay_ok:
                    payout_matches += 1

            confusion[expected_lane][predicted_lane] += 1
            lat_s = round(resp.audit.latency_ms / 1000.0, 4)
            latencies_sec.append(lat_s)

            results.append(
                {
                    "test_id": case["test_id"],
                    "category": case["category"],
                    "expected_lane": expected_lane,
                    "predicted_lane": predicted_lane,
                    "lane_match": lane_ok,
                    "expected_coverage": expected_cov,
                    "predicted_coverage": resp.policy_rag.coverage_decision,
                    "coverage_match": cov_ok,
                    "cited_clause_id": resp.policy_rag.clause_id,
                    "citation_faithful": faithful,
                    "zero_hallucination_passed": zero_hal,
                    "guardrail_triggered": resp.policy_rag.guardrail_triggered,
                    "payable_amount": resp.triage.payable_amount,
                    "latency_ms": resp.audit.latency_ms,
                    "latency_s": lat_s,
                    "llm_provider_used": resp.triage.llm_provider_used,
                }
            )

    total = len(cases)
    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": "mock" if mock else chosen_provider,
        "total_cases": total,
        "metrics": {
            "triage_accuracy_pct": round((correct_lanes / total) * 100.0, 2) if total else 0.0,
            "citation_faithfulness_pct": round((faithful_citations / total) * 100.0, 2) if total else 0.0,
            "zero_hallucination_rate_pct": round((zero_hallucinations / total) * 100.0, 2) if total else 0.0,
            "payout_accuracy_pct": round((payout_matches / payout_checks) * 100.0, 2) if payout_checks else 100.0,
            "avg_latency_s": round(statistics.mean(latencies_sec), 4) if latencies_sec else 0.0,
            "avg_latency_ms": round(statistics.mean(latencies_sec) * 1000.0, 2) if latencies_sec else 0.0,
        },
        "confusion_matrix": confusion,
        "case_results": results,
    }

    if save_report:
        out_dir = PROJECT_ROOT / "eval" / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "latest_eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    gc.collect()
    return report


def print_summary_table(report: dict[str, Any]) -> None:
    m = report["metrics"]
    print("+------------------------------------+----------------+")
    print("| ClaimGuard Evaluation Metric       | Value          |")
    print("+------------------------------------+----------------+")
    print(f"| Cases Evaluated                    | {report['total_cases']:<14} |")
    print(f"| Execution Mode                     | {report['mode']:<14} |")
    print(f"| Triage Accuracy (%)                | {m['triage_accuracy_pct']:>13.2f}% |")
    print(f"| Citation Faithfulness (%)          | {m['citation_faithfulness_pct']:>13.2f}% |")
    print(f"| Zero-Hallucination Guardrail (%)   | {m['zero_hallucination_rate_pct']:>13.2f}% |")
    print(f"| Average Latency (s)                | {m['avg_latency_s']:>13.4f}s |")
    print("+------------------------------------+----------------+")

    failures = [r for r in report["case_results"] if not r["lane_match"] or not r["coverage_match"]]
    if failures:
        print(f"\nMismatches ({len(failures)}):")
        for f in failures:
            print(
                f"  - {f['test_id']} ({f['category']}): lane exp={f['expected_lane']} got={f['predicted_lane']} | "
                f"cov exp={f['expected_coverage']} got={f['predicted_coverage']}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ClaimGuard 25-claim evaluation suite.")
    parser.add_argument("--mock", action="store_true", help="Run fast offline mock mode without API tokens.")
    parser.add_argument("--llm-provider", default=None, help="Override LLM provider in live mode.")
    parser.add_argument("--no-save", action="store_true", help="Skip saving eval/results/latest_eval_report.json.")
    args = parser.parse_args()

    report = run_benchmark(mock=args.mock, llm_provider=args.llm_provider, save_report=not args.no_save)
    print_summary_table(report)


if __name__ == "__main__":
    main()
