"""Seed realistic Indian INR motor & health policy documents, SQLite policies, and claim histories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import get_settings
from src.db import get_connection, init_db


MOTOR_POLICY_CLAUSES = [
    (
        "M-1.1",
        "Own Damage & Accidental Perils",
        "The Insurer agrees to indemnify the Insured against accidental loss of or damage to the insured motor "
        "vehicle and standard accessories arising from accidental external collision, overturning, fire, explosion, "
        "lightning, burglary or theft, flood, cyclone, inundation, hailstorm, or landslide.",
    ),
    (
        "M-1.2",
        "Policy Period, Active Status & Compulsory Deductible",
        "Coverage applies strictly while policy status is ACTIVE and incident_date falls between start_date and "
        "end_date inclusive. Claims on EXPIRED, LAPSED, or CANCELLED policies or outside policy dates require HITL "
        "escalation and rejection. Every admissible motor claim is subject to compulsory deductible subtracted "
        "via payable_amount = max(0, claim_amount - deductible).",
    ),
    (
        "M-2.1",
        "Windshield Glass & Zero-Depreciation (ZERO_DEP)",
        "Accidental windshield glass breakage and body panel repairs are covered up to the policy coverage limit, "
        "subject to standard depreciation rules (0% on glass; waived on body parts when ZERO_DEP add-on is active).",
    ),
    (
        "M-2.2",
        "Engine Hydrostatic Lock Exclusion & ENGINE_PROTECT Rider",
        "Consequential engine or gearbox damage caused by hydrostatic water lock—such as driving through deep "
        "floodwater or cranking a submerged stalled engine—is strictly EXCLUDED unless the ENGINE_PROTECT add-on "
        "is active on the policy schedule.",
    ),
    (
        "M-3.1",
        "Drunk Driving / Intoxication Exclusion",
        "The Insurer shall NOT be liable for any claim if the insured or person driving is under the influence of "
        "intoxicating liquor (alcohol detected or BAC >= 0.03%) or narcotics at the time of the accident. Such "
        "claims are permanently EXCLUDED.",
    ),
    (
        "M-3.2",
        "Unlicensed Driver & Unauthorized Commercial Use Exclusion",
        "Any loss occurring while the vehicle is driven without a valid, effective driving license or operated for "
        "commercial hire, paid ride-sharing, or taxi service without a commercial endorsement is strictly EXCLUDED.",
    ),
    (
        "M-4.1",
        "Mandatory Motor Claim Documentation",
        "Standard motor accidental damage claims require a Garage Repair Estimate and a valid Driving License. "
        "Vehicle theft claims or third-party injury collisions require a Police FIR. Missing required documents "
        "route the claim to MISSING_INFO_FOLLOWUP when coverage is active.",
    ),
    (
        "M-5.1",
        "Straight-Through Processing (STP) & High-Value / Frequency Escalation",
        "Active, covered motor claims with complete mandatory documents, fewer than 3 prior claims in the last 12 "
        "months, and payable_amount <= INR 50,000 qualify for STRAIGHT_THROUGH_PROCESSING. Claims exceeding INR 50,000 "
        "or exhibiting >= 3 prior claims in 12 months escalate to HITL_ESCALATION.",
    ),
]

HEALTH_POLICY_CLAUSES = [
    (
        "H-1.1",
        "In-Patient Hospitalization & Accidental Emergency Care",
        "Subject to active policy status, valid policy dates, and available coverage limit, the Insurer indemnifies "
        "medically necessary in-patient hospitalization (>= 24 hours) for acute illness or accidental trauma, ICU "
        "charges, surgeon fees, inpatient diagnostics, and listed daycare procedures.",
    ),
    (
        "H-2.1",
        "Initial 30-Day Waiting Period & Accidental Waiver",
        "Non-accidental illnesses or infections contracted within the first 30 days from policy start_date are "
        "EXCLUDED during the initial waiting period. Emergency hospitalization resulting directly from an external "
        "accident is explicitly waived from the 30-day waiting period.",
    ),
    (
        "H-2.2",
        "24-Month Specified Disease Waiting Period",
        "A continuous coverage waiting period of 24 months from continuous_start_date applies to specified "
        "non-accidental procedures: Cataract, Hernia, Joint Replacement, Gallstones, Kidney Stones, and Sinusitis. "
        "Claims filed before completing 24 continuous months are EXCLUDED.",
    ),
    (
        "H-2.3",
        "36-Month Pre-Existing Disease (PED) Waiting Period",
        "Pre-Existing Diseases diagnosed, treated, or exhibiting symptoms within 48 months prior to inception are "
        "EXCLUDED for 36 continuous months from continuous_start_date unless the PED_WAIVER add-on is active.",
    ),
    (
        "H-3.1",
        "Non-Medical Consumables & Cosmetic Exclusion",
        "Non-medical consumables—including surgical gloves, admission kits, toiletries, sanitary pads, diapers, "
        "housekeeping supplies—and elective cosmetic or aesthetic procedures (unrelated to post-accident "
        "reconstruction) are strictly EXCLUDED from reimbursement.",
    ),
    (
        "H-4.1",
        "Mandatory Health Claim Documentation",
        "Every inpatient or daycare health hospitalization claim requires an Itemized Hospital Bill and a signed "
        "Hospital Discharge Summary. Active covered claims missing these documents route to MISSING_INFO_FOLLOWUP.",
    ),
    (
        "H-5.1",
        "Health STP Limit & High-Value / Repeat Claimant Escalation",
        "Active, covered health claims meeting all waiting periods with complete Itemized Hospital Bill and "
        "Discharge Summary, fewer than 3 prior claims in 12 months, and payable_amount <= INR 50,000 qualify for "
        "STRAIGHT_THROUGH_PROCESSING. Claims > INR 50,000 or >= 3 claims in 12 months route to HITL_ESCALATION.",
    ),
]

ENDORSEMENT_TEXT = """POL-END-2026 | ClaimGuard EV Rider & Anti-Fraud Escalation Addendum

[CLAUSE E-1.1] EV Battery & Charger Protection Rider (EV_BATTERY_SHIELD)
Policy Doc: POL-END-2026 | Section: Electric Vehicle Endorsement
When the EV_BATTERY_SHIELD add-on is active on a Motor policy, accidental water ingress or electrical surge damage to the high-voltage EV traction battery pack and home charger is COVERED up to the coverage limit subject to deductible.

[CLAUSE E-1.2] High-Frequency Claim & Repeat-Claimant Fraud Governance
Policy Doc: POL-END-2026 | Section: Special Investigation & Escalation
Any policyholder recording 3 or more claims within the trailing 12-month period (high_frequency_flag = true) triggers mandatory HITL_ESCALATION for special investigation review regardless of claim amount.
"""


def _write_policy_pdf(output_path: Path, title: str, doc_code: str, clauses: list[tuple[str, str, str]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=LETTER,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title=title,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("PolicyTitle", parent=styles["Heading1"], fontSize=14, leading=19, spaceAfter=12)
    head_style = ParagraphStyle("ClauseHeader", parent=styles["Heading2"], fontSize=11, leading=14, spaceBefore=8, spaceAfter=4)
    body_style = ParagraphStyle("ClauseBody", parent=styles["BodyText"], fontSize=10, leading=14, spaceAfter=8)

    story = [Paragraph(title, title_style), Spacer(1, 6)]
    for clause_id, sec_title, body in clauses:
        story.append(Paragraph(f"[CLAUSE {clause_id}] {sec_title}", head_style))
        story.append(Paragraph(f"Policy Doc: {doc_code} | Section: {sec_title}", body_style))
        story.append(Paragraph(body, body_style))
    doc.build(story)


def generate_policy_documents(policies_dir: Path | None = None) -> list[Path]:
    """Generate sample Motor PDF, Health PDF, and Endorsements TXT under data/policies/."""
    target_dir = Path(policies_dir) if policies_dir else get_settings().policies_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    motor_pdf = target_dir / "motor_comprehensive_2026.pdf"
    _write_policy_pdf(
        motor_pdf,
        "MOT-INDIA-2026 | Motor Comprehensive Package Policy",
        "MOT-INDIA-2026",
        MOTOR_POLICY_CLAUSES,
    )
    created.append(motor_pdf)

    health_pdf = target_dir / "health_shield_2026.pdf"
    _write_policy_pdf(
        health_pdf,
        "HLT-INDIA-2026 | HealthGuard Family Floater Indemnity Policy",
        "HLT-INDIA-2026",
        HEALTH_POLICY_CLAUSES,
    )
    created.append(health_pdf)

    end_txt = target_dir / "endorsements_2026.txt"
    end_txt.write_text(ENDORSEMENT_TEXT, encoding="utf-8")
    created.append(end_txt)
    return created


SEED_POLICIES = [
    {
        "policy_id": "MOT-1001",
        "holder_id": "HOLD-101",
        "holder_name": "Aarav Mehta",
        "policy_type": "MOTOR",
        "plan_name": "MotorGuard Zero-Dep Comprehensive",
        "status": "ACTIVE",
        "start_date": "2026-01-01",
        "end_date": "2026-12-31",
        "continuous_start_date": "2023-01-01",
        "deductible": 2000.0,
        "coverage_limit": 800000.0,
        "utilized_amount": 0.0,
        "add_ons": ["ZERO_DEP"],
        "notes": "Clean active motor policy with Zero-Dep.",
    },
    {
        "policy_id": "MOT-1002",
        "holder_id": "HOLD-102",
        "holder_name": "Sneha Nair",
        "policy_type": "MOTOR",
        "plan_name": "MotorGuard Standard Comprehensive",
        "status": "ACTIVE",
        "start_date": "2026-02-01",
        "end_date": "2027-01-31",
        "continuous_start_date": "2024-02-01",
        "deductible": 2000.0,
        "coverage_limit": 650000.0,
        "utilized_amount": 12000.0,
        "add_ons": [],
        "notes": "Standard comprehensive policy without ENGINE_PROTECT.",
    },
    {
        "policy_id": "MOT-1003",
        "holder_id": "HOLD-103",
        "holder_name": "Kabir Verma",
        "policy_type": "MOTOR",
        "plan_name": "MotorGuard EV Protect Plus",
        "status": "ACTIVE",
        "start_date": "2026-03-01",
        "end_date": "2027-02-28",
        "continuous_start_date": "2025-03-01",
        "deductible": 2500.0,
        "coverage_limit": 1400000.0,
        "utilized_amount": 0.0,
        "add_ons": ["ZERO_DEP", "ENGINE_PROTECT", "EV_BATTERY_SHIELD"],
        "notes": "EV comprehensive plan with battery & engine flood riders.",
    },
    {
        "policy_id": "MOT-1004",
        "holder_id": "HOLD-104",
        "holder_name": "Priya Deshmukh",
        "policy_type": "MOTOR",
        "plan_name": "MotorGuard Standard Comprehensive",
        "status": "EXPIRED",
        "start_date": "2025-01-01",
        "end_date": "2025-12-31",
        "continuous_start_date": "2022-01-01",
        "deductible": 2000.0,
        "coverage_limit": 500000.0,
        "utilized_amount": 0.0,
        "add_ons": [],
        "notes": "Expired motor policy (ended 2025-12-31).",
    },
    {
        "policy_id": "MOT-1005",
        "holder_id": "HOLD-105",
        "holder_name": "Vikram Malhotra",
        "policy_type": "MOTOR",
        "plan_name": "MotorGuard Zero-Dep",
        "status": "ACTIVE",
        "start_date": "2026-01-01",
        "end_date": "2026-12-31",
        "continuous_start_date": "2024-01-01",
        "deductible": 2000.0,
        "coverage_limit": 700000.0,
        "utilized_amount": 42000.0,
        "add_ons": ["ZERO_DEP"],
        "notes": "High-frequency claimant (3 prior claims in 2026).",
    },
    {
        "policy_id": "HLT-2001",
        "holder_id": "HOLD-201",
        "holder_name": "Neha Sharma",
        "policy_type": "HEALTH",
        "plan_name": "HealthGuard Gold Floater",
        "status": "ACTIVE",
        "start_date": "2026-01-01",
        "end_date": "2026-12-31",
        "continuous_start_date": "2021-01-01",
        "deductible": 2000.0,
        "coverage_limit": 1000000.0,
        "utilized_amount": 25000.0,
        "add_ons": [],
        "notes": "60+ months continuous health policy; all waiting periods satisfied.",
    },
    {
        "policy_id": "HLT-2002",
        "holder_id": "HOLD-202",
        "holder_name": "Rohan Iyer",
        "policy_type": "HEALTH",
        "plan_name": "HealthGuard Essential Silver",
        "status": "ACTIVE",
        "start_date": "2026-12-10",
        "end_date": "2027-12-09",
        "continuous_start_date": "2026-12-10",
        "deductible": 2000.0,
        "coverage_limit": 500000.0,
        "utilized_amount": 0.0,
        "add_ons": [],
        "notes": "New policy (<30 days in late Dec 2026): initial 30-day wait active for illness, waived for accident.",
    },
    {
        "policy_id": "HLT-2003",
        "holder_id": "HOLD-203",
        "holder_name": "Ananya Chatterjee",
        "policy_type": "HEALTH",
        "plan_name": "HealthGuard Essential Silver",
        "status": "ACTIVE",
        "start_date": "2026-09-01",
        "end_date": "2027-08-31",
        "continuous_start_date": "2025-09-01",
        "deductible": 2500.0,
        "coverage_limit": 500000.0,
        "utilized_amount": 0.0,
        "add_ons": [],
        "notes": "15 months continuous tenure (<24m specified disease & <36m PED wait).",
    },
    {
        "policy_id": "HLT-2004",
        "holder_id": "HOLD-204",
        "holder_name": "Suresh Menon",
        "policy_type": "HEALTH",
        "plan_name": "HealthGuard Senior Care",
        "status": "ACTIVE",
        "start_date": "2026-01-01",
        "end_date": "2026-12-31",
        "continuous_start_date": "2020-01-01",
        "deductible": 3000.0,
        "coverage_limit": 500000.0,
        "utilized_amount": 470000.0,
        "add_ons": ["PED_WAIVER"],
        "notes": "Only INR 30,000 remaining coverage; 84 months continuous tenure.",
    },
    {
        "policy_id": "HLT-2005",
        "holder_id": "HOLD-205",
        "holder_name": "Karan Joshi",
        "policy_type": "HEALTH",
        "plan_name": "HealthGuard Family Floater",
        "status": "LAPSED",
        "start_date": "2025-06-01",
        "end_date": "2026-05-31",
        "continuous_start_date": "2024-06-01",
        "deductible": 2000.0,
        "coverage_limit": 500000.0,
        "utilized_amount": 0.0,
        "add_ons": [],
        "notes": "Lapsed health policy.",
    },
]

SEED_PRIOR_CLAIMS = [
    {
        "claim_id": "HIST-M-101",
        "policy_id": "MOT-1002",
        "holder_id": "HOLD-102",
        "claimant_name": "Sneha Nair",
        "policy_type": "MOTOR",
        "incident_date": "2026-04-12",
        "incident_type": "MOTOR_COLLISION",
        "claim_amount": 14000.0,
        "payable_amount": 12000.0,
        "triage_lane": "STRAIGHT_THROUGH_PROCESSING",
        "status": "APPROVED",
        "description": "Minor bumper scratch in basement parking.",
        "created_at": "2026-04-13T10:00:00Z",
    },
    {
        "claim_id": "HIST-M-102",
        "policy_id": "MOT-1005",
        "holder_id": "HOLD-105",
        "claimant_name": "Vikram Malhotra",
        "policy_type": "MOTOR",
        "incident_date": "2026-02-14",
        "incident_type": "MOTOR_COLLISION",
        "claim_amount": 16000.0,
        "payable_amount": 14000.0,
        "triage_lane": "STRAIGHT_THROUGH_PROCESSING",
        "status": "APPROVED",
        "description": "Left fender dent at toll plaza.",
        "created_at": "2026-02-15T09:15:00Z",
    },
    {
        "claim_id": "HIST-M-103",
        "policy_id": "MOT-1005",
        "holder_id": "HOLD-105",
        "claimant_name": "Vikram Malhotra",
        "policy_type": "MOTOR",
        "incident_date": "2026-06-20",
        "incident_type": "MOTOR_WINDSHIELD",
        "claim_amount": 14000.0,
        "payable_amount": 12000.0,
        "triage_lane": "STRAIGHT_THROUGH_PROCESSING",
        "status": "APPROVED",
        "description": "Stone chip crack on front windshield.",
        "created_at": "2026-06-21T11:30:00Z",
    },
    {
        "claim_id": "HIST-M-104",
        "policy_id": "MOT-1005",
        "holder_id": "HOLD-105",
        "claimant_name": "Vikram Malhotra",
        "policy_type": "MOTOR",
        "incident_date": "2026-10-08",
        "incident_type": "MOTOR_COLLISION",
        "claim_amount": 18000.0,
        "payable_amount": 16000.0,
        "triage_lane": "STRAIGHT_THROUGH_PROCESSING",
        "status": "APPROVED",
        "description": "Rear door scrape in residential lane.",
        "created_at": "2026-10-09T14:45:00Z",
    },
    {
        "claim_id": "HIST-H-101",
        "policy_id": "HLT-2001",
        "holder_id": "HOLD-201",
        "claimant_name": "Neha Sharma",
        "policy_type": "HEALTH",
        "incident_date": "2026-05-10",
        "incident_type": "HEALTH_HOSPITALIZATION",
        "claim_amount": 27000.0,
        "payable_amount": 25000.0,
        "triage_lane": "STRAIGHT_THROUGH_PROCESSING",
        "status": "APPROVED",
        "description": "Acute viral fever inpatient admission for 2 days.",
        "created_at": "2026-05-12T08:30:00Z",
    },
]


def seed_all(
    db_path: Path | str | None = None,
    policies_dir: Path | str | None = None,
    reset: bool = True,
) -> dict[str, int]:
    """Generate policy documents and seed SQLite policies and claim histories."""
    docs = generate_policy_documents(Path(policies_dir) if policies_dir else None)
    resolved_db = Path(db_path) if db_path else get_settings().sqlite_db_path
    if reset and resolved_db.exists():
        resolved_db.unlink()
    target_db = init_db(resolved_db)

    with get_connection(target_db) as conn:
        if reset:
            conn.execute("DELETE FROM audit_logs;")
            conn.execute("DELETE FROM claims;")
            conn.execute("DELETE FROM policies;")

        for p in SEED_POLICIES:
            conn.execute(
                """
                INSERT INTO policies (
                    policy_id, holder_id, holder_name, policy_type, plan_name,
                    status, start_date, end_date, continuous_start_date,
                    deductible, coverage_limit, utilized_amount, add_ons_json, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(policy_id) DO UPDATE SET
                    status=excluded.status,
                    utilized_amount=excluded.utilized_amount,
                    add_ons_json=excluded.add_ons_json,
                    notes=excluded.notes
                """,
                (
                    p["policy_id"],
                    p["holder_id"],
                    p["holder_name"],
                    p["policy_type"],
                    p["plan_name"],
                    p["status"],
                    p["start_date"],
                    p["end_date"],
                    p["continuous_start_date"],
                    p["deductible"],
                    p["coverage_limit"],
                    p["utilized_amount"],
                    json.dumps(p["add_ons"]),
                    p["notes"],
                ),
            )

        for c in SEED_PRIOR_CLAIMS:
            conn.execute(
                """
                INSERT INTO claims (
                    claim_id, policy_id, holder_id, claimant_name, policy_type,
                    incident_date, incident_type, claim_amount, payable_amount,
                    triage_lane, status, description, submitted_docs_json,
                    missing_docs_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(claim_id) DO NOTHING
                """,
                (
                    c["claim_id"],
                    c["policy_id"],
                    c["holder_id"],
                    c["claimant_name"],
                    c["policy_type"],
                    c["incident_date"],
                    c["incident_type"],
                    c["claim_amount"],
                    c["payable_amount"],
                    c["triage_lane"],
                    c["status"],
                    c["description"],
                    json.dumps([]),
                    json.dumps([]),
                    c["created_at"],
                ),
            )

    return {
        "policy_docs_generated": len(docs),
        "policies_seeded": len(SEED_POLICIES),
        "prior_claims_seeded": len(SEED_PRIOR_CLAIMS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed ClaimGuard SQLite database and sample policy PDFs.")
    parser.add_argument("--no-reset", action="store_true", help="Keep existing claims and audit_logs.")
    args = parser.parse_args()
    summary = seed_all(reset=not args.no_reset)
    print(f"ClaimGuard Phase 1 seeding complete: {json.dumps(summary)}")


if __name__ == "__main__":
    main()
