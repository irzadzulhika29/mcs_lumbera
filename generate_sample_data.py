"""
Generate 100 sample rows for MCS (Member Credit Scoring) training data.
Features are based on example.json schema, with added management columns
and label column as specified in PLAN.md.
"""

import csv
import random
import uuid
from datetime import datetime, timedelta

random.seed(42)

# ─── Configuration ───────────────────────────────────────────────────────────
NUM_SAMPLES = 100

BUSINESS_SECTORS = [
    "AGRICULTURE", "TRADE", "MANUFACTURING", "SERVICES", "FISHERY",
    "LIVESTOCK", "TRANSPORTATION", "CONSTRUCTION", "FOOD_BEVERAGE", "OTHER"
]

OCCUPATION_CODES = [
    "FARMER", "TRADER", "TEACHER", "CIVIL_SERVANT", "PRIVATE_EMPLOYEE",
    "ENTREPRENEUR", "FISHERMAN", "LABORER", "DRIVER", "OTHER"
]

# ─── Helper functions ────────────────────────────────────────────────────────

def rand_decimal(low, high, decimals=2):
    """Generate random decimal string."""
    return f"{random.uniform(low, high):.{decimals}f}"


def rand_date(start_year=2024, end_year=2026):
    """Generate random date."""
    start = datetime(start_year, 1, 1)
    end = datetime(end_year, 6, 1)
    delta = (end - start).days
    return start + timedelta(days=random.randint(0, delta))


def generate_row(idx, obs_start, obs_end, perf_start, perf_end):
    """Generate a single realistic MCS sample row."""

    # ── Character features ────────────────────────────────────────────────
    active_transaction_months_12m = random.randint(0, 12)
    average_days_past_due_12m = rand_decimal(0, 90)
    average_sync_delay_seconds_12m = rand_decimal(0, 86400)
    character_score_rule = rand_decimal(0, 100)

    # ── Capacity features ────────────────────────────────────────────────
    active_loan_count = random.randint(0, 5)
    completed_loan_count = random.randint(0, 10)
    cash_withdrawal_total_12m = random.randint(0, 5000000)
    capacity_score_rule = rand_decimal(0, 100)

    # ── Capital features ──────────────────────────────────────────────────
    average_saving_balance_3m = rand_decimal(0, 50000000)
    average_saving_balance_6m = rand_decimal(0, 50000000)
    capital_score_rule = rand_decimal(0, 100)

    # ── Conditions features ──────────────────────────────────────────────
    business_sector_code = random.choice(BUSINESS_SECTORS)
    business_sector_risk_score = rand_decimal(0, 100)
    occupation_code = random.choice(OCCUPATION_CODES)
    conditions_score_rule = rand_decimal(0, 100)

    # ── Collateral features ──────────────────────────────────────────────
    collateral_data_available = random.choice([0, 1])
    collateral_value = random.randint(0, 100000000) if collateral_data_available else 0
    asset_data_available = random.choice([0, 1])
    asset_coverage_ratio = rand_decimal(0, 10, 4) if asset_data_available else "0.0000"
    collateral_score_rule = rand_decimal(0, 100)

    # ── Derived / composite features ─────────────────────────────────────
    # Weighted rule score (benchmark only, not a feature for training)
    char_s = float(character_score_rule)
    cap_s = float(capacity_score_rule)
    capt_s = float(capital_score_rule)
    cond_s = float(conditions_score_rule)
    coll_s = float(collateral_score_rule)
    mcs_rule_score = round(
        char_s * 0.25 + cap_s * 0.25 + capt_s * 0.20 + cond_s * 0.15 + coll_s * 0.15
    )

    # ── Label assignment (heuristic-based for realistic simulation) ──────
    # Higher scores → more likely eligible
    # Add noise to make it non-trivial
    base_prob = mcs_rule_score / 100.0
    noise = random.gauss(0, 0.15)
    prob = max(0.0, min(1.0, base_prob + noise))

    # Additional risk signals
    if float(average_days_past_due_12m) > 30:
        prob -= 0.2
    if active_transaction_months_12m < 3:
        prob -= 0.15
    if float(average_saving_balance_6m) > 5000000:
        prob += 0.1

    prob = max(0.0, min(1.0, prob))
    label_eligible = 1 if prob >= 0.50 else 0

    row = {
        # ── Management columns ──────────────────────────────────────────
        "training_sample_id": str(uuid.uuid4()),
        "member_id": str(uuid.uuid4()),
        "cooperative_id": str(uuid.uuid4()),
        "reference_loan_id": str(uuid.uuid4()),
        "observation_start_date": obs_start.strftime("%Y-%m-%d"),
        "observation_end_date": obs_end.strftime("%Y-%m-%d"),
        "performance_start_date": perf_start.strftime("%Y-%m-%d"),
        "performance_end_date": perf_end.strftime("%Y-%m-%d"),
        "feature_version": "v1.0",
        "label_version": "v1.0",
        "sample_status": "READY",

        # ── Character ──────────────────────────────────────────────────
        "active_transaction_months_12m": active_transaction_months_12m,
        "average_days_past_due_12m": average_days_past_due_12m,
        "average_sync_delay_seconds_12m": average_sync_delay_seconds_12m,
        "character_score_rule": character_score_rule,

        # ── Capacity ──────────────────────────────────────────────────
        "active_loan_count": active_loan_count,
        "completed_loan_count": completed_loan_count,
        "cash_withdrawal_total_12m": cash_withdrawal_total_12m,
        "capacity_score_rule": capacity_score_rule,

        # ── Capital ───────────────────────────────────────────────────
        "average_saving_balance_3m": average_saving_balance_3m,
        "average_saving_balance_6m": average_saving_balance_6m,
        "capital_score_rule": capital_score_rule,

        # ── Conditions ────────────────────────────────────────────────
        "business_sector_code": business_sector_code,
        "business_sector_risk_score": business_sector_risk_score,
        "occupation_code": occupation_code,
        "conditions_score_rule": conditions_score_rule,

        # ── Collateral ────────────────────────────────────────────────
        "collateral_data_available": collateral_data_available,
        "collateral_value": collateral_value,
        "asset_data_available": asset_data_available,
        "asset_coverage_ratio": asset_coverage_ratio,
        "collateral_score_rule": collateral_score_rule,

        # ── Benchmark (not for training) ─────────────────────────────
        "mcs_rule_score": mcs_rule_score,

        # ── Label ────────────────────────────────────────────────────
        "label_eligible": label_eligible,

        # ── Metadata ─────────────────────────────────────────────────
        "created_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    return row


# ─── Main generation logic ───────────────────────────────────────────────────

def main():
    rows = []

    # Generate chronologically ordered observation windows
    base_date = datetime(2024, 1, 1)
    for i in range(NUM_SAMPLES):
        # Stagger observation windows chronologically for time-based split
        offset_days = int(i * (730 / NUM_SAMPLES))  # Spread over ~2 years
        obs_start = base_date + timedelta(days=offset_days)
        obs_end = obs_start + timedelta(days=365)
        perf_start = obs_end + timedelta(days=1)
        perf_end = perf_start + timedelta(days=180)

        row = generate_row(i, obs_start, obs_end, perf_start, perf_end)
        rows.append(row)

    # Sort by observation_end_date (should already be sorted but ensure)
    rows.sort(key=lambda r: r["observation_end_date"])

    # Write CSV
    fieldnames = list(rows[0].keys())
    output_path = "mcs_sample.csv"

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Summary stats
    eligible_count = sum(1 for r in rows if r["label_eligible"] == 1)
    print(f"[OK] Generated {len(rows)} sample rows -> {output_path}")
    print(f"   Label distribution: {eligible_count} eligible (1) / {len(rows) - eligible_count} not eligible (0)")
    print(f"   Ratio: {eligible_count/len(rows)*100:.1f}% eligible")
    print(f"   Date range: {rows[0]['observation_end_date']} -> {rows[-1]['observation_end_date']}")


if __name__ == "__main__":
    main()
