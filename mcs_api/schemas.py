from typing import Optional

from pydantic import BaseModel


class ScoreRequest(BaseModel):
    request_id: Optional[str] = None
    member_id: Optional[str] = None
    active_loan_count: int = 0
    active_transaction_months_12m: int = 0
    asset_coverage_ratio: float = 0.0
    asset_data_available: int = 0
    average_days_past_due_12m: float = 0.0
    average_saving_balance_3m: float = 0.0
    average_saving_balance_6m: float = 0.0
    average_sync_delay_seconds_12m: float = 0.0
    business_sector_code: str = "OTHER"
    business_sector_risk_score: float = 0.0
    capacity_score_rule: float = 0.0
    capital_score_rule: float = 0.0
    cash_withdrawal_total_12m: float = 0.0
    character_score_rule: float = 0.0
    collateral_data_available: int = 0
    collateral_score_rule: float = 0.0
    collateral_value: float = 0.0
    completed_loan_count: int = 0
    conditions_score_rule: float = 0.0
    occupation_code: str = "OTHER"


class ScoreResponse(BaseModel):
    score: int
    probability: float
    eligible: bool
    callback: dict
