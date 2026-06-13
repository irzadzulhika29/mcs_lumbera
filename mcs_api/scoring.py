import json
import pickle
from dataclasses import dataclass

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from .config import settings

CATEGORICAL_COLUMNS = ["business_sector_code", "occupation_code"]

GRADE_EXPLANATIONS = {
    "AA": "Riwayat pembayaran baik, simpanan stabil, dan rasio angsuran rendah.",
    "A": "Profil anggota baik dengan risiko kredit rendah dan kondisi keuangan yang stabil.",
    "B": "Profil anggota cukup baik dengan risiko kredit moderat dan tetap perlu pemantauan.",
    "C": "Profil anggota memerlukan perhatian karena risiko kredit cukup tinggi.",
    "D": "Profil anggota buruk dengan risiko kredit tinggi dan perlu evaluasi menyeluruh.",
}


@dataclass
class ModelArtifacts:
    feature_columns: list[str]
    calibrator: object
    xgb_model: XGBClassifier

    @property
    def is_ready(self) -> bool:
        return bool(self.feature_columns) and self.calibrator is not None and self.xgb_model is not None


@dataclass(frozen=True)
class ScoreResult:
    score: int
    probability: float
    eligible: bool
    grade: str
    explanation: str


def load_artifacts() -> ModelArtifacts:
    model_dir = settings.model_dir

    with open(model_dir / "feature_columns.json", "r", encoding="utf-8") as file:
        feature_columns = json.load(file)

    with open(model_dir / "mcs_calibrator.pkl", "rb") as file:
        calibrator = pickle.load(file)

    xgb_model = XGBClassifier()
    xgb_model.load_model(model_dir / "mcs_xgboost_model.json")

    return ModelArtifacts(
        feature_columns=feature_columns,
        calibrator=calibrator,
        xgb_model=xgb_model,
    )


def build_mcs_grade(mcs_score_1000: int) -> str:
    if mcs_score_1000 >= 750:
        return "AA"
    if mcs_score_1000 >= 680:
        return "A"
    if mcs_score_1000 >= 580:
        return "B"
    if mcs_score_1000 >= 480:
        return "C"
    return "D"


def prepare_features(payload: dict, feature_columns: list[str]) -> pd.DataFrame:
    dataframe = pd.DataFrame([payload])
    dataframe = pd.get_dummies(dataframe, columns=CATEGORICAL_COLUMNS)

    for column in feature_columns:
        if column not in dataframe.columns:
            dataframe[column] = 0

    features = dataframe.reindex(columns=feature_columns, fill_value=0)
    return features.apply(pd.to_numeric, errors="coerce").fillna(0)


def score_member(payload: dict, artifacts: ModelArtifacts) -> ScoreResult:
    features = prepare_features(payload, artifacts.feature_columns)
    probability = float(artifacts.calibrator.predict_proba(features)[:, 1][0])
    score = int(np.clip(np.round(300 + (probability * 550)), 300, 850))
    grade = build_mcs_grade(score)

    return ScoreResult(
        score=score,
        probability=probability,
        eligible=probability >= 0.5,
        grade=grade,
        explanation=GRADE_EXPLANATIONS.get(grade, GRADE_EXPLANATIONS["D"]),
    )
