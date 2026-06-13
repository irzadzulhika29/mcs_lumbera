import logging

from fastapi import FastAPI, HTTPException

from .callbacks import send_mcs_callback
from .config import settings
from .scoring import ModelArtifacts, load_artifacts, score_member
from .schemas import ScoreRequest, ScoreResponse
from .utils import model_to_dict

app = FastAPI(title="MCS XGBoost API", description="Member Credit Scoring API")
logger = logging.getLogger("mcs_api")

artifacts = ModelArtifacts(feature_columns=[], calibrator=None, xgb_model=None)


@app.on_event("startup")
def load_model_artifacts() -> None:
    global artifacts

    try:
        artifacts = load_artifacts()
        logger.info("Model artifacts loaded successfully from %s", settings.model_dir)
    except Exception:
        logger.exception("Failed to load model artifacts from %s", settings.model_dir)
        artifacts = ModelArtifacts(feature_columns=[], calibrator=None, xgb_model=None)


@app.get("/predict")
def predict_usage() -> dict:
    return {
        "message": "Use POST /predict with a JSON body to get a score.",
        "health_endpoint": "/health",
    }


@app.post("/predict", response_model=ScoreResponse)
def predict(request: ScoreRequest) -> ScoreResponse:
    if not artifacts.is_ready:
        raise HTTPException(status_code=500, detail="Model not loaded")

    payload = model_to_dict(request)
    request_id = payload.pop("request_id", None)
    member_id = payload.pop("member_id", None)
    result = score_member(payload, artifacts)

    callback_result = {"sent": False, "reason": "request_id/member_id not provided"}
    if request_id and member_id:
        callback_payload = {
            "request_id": request_id,
            "member_id": member_id,
            "mcs_score": result.score,
            "mcs_grade": result.grade,
            "eligible": result.eligible,
            "eligibility_probability": round(result.probability, 4),
            "model_version": settings.model_version,
            "calculation_status": "COMPLETE",
            "explanation": result.explanation,
        }
        callback_result = send_mcs_callback(callback_payload)

    return ScoreResponse(
        score=result.score,
        probability=result.probability,
        eligible=result.eligible,
        callback=callback_result,
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
