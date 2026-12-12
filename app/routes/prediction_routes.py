from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from app.database.database import get_db
from app.models.prediction_models import PredictionRecord
from app.repository.prediction_repository import PredictionRepository
from app.schemas.prediction_schemas import PredictionResponse, PredictRequest
from app.service.prediction_service import PredictionService

router = APIRouter(tags=["predictions"])


@router.post("/predict", response_model=PredictionResponse, status_code=201)
def create_prediction(
    payload: PredictRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> PredictionRecord:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Preditor não inicializado.")

    service = PredictionService(
        repository=PredictionRepository(db),
        predictor=predictor,
    )
    return service.predict(
        baseline_value=payload.baseline_value,
        accelerations=payload.accelerations,
        fetal_movement=payload.fetal_movement,
        uterine_contractions=payload.uterine_contractions,
    )


@router.get("/predictions", response_model=list[PredictionResponse])
def list_predictions(
    db: Session = Depends(get_db),
) -> list[PredictionRecord]:
    service = PredictionService(repository=PredictionRepository(db))
    return service.list_predictions()