from datetime import datetime
import uuid
from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    baseline_value: float = Field(..., description="Valor basal da frequência cardíaca fetal")
    accelerations: float = Field(..., description="Acelerações da frequência cardíaca fetal")
    fetal_movement: float = Field(..., description="Movimentos fetais")
    uterine_contractions: float = Field(..., description="Contrações uterinas")


class PredictionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    seq_id: int
    baseline_value: float
    accelerations: float
    fetal_movement: float
    uterine_contractions: float
    predicted_class: int
    predicted_label: str
    created_at: datetime