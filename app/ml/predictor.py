from pathlib import Path
from typing import Any
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "model" / "modelo_saude_fetal.joblib"

FEATURE_COLUMNS = {
    "baseline_value": "baseline value",
    "accelerations": "accelerations",
    "fetal_movement": "fetal_movement",
    "uterine_contractions": "uterine_contractions",
}


class FetalHealthPredictor:
    def __init__(self, model: Any) -> None:
        self._model = model

    @classmethod
    def from_joblib(
        cls,
        model_path: str | Path = DEFAULT_MODEL_PATH,
    ) -> "FetalHealthPredictor":
        resolved_path = Path(model_path)
        if not resolved_path.exists():
            raise FileNotFoundError(f"Arquivo do modelo não encontrado: {resolved_path}")
        loaded_model = joblib.load(resolved_path)
        return cls(loaded_model)

    def predict(
        self,
        *,
        baseline_value: float,
        accelerations: float,
        fetal_movement: float,
        uterine_contractions: float,
    ) -> int:
        features_df = pd.DataFrame(
            [
                {
                    FEATURE_COLUMNS["baseline_value"]: baseline_value,
                    FEATURE_COLUMNS["accelerations"]: accelerations,
                    FEATURE_COLUMNS["fetal_movement"]: fetal_movement,
                    FEATURE_COLUMNS["uterine_contractions"]: uterine_contractions,
                }
            ]
        )
        raw_prediction = self._model.predict(features_df)
        return int(raw_prediction[0])