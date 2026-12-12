from app.models.prediction_models import PredictionRecord
from app.ml.predictor import FetalHealthPredictor
from app.repository.prediction_repository import PredictionRepository

CLASS_LABELS = {
    1: "Normal",
    2: "Suspect",
    3: "Pathological",
}


class PredictionService:
    def __init__(
        self,
        repository: PredictionRepository,
        predictor: FetalHealthPredictor | None = None,
    ) -> None:
        self._repository = repository
        self._predictor = predictor

    def predict(
        self,
        *,
        baseline_value: float,
        accelerations: float,
        fetal_movement: float,
        uterine_contractions: float,
    ) -> PredictionRecord:
        if self._predictor is None:
            raise RuntimeError("Predictor não configurado para realizar inferência.")

        predicted_class = self._predictor.predict(
            baseline_value=baseline_value,
            accelerations=accelerations,
            fetal_movement=fetal_movement,
            uterine_contractions=uterine_contractions,
        )
        predicted_label = CLASS_LABELS.get(
            predicted_class,
            f"Classe {predicted_class}",
        )

        return self._repository.create(
            baseline_value=baseline_value,
            accelerations=accelerations,
            fetal_movement=fetal_movement,
            uterine_contractions=uterine_contractions,
            predicted_class=predicted_class,
            predicted_label=predicted_label,
        )

    def list_predictions(self) -> list[PredictionRecord]:
        return self._repository.list_all()