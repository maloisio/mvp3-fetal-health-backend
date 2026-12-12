import os
from pathlib import Path

import pandas as pd
import pytest
from sklearn.metrics import accuracy_score

from app.ml.predictor import FEATURE_COLUMNS, FetalHealthPredictor

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
REAL_MODEL_PATH = REPO_ROOT / "model" / "modelo_saude_fetal.joblib"
DEFAULT_DATASET_PATH = REPO_ROOT / "model" / "dataset" / "fetal_health_test.csv"

MIN_MODEL_ACCURACY = 0.80
TARGET_COLUMN = "fetal_health"


class DummyClassifier:
    """Modelo simulado para validar o contrato do FetalHealthPredictor."""

    def __init__(self, fixed_class: int = 1) -> None:
        self.fixed_class = fixed_class
        self.last_df: pd.DataFrame | None = None

    def predict(self, features_df: pd.DataFrame) -> list[int]:
        self.last_df = features_df
        return [self.fixed_class for _ in range(len(features_df))]


def _resolve_eval_dataset() -> Path | None:
    env_path = os.getenv("FETAL_HEALTH_TEST_CSV")
    if env_path:
        candidate = Path(env_path)
        if not candidate.is_absolute():
            candidate = REPO_ROOT / candidate
        return candidate if candidate.exists() else None

    return DEFAULT_DATASET_PATH if DEFAULT_DATASET_PATH.exists() else None


def test_predict_sends_exact_feature_columns_and_values() -> None:
    dummy = DummyClassifier(fixed_class=2)
    predictor = FetalHealthPredictor(model=dummy)

    result = predictor.predict(
        baseline_value=132.0,
        accelerations=0.004,
        fetal_movement=0.01,
        uterine_contractions=0.005,
    )

    assert result == 2
    assert isinstance(result, int)
    assert dummy.last_df is not None
    assert list(dummy.last_df.columns) == list(FEATURE_COLUMNS.values())
    assert len(dummy.last_df) == 1

    row = dummy.last_df.iloc[0]
    assert row["baseline value"] == pytest.approx(132.0)
    assert row["accelerations"] == pytest.approx(0.004)
    assert row["fetal_movement"] == pytest.approx(0.01)
    assert row["uterine_contractions"] == pytest.approx(0.005)


def test_from_joblib_raises_file_not_found_for_missing_path(tmp_path: Path) -> None:
    missing_file = tmp_path / "nao_existe.joblib"

    with pytest.raises(FileNotFoundError, match="Arquivo do modelo não encontrado"):
        FetalHealthPredictor.from_joblib(missing_file)


@pytest.mark.skipif(
    not REAL_MODEL_PATH.exists(),
    reason="Arquivo model/modelo_saude_fetal.joblib não encontrado.",
)
def test_real_model_loads_and_returns_valid_class() -> None:
    predictor = FetalHealthPredictor.from_joblib(REAL_MODEL_PATH)

    prediction = predictor.predict(
        baseline_value=120.0,
        accelerations=0.004,
        fetal_movement=0.0,
        uterine_contractions=0.004,
    )

    assert isinstance(prediction, int)
    assert prediction in {1, 2, 3}


@pytest.mark.skipif(
    not REAL_MODEL_PATH.exists(),
    reason="Arquivo model/modelo_saude_fetal.joblib não encontrado.",
)
def test_real_model_meets_minimum_accuracy() -> None:
    dataset_path = _resolve_eval_dataset()
    if dataset_path is None:
        pytest.skip("Arquivo model/dataset/fetal_health.csv não encontrado.")

    df = pd.read_csv(dataset_path)
    required_cols = [*FEATURE_COLUMNS.values(), TARGET_COLUMN]
    missing_cols = [col for col in required_cols if col not in df.columns]
    assert not missing_cols, f"Colunas ausentes no CSV: {missing_cols}"

    predictor = FetalHealthPredictor.from_joblib(REAL_MODEL_PATH)

    y_true = df[TARGET_COLUMN].astype(int).tolist()
    y_pred = [
        predictor.predict(
            baseline_value=float(row[FEATURE_COLUMNS["baseline_value"]]),
            accelerations=float(row[FEATURE_COLUMNS["accelerations"]]),
            fetal_movement=float(row[FEATURE_COLUMNS["fetal_movement"]]),
            uterine_contractions=float(row[FEATURE_COLUMNS["uterine_contractions"]]),
        )
        for _, row in df.iterrows()
    ]

    accuracy = accuracy_score(y_true, y_pred)
    assert accuracy >= MIN_MODEL_ACCURACY, (
        f"Acurácia {accuracy:.4f} abaixo do mínimo exigido ({MIN_MODEL_ACCURACY:.4f})"
    )