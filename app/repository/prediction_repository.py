from datetime import datetime, timezone
import uuid
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.prediction_models import PredictionRecord


class PredictionRepository:
    def __init__(self, db: Session) -> None:
        self._db = db

    def create(
        self,
        *,
        baseline_value: float,
        accelerations: float,
        fetal_movement: float,
        uterine_contractions: float,
        predicted_class: int,
        predicted_label: str,
        created_at: datetime | None = None,
    ) -> PredictionRecord:
        record = PredictionRecord(
            baseline_value=baseline_value,
            accelerations=accelerations,
            fetal_movement=fetal_movement,
            uterine_contractions=uterine_contractions,
            predicted_class=predicted_class,
            predicted_label=predicted_label,
            created_at=created_at or datetime.now(timezone.utc),
        )
        self._db.add(record)
        self._db.commit()
        self._db.refresh(record)
        return record

    def list_all(self, *, descending: bool = True) -> list[PredictionRecord]:
        order_col = (
            PredictionRecord.seq_id.desc()
            if descending
            else PredictionRecord.seq_id.asc()
        )
        stmt = select(PredictionRecord).order_by(order_col)
        return list(self._db.scalars(stmt).all())

    def get_by_id(self, prediction_id: uuid.UUID) -> PredictionRecord | None:
        stmt = select(PredictionRecord).where(PredictionRecord.id == prediction_id)
        return self._db.scalar(stmt)