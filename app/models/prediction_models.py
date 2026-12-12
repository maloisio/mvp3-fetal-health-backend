from datetime import datetime, timezone
import uuid
from sqlalchemy import DateTime, Float, Identity, Integer, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class PredictionRecord(Base):
    __tablename__ = "predictions"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid.uuid4,
    )
    seq_id: Mapped[int] = mapped_column(
        Integer,
        Identity(),
        unique=True,
        index=True,
        nullable=False,
    )
    baseline_value: Mapped[float] = mapped_column(Float, nullable=False)
    accelerations: Mapped[float] = mapped_column(Float, nullable=False)
    fetal_movement: Mapped[float] = mapped_column(Float, nullable=False)
    uterine_contractions: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_class: Mapped[int] = mapped_column(Integer, nullable=False)
    predicted_label: Mapped[str] = mapped_column(String(50), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )