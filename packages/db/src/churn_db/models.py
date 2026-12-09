from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Shared declarative base for all churn_db ORM models."""


class Customer(Base):
    __tablename__ = "customers"

    msno: Mapped[str] = mapped_column(String(64), primary_key=True)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str] = mapped_column(String(255), nullable=False)
    phone: Mapped[str] = mapped_column(String(32), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    predictions: Mapped[list[ChurnPrediction]] = relationship(back_populates="customer")


class ScoringRun(Base):
    __tablename__ = "scoring_runs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('running', 'success', 'failed')",
            name="ck_scoring_runs_status",
        ),
        CheckConstraint(
            "threshold >= 0.0 AND threshold <= 1.0",
            name="ck_scoring_runs_threshold_range",
        ),
        CheckConstraint(
            "total_scored IS NULL OR total_scored >= 0",
            name="ck_scoring_runs_total_scored_non_negative",
        ),
        Index(
            "uq_scoring_runs_running_date",
            "run_date",
            unique=True,
            postgresql_where=text("status = 'running'"),
        ),
        Index(
            "ix_scoring_runs_status_date_id",
            "status",
            text("run_date DESC"),
            text("id DESC"),
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    run_date: Mapped[date] = mapped_column(Date, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    threshold: Mapped[float] = mapped_column(Float, nullable=False)
    total_scored: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    finished_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    predictions: Mapped[list[ChurnPrediction]] = relationship(back_populates="run")


class ChurnPrediction(Base):
    __tablename__ = "churn_predictions"
    __table_args__ = (
        UniqueConstraint(
            "run_id",
            "msno",
            name="uq_churn_predictions_run_msno",
        ),
        CheckConstraint(
            "churn_probability >= 0.0 AND churn_probability <= 1.0",
            name="ck_churn_predictions_prob_range",
        ),
        CheckConstraint(
            "risk_tier IN ('high', 'medium', 'low')",
            name="ck_churn_predictions_risk_tier",
        ),
        Index(
            "ix_churn_predictions_run_prob_high_risk",
            "run_id",
            text("churn_probability DESC"),
            postgresql_where=text("is_high_risk = TRUE"),
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(
        ForeignKey("scoring_runs.id", ondelete="CASCADE"), nullable=False
    )
    msno: Mapped[str] = mapped_column(
        String(64), ForeignKey("customers.msno", ondelete="CASCADE"), nullable=False
    )
    churn_probability: Mapped[float] = mapped_column(Float, nullable=False)
    is_high_risk: Mapped[bool] = mapped_column(Boolean, nullable=False)
    risk_tier: Mapped[str] = mapped_column(String(16), nullable=False)
    top_reasons: Mapped[list[dict]] = mapped_column(JSONB, nullable=False)
    run: Mapped[ScoringRun] = relationship(back_populates="predictions")
    customer: Mapped[Customer] = relationship(back_populates="predictions")
