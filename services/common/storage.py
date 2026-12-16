"""Lightweight SQLAlchemy storage (SQLite default for dev, PostgreSQL compatible)."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from typing import Any, Dict, List, Optional

from sqlalchemy import Column, DateTime, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class Base(DeclarativeBase):
    pass


class ExperimentRunORM(Base):
    __tablename__ = "experiment_runs"
    id = Column(String(64), primary_key=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    execution_mode = Column(String(64), nullable=False)
    name = Column(String(128), nullable=False)
    status = Column(String(32), default="completed")
    config_json = Column(Text, nullable=False)
    rows_json = Column(Text, nullable=False)


class AgentRecommendationORM(Base):
    __tablename__ = "agent_recommendations"
    id = Column(String(64), primary_key=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    category = Column(String(64), nullable=False)
    severity = Column(String(32), nullable=False)
    title = Column(String(256), nullable=False)
    rationale = Column(Text, nullable=False)
    evidence_json = Column(Text, nullable=False)
    action_json = Column(Text, nullable=False)
    estimated_effect = Column(String(256), default="")
    confidence = Column(String(32), default="medium")
    status = Column(String(32), default="pending")
    applied_at = Column(DateTime, nullable=True)


class ConfigHistoryORM(Base):
    __tablename__ = "config_history"
    id = Column(Integer, primary_key=True, autoincrement=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    actor = Column(String(64), default="user")
    note = Column(String(256), default="")
    config_json = Column(Text, nullable=False)
    previous_json = Column(Text, nullable=False)


class MetadataStore:
    def __init__(self, database_url: Optional[str] = None):
        if database_url is None:
            os.makedirs("data/local", exist_ok=True)
            database_url = os.environ.get("DATABASE_URL", "sqlite:///data/local/adaptbatch.db")
        if database_url.startswith("sqlite:///"):
            db_file = database_url.replace("sqlite:///", "", 1)
            parent = os.path.dirname(db_file)
            if parent:
                os.makedirs(parent, exist_ok=True)
        connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
        self.engine = create_engine(database_url, connect_args=connect_args, future=True)
        Base.metadata.create_all(self.engine)
        self.SessionLocal = sessionmaker(bind=self.engine, autoflush=False, autocommit=False)

    def save_experiment(
        self,
        exp_id: str,
        *,
        execution_mode: str,
        name: str,
        status: str,
        config: Dict[str, Any],
        rows: List[Dict[str, Any]],
    ) -> None:
        with self.SessionLocal() as db:
            obj = db.get(ExperimentRunORM, exp_id)
            if obj is None:
                obj = ExperimentRunORM(
                    id=exp_id,
                    execution_mode=execution_mode,
                    name=name,
                    status=status,
                    config_json=json.dumps(config),
                    rows_json=json.dumps(rows),
                )
                db.add(obj)
            else:
                obj.status = status
                obj.rows_json = json.dumps(rows)
            db.commit()

    def list_experiments(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self.SessionLocal() as db:
            q = db.query(ExperimentRunORM).order_by(ExperimentRunORM.created_at.desc()).limit(limit).all()
            return [
                {
                    "id": r.id,
                    "created_at": r.created_at.isoformat() if r.created_at else "",
                    "execution_mode": r.execution_mode,
                    "name": r.name,
                    "status": r.status,
                    "config": json.loads(r.config_json),
                    "rows": json.loads(r.rows_json),
                }
                for r in q
            ]

    def save_recommendation(self, rec: Dict[str, Any]) -> None:
        with self.SessionLocal() as db:
            obj = db.get(AgentRecommendationORM, rec["id"])
            if obj is None:
                obj = AgentRecommendationORM(
                    id=rec["id"],
                    category=rec["category"],
                    severity=rec["severity"],
                    title=rec["title"],
                    rationale=rec["rationale"],
                    evidence_json=json.dumps(rec.get("evidence", {})),
                    action_json=json.dumps(rec.get("action", {})),
                    estimated_effect=rec.get("estimated_effect", ""),
                    confidence=str(rec.get("confidence", "medium")),
                    status=rec.get("status", "pending"),
                )
                db.add(obj)
            else:
                obj.status = rec.get("status", obj.status)
                if rec.get("status") == "applied":
                    obj.applied_at = datetime.now(timezone.utc)
            db.commit()

    def list_recommendations(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self.SessionLocal() as db:
            rows = db.query(AgentRecommendationORM).order_by(AgentRecommendationORM.created_at.desc()).limit(limit).all()
            return [
                {
                    "id": r.id,
                    "created_at": r.created_at.isoformat() if r.created_at else "",
                    "category": r.category,
                    "severity": r.severity,
                    "title": r.title,
                    "rationale": r.rationale,
                    "evidence": json.loads(r.evidence_json),
                    "action": json.loads(r.action_json),
                    "estimated_effect": r.estimated_effect,
                    "confidence": r.confidence,
                    "status": r.status,
                    "applied_at": r.applied_at.isoformat() if r.applied_at else None,
                }
                for r in rows
            ]

    def update_recommendation_status(self, rec_id: str, status: str) -> Optional[Dict[str, Any]]:
        with self.SessionLocal() as db:
            obj = db.get(AgentRecommendationORM, rec_id)
            if obj is None:
                return None
            obj.status = status
            if status == "applied":
                obj.applied_at = datetime.now(timezone.utc)
            db.commit()
            return {
                "id": obj.id,
                "category": obj.category,
                "title": obj.title,
                "action": json.loads(obj.action_json),
                "status": obj.status,
            }

    def record_config_change(self, actor: str, note: str, new_cfg: Dict[str, Any], prev_cfg: Dict[str, Any]) -> None:
        with self.SessionLocal() as db:
            db.add(ConfigHistoryORM(
                actor=actor,
                note=note,
                config_json=json.dumps(new_cfg),
                previous_json=json.dumps(prev_cfg),
            ))
            db.commit()

    def list_config_history(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self.SessionLocal() as db:
            rows = db.query(ConfigHistoryORM).order_by(ConfigHistoryORM.id.desc()).limit(limit).all()
            return [
                {
                    "id": r.id,
                    "created_at": r.created_at.isoformat() if r.created_at else "",
                    "actor": r.actor,
                    "note": r.note,
                    "config": json.loads(r.config_json),
                    "previous": json.loads(r.previous_json),
                }
                for r in rows
            ]
