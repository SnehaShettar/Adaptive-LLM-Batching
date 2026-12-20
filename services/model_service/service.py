"""Model Management and Training Registry Service."""
from __future__ import annotations

import csv
import json
import os
from typing import Any, Dict, List, Optional

from adaptbatch.cost_model import CostModel
from adaptbatch.registry import ModelRegistry


class ModelManagementService:
    def __init__(self, models_dir: str = "models", results_dir: str = "results"):
        self.registry = ModelRegistry(models_dir)
        self.results_dir = results_dir
        self.training_log_path = os.path.join(results_dir, "training_runs.json")

    def overview(self) -> Dict[str, Any]:
        reg = self.registry.list_models()
        # Include built-in fallback models so Model Laboratory always lists real baselines
        baselines = [
            {
                "model_id": "ema-v1-fallback",
                "artifact_type": "output_length",
                "model_family": "ema",
                "version": "1.0.0",
                "target_inference_model": "universal",
                "hardware_target": "universal",
                "dataset_version": "online",
                "evaluation_metrics": {"note": "Online per-task EMA (alpha=0.05)"},
                "active": reg["active_output_length"] is None,
                "builtin": True,
                "valid": True,
            },
            {
                "model_id": "roofline-analytical-v1",
                "artifact_type": "step_latency",
                "model_family": "analytical_roofline",
                "version": "1.0.0",
                "target_inference_model": "universal",
                "hardware_target": "universal",
                "dataset_version": "calibrated_or_spec",
                "evaluation_metrics": {"note": "Analytical roofline + online scalar EMA"},
                "active": reg["active_step_latency"] is None,
                "builtin": True,
                "valid": True,
            },
        ]
        return {
            **reg,
            "baselines": baselines,
            "training_runs": self.list_training_runs(),
        }

    def import_artifact(self, path: str, activate: bool = False, expected_model: Optional[str] = None) -> Dict[str, Any]:
        return self.registry.import_artifact(
            path, activate=activate, expected_inference_model=expected_model
        )

    def activate(self, artifact_type: str, model_id: Optional[str]) -> Dict[str, Any]:
        return self.registry.activate(artifact_type, model_id)

    def rollback(self, artifact_type: str) -> Dict[str, Any]:
        return self.registry.rollback(artifact_type)

    def load_active_output_predictor(self):
        return self.registry.load_active_output_predictor()

    def load_active_latency_model(self, cost_model: CostModel):
        return self.registry.load_active_latency_model(cost_model)

    def list_training_runs(self) -> List[Dict[str, Any]]:
        runs: List[Dict[str, Any]] = []
        if os.path.isfile(self.training_log_path):
            try:
                with open(self.training_log_path) as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        runs.extend(data)
            except Exception:
                pass
        # Load Kaggle / Colab comparison tables if present
        for fname, label in (
            ("test_comparison_final.csv", "Kaggle Multi-Dataset Held-Out Test"),
            ("val_comparison_all_models.csv", "Kaggle Multi-Dataset Validation (12 Families)"),
        ):
            fp = os.path.join(self.results_dir, fname)
            if os.path.isfile(fp):
                with open(fp) as f:
                    csv_rows = list(csv.DictReader(f))
                runs.append({
                    "run_id": fname[:-4],
                    "artifact_type": "output_length_comparison",
                    "model_family": label,
                    "dataset_version": "kaggle-multi-4datasets-v2",
                    "hardware_target": "Tesla T4",
                    "evaluation_metrics": {
                        "models_evaluated": len(csv_rows),
                        "best_mae": min(float(r["mae"]) for r in csv_rows if r.get("mae")),
                    },
                    "history_rows": csv_rows,
                    "provenance": f"results/{fname}",
                })
        # Also scan imported artifacts' metrics.csv for real recorded metrics
        reg = self.registry.list_models()
        for group in ("output_length", "step_latency"):
            for m in reg[group]:
                if not m.get("valid"):
                    continue
                metrics_csv = os.path.join(m["path"], "metrics.csv")
                rows = []
                if os.path.isfile(metrics_csv):
                    with open(metrics_csv) as f:
                        rows = list(csv.DictReader(f))
                runs.append({
                    "run_id": m["model_id"],
                    "artifact_type": group,
                    "model_family": m.get("model_family"),
                    "dataset_version": m.get("dataset_version"),
                    "hardware_target": m.get("hardware_target"),
                    "evaluation_metrics": m.get("evaluation_metrics", {}),
                    "history_rows": rows,
                    "provenance": "imported_artifact",
                })
        from adaptbatch.v3_results import training_records
        return runs + list(training_records(self.results_dir))

    def record_training_run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        os.makedirs(self.results_dir, exist_ok=True)
        runs = self.list_training_runs()
        # Filter only training_log entries when persisting
        existing = []
        if os.path.isfile(self.training_log_path):
            try:
                with open(self.training_log_path) as f:
                    existing = json.load(f)
            except Exception:
                existing = []
        existing.append(payload)
        with open(self.training_log_path, "w") as f:
            json.dump(existing, f, indent=2)
        return payload
