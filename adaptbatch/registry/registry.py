"""Model artifact registry with champion/challenger comparison and rollback."""
from __future__ import annotations

import json
import os
import shutil
import time
from typing import Any, Dict, List, Optional

from ..cost_model import CostModel, ResidualLatencyModel
from ..predictor import ArtifactLinearQuantilePredictor, BaseOutputPredictor, EMAOutputPredictorV2
from .validator import ArtifactValidationError, validate_artifact_dir


class ModelRegistry:
    """Manages versioned output-length and step-latency model artifacts under `models/`."""

    def __init__(self, root_dir: str = "models"):
        self.root_dir = root_dir
        self.output_dir = os.path.join(root_dir, "output_length")
        self.latency_dir = os.path.join(root_dir, "step_latency")
        self.state_path = os.path.join(root_dir, "registry_state.json")
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.latency_dir, exist_ok=True)
        self._state = self._load_state()

    def _load_state(self) -> Dict[str, Any]:
        if os.path.isfile(self.state_path):
            try:
                with open(self.state_path) as f:
                    return json.load(f)
            except Exception:
                pass
        return {
            "active_output_length": None,
            "active_step_latency": None,
            "history": [],
        }

    def _save_state(self) -> None:
        os.makedirs(self.root_dir, exist_ok=True)
        with open(self.state_path, "w") as f:
            json.dump(self._state, f, indent=2)

    def _scan_dir(self, base: str, artifact_type: str) -> List[Dict[str, Any]]:
        entries: List[Dict[str, Any]] = []
        if not os.path.isdir(base):
            return entries
        for name in sorted(os.listdir(base)):
            p = os.path.join(base, name)
            if not os.path.isdir(p):
                continue
            try:
                manifest, cal = validate_artifact_dir(p)
                entries.append({
                    "model_id": manifest["model_id"],
                    "artifact_type": artifact_type,
                    "model_family": manifest["model_family"],
                    "version": manifest["version"],
                    "target_inference_model": manifest["target_inference_model"],
                    "hardware_target": manifest["hardware_target"],
                    "dataset_version": manifest["dataset_version"],
                    "evaluation_metrics": manifest["evaluation_metrics"],
                    "calibration": cal,
                    "path": p,
                    "valid": True,
                    "error": None,
                    "active": (
                        self._state.get(f"active_{artifact_type}") == manifest["model_id"]
                    ),
                })
            except Exception as exc:
                entries.append({
                    "model_id": name,
                    "artifact_type": artifact_type,
                    "valid": False,
                    "error": str(exc),
                    "path": p,
                    "active": False,
                })
        return entries

    def list_models(self) -> Dict[str, Any]:
        out_models = self._scan_dir(self.output_dir, "output_length")
        lat_models = self._scan_dir(self.latency_dir, "step_latency")
        return {
            "active_output_length": self._state.get("active_output_length"),
            "active_step_latency": self._state.get("active_step_latency"),
            "fallback_output_active": self._state.get("active_output_length") is None,
            "fallback_latency_active": self._state.get("active_step_latency") is None,
            "output_length": out_models,
            "step_latency": lat_models,
            "history": self._state.get("history", [])[-30:],
        }

    def import_artifact(
        self,
        source_dir: str,
        *,
        activate: bool = False,
        expected_inference_model: Optional[str] = None,
    ) -> Dict[str, Any]:
        manifest, cal = validate_artifact_dir(
            source_dir, expected_inference_model=expected_inference_model
        )
        atype = manifest["artifact_type"]
        model_id = manifest["model_id"]
        dest_base = self.output_dir if atype == "output_length" else self.latency_dir
        dest_dir = os.path.join(dest_base, model_id)
        if os.path.abspath(source_dir) != os.path.abspath(dest_dir):
            if os.path.exists(dest_dir):
                shutil.rmtree(dest_dir)
            shutil.copytree(source_dir, dest_dir)
        self._state.setdefault("history", []).append({
            "timestamp": time.time(),
            "action": "import",
            "artifact_type": atype,
            "model_id": model_id,
            "version": manifest["version"],
        })
        if activate:
            self.activate(atype, model_id)
        else:
            self._save_state()
        return {"manifest": manifest, "calibration": cal, "path": dest_dir, "activated": activate}

    def activate(self, artifact_type: str, model_id: Optional[str]) -> Dict[str, Any]:
        if artifact_type not in ("output_length", "step_latency"):
            raise ValueError(f"Unknown artifact_type {artifact_type!r}")
        key = f"active_{artifact_type}"
        prev = self._state.get(key)
        if model_id is None or model_id in ("fallback", "ema", "analytical"):
            self._state[key] = None
            self._state.setdefault("history", []).append({
                "timestamp": time.time(),
                "action": "fallback",
                "artifact_type": artifact_type,
                "previous": prev,
                "new": None,
            })
            self._save_state()
            return {"artifact_type": artifact_type, "active": None, "fallback": True}

        base = self.output_dir if artifact_type == "output_length" else self.latency_dir
        target_dir = os.path.join(base, model_id)
        manifest, _ = validate_artifact_dir(target_dir)
        self._state[key] = manifest["model_id"]
        self._state.setdefault("history", []).append({
            "timestamp": time.time(),
            "action": "activate",
            "artifact_type": artifact_type,
            "previous": prev,
            "new": manifest["model_id"],
        })
        self._save_state()
        return {"artifact_type": artifact_type, "active": manifest["model_id"], "fallback": False}

    def rollback(self, artifact_type: str) -> Dict[str, Any]:
        key = f"active_{artifact_type}"
        hist = [h for h in self._state.get("history", []) if h.get("artifact_type") == artifact_type and h.get("action") in ("activate", "fallback")]
        target = hist[-1].get("previous") if hist else None
        return self.activate(artifact_type, target)

    def load_active_output_predictor(self) -> BaseOutputPredictor:
        active_id = self._state.get("active_output_length")
        if not active_id:
            return EMAOutputPredictorV2()
        target_dir = os.path.join(self.output_dir, active_id)
        try:
            manifest, _ = validate_artifact_dir(target_dir)
            if manifest["serialization"] == "npz":
                return ArtifactLinearQuantilePredictor.load_safe(
                    target_dir, version=f"{manifest['model_id']}@{manifest['version']}"
                )
        except Exception:
            pass
        return EMAOutputPredictorV2()

    def load_active_latency_model(self, cost_model: CostModel) -> ResidualLatencyModel:
        active_id = self._state.get("active_step_latency")
        if not active_id:
            return ResidualLatencyModel(cost_model)
        target_dir = os.path.join(self.latency_dir, active_id)
        try:
            manifest, _ = validate_artifact_dir(target_dir)
            if manifest["serialization"] == "npz":
                return ResidualLatencyModel.load_safe(
                    target_dir, cost_model, version=f"{manifest['model_id']}@{manifest['version']}"
                )
        except Exception:
            pass
        return ResidualLatencyModel(cost_model)
