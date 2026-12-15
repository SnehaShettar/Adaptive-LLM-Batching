"""Safe model artifact validation against docs/MODEL_ARTIFACT_CONTRACT.md."""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple


DISALLOWED_EXTENSIONS = {".pkl", ".pickle", ".joblib", ".dill", ".pt", ".pth", ".bin"}
ALLOWED_SERIALIZATIONS = {"json", "npz", "safetensors"}
ALLOWED_ARTIFACT_TYPES = {"output_length", "step_latency"}
REQUIRED_MANIFEST_KEYS = {
    "schema_version",
    "artifact_type",
    "model_id",
    "model_family",
    "version",
    "serialization",
    "feature_names",
    "target_definition",
    "target_inference_model",
    "hardware_target",
    "dataset_version",
    "evaluation_metrics",
}


class ArtifactValidationError(ValueError):
    """Raised when an imported model artifact violates safety or schema rules."""


def validate_artifact_dir(
    artifact_dir: str,
    *,
    expected_inference_model: str | None = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if not os.path.isdir(artifact_dir):
        raise ArtifactValidationError(f"Artifact directory does not exist: {artifact_dir}")

    # 1) Block untrusted pickle/binary serialization files
    for root, _, files in os.walk(artifact_dir):
        for fn in files:
            _, ext = os.path.splitext(fn.lower())
            if ext in DISALLOWED_EXTENSIONS:
                raise ArtifactValidationError(
                    f"Disallowed unsafe serialization file {fn!r}; only JSON/NPZ/safetensors are permitted."
                )

    manifest_path = os.path.join(artifact_dir, "manifest.json")
    if not os.path.isfile(manifest_path):
        raise ArtifactValidationError("Missing required manifest.json")
    with open(manifest_path) as f:
        manifest = json.load(f)

    missing = REQUIRED_MANIFEST_KEYS - set(manifest.keys())
    if missing:
        raise ArtifactValidationError(f"manifest.json missing keys: {sorted(missing)}")

    schema_ver = str(manifest["schema_version"])
    if not schema_ver.startswith("2."):
        raise ArtifactValidationError(f"Unsupported schema_version {schema_ver!r}; expected 2.x")

    atype = manifest["artifact_type"]
    if atype not in ALLOWED_ARTIFACT_TYPES:
        raise ArtifactValidationError(f"Invalid artifact_type {atype!r}")

    ser = manifest["serialization"]
    if ser not in ALLOWED_SERIALIZATIONS:
        raise ArtifactValidationError(f"Unsupported serialization {ser!r}; allowed: {sorted(ALLOWED_SERIALIZATIONS)}")

    feats = manifest["feature_names"]
    if not isinstance(feats, list) or not feats or not all(isinstance(x, str) for x in feats):
        raise ArtifactValidationError("feature_names must be a non-empty list of strings")

    expected_target = "log1p_output_tokens" if atype == "output_length" else "log_latency_ratio"
    if manifest["target_definition"] not in (expected_target, "output_tokens", "step_latency_s"):
        raise ArtifactValidationError(
            f"Incompatible target_definition {manifest['target_definition']!r} for {atype}"
        )

    if expected_inference_model and manifest["target_inference_model"] not in ("universal", expected_inference_model):
        raise ArtifactValidationError(
            f"Artifact targets {manifest['target_inference_model']!r}, incompatible with {expected_inference_model!r}"
        )

    cal_ref = manifest.get("calibration_ref", "calibration.json")
    cal_path = os.path.join(artifact_dir, cal_ref)
    if not os.path.isfile(cal_path):
        raise ArtifactValidationError(f"Missing calibration file: {cal_ref}")
    with open(cal_path) as f:
        calibration = json.load(f)

    if ser == "npz" and not os.path.isfile(os.path.join(artifact_dir, "weights.npz")):
        raise ArtifactValidationError("serialization='npz' requires weights.npz")
    if ser == "safetensors":
        has_st = any(fn.endswith(".safetensors") for fn in os.listdir(artifact_dir))
        if not has_st:
            raise ArtifactValidationError("serialization='safetensors' requires a .safetensors file")

    return manifest, calibration
