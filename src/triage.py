"""Lightweight QC classifier with 3-state uncertainty triage and few-shot adaptation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from huggingface_hub import hf_hub_download
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_CLASS_NAMES: dict[int, str] = {
    0: "At-Risk",
    1: "Healthy",
}

@dataclass
class TriageResult:
    """Prediction output for a single organoid with uncertainty gating."""
    label: str  # "Healthy", "At-Risk", or "Uncertain"
    raw_prediction: str  # Argmax class even when gated as Uncertain
    confidence: float
    probabilities: dict[str, float]
    is_uncertain: bool

def fuse_features(
    embedding: np.ndarray | None = None,
    morph_vector: np.ndarray | None = None,
    mode: str = "dinov2",
) -> np.ndarray:
    """Build a 1D feature vector matching the selected mode."""
    if mode == "dinov2":
        if embedding is None:
            raise ValueError("embedding is required for mode='dinov2'.")
        return np.asarray(embedding, dtype=np.float32).ravel()

    if mode == "morphometrics":
        if morph_vector is None:
            raise ValueError("morph_vector is required for mode='morphometrics'.")
        return np.asarray(morph_vector, dtype=np.float32).ravel()

    if mode == "fused":
        if embedding is None or morph_vector is None:
            raise ValueError("Both embedding and morph_vector are required for mode='fused'.")
        return np.concatenate(
            [
                np.asarray(embedding, dtype=np.float32).ravel(),
                np.asarray(morph_vector, dtype=np.float32).ravel(),
            ]
        )

    raise ValueError(f"Unsupported feature mode: {mode}")

class OrganoidTriageClassifier:
    """Standardized logistic regression head with confidence-based triage."""

    def __init__(
        self,
        feature_mode: str = "dinov2",
        confidence_threshold: float = 0.70,
        class_names: dict[int, str] | None = None,
        c_reg: float = 1.0,
        random_state: int = 42,
    ) -> None:
        self.feature_mode = feature_mode
        self.confidence_threshold = confidence_threshold
        self.class_names = class_names or dict(DEFAULT_CLASS_NAMES)
        self.metadata: dict[str, Any] = {}

        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=c_reg,
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        )

    def fit(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        metadata: dict[str, Any] | None = None,
    ) -> OrganoidTriageClassifier:
        """Fit the linear head on extracted feature vectors (also used for few-shot)."""
        x_arr = np.asarray(features, dtype=np.float32)
        y_arr = np.asarray(labels, dtype=np.int64)
        self.pipeline.fit(x_arr, y_arr)
        if metadata:
            self.metadata.update(metadata)
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Return class probabilities of shape (N, num_classes)."""
        x_arr = np.asarray(features, dtype=np.float32)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        return self.pipeline.predict_proba(x_arr)

    def predict_one(self, feature_vector: np.ndarray) -> TriageResult:
        """Predict quality state for a single organoid with uncertainty gating."""
        probs = self.predict_proba(feature_vector)[0]
        classes = self.pipeline.classes_

        prob_map = {
            self.class_names.get(int(cls_id), str(cls_id)): float(prob)
            for cls_id, prob in zip(classes, probs)
        }

        best_idx = int(np.argmax(probs))
        confidence = float(probs[best_idx])
        best_cls_id = int(classes[best_idx])
        raw_prediction = self.class_names.get(best_cls_id, str(best_cls_id))

        is_uncertain = confidence < self.confidence_threshold
        final_label = "Uncertain" if is_uncertain else raw_prediction

        return TriageResult(
            label=final_label,
            raw_prediction=raw_prediction,
            confidence=confidence,
            probabilities=prob_map,
            is_uncertain=is_uncertain,
        )

    def save(self, output_path: str | Path) -> Path:
        """Serialize classifier state and metadata to a joblib file."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pipeline": self.pipeline,
            "feature_mode": self.feature_mode,
            "confidence_threshold": self.confidence_threshold,
            "class_names": self.class_names,
            "metadata": self.metadata,
        }
        joblib.dump(payload, out)
        return out

    @classmethod
    def load(
        cls,
        model_path: str | Path | None = None,
        repo_id: str | None = None,
        filename: str = "qc_head_brain_crosslab.joblib",
    ) -> OrganoidTriageClassifier:
        """Load a saved triage classifier from local disk or Hugging Face Hub."""
        if model_path is None:
            if repo_id is None:
                raise ValueError("Provide either model_path or Hugging Face repo_id.")
            model_path = hf_hub_download(repo_id=repo_id, filename=filename)

        payload = joblib.load(model_path)
        instance = cls(
            feature_mode=payload["feature_mode"],
            confidence_threshold=payload["confidence_threshold"],
            class_names=payload["class_names"],
        )
        instance.pipeline = payload["pipeline"]
        instance.metadata = payload.get("metadata", {})
        return instance