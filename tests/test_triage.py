"""Local smoke test for 3-state triage classifier and joblib serialization."""

import tempfile
from pathlib import Path

import numpy as np

from src.triage import OrganoidTriageClassifier

def main() -> None:
    rng = np.random.default_rng(42)
    x_at_risk = rng.normal(loc=-2.0, scale=0.6, size=(25, 384)).astype(np.float32)
    x_healthy = rng.normal(loc=2.0, scale=0.6, size=(25, 384)).astype(np.float32)
    x_train = np.vstack([x_at_risk, x_healthy])
    y_train = np.array([0] * 25 + [1] * 25)

    clf = OrganoidTriageClassifier(feature_mode="dinov2", confidence_threshold=0.70)
    clf.fit(x_train, y_train, metadata={"source": "synthetic_test"})

    res_healthy = clf.predict_one(np.full(384, 2.0, dtype=np.float32))
    res_uncertain = clf.predict_one(np.zeros(384, dtype=np.float32))

    print(f"Clear healthy sample: {res_healthy}")
    print(f"Ambiguous sample: {res_uncertain}")

    assert res_healthy.label == "Healthy" and not res_healthy.is_uncertain
    assert res_uncertain.label == "Uncertain" and res_uncertain.is_uncertain

    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = clf.save(Path(tmpdir) / "test_head.joblib")
        reloaded = OrganoidTriageClassifier.load(model_path=save_path)
        res_reloaded = reloaded.predict_one(np.full(384, 2.0, dtype=np.float32))
        assert res_reloaded.label == "Healthy"

    print("All triage checks passed!")


if __name__ == "__main__":
    main()