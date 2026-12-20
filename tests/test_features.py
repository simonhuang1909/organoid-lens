"""Local CPU smoke test for morphometrics and DINOv2 feature extraction."""

import cv2
import numpy as np

from src.embeddings import DINOv2Extractor
from src.morphometrics import extract_morphometrics, morphometrics_to_vector

def make_synthetic_organoid(size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Create a synthetic brightfield organoid with a darker necrotic-like core."""
    img = np.full((size, size, 3), 210, dtype=np.uint8)
    mask = np.zeros((size, size), dtype=np.uint8)
    center = (size // 2, size // 2)

    # Outer proliferating rim (medium gray) and darker core
    cv2.circle(img, center, 70, (140, 140, 140), -1)
    cv2.circle(img, center, 32, (60, 60, 60), -1)
    cv2.circle(mask, center, 70, 1, -1)
    return img, mask

def main() -> None:
    img, mask = make_synthetic_organoid()

    metrics = extract_morphometrics(img, mask)
    vec = morphometrics_to_vector(metrics)
    print("Morphometrics extracted:")
    for key, val in metrics.items():
        print(f"  {key}: {val:.4f}")

    assert vec.shape == (12,), f"Unexpected morphometric vector shape: {vec.shape}"
    assert metrics["circularity"] > 0.90, "Synthetic circle should have high circularity"
    assert metrics["core_border_ratio"] < 0.85, "Dark core should yield low core_border_ratio"

    extractor = DINOv2Extractor()
    emb, heatmap = extractor.extract(img, return_heatmap=True)
    print(f"\nDINOv2 embedding shape: {emb.shape}, L2 norm: {np.linalg.norm(emb):.4f}")
    print(f"Heatmap shape: {heatmap.shape}, range: [{heatmap.min():.3f}, {heatmap.max():.3f}]")

    assert emb.shape == (384,)
    assert heatmap.shape == (256, 256)
    print("\nAll feature extraction checks passed!")


if __name__ == "__main__":
    main()