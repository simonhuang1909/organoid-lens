"""Interpretable morphological and intensity biomarkers for brightfield organoids."""

from __future__ import annotations

import cv2
import numpy as np

MORPHOMETRIC_FEATURES: tuple[str, ...] = (
    "area_px",
    "perimeter_px",
    "circularity",
    "solidity",
    "eccentricity",
    "aspect_ratio",
    "mean_intensity",
    "std_intensity",
    "core_intensity",
    "border_intensity",
    "core_border_ratio",
    "internal_texture_grad",
)

def extract_morphometrics(
    image_rgb: np.ndarray, binary_mask: np.ndarray
) -> dict[str, float]:
    """Compute shape, opacity, and texture features for a single organoid mask."""
    mask = (binary_mask > 0).astype(np.uint8)
    area = float(mask.sum())

    if area < 10.0:
        return {name: 0.0 for name in MORPHOMETRIC_FEATURES}
    
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # Extract external contour (largest connected component)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return {name: 0.0 for name in MORPHOMETRIC_FEATURES}
    
    contour = max(contours, key=cv2.contourArea)
    perimeter = float(cv2.arcLength(contour, closed=True))

    # Circularity: 1.0 = perfect circle, lower = irregular or budding shape
    circularity = (
        min((4.0 * np.pi * area) / (perimeter * perimeter), 1.0)
        if perimeter > 0.0
        else 0.0
    )

    # Solidity: ratio of area to convex hull area (drops when organoid buds)
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    solidity = min(area / hull_area, 1.0) if hull_area > 0.0 else 0.0

    # Ellipse fit for elongation and eccentricity
    eccentricity = 0.0
    aspect_ratio = 1.0
    if len(contour) >= 5:
        (_, _), (axis1, axis2), _ = cv2.fitEllipse(contour)
        major = max(axis1, axis2)
        minor = min(axis1, axis2)
        if major > 0.0:
            ratio = min(minor / major, 1.0)
            eccentricity = float(np.sqrt(max(0.0, 1.0 - ratio * ratio)))
            aspect_ratio = float(major / max(minor, 1e-6))
    
    # Global grayscale intensity inside the organoid
    organoid_pixels = gray[mask > 0]
    mean_intensity = float(organoid_pixels.mean())
    std_intensity = float(organoid_pixels.std())

    # Core vs border opacity using Euclidean distance transform
    dist_map = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    max_dist = float(dist_map.max())
    if max_dist > 0.0:
        core_mask = (dist_map >= 0.5 * max_dist) & (mask > 0)
        border_mask = (dist_map < 0.5 * max_dist) & (mask > 0)
        core_intensity = float(gray[core_mask].mean()) if np.any(core_mask) else mean_intensity
        border_intensity = (
            float(gray[border_mask].mean()) if np.any(border_mask) else mean_intensity
        )
    else:
        core_intensity = mean_intensity
        border_intensity = mean_intensity
    
    # Lower ratio indicates a darker core relative to the outer rim (potential necrosis)
    core_border_ratio = float(core_intensity / max(border_intensity, 1.0))

    # Internal texture roughness via Sobel gradient magnitude inside the mask
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(grad_x * grad_x + grad_y * grad_y)
    internal_texture_grad = float(grad_mag[mask > 0].mean())

    return {
        "area_px": area,
        "perimeter_px": perimeter,
        "circularity": float(circularity),
        "solidity": float(solidity),
        "eccentricity": eccentricity,
        "aspect_ratio": aspect_ratio,
        "mean_intensity": mean_intensity,
        "std_intensity": std_intensity,
        "core_intensity": core_intensity,
        "border_intensity": border_intensity,
        "core_border_ratio": core_border_ratio,
        "internal_texture_grad": internal_texture_grad,
    }

def morphometrics_to_vector(metrics: dict[str, float]) -> np.ndarray:
    """Convert a morphometrics dict into an ordered 1D float32 feature vector."""
    return np.array([metrics[name] for name in MORPHOMETRIC_FEATURES], dtype=np.float32)