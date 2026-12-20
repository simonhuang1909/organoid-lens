"""Multi-organ organoid instance segmentation using YOLOv8n-seg."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

@dataclass
class OrganoidInstance:
    """Single segmented organoid with its bounding box, binary mask, and crop."""

    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in original image coords
    confidence: float
    mask: np.ndarray  # Binary uint8 mask (H, W) with values {0, 1}
    crop: np.ndarray  # RGB crop with margin, ready for DINOv2

class OrganoidSegmenter:
    """Wrapper around YOLOv8n-seg for brightfield organoid segmentation."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        repo_id: str | None = None,
        filename: str = "yolov8n_seg_orgline.pt",
        conf_threshold: float = 0.25,
        img_size: int = 640,
        crop_margin: float = 0.12,
    ) -> None:
        if model_path is None:
            if repo_id is None:
                raise ValueError("Provide either model_path or Hugging Face repo_id.")
            model_path = hf_hub_download(repo_id=repo_id, filename=filename)

        self.model = YOLO(str(model_path))
        self.conf_threshold = conf_threshold
        self.img_size = img_size
        self.crop_margin = crop_margin

    def segment(self, image_rgb: np.ndarray) -> list[OrganoidInstance]:
        """Run instance segmentation on an RGB image and return sorted instances."""
        orig_h, orig_w = image_rgb.shape[:2]

        # Ultralytics expects BGR when given a NumPy array
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        results = self.model.predict(
            source=image_bgr,
            imgsz=self.img_size,
            conf=self.conf_threshold,
            retina_masks=True,
            verbose=False,
        )

        result = results[0]
        if result.masks is None or result.boxes is None:
            return []

        raw_masks = result.masks.data.cpu().numpy()
        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()

        instances: list[OrganoidInstance] = []
        for raw_mask, box, conf in zip(raw_masks, boxes, confs):
            # Resize mask back to original image dimensions
            resized_mask = cv2.resize(
                raw_mask, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR
            )
            binary_mask = (resized_mask > 0.5).astype(np.uint8)

            x1, y1, x2, y2 = [int(round(v)) for v in box]
            crop = self._extract_padded_crop(image_rgb, x1, y1, x2, y2)

            instances.append(
                OrganoidInstance(
                    bbox=(x1, y1, x2, y2),
                    confidence=float(conf),
                    mask=binary_mask,
                    crop=crop,
                )
            )

        # Sort by mask area descending (main organoid first)
        instances.sort(key=lambda inst: int(inst.mask.sum()), reverse=True)
        return instances

    def _extract_padded_crop(
        self, image_rgb: np.ndarray, x1: int, y1: int, x2: int, y2: int
    ) -> np.ndarray:
        """Extract a square-ish crop around the organoid without blacking out the background."""
        orig_h, orig_w = image_rgb.shape[:2]
        box_w = x2 - x1
        box_h = y2 - y1
        pad_x = int(round(box_w * self.crop_margin))
        pad_y = int(round(box_h * self.crop_margin))

        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(orig_w, x2 + pad_x)
        cy2 = min(orig_h, y2 + pad_y)
        return image_rgb[cy1:cy2, cx1:cx2].copy()