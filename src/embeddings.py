"""Frozen DINOv2-small feature extractor and spatial relevance heatmap generator."""

from __future__ import annotations

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

class DINOv2Extractor:
    """Extract normalized DINOv2-small embeddings and patch-level relevance maps."""

    def __init__(
        self,
        backbone: str = "vit_small_patch14_dinov2.lvd142m",
        img_size: int = 224,
        device: str | None = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.img_size = img_size

        self.model = timm.create_model(
            backbone,
            pretrained=True,
            num_classes=0,
            dynamic_img_size=True,
        ).to(self.device)
        self.model.eval()
    
        # Freeze all backbone weights
        for param in self.model.parameters():
            param.requires_grad = False
        
        self.num_prefix_tokens = getattr(self.model, "num_prefix_tokens", 1)
        self.patch_size = self.model.patch_embed.patch_size[0]
        self.grid_size = img_size // self.patch_size

        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    
    def _preprocess(self, crop_rgb: np.ndarray) -> torch.Tensor:
        """Convert an RGB NumPy crop into a normalized batch tensor."""
        pil_img = Image.fromarray(crop_rgb)
        return self.transform(pil_img).unsqueeze(0).to(self.device)
    
    @torch.inference_mode()
    def extract(
        self, crop_rgb: np.ndarray, return_heatmap: bool = False
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Extract an L2-normalized 384-d embedding and optional spatial heatmap."""
        tensor = self._preprocess(crop_rgb)
        tokens = self.model.forward_features(tensor) # (1, prefix + N_patches, D)

        cls_tokens = tokens[:, 0, :]
        cls_norm = F.normalize(cls_tokens, dim=-1)
        embedding = cls_norm.squeeze(0).cpu().numpy().astype(np.float32)

        if not return_heatmap:
            return embedding
        
        # Compute cosine similarity between CLS token and each spatial patch token
        patch_tokens = tokens[:, self.num_prefix_tokens:, :]
        patch_norm = F.normalize(patch_tokens, dim=-1)
        sim = torch.bmm(patch_norm, cls_norm.unsqueeze(-1)).squeeze(0).squeeze(-1)

        # Keep positive alignment and normalize to [0, 1]
        sim_map = F.relu(sim).reshape(self.grid_size, self.grid_size).cpu().numpy()
        sim_min, sim_max = float(sim_map.min()), float(sim_map.max())
        if sim_max - sim_min > 1e-6:
            sim_map = (sim_map - sim_min) / (sim_max - sim_min)
        else:
            sim_map = np.zeros_like(sim_map, dtype=np.float32)
        
        crop_h, crop_w = crop_rgb.shape[:2]
        heatmap = cv2.resize(sim_map, (crop_w, crop_h), interpolation=cv2.INTER_CUBIC)
        heatmap = np.clip(heatmap, 0.0, 1.0).astype(np.float32)

        return embedding, heatmap
    
    @torch.inference_mode()
    def extract_batch(self, crops_rgb: list[np.ndarray], batch_size: int = 32) -> np.ndarray:
        """Extract L2-normalized embeddings for a list of RGB crops."""
        if not crops_rgb:
            return np.empty((0, self.model.num_features), dtype=np.float32)
        
        all_embeddings: list[np.ndarray] = []
        for start in range(0, len(crops_rgb), batch_size):
            batch_crops = crops_rgb[start: start + batch_size]
            batch_tensor = torch.cat([self._preprocess(c) for c in batch_crops], dim=0)
            tokens = self.model.forward_features(batch_tensor)
            cls_norm = F.normalize(tokens[:, 0, :], dim=-1)
            all_embeddings.append(cls_norm.cpu().numpy().astype(np.float32))
        
        return np.vstack(all_embeddings)


