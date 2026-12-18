"""Local SAM ViT-B. A pixel prompt identifies the instance; no class or colour input."""

import hashlib
from pathlib import Path

import cv2
import numpy as np

MODEL = Path.home() / ".cache/amazingpiper-models/sam_vit_b_01ec64.pth"
SHA = "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912"


class Segmenter:
    def __init__(self, path=MODEL):
        import torch
        from segment_anything import SamPredictor, sam_model_registry

        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
                raise ValueError("checkpoint SHA256 mismatch")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        net = sam_model_registry["vit_b"](checkpoint=None)
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.predictor = SamPredictor(net.to(self.device).eval())

    def predict(self, bgr, point, radius=90):
        h, w = bgr.shape[:2]
        points = np.asarray(point, dtype=int).reshape(-1, 2)
        x, y = points.mean(0).astype(int)
        if np.any(points < 0) or np.any(points >= [w, h]):
            raise ValueError("prompt outside image")
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError("prompt outside image")
        x0, y0 = max(0, x - radius), max(0, y - radius)
        crop = bgr[y0 : y + radius, x0 : x + radius]
        local_points = points - [x0, y0]
        if np.any(local_points < 0) or np.any(local_points >= crop.shape[1::-1]):
            raise ValueError("prompt outside crop")
        self.predictor.set_image(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        masks, scores, _ = self.predictor.predict(
            point_coords=local_points,
            point_labels=np.ones(len(points), dtype=np.int32),
            multimask_output=True,
        )
        for i in np.argsort(-scores):
            _, labels = cv2.connectedComponents(masks[i].astype("uint8"))
            objects = labels[local_points[:, 1], local_points[:, 0]]
            obj = objects[0]
            if not obj or not np.all(objects == obj):
                continue
            local = labels == obj
            if local.sum() < 80 or local[[0, -1]].any() or local[:, [0, -1]].any():
                continue
            region = np.zeros((h, w), bool)
            region[y0 : y0 + len(local), x0 : x0 + local.shape[1]] = local
            return region, {
                "checkpoint": MODEL.name,
                "device": self.device,
                "prompt_xy": points[0].tolist()
                if len(points) == 1
                else points.tolist(),
                "sam_score": float(scores[i]),
                "pixels": int(local.sum()),
            }
        raise ValueError("no bounded SAM mask at prompt")
