"""
lip_detector.py
---------------
Detects and extracts the lip region from a face image using MediaPipe
Face Mesh (478 landmarks). No C++ compilation needed — installs instantly.

Replaces the original dlib-based detect_lips.py.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

OUTER_LIP = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
             409, 270, 269, 267, 0, 37, 39, 40, 185]
INNER_LIP = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
             415, 310, 311, 312, 13, 82, 81, 80, 191]
ALL_LIP_INDICES = list(set(OUTER_LIP + INNER_LIP))


@dataclass
class LipRegion:
    lip_image: np.ndarray
    mask: np.ndarray
    annotated: np.ndarray
    bbox: tuple


class LipDetector:
    def __init__(self, padding_ratio: float = 0.25) -> None:
        self.padding_ratio = padding_ratio
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
        )

    def extract(self, image) -> Optional[LipRegion]:
        rgb = self._to_rgb(image)
        h, w = rgb.shape[:2]
        results = self._mesh.process(rgb)
        if not results.multi_face_landmarks:
            logger.warning("No face detected.")
            return None
        landmarks = results.multi_face_landmarks[0].landmark
        lip_pts = np.array([
            [int(landmarks[i].x * w), int(landmarks[i].y * h)]
            for i in ALL_LIP_INDICES
        ], dtype=np.int32)
        return self._build(rgb, lip_pts, h, w)

    def _build(self, rgb, lip_pts, h, w):
        x, y, bw, bh = cv2.boundingRect(lip_pts)
        px, py = int(bw * self.padding_ratio), int(bh * self.padding_ratio)
        x1, y1 = max(0, x - px), max(0, y - py)
        x2, y2 = min(w, x + bw + px), min(h, y + bh + py)
        crop = rgb[y1:y2, x1:x2].copy()
        mask = np.zeros(crop.shape[:2], dtype=np.uint8)
        shifted = lip_pts - np.array([x1, y1])
        cv2.fillPoly(mask, [shifted], 255)
        masked = crop.copy()
        masked[mask == 0] = 0
        annotated = rgb.copy()
        cv2.polylines(annotated, [lip_pts], True, (220, 50, 50), 2)
        return LipRegion(lip_image=masked, mask=mask,
                         annotated=annotated, bbox=(x1, y1, x2-x1, y2-y1))

    @staticmethod
    def _to_rgb(image):
        if isinstance(image, Image.Image):
            return np.array(image.convert("RGB"))
        if isinstance(image, np.ndarray):
            if image.ndim == 3 and image.shape[2] == 4:
                return cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
            return image
        return np.array(image)
