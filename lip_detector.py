from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

logger = logging.getLogger(__name__)

OUTER_LIP = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 409, 270, 269, 267, 0, 37, 39, 40, 185
]

INNER_LIP = [
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324,
    308, 415, 310, 311, 312, 13, 82, 81, 80, 191
]

ALL_LIP_INDICES = sorted(set(OUTER_LIP + INNER_LIP))

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent / "face_landmarker.task"
)


@dataclass
class LipRegion:
    lip_image: np.ndarray
    mask: np.ndarray
    annotated: np.ndarray
    bbox: tuple


class LipDetector:
    def __init__(
        self,
        padding_ratio: float = 0.25,
        model_path: str | Path = DEFAULT_MODEL_PATH,
    ) -> None:
        self.padding_ratio = padding_ratio

        model_path = Path(model_path)

        if not model_path.exists():
            raise FileNotFoundError(
                f"Face Landmarker model not found: {model_path}\n"
                "Download face_landmarker.task and place it next to this file."
            )

        base_options = python.BaseOptions(
            model_asset_path=str(model_path)
        )

        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )

        self._landmarker = vision.FaceLandmarker.create_from_options(
            options
        )

    def extract(self, image) -> Optional[LipRegion]:
        rgb = self._to_rgb(image)

        h, w = rgb.shape[:2]

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb,
        )

        results = self._landmarker.detect(mp_image)

        if not results.face_landmarks:
            logger.warning("No face detected.")
            return None

        landmarks = results.face_landmarks[0]

        lip_pts = np.array(
            [
                [
                    int(landmarks[i].x * w),
                    int(landmarks[i].y * h),
                ]
                for i in ALL_LIP_INDICES
            ],
            dtype=np.int32,
        )

        return self._build(rgb, lip_pts, h, w)

    def _build(
        self,
        rgb: np.ndarray,
        lip_pts: np.ndarray,
        h: int,
        w: int,
    ) -> LipRegion:
        x, y, bw, bh = cv2.boundingRect(lip_pts)

        px = int(bw * self.padding_ratio)
        py = int(bh * self.padding_ratio)

        x1 = max(0, x - px)
        y1 = max(0, y - py)

        x2 = min(w, x + bw + px)
        y2 = min(h, y + bh + py)

        crop = rgb[y1:y2, x1:x2].copy()

        mask = np.zeros(
            crop.shape[:2],
            dtype=np.uint8,
        )

        shifted = lip_pts - np.array([x1, y1])

        cv2.fillPoly(
            mask,
            [shifted],
            255,
        )

        masked = crop.copy()
        masked[mask == 0] = 0

        annotated = rgb.copy()

        cv2.polylines(
            annotated,
            [lip_pts],
            True,
            (220, 50, 50),
            2,
        )

        return LipRegion(
            lip_image=masked,
            mask=mask,
            annotated=annotated,
            bbox=(x1, y1, x2 - x1, y2 - y1),
        )

    @staticmethod
    def _to_rgb(image) -> np.ndarray:
        if isinstance(image, Image.Image):
            return np.array(image.convert("RGB"))

        if isinstance(image, np.ndarray):
            if image.ndim == 3 and image.shape[2] == 4:
                return cv2.cvtColor(
                    image,
                    cv2.COLOR_RGBA2RGB,
                )

            if image.ndim == 3 and image.shape[2] == 3:
                return image

            return np.array(image)

        return np.array(image)

    def close(self) -> None:
        if hasattr(self, "_landmarker"):
            self._landmarker.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
