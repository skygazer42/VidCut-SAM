from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Protocol, Tuple

import cv2
import numpy as np

Point = Tuple[int, int]


class PromptSegmenter(Protocol):
    def segment(self, frame: np.ndarray, point: Point) -> np.ndarray:
        ...


class SegmenterUnavailable(RuntimeError):
    """Raised when a requested segmentation backend is not configured or installed."""


@dataclass(frozen=True)
class ColorPromptSegmenter:
    """Deterministic point-prompt segmenter used until a SAM/SAM2 backend is wired."""

    tolerance: int = 12

    def segment(self, frame: np.ndarray, point: Point) -> np.ndarray:
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must be an HxWx3 image")

        x, y = point
        height, width = frame.shape[:2]
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError("point must be inside frame bounds")

        working = np.ascontiguousarray(frame.copy())
        flood_mask = np.zeros((height + 2, width + 2), dtype=np.uint8)
        flags = 4 | cv2.FLOODFILL_FIXED_RANGE | (255 << 8)
        diff = (self.tolerance, self.tolerance, self.tolerance)

        cv2.floodFill(
            working,
            flood_mask,
            seedPoint=(x, y),
            newVal=(255, 255, 255),
            loDiff=diff,
            upDiff=diff,
            flags=flags,
        )

        return flood_mask[1:-1, 1:-1].astype(bool)


@dataclass
class Sam2PromptSegmenter:
    checkpoint: str
    config: str
    device: str = "cpu"
    _predictor: object = field(init=False, repr=False)

    def __post_init__(self) -> None:
        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as exc:
            raise SegmenterUnavailable("SAM2 backend requires the `sam2` Python package") from exc

        model = build_sam2(self.config, self.checkpoint, device=self.device)
        self._predictor = SAM2ImagePredictor(model)

    def segment(self, frame: np.ndarray, point: Point) -> np.ndarray:
        _validate_frame_and_point(frame, point)
        x, y = point
        self._predictor.set_image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        masks, scores, _ = self._predictor.predict(
            point_coords=np.array([[x, y]], dtype=np.float32),
            point_labels=np.array([1], dtype=np.int32),
            multimask_output=True,
        )
        if len(masks) == 0:
            return np.zeros(frame.shape[:2], dtype=bool)
        best_index = int(np.argmax(scores))
        return np.asarray(masks[best_index], dtype=bool)


@dataclass
class UltralyticsSamPromptSegmenter:
    model_path: str
    _model: object = field(init=False, repr=False)

    def __post_init__(self) -> None:
        try:
            from ultralytics import SAM
        except ImportError as exc:
            raise SegmenterUnavailable("Ultralytics SAM backend requires the `ultralytics` Python package") from exc
        self._model = SAM(self.model_path)

    def segment(self, frame: np.ndarray, point: Point) -> np.ndarray:
        _validate_frame_and_point(frame, point)
        x, y = point
        results = self._model(frame, points=[[x, y]], labels=[1], verbose=False)
        if not results or results[0].masks is None:
            return np.zeros(frame.shape[:2], dtype=bool)
        masks = results[0].masks.data
        if hasattr(masks, "detach"):
            masks = masks.detach().cpu().numpy()
        masks = np.asarray(masks)
        if masks.ndim == 2:
            return masks.astype(bool)
        return masks[0].astype(bool)


def create_segmenter(
    *,
    backend: str | None = None,
    tolerance: int = 16,
    sam2_checkpoint: str | None = None,
    sam2_config: str | None = None,
    ultralytics_model: str | None = None,
    device: str | None = None,
) -> PromptSegmenter:
    selected = _normalize_backend(backend or os.getenv("VIDCUT_SEGMENTER_BACKEND", "auto"))
    checkpoint = sam2_checkpoint or os.getenv("VIDCUT_SAM2_CHECKPOINT")
    config = sam2_config or os.getenv("VIDCUT_SAM2_CONFIG")
    ultralytics_path = ultralytics_model or os.getenv("VIDCUT_ULTRALYTICS_SAM_MODEL")
    runtime_device = device or os.getenv("VIDCUT_SAM_DEVICE", "cpu")

    if selected == "auto":
        if checkpoint:
            selected = "sam2"
        elif ultralytics_path:
            selected = "ultralytics-sam"
        else:
            selected = "opencv"

    if selected in {"opencv", "color", "cv"}:
        return ColorPromptSegmenter(tolerance=tolerance)

    if selected == "sam2":
        if not checkpoint:
            raise SegmenterUnavailable("SAM2 backend requires VIDCUT_SAM2_CHECKPOINT")
        if not config:
            raise SegmenterUnavailable("SAM2 backend requires VIDCUT_SAM2_CONFIG")
        return Sam2PromptSegmenter(checkpoint=checkpoint, config=config, device=runtime_device)

    if selected in {"ultralytics-sam", "ultralytics", "sam"}:
        if not ultralytics_path:
            raise SegmenterUnavailable("Ultralytics SAM backend requires VIDCUT_ULTRALYTICS_SAM_MODEL")
        return UltralyticsSamPromptSegmenter(model_path=ultralytics_path)

    raise SegmenterUnavailable(f"unknown segmenter backend: {selected}")


def _validate_frame_and_point(frame: np.ndarray, point: Point) -> None:
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame must be an HxWx3 image")
    x, y = point
    height, width = frame.shape[:2]
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError("point must be inside frame bounds")


def _normalize_backend(value: str) -> str:
    return value.strip().lower().replace("_", "-")
