from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from typing import Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class DriftMetrics:
    iou: float
    area_ratio: float
    centroid_shift: float
    boundary_ratio: float
    appearance_similarity: float
    has_drift: bool
    reasons: Tuple[str, ...]


def mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    first_mask = np.asarray(first, dtype=bool)
    second_mask = np.asarray(second, dtype=bool)
    if first_mask.shape != second_mask.shape:
        raise ValueError("masks must have the same shape")

    union = np.logical_or(first_mask, second_mask).sum()
    if union == 0:
        return 1.0

    intersection = np.logical_and(first_mask, second_mask).sum()
    return float(intersection / union)


def detect_drift(
    previous: np.ndarray,
    current: np.ndarray,
    *,
    previous_frame: np.ndarray | None = None,
    current_frame: np.ndarray | None = None,
    min_iou: float = 0.35,
    max_area_change: float = 1.25,
    max_centroid_shift: float = 32.0,
    max_boundary_change: float = 1.0,
    min_appearance_similarity: float = 0.65,
) -> DriftMetrics:
    previous_mask = np.asarray(previous, dtype=bool)
    current_mask = np.asarray(current, dtype=bool)
    if previous_mask.shape != current_mask.shape:
        raise ValueError("masks must have the same shape")

    iou = mask_iou(previous_mask, current_mask)
    previous_area = int(previous_mask.sum())
    current_area = int(current_mask.sum())
    area_ratio = _area_ratio(previous_area, current_area)
    centroid_shift = _centroid_shift(previous_mask, current_mask)
    boundary_ratio = _boundary_ratio(previous_mask, current_mask)
    appearance_similarity = _appearance_similarity(
        previous_frame,
        current_frame,
        previous_mask,
        current_mask,
    )

    reasons = []
    if iou < min_iou:
        reasons.append("iou")
    if abs(current_area - previous_area) / max(previous_area, 1) > max_area_change:
        reasons.append("area")
    if centroid_shift > max_centroid_shift:
        reasons.append("centroid")
    if abs(boundary_ratio - 1.0) > max_boundary_change:
        reasons.append("boundary")
    if appearance_similarity < min_appearance_similarity:
        reasons.append("appearance")

    return DriftMetrics(
        iou=iou,
        area_ratio=area_ratio,
        centroid_shift=centroid_shift,
        boundary_ratio=boundary_ratio,
        appearance_similarity=appearance_similarity,
        has_drift=bool(reasons),
        reasons=tuple(reasons),
    )


def propagate_mask_optical_flow(
    previous_frame: np.ndarray,
    current_frame: np.ndarray,
    previous_mask: np.ndarray,
) -> np.ndarray:
    if previous_frame.shape[:2] != current_frame.shape[:2]:
        raise ValueError("frames must have the same dimensions")

    mask = np.asarray(previous_mask, dtype=bool)
    if previous_frame.shape[:2] != mask.shape:
        raise ValueError("mask dimensions must match frame dimensions")

    previous_gray = cv2.cvtColor(np.asarray(previous_frame, dtype=np.uint8), cv2.COLOR_BGR2GRAY)
    current_gray = cv2.cvtColor(np.asarray(current_frame, dtype=np.uint8), cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(
        previous_gray,
        current_gray,
        None,
        0.5,
        3,
        15,
        3,
        5,
        1.2,
        0,
    )

    rows, cols = np.nonzero(mask)
    propagated = np.zeros_like(mask)
    if rows.size == 0:
        return propagated

    offsets = flow[rows, cols]
    target_cols = np.rint(cols + offsets[:, 0]).astype(int)
    target_rows = np.rint(rows + offsets[:, 1]).astype(int)
    valid = (
        (0 <= target_rows)
        & (target_rows < mask.shape[0])
        & (0 <= target_cols)
        & (target_cols < mask.shape[1])
    )
    propagated[target_rows[valid], target_cols[valid]] = True
    propagated = cv2.morphologyEx(
        propagated.astype(np.uint8),
        cv2.MORPH_CLOSE,
        np.ones((3, 3), dtype=np.uint8),
    ).astype(bool)

    if propagated.sum() < max(1, mask.sum() * 0.5):
        return mask.copy()
    return propagated


def _area_ratio(first_area: int, second_area: int) -> float:
    larger = max(first_area, second_area)
    smaller = min(first_area, second_area)
    if larger == 0:
        return 1.0
    if smaller == 0:
        return float("inf")
    return float(larger / smaller)


def _centroid_shift(first: np.ndarray, second: np.ndarray) -> float:
    first_centroid = _centroid(first)
    second_centroid = _centroid(second)
    if first_centroid is None or second_centroid is None:
        return float("inf") if first_centroid != second_centroid else 0.0

    return float(hypot(first_centroid[0] - second_centroid[0], first_centroid[1] - second_centroid[1]))


def _centroid(mask: np.ndarray) -> Tuple[float, float] | None:
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return None
    return float(cols.mean()), float(rows.mean())


def _boundary_ratio(first: np.ndarray, second: np.ndarray) -> float:
    first_boundary = _boundary_length(first)
    second_boundary = _boundary_length(second)
    larger = max(first_boundary, second_boundary)
    smaller = min(first_boundary, second_boundary)
    if larger == 0:
        return 1.0
    if smaller == 0:
        return float("inf")
    return float(larger / smaller)


def _boundary_length(mask: np.ndarray) -> float:
    mask_image = np.asarray(mask, dtype=np.uint8) * 255
    contours, _ = cv2.findContours(mask_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return float(sum(cv2.arcLength(contour, closed=True) for contour in contours))


def _appearance_similarity(
    previous_frame: np.ndarray | None,
    current_frame: np.ndarray | None,
    previous_mask: np.ndarray,
    current_mask: np.ndarray,
) -> float:
    if previous_frame is None or current_frame is None:
        return 1.0
    if previous_frame.shape[:2] != previous_mask.shape or current_frame.shape[:2] != current_mask.shape:
        raise ValueError("frame and mask dimensions must match")

    previous_embedding = _masked_color_embedding(previous_frame, previous_mask)
    current_embedding = _masked_color_embedding(current_frame, current_mask)
    if previous_embedding is None and current_embedding is None:
        return 1.0
    if previous_embedding is None or current_embedding is None:
        return 0.0

    denominator = float(np.linalg.norm(previous_embedding) * np.linalg.norm(current_embedding))
    if denominator == 0.0:
        return 1.0
    return float(np.dot(previous_embedding, current_embedding) / denominator)


def _masked_color_embedding(frame: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    pixels = np.asarray(frame, dtype=np.uint8)[np.asarray(mask, dtype=bool)]
    if pixels.size == 0:
        return None

    histograms = [
        np.histogram(pixels[:, channel], bins=8, range=(0, 256), density=False)[0].astype(np.float32)
        for channel in range(3)
    ]
    embedding = np.concatenate(histograms)
    total = float(embedding.sum())
    if total == 0.0:
        return embedding
    return embedding / total
