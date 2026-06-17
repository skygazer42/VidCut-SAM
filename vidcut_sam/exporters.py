from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class FrameAnnotation:
    frame_index: int
    mask: np.ndarray
    object_id: str
    category_id: int = 1
    category_name: str = "target"


def export_alpha_frames(
    frames: Sequence[np.ndarray],
    masks: Sequence[np.ndarray],
    output_dir: str | Path,
    *,
    prefix: str = "alpha",
) -> List[Path]:
    if len(frames) != len(masks):
        raise ValueError("frames and masks must have the same length")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    paths: List[Path] = []
    for index, (frame, mask) in enumerate(zip(frames, masks)):
        frame_array = np.asarray(frame, dtype=np.uint8)
        mask_array = np.asarray(mask, dtype=bool)
        if frame_array.ndim != 3 or frame_array.shape[2] != 3:
            raise ValueError("each frame must be an HxWx3 image")
        if frame_array.shape[:2] != mask_array.shape:
            raise ValueError("frame and mask dimensions must match")

        alpha = (mask_array.astype(np.uint8) * 255)[..., None]
        rgba = np.concatenate([frame_array, alpha], axis=2)
        path = destination / f"{prefix}_{index:06d}.png"
        if not cv2.imwrite(str(path), rgba):
            raise OSError(f"failed to write {path}")
        paths.append(path)

    return paths


def export_mask_pngs(
    masks: Sequence[np.ndarray],
    output_dir: str | Path,
    *,
    prefix: str = "mask",
) -> List[Path]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    paths: List[Path] = []
    for index, mask in enumerate(masks):
        mask_array = np.asarray(mask, dtype=bool).astype(np.uint8) * 255
        path = destination / f"{prefix}_{index:06d}.png"
        if not cv2.imwrite(str(path), mask_array):
            raise OSError(f"failed to write {path}")
        paths.append(path)

    return paths


def assemble_alpha_video(
    alpha_frame_paths: Sequence[str | Path],
    output_path: str | Path,
    *,
    fps: float,
) -> Path:
    paths = [Path(path) for path in alpha_frame_paths]
    if not paths:
        raise ValueError("alpha_frame_paths cannot be empty")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    pattern = _sequence_pattern(paths[0])
    command = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-framerate",
        str(fps),
        "-i",
        str(pattern),
        "-c:v",
        "libvpx-vp9",
        "-pix_fmt",
        "yuva420p",
        str(output),
    ]
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "ffmpeg failed to assemble alpha video")
    return output


def export_coco_annotations(
    annotations: Iterable[FrameAnnotation],
    *,
    image_size: Tuple[int, int],
    output_path: str | Path,
) -> Path:
    height, width = image_size
    annotation_list = list(annotations)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    image_ids = {frame_index: idx + 1 for idx, frame_index in enumerate(sorted({item.frame_index for item in annotation_list}))}
    category_names = {
        item.category_id: item.category_name
        for item in sorted(annotation_list, key=lambda value: value.category_id)
    }

    data = {
        "images": [
            {
                "id": image_id,
                "file_name": f"frame_{frame_index:06d}.png",
                "width": width,
                "height": height,
            }
            for frame_index, image_id in image_ids.items()
        ],
        "annotations": [],
        "categories": [
            {"id": category_id, "name": name}
            for category_id, name in category_names.items()
        ],
    }

    for annotation_id, item in enumerate(annotation_list, start=1):
        mask = np.asarray(item.mask, dtype=bool)
        _validate_mask_shape(mask, image_size)
        bbox = _mask_bbox(mask)
        polygon = _mask_polygon(mask)
        data["annotations"].append(
            {
                "id": annotation_id,
                "image_id": image_ids[item.frame_index],
                "category_id": item.category_id,
                "segmentation": [polygon] if polygon else [],
                "bbox": list(bbox),
                "area": int(mask.sum()),
                "iscrowd": 0,
            }
        )

    output.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return output


def export_trajectory(
    annotations: Iterable[FrameAnnotation],
    output_path: str | Path,
) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    records = []
    for item in annotations:
        mask = np.asarray(item.mask, dtype=bool)
        records.append(
            {
                "frame_index": item.frame_index,
                "object_id": item.object_id,
                "centroid": _mask_centroid(mask),
                "area": int(mask.sum()),
                "bbox": list(_mask_bbox(mask)),
            }
        )

    output.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return output


def export_yolo_segmentation(
    annotations: Iterable[FrameAnnotation],
    *,
    image_size: Tuple[int, int],
    output_dir: str | Path,
) -> List[Path]:
    height, width = image_size
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    paths: List[Path] = []
    for item in annotations:
        mask = np.asarray(item.mask, dtype=bool)
        _validate_mask_shape(mask, image_size)
        polygon = _mask_polygon(mask)
        class_id = item.category_id - 1
        normalized = _normalize_polygon(polygon, width=width, height=height)
        line = " ".join([str(class_id), *[f"{value:.6g}" for value in normalized]])
        path = destination / f"frame_{item.frame_index:06d}.txt"
        path.write_text(f"{line}\n", encoding="utf-8")
        paths.append(path)

    return paths


def _validate_mask_shape(mask: np.ndarray, image_size: Tuple[int, int]) -> None:
    if mask.shape != image_size:
        raise ValueError("mask shape must match image_size")


def _mask_bbox(mask: np.ndarray) -> Tuple[int, int, int, int]:
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return 0, 0, 0, 0

    x_min = int(cols.min())
    y_min = int(rows.min())
    x_max = int(cols.max())
    y_max = int(rows.max())
    return x_min, y_min, x_max - x_min + 1, y_max - y_min + 1


def _mask_centroid(mask: np.ndarray) -> List[float] | None:
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return None
    return [float(cols.mean()), float(rows.mean())]


def _mask_polygon(mask: np.ndarray) -> List[int]:
    mask_image = (mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(mask_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
    if contour.shape[0] < 3:
        x, y, width, height = _mask_bbox(mask)
        return [x, y, x + width - 1, y, x + width - 1, y + height - 1, x, y + height - 1]

    start = min(range(contour.shape[0]), key=lambda idx: (int(contour[idx, 1]), int(contour[idx, 0])))
    ordered = np.concatenate([contour[start:], contour[:start]])
    return [int(value) for point in ordered for value in point]


def _normalize_polygon(polygon: Sequence[int], *, width: int, height: int) -> List[float]:
    normalized: List[float] = []
    for index, value in enumerate(polygon):
        divisor = width if index % 2 == 0 else height
        normalized.append(float(value / divisor))
    return normalized


def _sequence_pattern(first_path: Path) -> Path:
    stem = first_path.stem
    if "_" not in stem:
        raise ValueError("alpha frame names must end with a numeric sequence")
    prefix, suffix = stem.rsplit("_", 1)
    if not suffix.isdigit():
        raise ValueError("alpha frame names must end with a numeric sequence")
    return first_path.with_name(f"{prefix}_%0{len(suffix)}d{first_path.suffix}")
