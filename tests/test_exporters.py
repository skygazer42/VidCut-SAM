import json
import shutil

import cv2
import numpy as np
import pytest

from vidcut_sam.exporters import (
    FrameAnnotation,
    assemble_alpha_video,
    export_alpha_frames,
    export_coco_annotations,
    export_mask_pngs,
    export_trajectory,
    export_yolo_segmentation,
)


def _rectangle_mask() -> np.ndarray:
    mask = np.zeros((8, 10), dtype=bool)
    mask[1:5, 2:6] = True
    return mask


def test_export_alpha_frames_writes_rgba_png_with_mask_alpha(tmp_path):
    frame = np.zeros((8, 10, 3), dtype=np.uint8)
    frame[:, :] = (40, 80, 120)
    mask = _rectangle_mask()

    paths = export_alpha_frames([frame], [mask], tmp_path)

    assert len(paths) == 1
    rgba = cv2.imread(str(paths[0]), cv2.IMREAD_UNCHANGED)
    assert rgba.shape == (8, 10, 4)
    assert rgba[2, 3, 3] == 255
    assert rgba[0, 0, 3] == 0
    assert tuple(rgba[2, 3, :3]) == (40, 80, 120)


def test_export_coco_annotations_writes_bbox_area_and_polygon(tmp_path):
    output_path = tmp_path / "annotations.json"
    annotation = FrameAnnotation(frame_index=0, mask=_rectangle_mask(), object_id="target-1")

    export_coco_annotations([annotation], image_size=(8, 10), output_path=output_path)

    data = json.loads(output_path.read_text())
    assert data["images"] == [{"id": 1, "file_name": "frame_000000.png", "width": 10, "height": 8}]
    assert data["categories"] == [{"id": 1, "name": "target"}]
    assert len(data["annotations"]) == 1
    coco_annotation = data["annotations"][0]
    assert coco_annotation["image_id"] == 1
    assert coco_annotation["category_id"] == 1
    assert coco_annotation["bbox"] == [2, 1, 4, 4]
    assert coco_annotation["area"] == 16
    assert coco_annotation["segmentation"]
    assert len(coco_annotation["segmentation"][0]) >= 8


def test_export_yolo_segmentation_writes_normalized_polygon_txt(tmp_path):
    annotation = FrameAnnotation(frame_index=0, mask=_rectangle_mask(), object_id="target-1")

    paths = export_yolo_segmentation([annotation], image_size=(8, 10), output_dir=tmp_path)

    assert len(paths) == 1
    line = paths[0].read_text().strip()
    parts = line.split()
    assert parts[0] == "0"
    coords = [float(value) for value in parts[1:]]
    assert len(coords) >= 8
    assert all(0.0 <= value <= 1.0 for value in coords)
    assert coords[0] == 0.2
    assert coords[1] == 0.125


def test_export_mask_pngs_and_trajectory_json(tmp_path):
    mask = _rectangle_mask()
    annotation = FrameAnnotation(frame_index=2, mask=mask, object_id="target-1")

    mask_paths = export_mask_pngs([mask], tmp_path / "masks")
    trajectory_path = export_trajectory([annotation], tmp_path / "trajectory.json")

    stored_mask = cv2.imread(str(mask_paths[0]), cv2.IMREAD_GRAYSCALE)
    assert stored_mask[2, 3] == 255
    assert stored_mask[0, 0] == 0

    trajectory = json.loads(trajectory_path.read_text())
    assert trajectory == [
        {
            "frame_index": 2,
            "object_id": "target-1",
            "centroid": [3.5, 2.5],
            "area": 16,
            "bbox": [2, 1, 4, 4],
        }
    ]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is required for alpha video assembly")
def test_assemble_alpha_video_writes_webm_file(tmp_path):
    frame = np.zeros((8, 10, 3), dtype=np.uint8)
    frame[:, :] = (40, 80, 120)
    mask = _rectangle_mask()
    alpha_paths = export_alpha_frames([frame, frame], [mask, mask], tmp_path / "alpha")

    video_path = assemble_alpha_video(alpha_paths, tmp_path / "alpha.webm", fps=5.0)

    assert video_path.exists()
    assert video_path.stat().st_size > 0
