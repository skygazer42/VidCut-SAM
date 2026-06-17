import numpy as np
import pytest

from vidcut_sam.segmentation import ColorPromptSegmenter, SegmenterUnavailable, create_segmenter
from vidcut_sam.tracking import detect_drift, mask_iou


def test_point_prompt_segments_connected_target_without_background():
    frame = np.zeros((24, 32, 3), dtype=np.uint8)
    frame[6:18, 8:20] = (18, 180, 90)
    frame[0:5, 0:5] = (18, 180, 90)

    mask = ColorPromptSegmenter(tolerance=8).segment(frame, point=(12, 10))

    assert mask.dtype == np.bool_
    assert mask[10, 12]
    assert mask[7, 9]
    assert not mask[2, 2]
    assert not mask[0, 31]
    assert mask.sum() == 12 * 12


def test_mask_iou_handles_identical_and_non_overlapping_masks():
    first = np.zeros((10, 10), dtype=bool)
    second = np.zeros((10, 10), dtype=bool)
    first[2:6, 2:6] = True
    second[2:6, 2:6] = True

    assert mask_iou(first, second) == 1.0

    second[:] = False
    second[6:9, 6:9] = True

    assert mask_iou(first, second) == 0.0


def test_detect_drift_flags_area_and_centroid_changes():
    previous = np.zeros((40, 40), dtype=bool)
    current = np.zeros((40, 40), dtype=bool)
    previous[5:15, 5:15] = True
    current[20:38, 20:38] = True

    metrics = detect_drift(
        previous,
        current,
        min_iou=0.4,
        max_area_change=1.0,
        max_centroid_shift=8.0,
    )

    assert metrics.iou == 0.0
    assert metrics.area_ratio > 3.0
    assert metrics.centroid_shift > 20.0
    assert metrics.has_drift
    assert "iou" in metrics.reasons
    assert "area" in metrics.reasons
    assert "centroid" in metrics.reasons


def test_create_segmenter_auto_uses_opencv_fallback_without_model_config(monkeypatch):
    monkeypatch.delenv("VIDCUT_SEGMENTER_BACKEND", raising=False)
    monkeypatch.delenv("VIDCUT_SAM2_CHECKPOINT", raising=False)
    monkeypatch.delenv("VIDCUT_ULTRALYTICS_SAM_MODEL", raising=False)

    segmenter = create_segmenter(tolerance=7)

    assert isinstance(segmenter, ColorPromptSegmenter)
    assert segmenter.tolerance == 7


def test_create_segmenter_explicit_sam2_requires_model_configuration(monkeypatch):
    monkeypatch.setenv("VIDCUT_SEGMENTER_BACKEND", "sam2")
    monkeypatch.delenv("VIDCUT_SAM2_CHECKPOINT", raising=False)

    with pytest.raises(SegmenterUnavailable, match="VIDCUT_SAM2_CHECKPOINT"):
        create_segmenter()


def test_detect_drift_flags_appearance_change_with_stable_mask_geometry():
    previous = np.zeros((20, 20), dtype=bool)
    current = np.zeros((20, 20), dtype=bool)
    previous[5:15, 5:15] = True
    current[5:15, 5:15] = True
    previous_frame = np.zeros((20, 20, 3), dtype=np.uint8)
    current_frame = np.zeros((20, 20, 3), dtype=np.uint8)
    previous_frame[previous] = (20, 180, 70)
    current_frame[current] = (190, 30, 40)

    metrics = detect_drift(
        previous,
        current,
        previous_frame=previous_frame,
        current_frame=current_frame,
        min_appearance_similarity=0.8,
    )

    assert metrics.iou == 1.0
    assert metrics.boundary_ratio == 1.0
    assert metrics.appearance_similarity < 0.8
    assert metrics.has_drift
    assert metrics.reasons == ("appearance",)


def test_detect_drift_flags_boundary_change_when_mask_shape_deforms():
    previous = np.zeros((30, 30), dtype=bool)
    current = np.zeros((30, 30), dtype=bool)
    previous[8:22, 8:22] = True
    current[8:22, 8:22] = True
    current[8:22:2, 8:22] = False

    metrics = detect_drift(
        previous,
        current,
        min_iou=0.0,
        max_area_change=2.0,
        max_centroid_shift=30.0,
        max_boundary_change=0.3,
    )

    assert metrics.boundary_ratio > 1.3
    assert metrics.has_drift
    assert metrics.reasons == ("boundary",)
