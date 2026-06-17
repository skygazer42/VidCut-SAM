from pathlib import Path

import numpy as np
import pytest

from vidcut_sam.segmentation import UltralyticsSamPromptSegmenter


@pytest.mark.skipif(not Path("sam2.1_t.pt").exists(), reason="local SAM2 tiny weights not present")
def test_ultralytics_sam2_prompt_segmenter_segments_clicked_object():
    frame = np.zeros((128, 128, 3), dtype=np.uint8)
    frame[32:96, 40:104] = (30, 190, 80)
    segmenter = UltralyticsSamPromptSegmenter("sam2.1_t.pt")

    mask = segmenter.segment(frame, (64, 64))

    assert mask.shape == frame.shape[:2]
    assert mask.dtype == np.bool_
    assert mask[64, 64]
    assert mask.sum() > 3000
