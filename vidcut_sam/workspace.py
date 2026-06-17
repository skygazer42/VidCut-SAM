from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np


class ProjectStore:
    def __init__(self, workspace_dir: str | Path):
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)

    def create_project(self, *, filename: str, content: bytes) -> Dict[str, Any]:
        project_id = uuid.uuid4().hex
        project_dir = self.project_dir(project_id)
        frames_dir = project_dir / "frames"
        project_dir.mkdir(parents=True, exist_ok=False)
        frames_dir.mkdir()

        video_path = project_dir / _safe_filename(filename or "source_video")
        video_path.write_bytes(content)
        frames, fps = _read_video_frames(video_path)
        if not frames:
            raise ValueError("uploaded video does not contain readable frames")

        for frame_index, frame in enumerate(frames):
            np.save(frames_dir / f"frame_{frame_index:06d}.npy", frame)
            cv2.imwrite(str(frames_dir / f"frame_{frame_index:06d}.png"), frame)

        height, width = frames[0].shape[:2]
        metadata = {
            "project_id": project_id,
            "source_name": filename,
            "video_path": str(video_path),
            "frame_count": len(frames),
            "width": width,
            "height": height,
            "fps": fps,
            "objects": {},
        }
        self.save_metadata(project_id, metadata)
        return metadata

    def project_dir(self, project_id: str) -> Path:
        return self.workspace_dir / project_id

    def metadata_path(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "project.json"

    def load_metadata(self, project_id: str) -> Dict[str, Any]:
        path = self.metadata_path(project_id)
        if not path.exists():
            raise KeyError(project_id)
        return json.loads(path.read_text(encoding="utf-8"))

    def save_metadata(self, project_id: str, metadata: Dict[str, Any]) -> None:
        self.metadata_path(project_id).write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    def load_frame(self, project_id: str, frame_index: int) -> np.ndarray:
        path = self.project_dir(project_id) / "frames" / f"frame_{frame_index:06d}.npy"
        if not path.exists():
            raise IndexError(frame_index)
        return np.load(path)

    def load_frames(self, project_id: str) -> List[np.ndarray]:
        metadata = self.load_metadata(project_id)
        return [self.load_frame(project_id, frame_index) for frame_index in range(metadata["frame_count"])]

    def create_object(
        self,
        project_id: str,
        *,
        label: str,
        frame_index: int,
        point: tuple[int, int],
        tolerance: int,
        mask: np.ndarray,
    ) -> Dict[str, Any]:
        metadata = self.load_metadata(project_id)
        object_id = uuid.uuid4().hex
        metadata["objects"][object_id] = {
            "object_id": object_id,
            "label": label,
            "category_id": len(metadata["objects"]) + 1,
            "seed_frame": frame_index,
            "seed_point": list(point),
            "tolerance": tolerance,
            "frames": {},
        }
        self.save_mask(project_id, object_id, frame_index, mask)
        metadata["objects"][object_id]["frames"][str(frame_index)] = {"mask_area": int(mask.sum())}
        self.save_metadata(project_id, metadata)
        return metadata["objects"][object_id]

    def save_mask(self, project_id: str, object_id: str, frame_index: int, mask: np.ndarray) -> Path:
        mask_dir = self.project_dir(project_id) / "masks" / object_id
        mask_dir.mkdir(parents=True, exist_ok=True)
        mask_array = np.asarray(mask, dtype=bool)
        npy_path = mask_dir / f"frame_{frame_index:06d}.npy"
        np.save(npy_path, mask_array)
        cv2.imwrite(str(mask_dir / f"frame_{frame_index:06d}.png"), mask_array.astype(np.uint8) * 255)
        return npy_path

    def load_mask(self, project_id: str, object_id: str, frame_index: int) -> np.ndarray:
        path = self.project_dir(project_id) / "masks" / object_id / f"frame_{frame_index:06d}.npy"
        if not path.exists():
            raise IndexError(frame_index)
        return np.load(path).astype(bool)

    def record_mask_frame(
        self,
        project_id: str,
        object_id: str,
        frame_index: int,
        mask: np.ndarray,
        extra: Dict[str, Any] | None = None,
    ) -> None:
        metadata = self.load_metadata(project_id)
        if object_id not in metadata["objects"]:
            raise KeyError(object_id)
        self.save_mask(project_id, object_id, frame_index, mask)
        frame_data = {"mask_area": int(mask.sum())}
        if extra:
            frame_data.update(extra)
        metadata["objects"][object_id]["frames"][str(frame_index)] = frame_data
        self.save_metadata(project_id, metadata)

    def export_dir(self, project_id: str, object_id: str) -> Path:
        path = self.project_dir(project_id) / "exports" / object_id
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True)
        return path


def _read_video_frames(path: Path) -> tuple[List[np.ndarray], float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return [], 0.0

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frames: List[np.ndarray] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    return frames, fps


def _safe_filename(filename: str) -> str:
    name = Path(filename).name
    return name or "source_video"
