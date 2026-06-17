from pathlib import Path
import asyncio
import time

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from vidcut_sam.api import create_app


@pytest.fixture
def anyio_backend():
    return "asyncio"


def _write_sample_video(path: Path) -> None:
    width, height = 32, 24
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        5.0,
        (width, height),
    )
    assert writer.isOpened()
    for frame_index in range(3):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        x0 = 8 + frame_index
        frame[7:17, x0 : x0 + 10] = (30, 190, 80)
        writer.write(frame)
    writer.release()


def test_project_upload_stores_video_metadata(tmp_path):
    video_path = tmp_path / "sample.avi"
    _write_sample_video(video_path)
    client = TestClient(create_app(workspace_dir=tmp_path / "workspace"))

    response = client.post(
        "/api/projects",
        files={"video": ("sample.avi", video_path.read_bytes(), "video/x-msvideo")},
    )

    assert response.status_code == 201
    data = response.json()
    assert data["project_id"]
    assert data["frame_count"] == 3
    assert data["width"] == 32
    assert data["height"] == 24


def test_prompt_propagate_and_export_workflow(tmp_path):
    video_path = tmp_path / "sample.avi"
    _write_sample_video(video_path)
    client = TestClient(create_app(workspace_dir=tmp_path / "workspace"))
    project = client.post(
        "/api/projects",
        files={"video": ("sample.avi", video_path.read_bytes(), "video/x-msvideo")},
    ).json()

    prompt = client.post(
        f"/api/projects/{project['project_id']}/objects",
        json={"frame_index": 0, "x": 12, "y": 11, "label": "vehicle", "tolerance": 18},
    )

    assert prompt.status_code == 201
    target = prompt.json()
    assert target["object_id"]
    assert target["label"] == "vehicle"
    assert target["mask_area"] >= 80

    propagation = client.post(
        f"/api/projects/{project['project_id']}/objects/{target['object_id']}/propagate",
        json={"start_frame": 0, "end_frame": 2},
    )

    assert propagation.status_code == 200
    propagation_data = propagation.json()
    assert [frame["frame_index"] for frame in propagation_data["frames"]] == [0, 1, 2]
    assert all(frame["mask_area"] >= 70 for frame in propagation_data["frames"])
    assert all("drift" in frame for frame in propagation_data["frames"][1:])

    correction = client.post(
        f"/api/projects/{project['project_id']}/objects/{target['object_id']}/corrections",
        json={"frame_index": 1, "x": 13, "y": 11, "tolerance": 48},
    )

    assert correction.status_code == 200
    correction_data = correction.json()
    assert correction_data["frame_index"] == 1
    assert correction_data["source"] == "manual_correction"
    assert correction_data["mask_area"] >= 80

    export = client.post(
        f"/api/projects/{project['project_id']}/objects/{target['object_id']}/exports",
        json={"formats": ["alpha_frames", "alpha_video", "mask_pngs", "trajectory", "coco", "yolo"]},
    )

    assert export.status_code == 200
    artifacts = export.json()["artifacts"]
    assert len(artifacts["alpha_frames"]) == 3
    assert Path(artifacts["alpha_frames"][0]).exists()
    assert Path(artifacts["alpha_video"]).exists()
    assert len(artifacts["mask_pngs"]) == 3
    assert Path(artifacts["mask_pngs"][0]).exists()
    assert Path(artifacts["trajectory"]).exists()
    assert Path(artifacts["coco"]).exists()
    assert Path(artifacts["yolo_dir"]).is_dir()


def test_serves_editor_shell_and_frame_asset(tmp_path):
    video_path = tmp_path / "sample.avi"
    _write_sample_video(video_path)
    client = TestClient(create_app(workspace_dir=tmp_path / "workspace"))
    project = client.post(
        "/api/projects",
        files={"video": ("sample.avi", video_path.read_bytes(), "video/x-msvideo")},
    ).json()

    shell = client.get("/")

    assert shell.status_code == 200
    assert "VidCut-SAM" in shell.text
    assert "/static/app.js" in shell.text

    frame = client.get(f"/api/projects/{project['project_id']}/frames/0.png")

    assert frame.status_code == 200
    assert frame.headers["content-type"] == "image/png"
    assert frame.content.startswith(b"\x89PNG")


@pytest.mark.anyio
async def test_upload_processing_does_not_block_health_endpoint(tmp_path):
    class SlowStore:
        def create_project(self, *, filename: str, content: bytes):
            time.sleep(0.5)
            return {
                "project_id": "slow-project",
                "frame_count": 1,
                "width": 16,
                "height": 16,
                "fps": 5.0,
            }

    app = create_app(workspace_dir=tmp_path / "workspace", store=SlowStore())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        started = time.perf_counter()
        upload = asyncio.create_task(client.post(
            "/api/projects",
            files={"video": ("sample.avi", b"fake video bytes", "video/x-msvideo")},
        ))
        await anyio_sleep(0.05)
        health = await client.get("/api/health")
        elapsed = time.perf_counter() - started
        upload_response = await upload

    assert health.status_code == 200
    assert health.json() == {"status": "ok"}
    assert elapsed < 0.25
    assert upload_response.status_code == 201


async def anyio_sleep(seconds: float) -> None:
    import anyio

    await anyio.sleep(seconds)
