from __future__ import annotations

from pathlib import Path
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from vidcut_sam.exporters import (
    FrameAnnotation,
    assemble_alpha_video,
    export_alpha_frames,
    export_coco_annotations,
    export_mask_pngs,
    export_trajectory,
    export_yolo_segmentation,
)
from vidcut_sam.segmentation import SegmenterUnavailable, create_segmenter
from vidcut_sam.tracking import detect_drift, propagate_mask_optical_flow
from vidcut_sam.workspace import ProjectStore


class PromptRequest(BaseModel):
    frame_index: int = Field(ge=0)
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    label: str = "target"
    tolerance: int = Field(default=16, ge=0, le=96)


class PropagationRequest(BaseModel):
    start_frame: int = Field(default=0, ge=0)
    end_frame: int | None = Field(default=None, ge=0)


class ExportRequest(BaseModel):
    formats: List[str] = Field(default_factory=lambda: ["alpha_frames", "mask_pngs", "trajectory", "coco", "yolo"])


def create_app(*, workspace_dir: str | Path = "workspace", store: ProjectStore | None = None) -> FastAPI:
    app = FastAPI(title="VidCut-SAM", version="0.1.0")
    store = store or ProjectStore(workspace_dir)
    static_dir = Path(__file__).with_name("static")
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/")
    def editor_shell() -> FileResponse:
        index_path = static_dir / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="editor shell not found")
        return FileResponse(index_path)

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/projects", status_code=status.HTTP_201_CREATED)
    async def create_project(video: UploadFile = File(...)) -> dict[str, object]:
        try:
            content = await video.read()
            metadata = await run_in_threadpool(
                store.create_project,
                filename=video.filename or "source_video",
                content=content,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "project_id": metadata["project_id"],
            "frame_count": metadata["frame_count"],
            "width": metadata["width"],
            "height": metadata["height"],
            "fps": metadata["fps"],
        }

    @app.get("/api/projects/{project_id}/frames/{frame_index}.png")
    def frame_png(project_id: str, frame_index: int) -> FileResponse:
        path = store.project_dir(project_id) / "frames" / f"frame_{frame_index:06d}.png"
        if not path.exists():
            raise HTTPException(status_code=404, detail="frame not found")
        return FileResponse(path, media_type="image/png")

    @app.get("/api/projects/{project_id}/objects/{object_id}/masks/{frame_index}.png")
    def mask_png(project_id: str, object_id: str, frame_index: int) -> FileResponse:
        path = store.project_dir(project_id) / "masks" / object_id / f"frame_{frame_index:06d}.png"
        if not path.exists():
            raise HTTPException(status_code=404, detail="mask not found")
        return FileResponse(path, media_type="image/png")

    @app.post("/api/projects/{project_id}/objects", status_code=status.HTTP_201_CREATED)
    def create_object(project_id: str, request: PromptRequest) -> dict[str, object]:
        try:
            frame = store.load_frame(project_id, request.frame_index)
            mask = create_segmenter(tolerance=request.tolerance).segment(frame, point=(request.x, request.y))
            item = store.create_object(
                project_id,
                label=request.label,
                frame_index=request.frame_index,
                point=(request.x, request.y),
                tolerance=request.tolerance,
                mask=mask,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="project not found") from exc
        except SegmenterUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (IndexError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "object_id": item["object_id"],
            "label": item["label"],
            "frame_index": request.frame_index,
            "mask_area": int(mask.sum()),
        }

    @app.post("/api/projects/{project_id}/objects/{object_id}/propagate")
    def propagate(project_id: str, object_id: str, request: PropagationRequest) -> dict[str, object]:
        try:
            metadata = store.load_metadata(project_id)
            if object_id not in metadata["objects"]:
                raise KeyError(object_id)
            end_frame = request.end_frame if request.end_frame is not None else metadata["frame_count"] - 1
            if request.start_frame > end_frame or end_frame >= metadata["frame_count"]:
                raise ValueError("invalid frame range")

            previous_frame = store.load_frame(project_id, request.start_frame)
            previous_mask = store.load_mask(project_id, object_id, request.start_frame)
            frames = [{"frame_index": request.start_frame, "mask_area": int(previous_mask.sum())}]

            for frame_index in range(request.start_frame + 1, end_frame + 1):
                current_frame = store.load_frame(project_id, frame_index)
                current_mask = propagate_mask_optical_flow(previous_frame, current_frame, previous_mask)
                drift = detect_drift(
                    previous_mask,
                    current_mask,
                    previous_frame=previous_frame,
                    current_frame=current_frame,
                )
                drift_payload = {
                    "iou": drift.iou,
                    "area_ratio": drift.area_ratio,
                    "centroid_shift": drift.centroid_shift,
                    "boundary_ratio": drift.boundary_ratio,
                    "appearance_similarity": drift.appearance_similarity,
                    "has_drift": drift.has_drift,
                    "reasons": list(drift.reasons),
                }
                store.record_mask_frame(project_id, object_id, frame_index, current_mask, {"drift": drift_payload})
                frames.append(
                    {
                        "frame_index": frame_index,
                        "mask_area": int(current_mask.sum()),
                        "drift": drift_payload,
                    }
                )
                previous_frame = current_frame
                previous_mask = current_mask
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="project or object not found") from exc
        except (IndexError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {"project_id": project_id, "object_id": object_id, "frames": frames}

    @app.post("/api/projects/{project_id}/objects/{object_id}/corrections")
    def correct_mask(project_id: str, object_id: str, request: PromptRequest) -> dict[str, object]:
        try:
            metadata = store.load_metadata(project_id)
            if object_id not in metadata["objects"]:
                raise KeyError(object_id)
            frame = store.load_frame(project_id, request.frame_index)
            mask = create_segmenter(tolerance=request.tolerance).segment(frame, point=(request.x, request.y))
            store.record_mask_frame(
                project_id,
                object_id,
                request.frame_index,
                mask,
                {
                    "source": "manual_correction",
                    "correction": {"x": request.x, "y": request.y, "tolerance": request.tolerance},
                },
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="project or object not found") from exc
        except SegmenterUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (IndexError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "project_id": project_id,
            "object_id": object_id,
            "frame_index": request.frame_index,
            "mask_area": int(mask.sum()),
            "source": "manual_correction",
        }

    @app.post("/api/projects/{project_id}/objects/{object_id}/exports")
    def export_object(project_id: str, object_id: str, request: ExportRequest) -> dict[str, object]:
        try:
            metadata = store.load_metadata(project_id)
            item = metadata["objects"][object_id]
            frame_indices = sorted(int(frame_index) for frame_index in item["frames"])
            frames = [store.load_frame(project_id, frame_index) for frame_index in frame_indices]
            masks = [store.load_mask(project_id, object_id, frame_index) for frame_index in frame_indices]
            annotations = [
                FrameAnnotation(
                    frame_index=frame_index,
                    mask=mask,
                    object_id=object_id,
                    category_id=int(item["category_id"]),
                    category_name=item["label"],
                )
                for frame_index, mask in zip(frame_indices, masks)
            ]
            output_dir = store.export_dir(project_id, object_id)
            artifacts: dict[str, object] = {}
            if "alpha_frames" in request.formats:
                alpha_frame_paths = export_alpha_frames(frames, masks, output_dir / "alpha")
                artifacts["alpha_frames"] = [str(path) for path in alpha_frame_paths]
            else:
                alpha_frame_paths = []
            if "alpha_video" in request.formats:
                if not alpha_frame_paths:
                    alpha_frame_paths = export_alpha_frames(frames, masks, output_dir / "alpha")
                artifacts["alpha_video"] = str(
                    assemble_alpha_video(
                        alpha_frame_paths,
                        output_dir / "alpha.webm",
                        fps=float(metadata["fps"] or 30.0),
                    )
                )
            if "mask_pngs" in request.formats:
                artifacts["mask_pngs"] = [str(path) for path in export_mask_pngs(masks, output_dir / "masks")]
            if "trajectory" in request.formats:
                artifacts["trajectory"] = str(export_trajectory(annotations, output_dir / "trajectory.json"))
            if "coco" in request.formats:
                artifacts["coco"] = str(
                    export_coco_annotations(
                        annotations,
                        image_size=(metadata["height"], metadata["width"]),
                        output_path=output_dir / "coco.json",
                    )
                )
            if "yolo" in request.formats:
                paths = export_yolo_segmentation(
                    annotations,
                    image_size=(metadata["height"], metadata["width"]),
                    output_dir=output_dir / "yolo",
                )
                artifacts["yolo_dir"] = str((output_dir / "yolo").resolve())
                artifacts["yolo_files"] = [str(path) for path in paths]
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="project or object not found") from exc
        except (IndexError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {"project_id": project_id, "object_id": object_id, "artifacts": artifacts}

    return app


app = create_app()
