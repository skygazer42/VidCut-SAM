# VidCut-SAM

交互式视频分割 / 自动抠像编辑器。

用户上传视频后，在目标上点一下，系统生成首帧 mask，跨帧传播并输出漂移信号，可在关键帧手动修正，最后导出透明背景视频/帧、mask PNG、轨迹、COCO JSON 和 YOLO-seg 标注。

## Current MVP

- Web editor: upload video, inspect frame, click target, create object, correct keyframes, propagate, export
- Backend API: FastAPI project workspace with persisted frames, masks, object metadata and exports
- Prompt segmentation: selectable backend with OpenCV fallback plus optional SAM2 / Ultralytics SAM adapters
- Mask propagation: optical-flow mask warp with IoU, area, centroid, boundary and appearance-similarity drift checks
- Export formats: RGBA alpha PNG frames, alpha WebM video, mask PNGs, trajectory JSON, COCO annotations, YOLO-seg labels

The SAM/SAM2 integration point is isolated in `vidcut_sam.segmentation.create_segmenter`, so model-backed prompt segmentation can be enabled without changing the API or export contracts.

## Segmentation Backends

Default mode is `auto`: use SAM2 when SAM2 env vars are present, use Ultralytics SAM when its model env var is present, otherwise fall back to OpenCV color-connected segmentation.

```bash
# deterministic fallback
export VIDCUT_SEGMENTER_BACKEND=opencv

# SAM2 adapter
export VIDCUT_SEGMENTER_BACKEND=sam2
export VIDCUT_SAM2_CHECKPOINT=/path/to/sam2_checkpoint.pt
export VIDCUT_SAM2_CONFIG=/path/to/sam2_config.yaml
export VIDCUT_SAM_DEVICE=cuda

# Ultralytics SAM/SAM2 adapter
export VIDCUT_SEGMENTER_BACKEND=ultralytics-sam
export VIDCUT_ULTRALYTICS_SAM_MODEL=sam2.1_t.pt
```

If a requested model backend is missing its package or model path, prompt/correction endpoints return HTTP 503 with the missing requirement.

This workspace has been smoke-tested with Ultralytics `sam2.1_t.pt` on a synthetic clicked object. The weight file is ignored by git; if it is absent, Ultralytics can download it when that model name is used.

## Run

```bash
python3 -m pip install -r requirements.txt
uvicorn vidcut_sam.api:app --host 127.0.0.1 --port 7860 --reload
```

Open `http://127.0.0.1:7860`.

## Test

Use `python3 -m pytest` instead of the bare `pytest` launcher in this environment so the repo root is on `sys.path`.

```bash
python3 -m pytest -q
python3 -m compileall vidcut_sam
```

## API Sketch

- `GET /api/health`
- `POST /api/projects` with multipart field `video`
- `GET /api/projects/{project_id}/frames/{frame_index}.png`
- `POST /api/projects/{project_id}/objects`
- `POST /api/projects/{project_id}/objects/{object_id}/propagate`
- `POST /api/projects/{project_id}/objects/{object_id}/corrections`
- `GET /api/projects/{project_id}/objects/{object_id}/masks/{frame_index}.png`
- `POST /api/projects/{project_id}/objects/{object_id}/exports`

Exports are written under `workspace/{project_id}/exports/{object_id}/`.
