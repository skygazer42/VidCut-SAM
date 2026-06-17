# VidCut-SAM MVP Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a usable interactive video segmentation and matting editor where a user clicks a target, propagates masks across frames, reviews drift, corrects keyframes, and exports alpha media plus COCO/YOLO-seg annotations.

**Architecture:** Start with a local FastAPI app and static browser UI backed by a testable Python core. The core exposes pluggable segmentation, propagation, drift analysis, correction, and export services; the first implementation uses OpenCV-based prompt segmentation and optical-flow propagation as a deterministic fallback, with optional SAM2 and Ultralytics SAM adapters selected through environment variables.

**Tech Stack:** Python 3.10, NumPy, OpenCV, FastAPI, Uvicorn, pytest, static HTML/CSS/JavaScript, ffmpeg for optional alpha-video assembly.

---

### Task 1: Core Segmentation And Drift Primitives

**Files:**
- Create: `vidcut_sam/__init__.py`
- Create: `vidcut_sam/models.py`
- Create: `vidcut_sam/segmentation.py`
- Create: `vidcut_sam/tracking.py`
- Test: `tests/test_segmentation_tracking.py`

**Step 1: Write failing tests**

Write tests for:
- point-prompt segmentation returns a mask covering the clicked color-connected object, not the background
- mask IoU equals `1.0` for identical masks and `0.0` for non-overlapping masks
- drift metrics flag large area changes and large centroid jumps

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_segmentation_tracking.py -q`
Expected: import or missing-function failures.

**Step 3: Implement minimal code**

Create typed dataclasses for prompts and drift metrics. Implement a `ColorPromptSegmenter` using OpenCV flood fill around the clicked pixel with configurable tolerance, optional SAM2 / Ultralytics SAM segmenter adapters, plus `mask_iou()` and `detect_drift()` with IoU, area, centroid, boundary and appearance-similarity checks.

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_segmentation_tracking.py -q`
Expected: all tests pass.

### Task 2: Export Pipeline

**Files:**
- Create: `vidcut_sam/exporters.py`
- Test: `tests/test_exporters.py`

**Step 1: Write failing tests**

Write tests for:
- alpha-frame export writes RGBA PNGs whose alpha channel matches the mask
- COCO export creates one image, one annotation, bbox, area, and segmentation polygon
- YOLO-seg export creates normalized class and polygon coordinates

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_exporters.py -q`
Expected: import or missing-function failures.

**Step 3: Implement minimal code**

Implement mask PNG, RGBA frame PNG, COCO JSON, and YOLO-seg TXT exporters. Use OpenCV contours for polygons and keep video assembly optional through a helper that shells out to ffmpeg when called by the API.

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_exporters.py -q`
Expected: all tests pass.

### Task 3: Project Store And API

**Files:**
- Create: `vidcut_sam/workspace.py`
- Create: `vidcut_sam/api.py`
- Test: `tests/test_api.py`

**Step 1: Write failing tests**

Write tests for:
- project creation stores uploaded video metadata
- prompt endpoint creates an object and first-frame mask
- propagation endpoint stores masks and drift metrics
- export endpoint writes requested artifacts

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_api.py -q`
Expected: import or missing-route failures.

**Step 3: Implement minimal code**

Use an on-disk `workspace/` directory with project metadata JSON, uploaded videos, extracted preview frames, masks, and export folders. API routes should return stable IDs and artifact paths.

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_api.py -q`
Expected: all tests pass.

### Task 4: Static Web Editor

**Files:**
- Create: `vidcut_sam/static/index.html`
- Create: `vidcut_sam/static/styles.css`
- Create: `vidcut_sam/static/app.js`
- Modify: `vidcut_sam/api.py`

**Step 1: Write smoke test**

Extend `tests/test_api.py` to assert `GET /` serves the editor shell and required static assets.

**Step 2: Run smoke test to verify it fails**

Run: `pytest tests/test_api.py::test_serves_editor_shell -q`
Expected: route or asset failure.

**Step 3: Implement UI**

Build the first-screen editor, not a landing page: upload rail, video/canvas inspection area, mask overlay, timeline strip, object list, correction controls, drift warnings, and export actions.

**Step 4: Run smoke test to verify it passes**

Run: `pytest tests/test_api.py::test_serves_editor_shell -q`
Expected: pass.

### Task 5: End-To-End Verification

**Files:**
- Modify: `README.md`

**Step 1: Document run flow**

Document setup, `uvicorn vidcut_sam.api:app --reload`, prompt/correction/export workflow, and the SAM/SAM2 adapter boundary.

**Step 2: Run full verification**

Run:
- `pytest -q`
- `python -m compileall vidcut_sam`
- start `uvicorn vidcut_sam.api:app --host 127.0.0.1 --port 7860`
- request `GET /api/health`

Expected: tests pass, package compiles, and health endpoint returns `{"status":"ok"}`.

**Step 3: Commit**

Commit only after the full verification output is clean.
