from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

DATA_DIR = Path(os.getenv("DATA_DIR", "/data")).resolve()
JOBS_DIR = DATA_DIR / "jobs"
JOBS_FILE = DATA_DIR / "jobs.json"
WORKER_URL = os.getenv("WORKER_URL", "http://gpu-worker:8001").rstrip("/")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "30")) * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}
LOCK = threading.RLock()

DATA_DIR.mkdir(parents=True, exist_ok=True)
JOBS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Manga Forge API", version="1.0.0")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_jobs() -> dict[str, dict[str, Any]]:
    if not JOBS_FILE.exists():
        return {}
    try:
        return json.loads(JOBS_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


JOBS = load_jobs()


def persist() -> None:
    with LOCK:
        temp = JOBS_FILE.with_suffix(".tmp")
        temp.write_text(json.dumps(JOBS, indent=2), encoding="utf-8")
        temp.replace(JOBS_FILE)


def public_job(job: dict[str, Any]) -> dict[str, Any]:
    result = dict(job)
    for key in ("input_path", "style_path", "output_path"):
        result.pop(key, None)
    if job.get("input_path"):
        result["input_url"] = f"/api/jobs/{job['id']}/files/input"
    if job.get("style_path"):
        result["style_url"] = f"/api/jobs/{job['id']}/files/style"
    if job.get("output_path"):
        result["output_url"] = f"/api/jobs/{job['id']}/files/output"
    return result


async def save_upload(upload: UploadFile, destination: Path) -> None:
    if upload.content_type not in ALLOWED_TYPES:
        raise HTTPException(415, "Only PNG, JPEG, and WebP images are supported")
    content = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image exceeds the configured upload limit")
    destination.write_bytes(content)
    try:
        with Image.open(destination) as image:
            image.verify()
    except Exception as exc:
        destination.unlink(missing_ok=True)
        raise HTTPException(400, "The uploaded file is not a valid image") from exc


def update_job(job_id: str, **values: Any) -> None:
    with LOCK:
        JOBS[job_id].update(values, updated_at=now())
        persist()


def postprocess(source: Path, destination: Path, params: dict[str, Any]) -> None:
    with Image.open(source) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
        image = ImageEnhance.Brightness(image).enhance(params["brightness"])
        image = ImageEnhance.Contrast(image).enhance(params["contrast"])
        image = ImageEnhance.Color(image).enhance(params["saturation"])
        if params["sharpen"] > 0:
            image = image.filter(ImageFilter.UnsharpMask(radius=2, percent=int(params["sharpen"] * 120), threshold=3))
        if params["grayscale"]:
            image = ImageOps.grayscale(image).convert("RGB")
        image.save(destination, "PNG", optimize=True)


def run_job(job_id: str) -> None:
    job = JOBS[job_id]
    params = job["parameters"]
    try:
        update_job(job_id, status="running", progress=8, message="Preparing source image")
        source = Path(job["input_path"])
        generated = source

        if job["pipeline"] == "signature-style":
            update_job(job_id, progress=22, message="Protecting dialogue and rebuilding artwork")
            generated_path = source.parent / "generated.png"
            payload = {
                "mode": "signature-style",
                "input_path": str(source),
                "output_path": str(generated_path),
            }
            with httpx.Client(timeout=1800) as client:
                response = client.post(f"{WORKER_URL}/process", json=payload)
                response.raise_for_status()
            output = source.parent / "result.png"
            generated_path.replace(output)
            update_job(job_id, status="complete", progress=100, message="House-style page ready - dialogue preserved", output_path=str(output))
            return

        if job["pipeline"] in {"neural-style", "stable-diffusion"}:
            update_job(job_id, progress=18, message="Sending job to the GPU engine")
            payload = {
                "mode": job["pipeline"],
                "input_path": str(source),
                "style_path": job.get("style_path"),
                "output_path": str(source.parent / "generated.png"),
                "prompt": params["prompt"],
                "negative_prompt": params["negative_prompt"],
                "strength": params["strength"],
                "guidance": params["guidance"],
                "steps": params["steps"],
                "seed": params["seed"],
                "style_strength": params["style_strength"],
                "iterations": params["iterations"],
            }
            with httpx.Client(timeout=1800) as client:
                response = client.post(f"{WORKER_URL}/process", json=payload)
                response.raise_for_status()
            generated = Path(payload["output_path"])

        update_job(job_id, progress=88, message="Applying finishing adjustments")
        output = source.parent / "result.png"
        postprocess(generated, output, params)
        update_job(job_id, status="complete", progress=100, message="Artwork ready", output_path=str(output))
    except Exception as exc:
        detail = str(exc)
        if isinstance(exc, httpx.HTTPStatusError):
            try:
                detail = exc.response.json().get("detail", detail)
            except Exception:
                pass
        update_job(job_id, status="failed", message=detail[:500], error=detail[:1000])


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "healthy", "service": "manga-forge-api"}


@app.get("/api/capabilities")
def capabilities() -> dict[str, Any]:
    worker: dict[str, Any] = {"status": "offline", "cuda": False}
    try:
        worker = httpx.get(f"{WORKER_URL}/health", timeout=4).json()
    except Exception:
        pass
    return {
        "local": {
            "signature_style": {
                "status": "ready" if worker.get("status") == "healthy" else "offline",
                "label": "Fixed seinen house style",
                "dialogue_protection": "pixel-exact",
            }
        },
        "worker": worker,
    }


@app.post("/api/jobs", status_code=202)
async def create_job(
    image: UploadFile = File(...),
) -> dict[str, Any]:
    job_id = uuid.uuid4().hex
    folder = JOBS_DIR / job_id
    folder.mkdir(parents=True)
    input_path = folder / "input.png"
    await save_upload(image, input_path)
    job = {
        "id": job_id,
        "pipeline": "signature-style",
        "status": "queued",
        "progress": 0,
        "message": "Queued",
        "created_at": now(),
        "updated_at": now(),
        "input_path": str(input_path),
        "style_path": None,
        "output_path": None,
        "parameters": {
            "style": "fixed-seinen-house-style",
            "dialogue_protection": "pixel-exact-composite",
        },
    }
    with LOCK:
        JOBS[job_id] = job
        persist()
    threading.Thread(target=run_job, args=(job_id,), daemon=True).start()
    return public_job(job)


@app.get("/api/jobs")
def list_jobs() -> list[dict[str, Any]]:
    with LOCK:
        ordered = sorted(JOBS.values(), key=lambda item: item["created_at"], reverse=True)
        return [public_job(job) for job in ordered[:30]]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    if job_id not in JOBS:
        raise HTTPException(404, "Job not found")
    return public_job(JOBS[job_id])


@app.get("/api/jobs/{job_id}/files/{kind}")
def get_file(job_id: str, kind: Literal["input", "style", "output"]):
    if job_id not in JOBS:
        raise HTTPException(404, "Job not found")
    path = JOBS[job_id].get(f"{kind}_path")
    if not path or not Path(path).is_file():
        raise HTTPException(404, "File is not available")
    return FileResponse(path, media_type="image/png", filename=f"manga-forge-{kind}-{job_id[:8]}.png")


@app.delete("/api/jobs/{job_id}", status_code=204)
def delete_job(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(404, "Job not found")
    if JOBS[job_id]["status"] == "running":
        raise HTTPException(409, "A running job cannot be deleted")
    folder = JOBS_DIR / job_id
    for file in folder.glob("*"):
        file.unlink(missing_ok=True)
    folder.rmdir()
    with LOCK:
        JOBS.pop(job_id)
        persist()
