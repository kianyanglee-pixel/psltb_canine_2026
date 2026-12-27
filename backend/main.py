"""
PSLTB Canine Affective State AI — FastAPI Inference Server (Stage 4 & Onwards Only).
Deployable directly to Render (Docker) or run locally via:
    uvicorn main:app --reload --port 8000
"""
import os
import uuid
import shutil
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get("MODELS_DIR", BASE_DIR / "models"))
OUTPUTS_DIR = Path(os.environ.get("OUTPUTS_DIR", BASE_DIR / "outputs"))
UPLOADS_DIR = Path(os.environ.get("UPLOADS_DIR", BASE_DIR / "uploads"))

for _d in (MODELS_DIR, OUTPUTS_DIR, UPLOADS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

from pipeline.inference import CanineStage4Engine  # noqa: E402

app = FastAPI(
    title="PSLTB Canine Affective State AI API",
    description="Dual-Branch Stage 4 Multi-Dog Video Inference (24-pt Body + 46-pt Face + Action + Clinical Pain + Facial Emotion + Gemini 2.5 Flash)",
    version="1.0.0",
)

# CORS: allow local dev + any Vercel preview/production domain
_cors_env = os.environ.get("ALLOWED_ORIGINS", "*").strip()
allowed_origins = ["*"] if _cors_env == "*" else [o.strip() for o in _cors_env.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")

engine = CanineStage4Engine(models_dir=MODELS_DIR)


@app.get("/")
def root():
    return {
        "service": "PSLTB Canine Affective State AI Backend",
        "stage": "Stage 4 Inference & Deployment",
        "health": "/api/health",
        "analyze": "POST /api/analyze",
    }


@app.get("/api/health")
def health():
    return {
        "ok": True,
        **engine.status,
    }


@app.post("/api/reload-models")
def reload_models():
    engine.reload_models()
    return {"ok": True, **engine.status}


@app.post("/api/live-frame")
async def live_frame(
    file: UploadFile = File(...),
    session_id: str = Form("default"),
    conf: float = Form(0.25),
):
    import cv2
    import numpy as np

    raw_bytes = await file.read()
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(status_code=400, detail="Invalid frame image.")
    return await run_in_threadpool(engine.analyze_live_frame, bgr, session_id, float(conf))


@app.post("/api/analyze")
async def analyze_video(
    file: UploadFile = File(...),
    max_frames: int = Form(300),
    conf: float = Form(0.25),
    min_track_frames: int = Form(4),
    enable_gemini: bool = Form(True),
    gemini_api_key: str = Form(""),
):
    ext = Path(file.filename or "video.mp4").suffix.lower()
    if ext not in {".mp4", ".mov", ".avi", ".mkv", ".webm"}:
        raise HTTPException(status_code=400, detail="Unsupported video format. Please upload .mp4, .mov, .avi, or .webm.")

    job_id = uuid.uuid4().hex[:12]
    upload_path = UPLOADS_DIR / f"{job_id}{ext}"
    job_out_dir = OUTPUTS_DIR / job_id

    try:
        with open(upload_path, "wb") as wf:
            shutil.copyfileobj(file.file, wf)

        result = await run_in_threadpool(
            engine.analyze_video,
            str(upload_path),
            job_out_dir,
            max(30, min(int(max_frames), 600)),
            float(conf),
            max(1, int(min_track_frames)),
            bool(enable_gemini),
            gemini_api_key.strip(),
        )

        # Attach clean relative URLs for frontend streaming
        if result.get("full_video_file"):
            result["full_video_url"] = f"/outputs/{job_id}/{result['full_video_file']}"
        for d in result.get("dogs", []):
            d["live_video_url"] = f"/outputs/{job_id}/{d['live_video_file']}"

        result["job_id"] = job_id
        result["filename"] = file.filename
        return result
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}")
    finally:
        if upload_path.exists():
            try:
                upload_path.unlink()
            except OSError:
                pass
