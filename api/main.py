from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse
from api.routes import image, video
from api.schemas.responses import HealthResponse
from api.dependencies import get_predictor

# ── App Init ───────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: preload models so first request is fast
    print("Loading models on startup...")
    get_predictor()
    print("Models ready")
    yield
    # Shutdown: nothing to clean up

app = FastAPI(
    title="Deepfake Detection API",
    description="""
    Detects deepfakes in images and videos using:
    - MobileNetV2 for spatial artifact detection
    - CNN + BiLSTM for temporal inconsistency detection
    - Confidence-based ensemble combining both models
    """,
    version="1.0.0",
    docs_url="/docs",       # Swagger UI at /docs
    redoc_url="/redoc",     # ReDoc UI at /redoc
    lifespan=lifespan
)

# ── CORS ───────────────────────────────────────────────────────────────────────
# Allows the HTML frontend to call the API from the browser

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten this in production
    allow_methods=["*"],
    allow_headers=["*"]
)

# ── Static Frontend ─────────────────────────────────────────────────────────────
# Serves the HTML/CSS/JS frontend at /app
# Visit http://localhost:8000/app/index.html  to open the UI

app.mount("/app", StaticFiles(directory="frontend", html=True), name="frontend")

# ── Routes ─────────────────────────────────────────────────────────────────────

app.include_router(image.router, tags=["Image Detection"])
app.include_router(video.router, tags=["Video Detection"])

# ── Health Check ───────────────────────────────────────────────────────────────

@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Check if API and models are ready"
)
def health_check():
    try:
        predictor = get_predictor()
        image_loaded = predictor.ensemble.image_model is not None
        video_loaded = predictor.ensemble.video_model is not None
    except Exception:
        image_loaded = False
        video_loaded = False

    return HealthResponse(
        status="ok" if (image_loaded and video_loaded) else "degraded",
        image_model_loaded=image_loaded,
        video_model_loaded=video_loaded,
        version="1.0.0"
    )

@app.get("/", summary="Root — redirects to frontend UI")
def root():
    return RedirectResponse(url="/app/index.html")
