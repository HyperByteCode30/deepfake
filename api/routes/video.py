import time
import os
import tempfile
from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, Query
from api.schemas.responses import VideoPredictionResponse
from api.dependencies import predictor_dependency
from src.models.predictor import DeepfakePredictor

router = APIRouter()

ALLOWED_TYPES = {'video/mp4', 'video/avi', 'video/quicktime'}
MAX_FILE_SIZE = 100 * 1024 * 1024  # 100MB


@router.post(
    "/predict/video",
    response_model=VideoPredictionResponse,
    summary="Detect deepfake in a video",
    description="""
    Upload a video file (MP4, AVI, MOV).
    Analyzes frames temporally using CNN + BiLSTM.
    Returns per-frame scores and final verdict.
    """
)
async def predict_video(
    file: UploadFile = File(..., description="Video to analyze"),
    strategy: str = Query(
        default='confidence',
        enum=['confidence', 'weighted', 'average'],
        description="How to combine image and video model scores"
    ),
    predictor: DeepfakePredictor = Depends(predictor_dependency)
):
    # ── Validation ─────────────────────────────────────────────────────

    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {file.content_type}. "
                   f"Allowed: {ALLOWED_TYPES}"
        )

    contents = await file.read()

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail="File too large. Maximum size: 100MB"
        )

    # ── Save to temp file ──────────────────────────────────────────────
    # cv2 and our FrameExtractor need a file path, not bytes
    # so we write to a temp file, process, then delete it

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            delete=False, suffix='.mp4'
        ) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        # ── Predict ────────────────────────────────────────────────────

        # update strategy if user specified one
        predictor.ensemble.strategy = strategy

        start = time.time()
        result = predictor.predict(tmp_path)
        elapsed = round(time.time() - start, 3)

    except ValueError as e:
        # raised by ensemble when not enough faces detected
        raise HTTPException(status_code=422, detail=str(e))

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

    finally:
        # always clean up temp file even if prediction failed
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    # ── Return ─────────────────────────────────────────────────────────

    return VideoPredictionResponse(
        label=result['label'],
        confidence=result['confidence'],
        final_score=result['final_score'],
        image_model_score=result['image_model_score'],
        video_model_score=result['video_model_score'],
        per_frame_scores=result['per_frame_scores'],
        frames_analyzed=result['frames_analyzed'],
        strategy_used=result['strategy_used'],
        input_type='video',
        processing_time_seconds=elapsed
    )