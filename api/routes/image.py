import time
import numpy as np
import cv2
from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
from api.schemas.responses import ImagePredictionResponse
from api.dependencies import predictor_dependency
from src.models.predictor import DeepfakePredictor

router = APIRouter()

ALLOWED_TYPES = {'image/jpeg', 'image/png', 'image/webp'}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB


@router.post(
    "/predict/image",
    response_model=ImagePredictionResponse,
    summary="Detect deepfake in an image",
    description="""
    Upload a face image (JPG, PNG, WEBP).
    Returns REAL or FAKE with confidence score.
    """
)
async def predict_image(
    file: UploadFile = File(..., description="Face image to analyze"),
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
            detail=f"File too large. Maximum size: 10MB"
        )

    # ── Preprocess ─────────────────────────────────────────────────────

    try:
        # decode bytes → numpy array
        np_arr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(
                status_code=400,
                detail="Could not decode image. File may be corrupted."
            )

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # ── Face detection ─────────────────────────────────────────────
        # CRITICAL: training data was preprocessed with FaceDetector.detect_and_crop().
        # If we skip face detection here the model sees a full-frame 224×224 image
        # instead of a face crop — a completely different feature distribution —
        # causing biased/wrong predictions (everything shows as FAKE).
        face_crop = predictor.ensemble.detector.detect_and_crop(
            img_rgb, target_size=(224, 224)
        )
        if face_crop is not None:
            img_processed = face_crop              # matched to training pipeline ✅
        else:
            # No face found — fall back to a centre-square crop (same as dataset_loader.py)
            h, w = img_rgb.shape[:2]
            crop_size = min(h, w)
            y1 = (h - crop_size) // 2
            x1 = (w - crop_size) // 2
            img_processed = cv2.resize(
                img_rgb[y1:y1+crop_size, x1:x1+crop_size], (224, 224)
            )

        img_normalized = img_processed.astype(np.float32) / 255.0

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Preprocessing failed: {e}")

    # ── Predict ────────────────────────────────────────────────────────

    try:
        start = time.time()
        result = predictor.predict(img_normalized, generate_gradcam=False)
        elapsed = round(time.time() - start, 3)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

    # ── Return ─────────────────────────────────────────────────────────

    return ImagePredictionResponse(
        label=result['label'],
        confidence=result['confidence'],
        final_score=result['final_score'],
        source=result.get('source', 'image_model'),
        input_type='image',
        processing_time_seconds=elapsed
    )