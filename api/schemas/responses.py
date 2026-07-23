from pydantic import BaseModel
from typing import Optional, List

class ImagePredictionResponse(BaseModel):
    """
    Returned by /predict/image
    """
    label: str                    # "FAKE" or "REAL"
    confidence: float             # 0-100
    final_score: float            # 0.0 - 1.0 raw model output
    source: str                   # "image_model"
    input_type: str               # "image"
    processing_time_seconds: float

class VideoPredictionResponse(BaseModel):
    """
    Returned by /predict/video
    """
    label: str                    # "FAKE" or "REAL"
    confidence: float             # 0-100
    final_score: float            # 0.0 - 1.0
    image_model_score: float      # per-frame average
    video_model_score: float      # temporal model score
    per_frame_scores: List[float] # score per analyzed frame
    frames_analyzed: int
    strategy_used: str
    input_type: str               # "video"
    processing_time_seconds: float

class HealthResponse(BaseModel):
    status: str
    image_model_loaded: bool
    video_model_loaded: bool
    version: str

class ErrorResponse(BaseModel):
    error: str
    detail: str