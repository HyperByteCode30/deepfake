import os

class Config:
    # model paths
    IMAGE_MODEL_PATH = os.getenv(
        'IMAGE_MODEL_PATH',
        'checkpoints/best_model.keras'
    )
    VIDEO_MODEL_PATH = os.getenv(
        'VIDEO_MODEL_PATH',
        'checkpoints/video/best_model.keras'
    )

    # ensemble
    MODEL_STRATEGY = os.getenv('MODEL_STRATEGY', 'confidence')

    # video processing
    SEQUENCE_LENGTH = int(os.getenv('SEQUENCE_LENGTH', '20'))
    FRAME_INTERVAL = int(os.getenv('FRAME_INTERVAL', '10'))
    MAX_FRAMES = int(os.getenv('MAX_FRAMES', '50'))

    # api
    MAX_IMAGE_SIZE_MB = int(os.getenv('MAX_IMAGE_SIZE_MB', '10'))
    MAX_VIDEO_SIZE_MB = int(os.getenv('MAX_VIDEO_SIZE_MB', '100'))
    API_URL = os.getenv('API_URL', 'http://localhost:8000')

    # logging
    LOG_LEVEL = os.getenv('LOG_LEVEL', 'info')