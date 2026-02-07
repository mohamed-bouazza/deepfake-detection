"""
FastAPI Application for Deepfake Detection.

Main entry point for the backend API.
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import logging

from src.core.config import settings
from src.api.v1.upload.router import router as upload_router
from src.api.v1.analysis.router import router as analysis_router

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan handler.

    Startup:
    - Initialize upload directory
    - Pre-load models (optional, can be lazy loaded)

    Shutdown:
    - Cleanup resources
    """
    logger.info("Starting Deepfake Detection API...")

    # Ensure upload directory exists
    settings.get_upload_path()
    settings.get_model_path()

    logger.info(f"Upload directory: {settings.UPLOAD_DIR}")
    logger.info(f"Model directory: {settings.MODEL_DIR}")
    logger.info(f"Device: {settings.DEVICE}")

    yield

    logger.info("Shutting down Deepfake Detection API...")


# Create FastAPI application
app = FastAPI(
    title=settings.API_TITLE,
    version=settings.API_VERSION,
    description="""
    ## Deepfake Detection API

    Detect AI-generated fake images and videos using deep learning.

    ### Features
    - **Image Analysis**: Detect deepfakes in uploaded images
    - **Video Analysis**: Analyze videos frame-by-frame
    - **Visual Explanations**: GradCAM heatmaps showing detection regions

    ### Models
    - EfficientNet-B4 for spatial feature extraction
    - DCT-based frequency analysis
    - Fusion module for combined predictions
    """,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=settings.CORS_ALLOW_CREDENTIALS,
    allow_methods=settings.CORS_ALLOW_METHODS,
    allow_headers=settings.CORS_ALLOW_HEADERS,
)

# Include routers
app.include_router(upload_router, prefix=settings.API_V1_PREFIX)
app.include_router(analysis_router, prefix=settings.API_V1_PREFIX)


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": settings.API_TITLE,
        "version": settings.API_VERSION,
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "version": settings.API_VERSION,
        "device": settings.DEVICE
    }


@app.get("/config")
async def get_config():
    """Get current configuration (non-sensitive)."""
    return {
        "image_size": settings.IMAGE_SIZE,
        "max_image_size_mb": settings.MAX_IMAGE_SIZE / (1024 * 1024),
        "max_video_size_mb": settings.MAX_VIDEO_SIZE / (1024 * 1024),
        "video_sample_frames": settings.VIDEO_SAMPLE_FRAMES,
        "allowed_image_formats": settings.ALLOWED_IMAGE_EXTENSIONS,
        "allowed_video_formats": settings.ALLOWED_VIDEO_EXTENSIONS,
        "device": settings.DEVICE
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG
    )
