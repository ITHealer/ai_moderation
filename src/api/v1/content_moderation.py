import os
import tempfile
from contextlib import asynccontextmanager
from typing import Optional
from io import BytesIO

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import JSONResponse
from openai import OpenAI
from PIL import Image

from src.utils.config import get_settings
from src.schemas.models import (
    TextModerationRequest,
    TextModerationResponse,
    ImageModerationResponse,
    KeyframeMethod,
    JobSubmitResponse,
    JobStatusResponse,
    QueueStatsResponse,
    JobProgressResponse
)
from src.services.text_moderation import TextModerationService
from src.services.image_moderation import ImageModerationService
from src.services.asr_service import ASRService
from src.services.video_moderation import VideoModerationService
from src.services.batch_processor import ImageBatchProcessor
from src.core.job_manager import job_manager, JobStatus
from src.core.queue_system import queue_system, Task, TaskType
from src.core.workers import WorkerPool
from src.utils.utils import (
    suppress_warnings,
    base64_to_image,
    download_image_from_url,
    validate_image
)
from src.services.decision_engine import ModerationDecisionEngine

# ============================================================================
# WEBHOOK ROUTER IMPORT
# ============================================================================
try:
    from src.api.v1.webhook_ingest import router as webhook_router
    WEBHOOK_AVAILABLE = True
except ImportError as e:
    WEBHOOK_AVAILABLE = False
    print(f"⚠️  Webhook router not available: {e}")


# Global service instances
text_service: TextModerationService = None
image_service: ImageModerationService = None
video_service: VideoModerationService = None
batch_processor: ImageBatchProcessor = None
worker_pool: WorkerPool = None
decision_engine: ModerationDecisionEngine = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cleanup services"""
    global text_service, image_service, video_service, batch_processor, worker_pool, decision_engine
    
    settings = get_settings()
    suppress_warnings()
    
    # Startup logs
    print("\n" + "="*70)
    print(f"🚀 {settings.app_name} v{settings.app_version}")
    print("="*70)
    
    # Check RAG dependencies
    rag_available = False
    try:
        import faiss
        from sentence_transformers import SentenceTransformer
        rag_available = True
        print("✅ RAG dependencies available")
    except ImportError as e:
        print(f"⚠️  RAG dependencies missing: {e}")
        print("   Install with: pip install faiss-cpu sentence-transformers")
        if settings.enable_policy_check_default:
            print("   ⚠️  Policy check is ENABLED but dependencies missing!")
    
    # Configuration logs
    print(f"📋 Configuration:")
    print(f"   Ollama Endpoint: {settings.ollama_base_url}")
    print(f"   Text Model: {settings.ollama_text_model}")
    print(f"   VLM Model: {settings.ollama_vlm_model}")
    print(f"   Device: {settings.device}")
    
    # NEW: Redis config
    print(f"\n🔄 Queue System:")
    print(f"   Redis URL: {settings.redis_url_moderation}")
    print(f"   Webhook: {'ENABLED' if WEBHOOK_AVAILABLE else 'DISABLED'}")
    
    print(f"\n⚖️  Threshold Settings:")
    print(f"   Violence/Threats: {settings.threshold_violence_threats:.0%}")
    # print(f"   Sexual Explicit: {settings.threshold_sexual_explicit:.0%}")
    print(f"   Dangerous: {settings.threshold_dangerous:.0%}")
    print(f"   Criminal: {settings.threshold_criminal:.0%}")
    print(f"   Gore: {settings.threshold_gore:.0%}")
    print(f"   Offensive_Language: {settings.threshold_Offensive_Language:.0%}")
    print(f"   Self Harm: {settings.threshold_self_harm:.0%}")
    print(f"\n📋 Policy Check:")
    print(f"   Default Enabled: {settings.enable_policy_check_default}")
    print(f"   RAG Available: {rag_available}")
    if settings.enable_policy_check_default and rag_available:
        print(f"   Policy File: {settings.policy_file_path}")
        print(f"   RAG Model: {settings.rag_embedding_model}")
    print("="*70)
    
    # Initialize Ollama client
    ollama_base_url = settings.ollama_base_url    
    ollama_client = OpenAI(base_url=ollama_base_url, api_key=settings.ollama_api_key)
    
    # Initialize services
    text_service = TextModerationService(ollama_client, settings.ollama_text_model)
    image_service = ImageModerationService(ollama_client, settings.ollama_vlm_model)
    asr_service = ASRService(settings.whisper_model_id, settings.device)
    video_service = VideoModerationService(
        text_service,
        image_service,
        asr_service,
        enable_final_validation=settings.enable_video_final_validation  
    )
    decision_engine = ModerationDecisionEngine()
    
    # Initialize batch processor
    batch_processor = ImageBatchProcessor(
        image_service=image_service,
        job_manager=job_manager,
        batch_size=8,
        batch_timeout=2.0
    )
    batch_processor.start()
    
    # Initialize and start worker pool (INTERNAL QUEUE)
    worker_pool = WorkerPool(
        queue_system=queue_system,
        job_manager=job_manager,
        text_service=text_service,
        image_service=image_service,
        video_service=video_service,
        num_text_workers=settings.num_text_workers,
        num_image_workers=settings.num_image_workers,
        num_video_workers=settings.num_video_workers     
    )
    worker_pool.start_all()
    
    print("="*70)
    print("✨ All services initialized successfully!")
    print("="*70 + "\n")
    
    yield
    
    # Cleanup
    print("\n🔴 Shutting down services...")
    batch_processor.stop()
    worker_pool.stop_all()


# Create FastAPI app
settings = get_settings()
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Content moderation API with async job processing and webhook support",
    lifespan=lifespan
)


# ============================================================================
# INCLUDE WEBHOOK ROUTER
# ============================================================================
if WEBHOOK_AVAILABLE:
    app.include_router(webhook_router, tags=["Webhook"])
    print("✅ Webhook router registered at startup")


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "status": "operational",
        "features": [
            "async_job_processing",
            "batch_image_moderation",
            "keyframe_detection",
            "queue_system",
            "webhook_ingestion" if WEBHOOK_AVAILABLE else None
        ]
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "services": {
            "text_moderation": text_service is not None,
            "image_moderation": image_service is not None,
            "video_moderation": video_service is not None,
            "batch_processor": batch_processor is not None,
            "worker_pool": worker_pool is not None,
            "webhook": WEBHOOK_AVAILABLE
        }
    }


@app.get("/stats")
async def get_stats():
    """Get queue statistics"""
    stats = queue_system.get_stats()
    return QueueStatsResponse(**stats)

# ============================================================================
# SYNC ENDPOINTS
# ============================================================================

@app.post("/api/v1/moderate/text", response_model=TextModerationResponse)
async def moderate_text(
    text: str = Form(..., description="Text content to moderate"),
    enable_policy_check: bool = Form(
        default=None,
        description="Enable RAG policy checking (overrides global setting)"
    )
):
    """Moderate text content with threshold-based decision"""
    try:
        result = text_service.moderate(text, enable_policy_check=enable_policy_check)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/moderate/image", response_model=ImageModerationResponse)
async def moderate_image(
    file: Optional[UploadFile] = File(None, description="Image file to moderate"),
    image_url: Optional[str] = Form(None, description="URL to image"),
    image_base64: Optional[str] = Form(None, description="Base64-encoded image"),
    enable_policy_check: bool = Form(
        default=None,
        description="Enable RAG policy checking (overrides global setting)"
    )
):
    """Moderate image content with threshold-based decision"""
    try:
        # Get image from source
        if file:
            image_data = await file.read()
            image = Image.open(BytesIO(image_data))
        elif image_url:
            image = download_image_from_url(image_url)
        elif image_base64:
            image = base64_to_image(image_base64)
        else:
            raise HTTPException(status_code=400, detail="No image provided")
        
        # Validate and moderate
        validate_image(image)
        result = image_service.moderate(image, enable_policy_check=enable_policy_check)
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# ASYNC ENDPOINTS
# ============================================================================

@app.post("/api/v1/jobs/moderate/text", response_model=JobSubmitResponse)
async def moderate_text_async(request: TextModerationRequest):
    """Submit text moderation job (async)"""
    try:
        job_id = job_manager.create_job("text", metadata={"text_length": len(request.text)})
        
        task = Task(
            job_id=job_id,
            task_type=TaskType.TEXT,
            data=request.text,
            priority=1
        )
        
        if not queue_system.submit_task(task):
            raise HTTPException(status_code=503, detail="Queue is full, please try again later")
        
        return JobSubmitResponse(
            job_id=job_id,
            status="pending",
            message="Text moderation job submitted successfully"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to submit job: {str(e)}")


@app.post("/api/v1/jobs/moderate/image", response_model=JobSubmitResponse)
async def moderate_image_async(
    file: Optional[UploadFile] = File(None),
    image_url: Optional[str] = Form(None),
    image_base64: Optional[str] = Form(None),
    use_batch: bool = Form(False)
):
    """Submit image moderation job (async)"""
    try:
        # Get image from source
        if file:
            image_bytes = await file.read()
            image = Image.open(BytesIO(image_bytes))
            if image.mode != "RGB":
                image = image.convert("RGB")
        elif image_url:
            image = download_image_from_url(image_url)
            if not image:
                raise HTTPException(status_code=400, detail="Failed to download image from URL")
        elif image_base64:
            image = base64_to_image(image_base64)
            if not image:
                raise HTTPException(status_code=400, detail="Failed to decode base64 image")
        else:
            raise HTTPException(status_code=400, detail="No image provided")
        
        # Validate image
        if not validate_image(image):
            raise HTTPException(status_code=400, detail="Invalid image")
        
        # Create job
        job_id = job_manager.create_job("image", metadata={"use_batch": use_batch})
        
        if use_batch:
            batch_processor.submit(job_id, image)
            message = "Image submitted to batch processor"
        else:
            task = Task(
                job_id=job_id,
                task_type=TaskType.IMAGE,
                data=image,
                priority=1
            )
            
            if not queue_system.submit_task(task):
                raise HTTPException(status_code=503, detail="Queue is full")
            
            message = "Image moderation job submitted successfully"
        
        return JobSubmitResponse(
            job_id=job_id,
            status="pending",
            message=message
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to submit job: {str(e)}")


@app.post("/api/v1/jobs/moderate/video", response_model=JobSubmitResponse)
async def moderate_video_async(
    file: Optional[UploadFile] = File(None),
    video_url: Optional[str] = Form(None),
    sampling_fps: float = Form(0.5),
    keyframe_method: KeyframeMethod = Form(KeyframeMethod.UNIFORM),
    scene_detector_type: str = Form("content"),
    scene_threshold: float = Form(27.0),
    min_scene_length: float = Form(1.0),
    enable_policy_check: bool = Form(
        default=None,
        description="Enable RAG policy checking for frames (overrides global setting)"
    )
):
    """Submit video moderation job with optional policy checking"""
    temp_video_path = None
    
    try:
        # Handle video source
        if file:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_file:
                temp_video_path = temp_file.name
                content = await file.read()
                temp_file.write(content)
        elif video_url:
            import requests
            response = requests.get(video_url, timeout=30, stream=True)
            response.raise_for_status()
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_file:
                temp_video_path = temp_file.name
                for chunk in response.iter_content(chunk_size=8192):
                    temp_file.write(chunk)
        else:
            raise HTTPException(status_code=400, detail="No video provided")
        
        # Create job
        job_id = job_manager.create_job(
            "video",
            metadata={
                "keyframe_method": keyframe_method.value,
                "sampling_fps": sampling_fps,
                "scene_detector_type": scene_detector_type,
                "scene_threshold": scene_threshold,
                "min_scene_length": min_scene_length,
                "enable_policy_check": enable_policy_check,
                "video_path": temp_video_path
            }
        )
        
        # Create task
        task = Task(
            job_id=job_id,
            task_type=TaskType.VIDEO,
            data=(
                temp_video_path,
                sampling_fps,
                keyframe_method,
                scene_detector_type,
                scene_threshold,
                min_scene_length,
                enable_policy_check
            ),
            priority=2
        )
        
        if not queue_system.submit_task(task):
            if temp_video_path and os.path.exists(temp_video_path):
                os.remove(temp_video_path)
            raise HTTPException(status_code=503, detail="Queue is full")
        
        # Build response message
        method_display = {
            KeyframeMethod.UNIFORM: f"uniform sampling ({sampling_fps} fps)",
            KeyframeMethod.DIFFERENCE: "frame difference analysis (adaptive)",
            KeyframeMethod.SCENE: f"scene detection ({scene_detector_type}, threshold={scene_threshold})"
        }
        
        policy_status = "enabled" if enable_policy_check else "disabled"
        
        return JobSubmitResponse(
            job_id=job_id,
            status="pending",
            message=(
                f"Video moderation job submitted successfully. "
                f"Method: {method_display[keyframe_method]}. "
                f"Policy check: {policy_status}."
            )
        )
        
    except HTTPException:
        raise
    except Exception as e:
        if temp_video_path and os.path.exists(temp_video_path):
            try:
                os.remove(temp_video_path)
            except:
                pass
        raise HTTPException(status_code=500, detail=f"Failed to submit job: {str(e)}")


# ============================================================================
# JOB MANAGEMENT ENDPOINTS
# ============================================================================

@app.get("/api/v1/jobs/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str):
    """Get job status and result"""
    job = job_manager.get_job(job_id)
    
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    progress = None
    if job.progress.total > 0:
        progress = JobProgressResponse(
            processed=job.progress.processed,
            total=job.progress.total,
            percentage=job.progress.percentage
        )
    
    return JobStatusResponse(
        job_id=job.job_id,
        job_type=job.job_type,
        status=job.status.value,
        created_at=job.created_at,
        started_at=job.started_at,
        completed_at=job.completed_at,
        progress=progress,
        result=job.result,
        error=job.error
    )


@app.delete("/api/v1/jobs/{job_id}")
async def cancel_job(job_id: str):
    """Cancel a pending job"""
    job = job_manager.get_job(job_id)
    
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    if job.status == JobStatus.PENDING:
        job_manager.update_status(job_id, JobStatus.CANCELLED)
        return {"message": "Job cancelled successfully"}
    elif job.status == JobStatus.PROCESSING:
        raise HTTPException(status_code=400, detail="Cannot cancel job that is already processing")
    else:
        raise HTTPException(status_code=400, detail=f"Job is already {job.status.value}")


# ============================================================================
# CONFIGURATION ENDPOINTS
# ============================================================================

@app.get("/api/v1/config/thresholds")
async def get_thresholds():
    """Get current threshold configuration"""
    if decision_engine:
        return {
            "thresholds": decision_engine.get_threshold_info(),
            "review_margin": decision_engine.REVIEW_MARGIN,
            "logic": {
                "approve": "confidence >= threshold",
                "flag_for_review": "threshold - 20% <= confidence < threshold",
                "delete": "confidence < threshold - 20%"
            }
        }
    return {"error": "Decision engine not initialized"}


@app.get("/api/v1/config/policy")
async def get_policy_config():
    """Get policy check configuration"""
    settings = get_settings()
    return {
        "enabled": settings.enable_policy_check_default,
        "policy_file": settings.policy_file_path,
        "rag_model": settings.rag_embedding_model,
        "min_relevance": settings.rag_min_relevance,
        "top_k": settings.rag_top_k
    }


# ============================================================================
# STATISTICS ENDPOINTS
# ============================================================================

@app.get("/stats/workers")
async def get_worker_stats():
    """Get worker pool statistics"""
    if worker_pool:
        return worker_pool.get_stats()
    return {"error": "Worker pool not initialized"}


@app.get("/stats/queue")
async def get_queue_stats():
    """Get queue statistics"""
    return queue_system.get_stats()


# ============================================================================
# EXCEPTION HANDLER
# ============================================================================

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler"""
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc)
        }
    )


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "src.api.v1.content_moderation:app",
        host="0.0.0.0",
        port=8999,
        reload=settings.debug
    )