import os
import uuid
import json
from typing import Optional, List, Literal, Dict, Any
from datetime import datetime
from lingua import Language, LanguageDetectorBuilder
import redis.asyncio as aioredis
from fastapi import APIRouter, Response, status, Header, Body
from pydantic import BaseModel, Field, AnyHttpUrl

from src.schemas.response import BasicResponse

# ============================================================================
# CONFIGURATION
# ============================================================================

REDIS_URL_MODERATION = os.getenv("REDIS_URL_MODERATION", "redis://localhost:6379/0") # Redis use for moderation post
REDIS_URL_COMMENT = os.getenv("REDIS_URL_COMMENT", "redis://localhost:6379/1") # Redis use for generate comment
API_KEY_REVIEW_GENERATOR = os.getenv("API_KEY_REVIEW_GENERATOR", "")

# Queue streams
TEXT_QUEUE_STREAM = "moderation:text:queue"
MEDIA_QUEUE_STREAM = "moderation:media:queue"
TEXT_COMMENT_QUEUE_STREAM = "interaction:text:queue"
MEDIA_COMMENT_QUEUE_STREAM = "interaction:media:queue"

# Job tracking
JOB_TRACKING_PREFIX = "job:track:moderation:"
JOB_TRACKING_COMMENT = "job:track:comment:"
JOB_TTL = 86400 * 7  # 7 days


# ============================================================================
# MODELS
# ============================================================================

class ModerationJobRequest(BaseModel):
    """Webhook request from BE team"""
    post_id: str = Field(..., description="Post ID")
    content_type: List[Literal["text", "image", "video", "audio"]] = Field(..., description="Content types")
    content: Optional[str] = Field(None, description="Text content")
    image_urls: Optional[List[str]] = Field(None, description="Image URLs")
    audio_urls: Optional[List[str]] = Field(None, description="Audio URLs")
    image_video: Optional[List[str]] = Field(None, description="Video URLs")
    risk_tier: Literal["new", "low", "medium", "high"] = Field(..., description="Risk tier")
    trace_id: str = Field(..., description="Trace ID")
    callback_url: AnyHttpUrl = Field(..., description="Callback URL")
    user_id: str = Field(..., description="User ID")

class CommentJobRequest(BaseModel):
    """Webhook request from BE team"""
    user_lang: Optional[str] = Field(..., description="Language output")
    post_id: str = Field(..., description="Post ID")
    content: Optional[str] = Field("", description="Text content")
    image_urls: Optional[List[str]] = Field([], description="Image URLs")
    image_video: Optional[List[str]] = Field([], description="Video URLs")

class ModerationJobAccepted(BaseModel):
    """Response when job accepted"""
    trace_id: str
    queued_jobs: Dict[str, List[str]]
    status: Literal["queued"] = "queued"

_redis: Optional[aioredis.Redis] = None
_LANGUAGE_DETECTOR = None

async def get_redis(redis_url) -> aioredis.Redis:
    return aioredis.from_url(redis_url, decode_responses=True)

# ============================================================================
# Detect lang
# ============================================================================

def detect_language(text: str) -> Optional[str]:
    """
    Detect ngôn ngữ của `text` và trả về ISO code dạng:
    - 'en', 'vi', 'fr', 'es', 'de', 'ja', 'ko', 'zh', 'ru', ...
    - 'zh-cn' cho Mandarin (nếu thư viện trả dạng khác như 'cmn')
    
    Quy ước:
    - Trả về None nếu text rỗng.
    - Fallback 'en' nếu không detect được hoặc có lỗi.
    - Có thể truyền logger (logging.Logger) vào để log, nếu không thì bỏ qua.
    """
    global _LANGUAGE_DETECTOR

    if not text or text.strip() == "":
        return None

    # Lazy init detector
    if _LANGUAGE_DETECTOR is None:
        try:
            languages = [
                Language.ENGLISH,
                Language.VIETNAMESE,
                Language.FRENCH,
                Language.SPANISH,
                Language.GERMAN,
                Language.JAPANESE,
                Language.KOREAN,
                Language.CHINESE,
                Language.RUSSIAN,
            ]
            _LANGUAGE_DETECTOR = LanguageDetectorBuilder.from_languages(*languages).build()
        except Exception as e:
            print(f"Error initializing language detector: {str(e)}")
            # Nếu không init được thì default 'en'
            return ""

    try:
        detected_lang = _LANGUAGE_DETECTOR.detect_language_of(text)
        if detected_lang:
            iso_code = detected_lang.iso_code_639_1.name.lower()

            # Mapping bổ sung cho Chinese
            mapping = {
                "zh": "zh",      # Chinese
                "cmn": "zh-cn",  # Mandarin Chinese (phòng trường hợp lib dùng mã này)
            }

            # print(f"Detected language: {iso_code}")

            return mapping.get(iso_code, iso_code)

        print("Could not detect language, falling back to default 'en'")
        return ""

    except Exception as e:
        print(f"Error detecting language: {str(e)}")
        return ""
        
# ============================================================================
# QUEUE ROUTER
# ============================================================================

class QueueRouter:
    """Route content to appropriate queues"""
    
    PRIORITY_MAP = {"high": 4, "medium": 3, "low": 2, "new": 1}    
    @staticmethod
    async def route_job(payload: ModerationJobRequest | CommentJobRequest, redis: aioredis.Redis) -> Dict[str, List[str]]:
        """Route job to queues"""
        queued_jobs = {}
        base_data = {}
        text_stream = ""
        media_stream = ""
        key_prefix = ""
        if isinstance(payload, ModerationJobRequest):
            text_stream = TEXT_QUEUE_STREAM
            media_stream = MEDIA_QUEUE_STREAM
            key_prefix = JOB_TRACKING_PREFIX
            priority = QueueRouter.PRIORITY_MAP.get(payload.risk_tier, 1)            
            base_data = {
                "trace_id": payload.trace_id,
                "post_id": payload.post_id,
                "user_id": payload.user_id,
                "risk_tier": payload.risk_tier,
                "priority": str(priority),
                "callback_url": str(payload.callback_url),
                "submitted_at": datetime.utcnow().isoformat(),
                "content_type_queue": json.dumps(payload.content_type),
                "content_queue": json.dumps(payload.content),
                "image_urls_queue": json.dumps(payload.image_urls),
                "audio_urls_queue": json.dumps(payload.audio_urls),    
                "image_video_queue": json.dumps(payload.image_video)
            }
        
        else:
            text_stream = TEXT_COMMENT_QUEUE_STREAM
            media_stream = MEDIA_COMMENT_QUEUE_STREAM
            key_prefix = JOB_TRACKING_COMMENT
            trace_id = f"comment_{uuid.uuid4().hex[:8]}"
            base_data = {
                "trace_id": trace_id,
                "target_lang": payload.user_lang,
                "post_id": payload.post_id
            }
        
        trace_id = base_data.get("trace_id")
        tracking_moderation = []

        # TEXT
        if payload.content:
            job_id = f"{trace_id}:text:{uuid.uuid4().hex[:8]}"
            text_job = {**base_data, "job_id": job_id, "content_type": "text", "content": payload.content}
            
            await redis.xadd(text_stream, text_job)
            await QueueRouter._track_job(redis, job_id, text_job, key_prefix=key_prefix)
            queued_jobs.setdefault("text_queue", []).append(job_id)
            print(f"   ✅ TEXT queued: {job_id}")
            tracking_moderation.append(job_id)
        
        # IMAGES
        if payload.image_urls:
            for idx, url in enumerate(payload.image_urls):
                job_id = f"{trace_id}:image:{idx}:{uuid.uuid4().hex[:8]}"
                image_job = {**base_data, "job_id": job_id, "content_type": "image", "image_url": url, "image_index": str(idx)}
                
                await redis.xadd(media_stream, image_job)
                await QueueRouter._track_job(redis, job_id, image_job, key_prefix=key_prefix)
                queued_jobs.setdefault("image_video_queue", []).append(job_id)
                tracking_moderation.append(job_id)
            print(f"   ✅ {len(payload.image_urls)} IMAGEs queued")
        
        # AUDIOS
        if isinstance(payload, ModerationJobRequest):
            if payload.audio_urls:
                for idx, url in enumerate(payload.audio_urls):
                    job_id = f"{trace_id}:audio:{idx}:{uuid.uuid4().hex[:8]}"
                    audio_job = {**base_data, "job_id": job_id, "content_type": "audio", "audio_url": url, "audio_index": str(idx)}
                    
                    await redis.xadd(media_stream, audio_job)
                    await QueueRouter._track_job(redis, job_id, audio_job, key_prefix=key_prefix)
                    queued_jobs.setdefault("audio_queue", []).append(job_id)
                    tracking_moderation.append(job_id)
                print(f"   ✅ {len(payload.image_urls)} AUDIOs queued")

        # VIDEOS
        if payload.image_video:
            for idx, url in enumerate(payload.image_video):
                job_id = f"{trace_id}:video:{idx}:{uuid.uuid4().hex[:8]}"
                video_job = {**base_data, "job_id": job_id, "content_type": "video", "video_url": url, "video_index": str(idx)}
                
                await redis.xadd(media_stream, video_job)
                await QueueRouter._track_job(redis, job_id, video_job, key_prefix=key_prefix)
                queued_jobs.setdefault("image_video_queue", []).append(job_id)
                tracking_moderation.append(job_id)
            print(f"   ✅ {len(payload.image_video)} VIDEOs queued")
        
        await QueueRouter._track_job(redis, trace_id, {"tracking_jobs":json.dumps(tracking_moderation)}, key_prefix=key_prefix)
        return queued_jobs
    
    @staticmethod
    async def _track_job(redis: aioredis.Redis, job_id: str, job_data: dict, key_prefix: str):
        tracking_key = f"{key_prefix}{job_id}"
        tracking_data = {**job_data, "status": "queued", "queued_at": datetime.utcnow().isoformat()}
        await redis.hset(tracking_key, mapping=tracking_data)
        await redis.expire(tracking_key, JOB_TTL)


# ============================================================================
# ROUTER
# ============================================================================

router = APIRouter()

@router.post("/api/v1/moderation/ingest", response_model=BasicResponse, status_code=status.HTTP_202_ACCEPTED)
async def submit_moderation_job(
    response: Response,
    payload: ModerationJobRequest = Body(...),
    api_key_review: Optional[str] = Header(None, alias="X-API-Key")
):
    """
    📥 WEBHOOK ENDPOINT - Receive moderation requests from BE team
    
    Flow:
    1. Validate API key
    2. Route to appropriate queues (text/image_video)
    3. Return 202 Accepted with job IDs
    4. Workers process asynchronously
    5. Results sent to callback_url
    """  
    
    # Validate API key
    if not api_key_review or api_key_review != API_KEY_REVIEW_GENERATOR:
        response.status_code = status.HTTP_401_UNAUTHORIZED
        return BasicResponse(status="Failed", message="Invalid API key", data=None)
    
    # Validate
    if not payload.trace_id or not payload.callback_url:
        response.status_code = status.HTTP_400_BAD_REQUEST
        return BasicResponse(status="Failed", message="trace_id and callback_url required", data=None)
    
    print(f"\n{'='*70}")
    print(f"📥 WEBHOOK REQUEST")
    print(f"{'='*70}")
    print(f"   Trace: {payload.trace_id}")
    print(f"   Post: {payload.post_id}")
    print(f"   Types: {payload.content_type}")
    print(f"   Risk: {payload.risk_tier}")

    has_content = (
        (payload.content and "text" in payload.content_type) or
        (payload.image_urls and "image" in payload.content_type) or
        (payload.audio_urls and "audio" in payload.content_type) or
        (payload.image_video and "video" in payload.content_type)
    )
    
    if not has_content:
        response.status_code = status.HTTP_400_BAD_REQUEST
        return BasicResponse(status="Failed", message="No content provided", data=None)
    
    # Route to queues
    try:
        redis = await get_redis(REDIS_URL_MODERATION)
        queued_jobs = await QueueRouter.route_job(payload, redis)
        
        total = sum(len(jobs) for jobs in queued_jobs.values())
        print(f"\n   📊 Queued: {total} jobs")
        for queue, jobs in queued_jobs.items():
            print(f"      {queue}: {len(jobs)}")
        print(f"{'='*70}\n")
        
        return BasicResponse(
            status="Success",
            message=f"{total} job(s) queued",
            data=ModerationJobAccepted(trace_id=payload.trace_id, queued_jobs=queued_jobs).dict()
        )
    
    except Exception as e:
        print(f"   ❌ Error: {e}")
        import traceback
        traceback.print_exc()
        response.status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
        return BasicResponse(status="Failed", message=f"Error: {str(e)}", data=None)

# @router.post("/api/v1/comment/ingest", response_model=BasicResponse, status_code=status.HTTP_202_ACCEPTED)
async def submit_comment_job(
    response: Response,
    payload: CommentJobRequest = Body(...),
    api_key_review: Optional[str] = Header(None, alias="X-API-Key")
):
    """
    📥 WEBHOOK ENDPOINT - Receive moderation requests from BE team
    
    Flow:
    1. Validate API key
    2. Route to appropriate queues (text/image_video)
    3. Return 202 Accepted with job IDs
    4. Workers process asynchronously
    5. Results sent to callback_url
    """   
    # Validate API key
    if not api_key_review or api_key_review != API_KEY_REVIEW_GENERATOR:
        response.status_code = status.HTTP_401_UNAUTHORIZED
        return BasicResponse(status="Failed", message="Invalid API key", data=None)
    
    # Validate
    if not payload.content and not payload.image_urls and not payload.image_video:
        response.status_code = status.HTTP_400_BAD_REQUEST
        return BasicResponse(status="Failed", message="Request content not available", data=None)    
    
    print(f"\n{'='*70}")
    print(f"📥 WEBHOOK REQUEST")
    print(f"{'='*70}")
    print(f"   Post ID: {payload.post_id}")
    print(f"   Received Content: {payload.content[:10] if payload.content else ''}...")  
    print(f"   Received image: {len(payload.image_urls) if payload.image_urls else 0} images")
    print(f"   Received video: {len(payload.image_video) if payload.image_video else 0} videos")

    lang_mapping = {
        "vi": "Vietnamese", 
        "en": "English",
        "es": "Spanish",
        "zh": "Chinese",
        "zh-cn": "CHINESE (SIMPLIFIED, CHINA)",
        "zh-tw": "CHINESE (TRADITIONAL, TAIWAN)",
        "ja": "Japanese",
        "ko": "Korean",
        "fr": "French",
        "de": "German"
    } 
    
    # Route to queues
    try:
        lang_code = payload.user_lang
        if payload.content and len(payload.content) > 7:
            lang_code = detect_language(text=payload.content[:100]).lower()
            print(f"    Language code detect: {lang_code}")
        if not lang_code:
            lang_code = "en"
        lang_name = lang_mapping.get(lang_code)
        payload.user_lang = lang_name
        print(f"    Language user for generator comments: {lang_name}")

        redis = await get_redis(REDIS_URL_COMMENT)
        queued_jobs = await QueueRouter.route_job(payload, redis)
        
        total = sum(len(jobs) for jobs in queued_jobs.values())
        print(f"\n   📊 Queued: {total} jobs")
        for queue, jobs in queued_jobs.items():
            print(f"      {queue}: {len(jobs)}")
        print(f"{'='*70}\n")
        
        return BasicResponse(
            status="Success",
            message=f"{total} job(s) queued",
            data={"queued_jobs": queued_jobs}
        )
    
    except Exception as e:
        print(f"   ❌ Error: {e}")
        import traceback
        traceback.print_exc()
        response.status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
        return BasicResponse(status="Failed", message=f"Error: {str(e)}", data=None)
    
@router.get("/api/v1/moderation/job/{job_id}")
async def get_job_status(job_id: str):
    """Get webhook job status"""
    try:
        redis = await get_redis(REDIS_URL_MODERATION)
        tracking_key = f"{JOB_TRACKING_PREFIX}{job_id}"
        job_data = await redis.hgetall(tracking_key)
        
        if not job_data:
            return BasicResponse(status="Failed", message="Job not found", data=None)
        
        return BasicResponse(status="Success", message="Job found", data=job_data)
    except Exception as e:
        return BasicResponse(status="Failed", message=str(e), data=None)
    
# @router.get("/api/v1/comment/job/{job_id}")
async def get_job_status(job_id: str):
    """Get webhook job status"""
    try:
        redis = await get_redis(REDIS_URL_COMMENT)
        tracking_key = f"{JOB_TRACKING_COMMENT}{job_id}"
        job_data = await redis.hgetall(tracking_key)
        
        if not job_data:
            return BasicResponse(status="Failed", message="Job not found", data=None)
        
        return BasicResponse(status="Success", message="Job found", data=job_data)
    except Exception as e:
        return BasicResponse(status="Failed", message=str(e), data=None)