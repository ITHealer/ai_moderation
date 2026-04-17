import asyncio
import httpx
import json
from typing import Dict, Any, Optional, Literal
from datetime import datetime
import os

import redis.asyncio as aioredis
from openai import OpenAI

from src.utils.config import get_settings
from src.services.text_moderation import TextModerationService
from src.services.image_moderation import ImageModerationService
from src.services.audio_moderation import AudioModerationService
from src.services.video_moderation import VideoModerationService
from src.services.asr_service import ASRService
from src.services.decision_engine import ModerationDecisionEngine
from src.schemas.models import (
    ModerationCategory,
    CATEGORY_DISPLAY_NAMES,
    KeyframeMethod,
    TextModerationResponse,
    FrameModerationResult,
    VideoModerationSummary,
    VideoModerationResponse,
)
# ============================================================================
# CONFIGURATION
# ============================================================================
REDIS_URL_MODERATION = os.getenv("REDIS_URL_MODERATION") # Redis use for moderation post
TEXT_QUEUE_STREAM = "moderation:text:queue"
MEDIA_QUEUE_STREAM = "moderation:media:queue"
JOB_TRACKING_PREFIX = "job:track:moderation:"

# Consumer groups
TEXT_CONSUMER_GROUP = "text_workers"
IMAGE_VIDEO_CONSUMER_GROUP = "image_video_workers"

# API endpoints
# API_BASE_URL = get_settings().api_base_url or "http://localhost:8999"
API_KEY_CALLBACK = get_settings().API_KEY_CALLBACK 

# ============================================================================
# CALLBACK SERVICE
# ============================================================================

class CallbackService:
    """Service to send moderation results back to BE app"""
    @staticmethod
    async def need_send_callback(
        redis: aioredis.Redis,
        content_type: Literal["text", "image", "video", "audio"],
        trace_id: str,
        status: int,
    ):
        """
        Quyết định có cần callback hay không dựa trên:
        - Danh sách tất cả job của trace_id (tracking_jobs)
        - Trạng thái từng job (status, moderation_status)
        - Trạng thái callback (callback_done)

        Trả về:
            (need_callback: bool, callback_status: int)
        """
        key_trace = f"{JOB_TRACKING_PREFIX}{trace_id}"
        meta = await redis.hgetall(key_trace)

        if not meta:
            print(f"\n[need_send_callback] ⚠️ No meta found for trace_id={trace_id}")
            return False, status

        # Danh sách job_id được lưu trong meta
        tracking_jobs_raw = meta.get("tracking_jobs", "[]")
        try:
            tracking_jobs = json.loads(tracking_jobs_raw) if tracking_jobs_raw else []
        except Exception as e:
            print(f"[need_send_callback] ❌ Error parsing tracking_jobs: {e}")
            tracking_jobs = []

        callback_done = meta.get("callback_done", "NO") == "YES"
        callback_result = int(meta.get("callback_result", "10") or 10)

        # print("\n[DEBUG need_send_callback - AGGREGATED]")
        # print(f"  trace_id={trace_id}")
        # print(f"  content_type={content_type}, latest_status={status}")
        # print(f"  tracking_jobs={tracking_jobs}")
        # print(f"  callback_done={callback_done}, callback_result={callback_result}")

        # Nếu đã callback rồi thì không làm gì nữa
        if callback_done:
            print("  → Callback already done, skip.")
            return False, callback_result

        if not tracking_jobs:
            print("  → No tracking_jobs, nothing to aggregate.")
            return False, status

        any_violation = False
        violation_status = 10
        all_completed = True

        # Duyệt qua từng job trong tracking_jobs
        for job_id in tracking_jobs:
            job_key = f"{JOB_TRACKING_PREFIX}{job_id}"
            job_data = await redis.hgetall(job_key)

            if not job_data:
                # Không có data => chưa xử lý xong hoặc job chưa init
                print(f"  - Job {job_id}: no data -> not completed")
                all_completed = False
                continue

            job_state = job_data.get("status", "processing")
            job_moderation_status_str = job_data.get("result", "10") or "10"

            try:
                job_moderation_status = int(job_moderation_status_str)
            except ValueError:
                job_moderation_status = 10

            print(
                f"  - Job {job_id}: status={job_state}, "
                f"moderation_status={job_moderation_status}"
            )

            # Nếu job chưa completed thì chưa đủ điều kiện để callback cuối
            if job_state != "completed":
                all_completed = False
                continue

            # Nếu job đã completed và moderation_status != 10 => vi phạm
            if job_moderation_status != 10:
                any_violation = True
                violation_status = job_moderation_status
                break

        # Trường hợp có VI PHẠM
        if any_violation:
            print("  → Found violation job. Need callback with delete/violate status.")
            return True, violation_status

        # Nếu chưa có vi phạm nhưng tất cả job đã completed
        if all_completed:
            print("  → All jobs completed and no violation. Need callback APPROVE (10).")
            now = datetime.utcnow().isoformat()
            return True, 10

        # Còn job chưa completed, chưa callback
        print("  → Not all jobs completed yet. No callback now.")
        return False, status
    
    @staticmethod
    async def send_callback(
        redis: aioredis.Redis,
        callback_url: str,
        job_id: str,
        trace_id: str,
        post_id: str,
        type_reject: str,
        content_type: Literal["text", "image", "video", "audio"],
        result: Dict[str, Any],
        status: str = "completed",        
        reason_fail: Optional[str] = None
    ):
        """
        Send moderation result to callback URL.
        
        Args:
            callback_url: Webhook URL from BE app
            job_id: Job identifier
            trace_id: Trace ID
            post_id: Post ID
            content_type: Type of content (text/image/video)
            result: Moderation result
            status: Job status (completed/failed)
        """
        print(f"\n{'='*70}")
        print(f"Received updating ...")
        print(f"PostId: {post_id}")
        print(f"status: {status}")
        print(f"type_reject: {type_reject}")
        print(f"reason_fail: {reason_fail}")
        print(f"{'='*70}")

        need_callback, status = await CallbackService.need_send_callback(redis=redis, content_type=content_type, trace_id=trace_id, status=status)
        if need_callback:
            print(f"\n{'='*70}")
            print(f"Finished process, CallBack now to {callback_url}")
            print(f"PostId: {post_id}")
            print(f"TraceId: {trace_id}")
            print(f"Status: {30 if status == 20 else status}")
            print(f"{'='*70}")

            payload = {
                "postId": post_id,
                "traceId": trace_id,
                "status": 10,
                "typeReject": type_reject,
                "reasonFail": reason_fail,
            }       
            
            max_retries = 3  # ← ADD RETRY
            retry_delay = 2.0

            for attempt in range(max_retries):
                try:
                    async with httpx.AsyncClient(timeout=30.0) as client:
                        response = await client.post(
                            callback_url,
                            json=payload,
                            headers={"Content-Type": "application/json",
                                    "X-API-Key": API_KEY_CALLBACK}
                        )
                        
                        if response.status_code == 200:
                            print(f"   ✅ Callback sent successfully")
                            now = datetime.utcnow().isoformat()
                            key_trace = f"{JOB_TRACKING_PREFIX}{trace_id}"
                            await redis.hset(
                                key_trace,
                                mapping={
                                    "callback_done": "YES",
                                    "callback_result": 30 if status == 20 else status,
                                    "status": "completed",
                                    "updated_at": now,
                                },
                            )
                            return response
                        else:
                            print(f"   ⚠️  Status: {response.status_code}")
                            return response
                        
                except httpx.ConnectError as e:
                    print(f"   ❌ Connection failed (attempt {attempt + 1}/{max_retries}): {e}")
                    
                    if attempt < max_retries - 1:
                        print(f"   ⏳ Retrying in {retry_delay}s...")
                        await asyncio.sleep(retry_delay)
                    else:
                        print(f"   ❌ All {max_retries} attempts failed - giving up")
                        # Don't raise - just log and continue
                        # Workers should not crash if callback fails
                        return None
                        
                except Exception as e:
                    print(f"   ❌ Callback error (attempt {attempt + 1}/{max_retries}): {e}")
                    
                    if attempt < max_retries - 1:
                        await asyncio.sleep(retry_delay)
                    else:
                        print(f"   ❌ All attempts failed")
                        return None  

    async def queue_job_failed(message_data, retries=3, delay=3):
        url = f"{get_settings().api_base_url}/api/v1/moderation/ingest" 
        x_api_key = os.getenv("API_KEY_REVIEW_GENERATOR", "")
        payload = {
            "post_id": message_data["post_id"],
            "content_type": json.loads(message_data["content_type_queue"]),
            "content": message_data["content_queue"],
            "image_urls": json.loads(message_data["image_urls_queue"]),
            "audio_urls": json.loads(message_data["audio_urls_queue"]),
            "image_video": json.loads(message_data["image_video_queue"]),
            "risk_tier": message_data["risk_tier"],
            "trace_id": message_data["trace_id"],
            "callback_url": message_data["callback_url"],
            "user_id": message_data["user_id"]
        }

        headers = {
            "Content-Type": "application/json",
            "X-API-Key": x_api_key
        }

        for attempt in range(retries):
            try:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    response = await client.post(
                        url,
                        json=payload,
                        headers=headers
                    )
                    
                    if response.status_code == 202:
                        print(f"   ✅ Queue job again successfully")                    
                        return True
                    else:
                        print(f"   ⚠️  Status: {response.status_code}")
                        return False
                    
            except httpx.ConnectError as e:
                print(f"   ❌ Connection failed (attempt {attempt + 1}/{retries}): {e}")
                
                if attempt < retries - 1:
                    print(f"   ⏳ Retrying in {delay}s...")
                    await asyncio.sleep(delay)
                else:
                    print(f"   ❌ All {retries} attempts failed - giving up")
                    return False
                    
            except Exception as e:
                print(f"   ❌ Callback error (attempt {attempt + 1}/{retries}): {e}")
                
                if attempt < retries - 1:
                    await asyncio.sleep(delay)
                else:
                    print(f"   ❌ All attempts failed")
                    return False    

# ============================================================================
# BASE WORKER
# ============================================================================

class BaseQueueWorker:
    """Base class for queue workers"""
    
    def __init__(
        self,
        stream_name: str,
        consumer_group: str,
        consumer_name: str
    ):
        self.stream_name = stream_name
        self.consumer_group = consumer_group
        self.consumer_name = consumer_name
        self.redis: Optional[aioredis.Redis] = None
        self.running = False
    
    async def initialize(self):
        """Initialize Redis connection and consumer group"""
        self.redis = aioredis.from_url(REDIS_URL_MODERATION, decode_responses=True)
        
        # Create consumer group if not exists
        try:
            await self.redis.xgroup_create(
                self.stream_name,
                self.consumer_group,
                id='0',
                mkstream=True
            )
            print(f"✅ Created consumer group: {self.consumer_group}")
        except Exception as e:
            if "BUSYGROUP" not in str(e):
                print(f"⚠️  Consumer group error: {e}")
    
    async def start(self):
        """Start consuming from queue"""
        await self.initialize()
        self.running = True
        
        print(f"\n{'='*70}")
        print(f"🚀 WORKER STARTED")
        print(f"{'='*70}")
        print(f"   Stream: {self.stream_name}")
        print(f"   Consumer Group: {self.consumer_group}")
        print(f"   Consumer Name: {self.consumer_name}")
        print(f"{'='*70}\n")
        
        while self.running:
            try:
                # Read from stream
                messages = await self.redis.xreadgroup(
                    self.consumer_group,
                    self.consumer_name,
                    {self.stream_name: '>'},
                    count=1,
                    block=1000  # 1 second
                )
                
                if messages:
                    for stream, message_list in messages:
                        for message_id, message_data in message_list:
                            await self.process_message(message_id, message_data)
                            
                            # Acknowledge message
                            await self.redis.xack(
                                self.stream_name,
                                self.consumer_group,
                                message_id
                            )
                
            except Exception as e:
                print(f"❌ Worker error: {e}")
                import traceback
                traceback.print_exc()
                await asyncio.sleep(5)
    
    async def process_message(self, message_id: str, message_data: Dict[str, str]):
        """Override in subclass"""
        raise NotImplementedError
    
    async def update_job_status(
        self,
        job_id: str,
        status: str,
        result: Optional[Dict] = None,
        error: Optional[str] = None
    ):
        """Update job tracking in Redis"""
        tracking_key = f"{JOB_TRACKING_PREFIX}{job_id}"
        
        update_data = {
            "status": status,
            "updated_at": datetime.utcnow().isoformat()
        }
        
        if result:
            update_data["result"] = json.dumps(result)
        
        if error:
            update_data["error"] = error
        
        await self.redis.hset(tracking_key, mapping=update_data)
    
    async def stop(self):
        """Stop worker"""
        self.running = False
        if self.redis:
            await self.redis.close()
    
    def map_decision_to_code(self, decision: str) -> int:
        """
        Map moderation decision string to numeric code.
        approve         -> 10
        flag_for_review -> 20
        delete          -> 30
        """
        if not decision:
            raise ValueError("Decision is empty")
    
        decision_normalized = decision.strip().lower()
        mapping = {
            "approve": 10,
            "flag_for_review": 20,
            "delete": 30,
        }

        try:
            return mapping[decision_normalized]
        except KeyError:
            raise ValueError(f"Unknown decision to map code: {decision}")

    def map_category_to_code(self, category_code: str) -> int:
        """
        Map category_code string to numeric code.

        ERROR               -> 0
        SAFE                -> 10
        VIOLENCE_THREATS    -> 20
        OBSCENE             -> 30
        SELF_HARM           -> 40
        ILLEGAL             -> 50
        SEXUAL_EXPLICIT     -> 60
        HATE_DISCRIMINATION -> 70
        DANGEROUS           -> 80
        CRIMINAL            -> 90
        GORE                -> 100
        """
        if not category_code:
            raise ValueError("Category code is empty")

        category_normalized = category_code.strip().upper()
        mapping = {
            "ERROR": 0,
            "SAFE": 10,
            "VIOLENCE_THREATS": 20,
            "OBSCENE": 30,
            "SELF_HARM": 40,
            "ILLEGAL": 50,
            "SEXUAL_EXPLICIT": 60,
            "HATE_DISCRIMINATION": 70,
            "DANGEROUS": 80,
            "CRIMINAL": 90,
            "GORE": 100,
        }

        try:
            return mapping[category_normalized]
        except KeyError:
            print(f"Unknown category_code: {category_code}")
            if category_normalized == "APPROVE":
                return 10
            return 0

# ============================================================================
# TEXT WORKER
# ============================================================================

class TextQueueWorker(BaseQueueWorker):
    """Worker for text moderation queue"""
    
    def __init__(
        self, 
        worker_id: int, 
        text_service: TextModerationService, 
        decision_engine: ModerationDecisionEngine
    ):
        super().__init__(
            stream_name=TEXT_QUEUE_STREAM,
            consumer_group=TEXT_CONSUMER_GROUP,
            consumer_name=f"text_worker_{worker_id}"
        )
        # self.api_client = httpx.AsyncClient(timeout=60.0)
        self.worker_id = worker_id
        self.text_service = text_service 
        self.decision_engine = decision_engine
    
    async def process_message(self, message_id: str, message_data: Dict[str, str]):
        """Process text moderation job"""
        job_id = message_data.get("job_id")
        content = message_data.get("content", "")
        
        print(f"\n{'='*70}")
        print(f"📝 PROCESSING TEXT JOB")
        print(f"{'='*70}")
        print(f"   Worker: {self.consumer_name}")
        print(f"   Job ID: {job_id}")
        print(f"   Content length: {len(content)} chars")
        print(f"{'='*70}")
        
        try:
            # Update status to processing
            await self.update_job_status(job_id, "processing")
            
            print(f"\n[STEP 1] Calling TextModerationService.moderate()...")
            
            # Lấy enable_policy_check từ message data (nếu có)
            enable_policy_check = message_data.get("enable_policy_check")
            if enable_policy_check is not None:
                enable_policy_check = enable_policy_check.lower() == "true"
            
            result = self.text_service.moderate(
                content,
                enable_policy_check=enable_policy_check
            )
            
            # Convert result to dict if it's a Pydantic model
            if hasattr(result, 'model_dump'):
                result_dict = result.model_dump()
            elif hasattr(result, 'dict'):
                result_dict = result.dict()
            else:
                result_dict = result
            
            print(f"\n[STEP 2] Moderation Complete")
            print(f"   Decision: {result_dict.get('decision', 'N/A')}")
            print(f"   Category: {result_dict.get('category', 'N/A')}")
            print(f"   Confidence: {result_dict.get('confidence', 0):.2%}")

            decision = result_dict.get('decision', 'N/A')
            category_code = result_dict.get("category_code", )
            reasoning = result_dict.get("reasoning", "")
            
            if category_code == "SEXUAL_EXPLICIT":
                decision = "approve"

            # Update job status to completed
            await self.update_job_status(job_id, "completed", result=self.map_decision_to_code(decision))

            # Send callback to BE
            print(f"\n[STEP 3] Updating result text job...")
            await CallbackService.send_callback(
                redis=self.redis,
                callback_url=message_data["callback_url"],
                job_id=job_id,
                trace_id=message_data["trace_id"],
                post_id=message_data["post_id"],
                content_type="text",
                result=result_dict,
                status=self.map_decision_to_code(decision),
                type_reject=self.map_category_to_code(category_code),
                reason_fail=reasoning
            )
            
            print(f"\n{'='*70}")
            print(f"✅ TEXT JOB COMPLETED: {job_id}")
            print(f"{'='*70}\n")
        
        except Exception as e:
            print(f"\n❌ Error processing text job: {e}")
            import traceback
            traceback.print_exc()
            
            await self.update_job_status(job_id, "failed", error=str(e))
            
            # Try to send error callback
            # try:
            #     await CallbackService.queue_job_failed(message_data=message_data)
            # except:
            #     pass
            
            print(f"{'='*70}\n")


# ============================================================================
# IMAGE/VIDEO WORKER
# ============================================================================

class MediaQueueWorker(BaseQueueWorker):
    """Worker for image and video moderation queue"""
    
    def __init__(
        self,
        worker_id: int,
        image_service: ImageModerationService, 
        audio_service: AudioModerationService,
        video_service: VideoModerationService,
        decision_engine: ModerationDecisionEngine
    ):
        super().__init__(
            stream_name=MEDIA_QUEUE_STREAM,
            consumer_group=IMAGE_VIDEO_CONSUMER_GROUP,
            consumer_name=f"image_video_worker_{worker_id}"
        )
        # self.api_client = httpx.AsyncClient(timeout=300.0)  # 5 min for videos
        self.worker_id = worker_id
        self.image_service = image_service 
        self.audio_service = audio_service 
        self.video_service = video_service
        self.decision_engine = decision_engine
    
    async def process_message(self, message_id: str, message_data: Dict[str, str]):
        """Process image or video moderation job"""
        job_id = message_data.get("job_id")
        content_type = message_data.get("content_type")
        
        if content_type == "image":
            await self._process_image(message_id, message_data)
        elif content_type == "audio":
            await self._process_audio(message_id, message_data)
        elif content_type == "video":
            await self._process_video(message_id, message_data)
    
    async def _process_image(self, message_id: str, message_data: Dict[str, str]):
        """Process image moderation"""
        job_id = message_data.get("job_id")
        image_url = message_data.get("image_url")
        
        print(f"\n{'='*70}")
        print(f"🖼️  PROCESSING IMAGE JOB")
        print(f"{'='*70}")
        print(f"   Worker: {self.consumer_name}")
        print(f"   Job ID: {job_id}")
        print(f"   Image URL: {image_url}")
        print(f"{'='*70}")
        
        try:
            await self.update_job_status(job_id, "processing")
            
            # GỌI SERVICE TRỰC TIẾP
            print(f"\n[STEP 1] Downloading image from URL...")
            from src.utils.utils import download_image_from_url, validate_image
            
            image = download_image_from_url(image_url)
            if not image:
                raise Exception(f"Failed to download image from: {image_url}")
            
            validate_image(image)
            
            print(f"\n[STEP 2] Calling ImageModerationService.moderate()...")
            
            # Lấy enable_policy_check
            enable_policy_check = message_data.get("enable_policy_check")
            if enable_policy_check is not None:
                enable_policy_check = enable_policy_check.lower() == "true"
            
            result = self.image_service.moderate(
                image,
                enable_policy_check=enable_policy_check
            )
            
            # Convert to dict
            if hasattr(result, 'model_dump'):
                result_dict = result.model_dump()
            elif hasattr(result, 'dict'):
                result_dict = result.dict()
            else:
                result_dict = result
            
            print(f"\n[STEP 3] Moderation Complete")
            print(f"   Decision: {result_dict.get('decision', 'N/A')}")
            print(f"   Category: {result_dict.get('category', 'N/A')}")
            print(f"   Confidence: {result_dict.get('confidence', 0):.2%}")
            
            # Send callback
            print(f"\n[STEP 4] Updating result image job...")

            decision = result_dict.get('decision', 'N/A')
            category_code = result_dict.get("category_code", )
            reasoning = result_dict.get("reasoning", "")

            if category_code.upper() == "SEXUAL_EXPLICIT":
                decision = "approve"
                print(f"   ⚠️  Override decision to APPROVE for sexy content")

            await self.update_job_status(job_id, "completed", result=self.map_decision_to_code(decision))
            await CallbackService.send_callback(
                redis=self.redis,
                callback_url=message_data["callback_url"],
                job_id=job_id,
                trace_id=message_data["trace_id"],
                post_id=message_data["post_id"],
                content_type="image",
                result=result_dict,
                status=self.map_decision_to_code(decision),
                type_reject=self.map_category_to_code(category_code),
                reason_fail=reasoning
            )
            
            print(f"\n{'='*70}")
            print(f"✅ IMAGE JOB COMPLETED: {job_id}")
            print(f"{'='*70}\n")
        
        except Exception as e:
            print(f"\n❌ Error processing image job: {e}")
            import traceback
            traceback.print_exc()
            
            await self.update_job_status(job_id, "failed", error=str(e))
            
            # try:
            #     await CallbackService.queue_job_failed(message_data=message_data)
            # except:
            #     pass
            
            print(f"{'='*70}\n")
    
    async def _process_audio(self, message_id: str, message_data: Dict[str, str]):
        """Process audio moderation"""
        job_id = message_data.get("job_id")
        audio_url = message_data.get("audio_url")
        
        print(f"\n{'='*70}")
        print(f"🎧 PROCESSING AUDIO JOB")
        print(f"{'='*70}")
        print(f"   Worker: {self.consumer_name}")
        print(f"   Job ID: {job_id}")
        print(f"   Audio URL: {audio_url}")
        print(f"{'='*70}")

        temp_audio_path = None

        try:
            await self.update_job_status(job_id, "processing")

            # 1) Download audio
            print(f"\n[STEP 1] Downloading audio from URL...")
            import tempfile
            import requests
            import os

            response = requests.get(audio_url, timeout=30, stream=True)
            response.raise_for_status()

            # có thể đổi suffix theo định dạng thực tế (.mp3, .wav, ...)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_file:
                temp_audio_path = temp_file.name
                for chunk in response.iter_content(chunk_size=8192):
                    temp_file.write(chunk)

            print(f"   ✅ Audio downloaded to: {temp_audio_path}")

            # 2) Gọi AudioModerationService trực tiếp
            print(f"\n[STEP 2] Calling AudioModerationService.moderate()...")

            enable_policy_check = message_data.get("enable_policy_check")
            if enable_policy_check is not None:
                enable_policy_check = enable_policy_check.lower() == "true"

            # Giả sử Ngài đã gán self.audio_service trong __init__
            result = self.audio_service.moderate(
                audio_path=temp_audio_path,
                enable_policy_check=enable_policy_check,
                job_id=job_id,
            )

            # Convert Pydantic → dict
            if hasattr(result, "model_dump"):
                result_dict = result.model_dump()
            elif hasattr(result, "dict"):
                result_dict = result.dict()
            else:
                result_dict = result

            print(f"\n[STEP 3] Audio Moderation Complete")
            print(f"   Category:  {result_dict.get('category', 'N/A')}")
            print(f"   Decision:      {result_dict.get('decision', 'N/A')}")
            print(f"   Confidence:{result_dict.get('confidence', 0):.2%}")

            decision = result_dict.get("decision")
            category_code = result_dict.get("category_code")
            reasoning = result_dict.get("reasoning", "")

            print(f"\n[STEP 4] Updating result audio job...")

            # 3) Lưu status job
            await self.update_job_status(job_id, "completed", result=self.map_decision_to_code(decision))
            await CallbackService.send_callback(
                redis=self.redis,
                callback_url=message_data["callback_url"],
                job_id=job_id,
                trace_id=message_data["trace_id"],
                post_id=message_data["post_id"],
                content_type="audio",
                result=result_dict,
                status=self.map_decision_to_code(decision),
                type_reject=self.map_category_to_code(category_code),
                reason_fail=reasoning,
            )

            print(f"\n{'='*70}")
            print(f"✅ AUDIO JOB COMPLETED: {job_id}")
            print(f"{'='*70}\n")

        except Exception as e:
            print(f"\n❌ Error processing audio job: {e}")
            import traceback
            traceback.print_exc()

            await self.update_job_status(job_id, "failed", error=str(e))

            # try:
            #     await CallbackService.queue_job_failed(message_data=message_data)
            # except:
            #     pass

            print(f"{'='*70}\n")

        finally:
            # Cleanup temp audio file
            if temp_audio_path:
                try:
                    import os
                    if os.path.exists(temp_audio_path):
                        os.remove(temp_audio_path)
                        print(f"   🗑️  Cleaned up temp file: {temp_audio_path}")
                except:
                    pass
                
    async def _process_video(self, message_id: str, message_data: Dict[str, str]):
        """Process video moderation"""
        job_id = message_data.get("job_id")
        video_url = message_data.get("video_url")
        
        print(f"\n{'='*70}")
        print(f"🎬 PROCESSING VIDEO JOB")
        print(f"{'='*70}")
        print(f"   Worker: {self.consumer_name}")
        print(f"   Job ID: {job_id}")
        print(f"   Video URL: {video_url}")
        print(f"{'='*70}")

        temp_video_path = None
        
        try:
            await self.update_job_status(job_id, "processing")
            
            # Download video
            print(f"\n[STEP 1] Downloading video from URL...")
            import tempfile
            import requests
            
            response = requests.get(video_url, timeout=30, stream=True)
            response.raise_for_status()
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_file:
                temp_video_path = temp_file.name
                for chunk in response.iter_content(chunk_size=8192):
                    temp_file.write(chunk)
            
            print(f"   ✅ Video downloaded to: {temp_video_path}")
            
            # GỌI SERVICE TRỰC TIẾP
            print(f"\n[STEP 2] Calling VideoModerationService.moderate_video()...")
            
            # Get parameters
            sampling_fps = float(message_data.get("sampling_fps", "0.5"))
            keyframe_method = message_data.get("keyframe_method", KeyframeMethod.SCENE)
            enable_policy_check = message_data.get("enable_policy_check")
            if enable_policy_check is not None:
                enable_policy_check = enable_policy_check.lower() == "true"
            
            result = self.video_service.moderate(
                video_path=temp_video_path,
                sampling_fps=sampling_fps,
                keyframe_method=keyframe_method,
                enable_policy_check=enable_policy_check
            )
            
            # Convert to dict
            if hasattr(result, 'model_dump'):
                result_dict = result.model_dump()
            elif hasattr(result, 'dict'):
                result_dict = result.dict()
            else:
                result_dict = result
            
            print(f"\n[STEP 3] Video Moderation Complete")
            print(f"   Overall Decision: {result_dict.get('overall_decision', 'N/A')}")
            print(f"   Frames Processed: {len(result_dict.get('frame_results', []))}")
                          
            decision = result_dict.get('overall_decision', 'N/A')
            category_code = result_dict.get("overall_decision_code", )
            reasoning = result_dict.get("final_validation", {}).get("reasoning", "")

            # Send callback
            print(f"\n[STEP 4] Updating result video job...")
            await self.update_job_status(job_id, "completed", result=self.map_decision_to_code(decision))    
            await CallbackService.send_callback(
                redis=self.redis,
                callback_url=message_data["callback_url"],
                job_id=job_id,
                trace_id=message_data["trace_id"],
                post_id=message_data["post_id"],
                content_type="video",
                result=result_dict,
                status=self.map_decision_to_code(decision),
                type_reject=self.map_category_to_code(category_code),
                reason_fail=reasoning
            )
            
            print(f"\n{'='*70}")
            print(f"✅ VIDEO JOB COMPLETED: {job_id}")
            print(f"{'='*70}\n")
        
        except Exception as e:
            print(f"\n❌ Error processing video job: {e}")
            import traceback
            traceback.print_exc()
            
            await self.update_job_status(job_id, "failed", error=str(e))
            
            # try:
            #     await CallbackService.queue_job_failed(message_data=message_data)
            # except:
            #     pass
            
            print(f"{'='*70}\n")
        
        finally:
            # Cleanup temp video file
            if temp_video_path:
                try:
                    import os
                    if os.path.exists(temp_video_path):
                        os.remove(temp_video_path)
                        print(f"   🗑️  Cleaned up temp file: {temp_video_path}")
                except:
                    pass

# ============================================================================
# WORKER MANAGER
# ============================================================================

class WorkerManager:
    """Manage multiple workers with service initialization"""
    
    def __init__(
        self,
        num_text_workers: int = 2,
        num_image_video_workers: int = 2
    ):
        self.num_text_workers = num_text_workers
        self.num_image_video_workers = num_image_video_workers
        self.workers = []
        
        # Services will be initialized in start_all()
        self.text_service = None
        self.image_service = None
        self.audio_service = None
        self.video_service = None
        self.decision_engine = None
        
        print(f"\n{'='*70}")
        print(f"🏭 WORKER MANAGER INITIALIZED")
        print(f"{'='*70}")
        print(f"   Text Workers: {num_text_workers}")
        print(f"   Media Workers: {num_image_video_workers}")
        print(f"   Total: {num_text_workers + num_image_video_workers}")
        print(f"{'='*70}\n")
    
    def initialize_services(self):
        """Initialize moderation services"""
        print(f"\n{'='*70}")
        print(f"🔧 INITIALIZING SERVICES MODERATION")
        print(f"{'='*70}")
        
        settings = get_settings()
        
        # Initialize Ollama client
        ollama_base_url = settings.ollama_base_url
        if not ollama_base_url.endswith('/v1'):
            ollama_base_url = f"{ollama_base_url}/v1"
        
        print(f"   Ollama URL: {ollama_base_url}")
        print(f"   Text Model: {settings.ollama_text_model}")
        print(f"   VLM Model: {settings.ollama_vlm_model}")
        
        ollama_client = OpenAI(base_url=ollama_base_url, api_key=settings.ollama_api_key)
        
        # Initialize decision engine
        self.decision_engine = ModerationDecisionEngine()
        print(f"   ✅ DecisionEngine initialized")
        
        # Initialize text service
        self.text_service = TextModerationService(
            ollama_client,
            settings.ollama_text_model
        )
        print(f"   ✅ TextModerationService initialized")
        
        # Initialize image service
        self.image_service = ImageModerationService(
            ollama_client,
            settings.ollama_vlm_model
        )
        print(f"   ✅ ImageModerationService initialized")       

        # Initialize ASR and video services
        asr_service = ASRService(settings.whisper_model_id, settings.device)
        print(f"   ✅ ASRService initialized")
        
        self.audio_service = AudioModerationService(
            self.text_service,
            asr_service
        )        
        print(f"   ✅ AudioModerationService initialized")

        self.video_service = VideoModerationService(
            self.text_service,
            self.image_service,
            asr_service,
            enable_final_validation=settings.enable_video_final_validation
        )
        print(f"   ✅ VideoModerationService initialized")
        
        print(f"{'='*70}\n")
    
    async def start_all(self):
        """Start all workers"""
        # Initialize services first
        self.initialize_services()
        
        # Create text workers
        for i in range(self.num_text_workers):
            worker = TextQueueWorker(
                worker_id=i,
                text_service=self.text_service,
                decision_engine=self.decision_engine
            )
            self.workers.append(worker)
        
        # Create image/video workers
        for i in range(self.num_image_video_workers):
            worker = MediaQueueWorker(
                worker_id=i,
                image_service=self.image_service,
                audio_service=self.audio_service,
                video_service=self.video_service,
                decision_engine=self.decision_engine
            )
            self.workers.append(worker)
        
        print(f"\n{'='*70}")
        print(f"🚀 STARTING ALL WORKERS")
        print(f"{'='*70}\n")
        
        # Start all workers
        tasks = [worker.start() for worker in self.workers]
        await asyncio.gather(*tasks)
    
    async def stop_all(self):
        """Stop all workers"""
        print(f"\n🛑 Stopping all workers...")
        for worker in self.workers:
            await worker.stop()
        print(f"✅ All workers stopped\n")