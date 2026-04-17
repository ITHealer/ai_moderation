import asyncio
import json
import random
import os
import uuid
import requests
from dataclasses import dataclass
from datetime import datetime
from typing import List, Dict, Optional, Any
from openai import OpenAI
import httpx
import redis.asyncio as aioredis
import tempfile

from src.utils.config import get_settings
from src.utils.utils import download_image_from_url, validate_image
from src.services.asr_service import ASRService
from src.services.text_moderation import TextModerationService
from src.services.image_moderation import ImageModerationService
from src.services.video_moderation import VideoModerationService
from src.services.comment_from_image import CommentFromImagesService
from src.services.comment_from_text import CommentFromContentService
from src.services.comment_from_video import CommentFromVideosService

# ============================================================================
# CONFIG
# ============================================================================

REDIS_COMMENT_URL = os.getenv("REDIS_URL_COMMENT")  
TEXT_COMMENT_QUEUE_STREAM = "interaction:text:queue"
MEDIA_COMMENT_QUEUE_STREAM = "interaction:media:queue"

# Consumer group tách riêng cho text / media
COMMENT_TEXT_CONSUMER_GROUP = "comment_text_workers"
COMMENT_MEDIA_CONSUMER_GROUP = "comment_media_workers"

# Job tracking key prefix 
JOB_TRACKING_COMMENT = "job:track:comment:"

# Callback config
API_KEY_CALLBACK = os.getenv("API_KEY_CALLBACK")

# ============================================================================
# CALLBACK SERVICE
# ============================================================================

class CallbackService:
    @staticmethod
    async def send_comment(
        redis: aioredis.Redis,
        trace_id: str,
        post_id: str
    ) -> bool:
        """
        Flow mới:
        1) Dùng trace_id để lấy list job (text / image / video) trong Redis.
        2) Nếu TẤT CẢ job đều có status = 'completed' → lấy tất cả comment.
        3) Random số comment gửi trong [3, 6], không vượt total_comments và total_available.
        4) Dàn đều comment giữa các source (text, image, video) nếu có.
        5) Gửi callback từng comment một, delay random 2–5s giữa mỗi lần gửi.

        Return:
            True nếu gửi được ÍT NHẤT 1 comment, False nếu không gửi được comment nào
            (hoặc job chưa completed).
        """

        settings = get_settings()
        callback_url = settings.endpoint_interact_comment

        # ---------------------------------------------------------
        # 1) Lấy meta trace + danh sách job theo trace_id
        # ---------------------------------------------------------
        key_trace = f"{JOB_TRACKING_COMMENT}{trace_id}"
        meta = await redis.hgetall(key_trace)

        if not meta:
            print(f"\n[send_comment] ⚠️ No meta found for trace_id={trace_id}")
            return False

        # meta["tracking_jobs"] là JSON list các job_key
        raw_jobs = meta.get("tracking_jobs", "[]")
        try:
            existing_job_keys = json.loads(raw_jobs) if raw_jobs else []
        except Exception as e:
            print(f"[send_comment] ❌ Error parsing tracking_jobs: {e}")
            existing_job_keys = []

        if not existing_job_keys:
            print(f"[send_comment] ⚠️ No job keys stored for trace_id={trace_id}")
            return False

        # ---------------------------------------------------------
        # 2) Kiểm tra tất cả job đều completed + gom thông tin job
        # ---------------------------------------------------------
        comment_pools = {
            "text": [],
            "image": [],
            "video": [],
        }  
        all_completed = True

        for job_key in existing_job_keys:
            job_data = await redis.hgetall(f"{JOB_TRACKING_COMMENT}{job_key}")
            if not job_data:
                print(f"   ⚠️ Job hash {job_key} not found, treat as not completed.")
                all_completed = False
                continue

            status = job_data.get("status")
            if status != "complete":
                all_completed = False

            content_type = job_data.get("content_type") 
            comment_list = json.loads(job_data.get("result")) if job_data.get("result") else []
            comment_pools[content_type].extend(comment_list)            

        if not all_completed:
            print("\n⚠️ Not all jobs are completed → do not send comments yet.")
            return False
    
        total_available = sum(
            len(v)
            for v in comment_pools.values()
            if isinstance(v, list)
        )
        if total_available == 0:
            print("\n⚠️ No comments available in Redis for this trace_id.")
            return False

        # ---------------------------------------------------------
        # 4) Tính số comment cần gửi: random 3–6,
        #    không vượt total_comments & total_available
        # ---------------------------------------------------------
        min_cmt = 3
        max_cmt = 6

        # Số tối đa có thể gửi = min(available, max_cmt, total_comments)
        max_allowed = min(total_available, max_cmt)
        if max_allowed <= 0:
            print("\n⚠️ max_allowed <= 0, nothing to send.")
            return False

        if max_allowed < min_cmt:
            target = max_allowed  # nếu còn ít hơn 3 thì gửi hết
        else:
            target = random.randint(min_cmt, max_allowed)

        print(
            f"\n🎯 total_available={total_available}, "
            f"target_to_send={target}"
        )

        # ---------------------------------------------------------
        # 5) Chọn comment dàn đều giữa text / image / video
        # ---------------------------------------------------------
        selected_items = CallbackService._select_balanced_comments(
            source_pools=comment_pools,
            target=target,
        )

        if not selected_items:
            print("\n⚠️ Balanced selection returned no comments.")
            return False

        # ---------------------------------------------------------
        # 6) Gửi callback từng comment (1 comment / request, delay 2–5s)
        # ---------------------------------------------------------        
        sent = 0
        success_count = 0
        fail_count = 0

        for idx, item in enumerate(selected_items, start=1):
            src_type = item["source"]
            comment_text = item["comment"]

            delay = random.uniform(2, 5)
            print(
                f"\n⏳ Waiting {delay:.2f}s before sending comment "
                f"#{idx}/{len(selected_items)} (source={src_type}) ..."
            )
            await asyncio.sleep(delay)

            payload = {
                "postId": post_id,
                "content": comment_text,
                "mediaFileNames": [],
                "mentionedUserIds": []
            }

            max_retries = 3
            for attempt in range(1, max_retries + 1):
                try:
                    async with httpx.AsyncClient(timeout=15.0) as client:
                        print(
                            f"\n📤 Sending comment #{idx}/{len(selected_items)} "
                            f"(attempt {attempt}/{max_retries}) to {callback_url}"
                        )
                        resp = await client.post(
                            callback_url,
                            json=payload,
                            headers={
                                "Content-Type": "application/json",
                                "X-API-Key": API_KEY_CALLBACK,
                            },
                        )

                    if resp.status_code == 200:
                        print(f"   ✅ Callback OK for comment #{idx}")
                        success_count += 1
                        break
                    else:
                        print(
                            f"   ⚠️ Non-200 status {resp.status_code} "
                            f"for comment #{idx}"
                        )
                        if 400 <= resp.status_code < 500:
                            fail_count += 1
                            break

                except Exception as e:
                    print(f"   ❌ Callback error on attempt {attempt}: {e}")

                if attempt < max_retries:
                    retry_delay = 2
                    print(f"   ⏳ Retry in {retry_delay}s...")
                    await asyncio.sleep(retry_delay)
                else:
                    print(
                        f"   ❌ GIVE UP on comment #{idx} after {max_retries} attempts"
                    )
                    fail_count += 1

            sent += 1

        print("\n" + "=" * 70)
        print(f"✅ DONE SENDING COMMENTS FOR trace_id={trace_id}, post_id={post_id}")
        print(f"   Sent: {sent}")
        print(f"   Success: {success_count}")
        print(f"   Failed: {fail_count}")
        print("=" * 70 + "\n")

        return success_count > 0

    @staticmethod
    def _select_balanced_comments(
        source_pools: Dict[str, List[str]],
        target: int,
    ) -> List[Dict[str, str]]:
        """
        Chọn `target` comment, dàn đều giữa các source ("text", "image", "video") nếu có.
        Trả về list dict: { "source": ..., "comment": ... }
        """
        pools = {k: v[:] for k, v in source_pools.items() if v}
        if not pools:
            return []

        final: List[Dict[str, str]] = []
        rng = random.Random()

        while len(final) < target and pools:
            for src in list(pools.keys()):
                if not pools[src]:
                    pools.pop(src, None)
                    continue

                if len(final) >= target:
                    break

                idx = rng.randrange(len(pools[src]))
                cmt = pools[src].pop(idx)
                final.append({"source": src, "comment": cmt})

            if not pools:
                break

        return final

# ============================================================================
# BASE QUEUE WORKER
# ============================================================================

class BaseQueueWorker:
    def __init__(self, stream_name: str, consumer_group: str, consumer_name: str):
        self.stream_name = stream_name
        self.consumer_group = consumer_group
        self.consumer_name = consumer_name
        self.redis: Optional[aioredis.Redis] = None
        self.running = False

    async def initialize(self):
        self.redis = aioredis.from_url(REDIS_COMMENT_URL, decode_responses=True)

        # Tạo consumer group nếu chưa có
        try:
            await self.redis.xgroup_create(
                self.stream_name, self.consumer_group, id="0", mkstream=True
            )
            print(f"✅ Created consumer group: {self.consumer_group}")
        except Exception as e:
            if "BUSYGROUP" not in str(e):
                print(f"⚠️ xgroup_create error: {e}")

    async def update_job_status(
        self,
        job_id: str,
        status: str,
        result: Optional[Dict] = None,
        error: Optional[str] = None
    ):
        """Update job tracking in Redis"""
        tracking_key = f"{JOB_TRACKING_COMMENT}{job_id}"
        
        update_data = {
            "status": status,
            "updated_at": datetime.utcnow().isoformat()
        }
        
        if result:
            update_data["result"] = json.dumps(result)
        
        if error:
            update_data["error"] = error
        
        await self.redis.hset(tracking_key, mapping=update_data)

    async def start(self):
        await self.initialize()
        self.running = True

        print(f"\n{'='*70}")
        print(f"🚀 COMMENT WORKER STARTED")
        print(f"{'='*70}")
        print(f"   Stream: {self.stream_name}")
        print(f"   Consumer Group: {self.consumer_group}")
        print(f"   Consumer Name: {self.consumer_name}")
        print(f"   Redis: {REDIS_COMMENT_URL}")
        print(f"{'='*70}\n")

        while self.running:
            try:
                messages = await self.redis.xreadgroup(
                    self.consumer_group,
                    self.consumer_name,
                    {self.stream_name: ">"},
                    count=1,
                    block=1000,
                )

                if not messages:
                    continue

                for stream, message_list in messages:
                    for message_id, message_data in message_list:
                        await self.process_message(message_id, message_data)
                        # ack
                        await self.redis.xack(
                            self.stream_name, self.consumer_group, message_id
                        )

            except Exception as e:
                print(f"❌ Worker error: {e}")
                import traceback

                traceback.print_exc()
                await asyncio.sleep(5)

    async def process_message(self, message_id: str, message_data: Dict[str, str]):
        raise NotImplementedError

    async def stop(self):
        self.running = False
        if self.redis:
            await self.redis.close()

# ============================================================================
# TEXT COMMENT WORKER
# ============================================================================

class TextCommentQueueWorker(BaseQueueWorker):
    """
    Worker chỉ xử lý TEXT:
    - 1 field `text` (string) cho mỗi job.
    - Backward-compatible: nếu có `text_list` là JSON array → lấy phần tử đầu.
    """

    def __init__(
        self,
        worker_id: int,
        text_comment_service: CommentFromContentService,
    ):
        super().__init__(
            stream_name=TEXT_COMMENT_QUEUE_STREAM,
            consumer_group=COMMENT_TEXT_CONSUMER_GROUP,
            consumer_name=f"text_comment_worker_{worker_id}",
        )
        self.worker_id = worker_id
        self.text_comment_service = text_comment_service

    async def process_message(self, message_id: str, message_data: Dict[str, str]):
        """
        message_data expected keys:
        - job_id
        - post_id
        - trace_id
        - callback_url
        - text  (1 string)  <-- chính
        (legacy: text_list (JSON array string) -> sẽ lấy phần tử đầu nếu có)
        """

        job_id = message_data.get("job_id")
        post_id = message_data.get("post_id")
        trace_id = message_data.get("trace_id") or job_id
        target_lang = message_data.get("target_lang")

        print(f"\n{'='*70}")
        print(f"📝 PROCESSING TEXT COMMENT JOB")
        print(f"{'='*70}")
        print(f"   Worker: {self.consumer_name}")
        print(f"   Job ID: {job_id}")
        print(f"   Post ID: {post_id}")
        print(f"   Trace ID: {trace_id}")
        print(f"{'='*70}")

        # Lấy single text content (không dùng list nữa)
        text_content = message_data.get("content") or ""

        # Nếu không có text -> đánh dấu no_text_comments
        if not text_content.strip():
            print("\n⚠️ No text content provided, mark job as no_text_comments.")
            await self.update_job_status(job_id=job_id,
                                         status="failed",
                                         error="No text content provided, mark job as no_text_comments.")
            await CallbackService.send_comment(redis=self.redis,
                                               trace_id=trace_id,
                                               post_id=post_id                                               
                                               )
            return

        # Gọi text_comment_service trên 1 content
        text_comments: List[str] = []
        if self.text_comment_service is not None:
            try:
                print("\n[TEXT] Generating comments from single content...")
                text_comments = self.text_comment_service.generate_comments(
                        content=text_content,
                        target_lang=target_lang
                    )
                
                print(f"   → Got {len(text_comments)} text comments.")
            except Exception as e:
                print(f"   ❌ Error in text_comment_service: {e}")

        if not text_comments:
            print("\n⚠️ No text comments generated.")
            await self.update_job_status(job_id=job_id,
                                         status="failed",
                                         error="⚠️ No text comments generated.")
            
            await CallbackService.send_comment(redis=self.redis,
                                               trace_id=trace_id,
                                               post_id=post_id                                               
                                               )
            return

        # Updating tracking
        await self.update_job_status(job_id=job_id,
                                    status="complete",
                                    result=text_comments)

        # 5) Gửi callback 
        await CallbackService.send_comment(redis=self.redis,
                                        trace_id=trace_id,
                                        post_id=post_id                                               
                                        )        

        print(f"\n{'='*70}")
        print(f"✅ TEXT COMMENT JOB COMPLETED for post {post_id}")
        print(f"{'='*70}\n")


# ============================================================================
# MEDIA COMMENT WORKER (IMAGE + VIDEO)
# ============================================================================

class MediaCommentQueueWorker(BaseQueueWorker):
    """
    Worker xử lý MEDIA:
    - image_url (string, 1 URL hoặc legacy JSON array -> lấy phần tử đầu)
    - video_url (string, 1 URL hoặc legacy JSON array -> lấy phần tử đầu)

    Một job ~ một post.
    Mỗi post: random từ 3–7 comment media, dàn đều giữa image/video nếu có.
    """

    def __init__(
        self,
        worker_id: int,
        image_comment_service: CommentFromImagesService,
        video_comment_service: CommentFromVideosService,
    ):
        super().__init__(
            stream_name=MEDIA_COMMENT_QUEUE_STREAM,
            consumer_group=COMMENT_MEDIA_CONSUMER_GROUP,
            consumer_name=f"media_comment_worker_{worker_id}",
        )
        self.worker_id = worker_id
        self.image_comment_service = image_comment_service
        self.video_comment_service = video_comment_service

    async def process_message(self, message_id: str, message_data: Dict[str, str]):
        """
        message_data expected keys:
        - job_id
        - post_id
        - trace_id
        - target_lang 
        - image_url (1 URL string, hoặc JSON array string -> lấy phần tử đầu)
        - video_url (1 URL string, hoặc JSON array string -> lấy phần tử đầu)
        """

        job_id = message_data.get("job_id")
        post_id = message_data.get("post_id")
        trace_id = message_data.get("trace_id") or job_id
        target_lang = message_data.get("target_lang")

        print(f"\n{'='*70}")
        print(f"🖼️🎥 PROCESSING MEDIA COMMENT JOB")
        print(f"{'='*70}")
        print(f"   Worker: {self.consumer_name}")
        print(f"   Job ID: {job_id}")
        print(f"   Post ID: {post_id}")
        print(f"   Trace ID: {trace_id}")
        print(f"{'='*70}")

        # Parse image_url & video_url: chỉ lấy 1 URL, nhưng hỗ trợ legacy JSON array
        raw_image = message_data.get("image_url")
        raw_video = message_data.get("video_url")

        image_url: Optional[str] = None
        video_url: Optional[str] = None

        if raw_image:
            try:
                parsed = json.loads(raw_image)
                if isinstance(parsed, list) and parsed:
                    image_url = str(parsed[0])
                    print("   ℹ️ Using first image URL from legacy image_url list.")
                else:
                    image_url = str(raw_image)
            except json.JSONDecodeError:
                image_url = str(raw_image)

        if raw_video:
            try:
                parsed = json.loads(raw_video)
                if isinstance(parsed, list) and parsed:
                    video_url = str(parsed[0])
                    print("   ℹ️ Using first video URL from legacy video_url list.")
                else:
                    video_url = str(raw_video)
            except json.JSONDecodeError:
                video_url = str(raw_video)

        # Nếu không có media -> đánh dấu no_media_comments
        if not image_url and not video_url:
            print("\n⚠️ No image/video url provided, mark job as no_media_comments.")            
            await self.update_job_status(job_id=job_id,
                                         status="failed",
                                         error="⚠️ No image/video url provided, mark job as no_media_comments.")
            
            await CallbackService.send_comment(redis=self.redis,
                                               trace_id=trace_id,
                                               post_id=post_id                                               
                                               )
            return

        # Gọi 2 service image/video để lấy pool comment
        image_comments: List[str] = []
        video_comments: List[str] = []

        # --- Image comments ---
        if image_url and self.image_comment_service is not None:
            try:
                image = download_image_from_url(image_url)
                if not image:
                    raise Exception(f"Failed to download image from: {image_url}")
                
                validate_image(image)

                print("\n[IMAGE] Generating comments from single image source...")
                image_comments = self.image_comment_service.generate_comments_from_image(
                        image=image,
                        max_comments=3,
                        target_lang=target_lang
                    )
                
                print(f"   → Got {len(image_comments)} image comments.")
            except Exception as e:
                print(f"   ❌ Error in image_comment_service: {e}")

        # --- Video comments ---
        if video_url and self.video_comment_service is not None:
            try:
                response = requests.get(video_url, timeout=30, stream=True)
                response.raise_for_status()
                temp_video_path = None
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_file:
                    temp_video_path = temp_file.name
                    for chunk in response.iter_content(chunk_size=8192):
                        temp_file.write(chunk)
                
                print(f"   ✅ Video downloaded to: {temp_video_path}")

                print("\n[VIDEO] Generating comments from single video source...")
                vid_result = self.video_comment_service.generate_comments_from_video(
                        video_path=temp_video_path,
                        target_lang=target_lang
                    )
                
                frame_comments = vid_result.frame_comments
                audio_comment = vid_result.audio_comment
                if frame_comments:
                    video_comments.extend(frame_comments)
                if audio_comment:
                    video_comments.append(audio_comment)

                print(f"   → Got {len(video_comments)} video comments.")
            except Exception as e:
                print(f"   ❌ Error in video_comment_service: {e}")
            finally:
                # Cleanup temp video file
                if temp_video_path:
                    try:
                        if os.path.exists(temp_video_path):
                            os.remove(temp_video_path)
                            print(f"   🗑️  Cleaned up temp file: {temp_video_path}")
                    except:
                        pass

        total_available = len(image_comments) + len(video_comments)
        if total_available == 0:
            print("\n⚠️ No media comments generated from any source.")
            await self.update_job_status(job_id=job_id,
                                         status="failed",
                                         error="⚠️ No media comments generated from any source.")
            
            await CallbackService.send_comment(redis=self.redis,
                                               trace_id=trace_id,
                                               post_id=post_id                                               
                                               )
            return

        # Updating tracking
        await self.update_job_status(job_id=job_id,
                                    status="complete",
                                    result=video_comments)
        
        await self.update_job_status(job_id=job_id,
                                    status="complete",
                                    result=image_comments)
        
        await CallbackService.send_comment(redis=self.redis,
                                            trace_id=trace_id,
                                            post_id=post_id                                               
                                            )

        print(f"\n{'='*70}")
        print(f"✅ MEDIA COMMENT JOB COMPLETED for post {post_id}")
        print(f"{'='*70}\n")


# ============================================================================
# WORKER MANAGER
# ============================================================================

class CommentWorkerManager:
    """
    Quản lý nhiều TextCommentQueueWorker và MediaCommentQueueWorker.
    - Khởi tạo 3 service comment (text / image / video)
    - Start nhiều worker song song cho từng loại.
    """

    def __init__(
        self,
        num_text_workers: int = 1,
        num_media_workers: int = 1,
    ):
        self.num_text_workers = num_text_workers
        self.num_media_workers = num_media_workers

        self.workers: List[BaseQueueWorker] = []

        # 3 service chính
        self.text_comment_service: Any = None
        self.image_comment_service: Any = None
        self.video_comment_service: Any = None

    def initialize_services(self):
        """
        Khởi tạo 3 service tạo comment từ text, image, video.
        """
        from src.services.comment_from_text import CommentFromContentService
        from src.services.comment_from_image import CommentFromImagesService
        from src.services.comment_from_video import CommentFromVideosService

        print(f"\n{'='*70}")
        print(f"🔧 INITIALIZING SERVICES INTERATION COMMENT")
        print(f"{'='*70}")

        settings = get_settings()
        
        # Initialize Ollama client
        ollama_base_url = settings.ollama_base_url
        if not ollama_base_url.endswith('/v1'):
            ollama_base_url = f"{ollama_base_url}/v1"
        ollama_client = OpenAI(base_url=ollama_base_url, api_key=settings.ollama_api_key)

        print("    Initialize Ollama client")
        print(f"   Ollama URL: {ollama_base_url}")
        print(f"   Text Model: {settings.ollama_text_model}")
        print(f"   VLM Model: {settings.ollama_vlm_model}")

         # Initialize text service
        self.moderation_text_service = TextModerationService(
            ollama_client,
            settings.ollama_text_model
        )
        print(f"   ✅ TextModerationService initialized")
        
        # Initialize image service
        self.moderation_image_service = ImageModerationService(
            ollama_client,
            settings.ollama_vlm_model
        )
        print(f"   ✅ ImageModerationService initialized")       

        # Initialize ASR and video services
        asr_service = ASRService(settings.whisper_model_id, settings.device)
        print(f"   ✅ ASRService initialized")

        self.moderation_video_service = VideoModerationService(
            self.moderation_text_service,
            self.moderation_image_service,
            asr_service,
            enable_final_validation=settings.enable_video_final_validation
        )
        print(f"   ✅ VideoModerationService initialized")

        self.text_comment_service = CommentFromContentService(
            ollama_client,
            settings.ollama_text_model
        )
        print(f"   ✅ Comment From Content Service initialized")

        self.image_comment_service = CommentFromImagesService(
            ollama_client,
            settings.ollama_vlm_model,
            image_moderation_service=self.moderation_image_service
        )
        print(f"   ✅ Comment From Images Service initialized")

        self.video_comment_service = CommentFromVideosService(
            text_comment_service=self.text_comment_service,
            image_comment_service=self.image_comment_service,
            image_moderation_service=self.moderation_image_service,
            text_moderation_service=self.moderation_text_service,
            asr_service=asr_service,
            max_first_frames=10
        )
        print(f"   ✅ Comment From Videos Service initialized")

        print(f"{'='*70}\n")

    async def start_all(self):
        self.initialize_services()

        # Tạo text workers
        for i in range(self.num_text_workers):
            worker = TextCommentQueueWorker(
                worker_id=i,
                text_comment_service=self.text_comment_service,
            )
            self.workers.append(worker)

        # Tạo media workers
        for j in range(self.num_media_workers):
            worker = MediaCommentQueueWorker(
                worker_id=j,
                image_comment_service=self.image_comment_service,
                video_comment_service=self.video_comment_service,
            )
            self.workers.append(worker)

        print(f"\n{'='*70}")
        print(
            f"🚀 STARTING {self.num_text_workers} TEXT WORKERS "
            f"AND {self.num_media_workers} MEDIA WORKERS"
        )
        print(f"{'='*70}\n")

        tasks = [w.start() for w in self.workers]
        await asyncio.gather(*tasks)

    async def stop_all(self):
        print("\n🛑 Stopping comment workers...")
        for w in self.workers:
            await w.stop()
        print("✅ All comment workers stopped")

