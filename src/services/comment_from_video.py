import os
import random
import tempfile
from typing import List, Optional, Dict, Any
import cv2
from moviepy.editor import VideoFileClip
from PIL import Image
from pydantic import BaseModel, Field
from openai import OpenAI

from src.utils.config import get_settings
from src.utils.file_utils import safe_remove_file
from src.utils.logging_utils import structured_logger
from src.services.asr_service import ASRService
from src.schemas.models import KeyframeMethod, SingleVideoCommentInfo
from src.services.keyframe_detectors import create_keyframe_detector
from src.services.video_moderation import VideoModerationService
from src.services.text_moderation import TextModerationService
from src.services.image_moderation import ImageModerationService
from src.services.comment_from_text import CommentFromContentService
from src.services.comment_from_image import CommentFromImagesService

MAX_FRAME_COMMENTS = 2

class CommentFromVideosService:
    """
    Service tạo comment từ **1 video** mỗi lần.

    Phụ thuộc vào:
    - ASRService: chuyển audio → text
    - text_comment_service: CommentFromContentService
        + method: generate_comments(content: str, target_lang: str) -> List[str]
    - image_comment_service: CommentFromImagesService
        + method: generate_comments_from_image(image: PIL.Image, max_comments: int, target_lang: Optional[str])
    - video_moderation_service: VideoModerationService
        + method: moderate(video_path=..., ...) → VideoModerationResponse (có field decision)

    ⚠️ QUY TẮC:
    - text_comment_service: chỉ được dùng trong STEP 1 (AUDIO → COMMENT)
    - image_comment_service: chỉ được dùng trong STEP 2 (FRAMES/KEYFRAMES → COMMENTS)
    - video_moderation_service.moderate:
        + Nếu decision != "approve" → KHÔNG tạo comment.
    """

    def __init__(
        self,
        asr_service: ASRService,
        text_comment_service: CommentFromContentService,
        image_comment_service: CommentFromImagesService,
        text_moderation_service: TextModerationService,
        image_moderation_service: ImageModerationService,
        max_first_frames: Optional[int] = 10,
    ):
        self.asr_service = asr_service
        # 🔒 TEXT SERVICE CHỈ DÙNG CHO AUDIO
        self.text_comment_service = text_comment_service
        # 🔒 IMAGE SERVICE CHỈ DÙNG CHO FRAME
        self.image_comment_service = image_comment_service
        # 🔒 VIDEO MODERATION SERVICE
        self.video_moderation_service = VideoModerationService(
            text_service=text_moderation_service,
            image_service=image_moderation_service,
            asr_service=asr_service,
        )

        self.max_first_frames = max_first_frames
        self.settings = get_settings()

        print("\n" + "=" * 70)
        print("🎥 CommentFromVideosService initialized")
        print("=" * 70)
        print(f"   Max first frames/keyframes per video for comments: {max_first_frames}")
        print("=" * 70 + "\n")

    # ------------------------------------------------------------------
    # PUBLIC API 
    # ------------------------------------------------------------------

    def generate_comments_from_video(
        self,
        video_path: str,
        keyframe_method: KeyframeMethod = KeyframeMethod.SCENE,
        sampling_fps: float = 0.5,
        scene_detector_type: str = "content",
        scene_threshold: float = 27.0,
        min_scene_length: float = 1.0,
        enable_policy_check: Optional[bool] = None,
        target_lang: Optional[str] = "ENGLISH",
    ) -> SingleVideoCommentInfo:
        """
        Tạo comment cho **1 video**.

        Flow:
        - STEP 0: Dùng VideoModerationService.moderate để kiểm tra video:
            + Nếu decision != "approve" → không tạo comment.
        - STEP 1: 1 comment từ audio (nếu transcript phù hợp) → TEXT SERVICE.
        - STEP 2: tối đa 2 comment từ keyframe/frame → CommentFromImagesService (per-frame).

        Args:
            video_path: đường dẫn video (local path)
            keyframe_method: phương pháp chọn keyframe (UNIFORM/DIFFERENCE/SCENE)
            sampling_fps: fps dùng cho UNIFORM
            scene_detector_type, scene_threshold, min_scene_length:
                tham số cho SCENE detector
            enable_policy_check: truyền xuống VideoModerationService.moderate
            target_lang: ngôn ngữ mong muốn cho comment image & audio

        Return:
            SingleVideoCommentInfo
        """
        print("\n" + "=" * 70)
        print("🎬 GENERATE COMMENTS FROM SINGLE VIDEO")
        print("=" * 70)
        print(f"   Video: {video_path}")
        print(f"   Keyframe method: {keyframe_method.value}")
        print("=" * 70)

        if not video_path or not os.path.exists(video_path):
            print("   ❌ Video file not found, skip.")
            return SingleVideoCommentInfo(
                video_path=video_path,
                audio_comment=None,
                frame_comments=[],
                used_frame_count=0,
                transcript_preview=None,
            )

        # ------------------------------------------------------------------
        # STEP 0: VIDEO MODERATION CHECK (DÙNG VideoModerationService)
        # ------------------------------------------------------------------
        print("\n[STEP 0] VIDEO MODERATION → CHECK DECISION")
        try:
            moderation_resp = self.video_moderation_service.moderate(
                video_path=video_path,
                sampling_fps=sampling_fps,
                keyframe_method=keyframe_method,
                scene_detector_type=scene_detector_type,
                scene_threshold=scene_threshold,
                min_scene_length=min_scene_length,
                enable_policy_check=enable_policy_check,
                progress_callback=None,
                job_id=None,
            )
        except TypeError:
            # fallback nếu signature khác
            moderation_resp = self.video_moderation_service.moderate(
                video_path=video_path,
                sampling_fps=sampling_fps,
                keyframe_method=keyframe_method,
                scene_detector_type=scene_detector_type,
                scene_threshold=scene_threshold,
                min_scene_length=min_scene_length,
                enable_policy_check=enable_policy_check,
            )
        except Exception as e:
            print(f"   ❌ Error when calling VideoModerationService.moderate: {e}")
            # An toàn nhất là KHÔNG sinh comment nếu moderation lỗi
            return SingleVideoCommentInfo(
                video_path=video_path,
                audio_comment=None,
                frame_comments=[],
                used_frame_count=0,
                transcript_preview=None,
            )

        decision = (moderation_resp.overall_decision or "").lower()
        print(f"   🔎 Moderation decision: {moderation_resp.overall_decision}")
        print(f"   🔎 Category: {getattr(moderation_resp, 'category', None)}")
        print(f"   🔎 Category code: {getattr(moderation_resp, 'category_code', None)}")
        print(f"   🔎 Confidence: {getattr(moderation_resp, 'confidence', None)}")
        print(f"   🔎 Reasoning: {getattr(moderation_resp, 'reasoning', None)}")

        if decision != "approve":
            print("\n⚠️ Video is NOT approved for comments. Skip all comment generation.")
            return SingleVideoCommentInfo(
                video_path=video_path,
                audio_comment=None,
                frame_comments=[],
                used_frame_count=0,
                transcript_preview=None,
            )

        # ------------------------------------------------------------------
        # STEP 1: TRANSCRIPT AUDIO → COMMENT (TEXT SERVICE)
        # ------------------------------------------------------------------
        audio_comment: Optional[str] = None
        frame_comments: List[str] = []
        transcript_preview: Optional[str] = None

        print("\n[STEP 1] AUDIO → TRANSCRIPT → COMMENT (TEXT SERVICE)")
        transcript = moderation_resp.transcript or ""

        if transcript and transcript.strip():
            transcript_preview = transcript[:200] + ("..." if len(transcript) > 200 else "")
            print(f"   📝 Transcript preview: {transcript_preview}")

            try:
                text_result = self.text_comment_service.generate_comments(
                    content=transcript,
                    target_lang=target_lang,
                    need_moderation=False
                )
                if text_result:
                    audio_comment = random.choice(text_result)
                    print(f"   ✅ Audio comment: {audio_comment}")
                else:
                    print("   ℹ️ Transcript hasn't a positive comment.")
            except Exception as e:
                print(f"   ❌ Error when generating comment from transcript: {e}")
        else:
            print("   ℹ️ No usable transcript, skip audio comment.")

        # ------------------------------------------------------------------
        # STEP 2: KEYFRAMES → IMAGE COMMENTS (CommentFromImagesService, tối đa 2)
        # ------------------------------------------------------------------
        print("\n[STEP 2] KEYFRAMES → IMAGE COMMENTS (CommentFromImagesService)")
        frames = self._extract_comment_frames_via_keyframes(
            video_path=video_path,
            keyframe_method=keyframe_method,
            sampling_fps=sampling_fps,
            scene_detector_type=scene_detector_type,
            scene_threshold=scene_threshold,
            min_scene_length=min_scene_length,
        )
        used_frame_count = len(frames)
        print(f"   📸 Using {used_frame_count} keyframes for comments.")

        if frames:
            for idx, frame_img in enumerate(frames, 1):
                if idx > MAX_FRAME_COMMENTS:
                    break

                print(
                    f"\n   [FRAME {idx+1}/{used_frame_count}] "
                    f"Generating comments via CommentFromImagesService..."
                )
                try:
                    img_cmts: List[str] = self.image_comment_service.generate_comments_from_image(
                        image=frame_img,
                        max_comments=2,
                        target_lang=target_lang,
                        need_moderation=False
                    )
                    if img_cmts:
                        frame_comments.extend(img_cmts)
                        print(f"      ✅ Got {len(img_cmts)} comments from this frame.")
                    else:
                        print("      ℹ️ No comments generated for this frame.")
                except Exception as e:
                    print(f"      ❌ Error when generating comments for frame {idx+1}: {e}")
        else:
            print("   ℹ️ No keyframes extracted, skip frame comments.")

        if len(frame_comments) >= 2:
            frame_comments = random.sample(frame_comments,2)

        print("\n🎯 DONE: Generated comments for single approved video.")
        return SingleVideoCommentInfo(
            video_path=video_path,
            audio_comment=audio_comment,
            frame_comments=frame_comments,
            used_frame_count=used_frame_count,
            transcript_preview=transcript_preview,
        )

    # ------------------------------------------------------------------
    # AUDIO HELPERS
    # ------------------------------------------------------------------

    def _extract_and_transcribe_audio(self, video_path: str) -> Optional[str]:
        """
        Tách audio từ video → WAV tạm → dùng ASRService.transcribe() → text.
        """
        clip = None
        temp_audio_path: Optional[str] = None

        try:
            clip = VideoFileClip(video_path)

            if clip.audio is None:
                structured_logger.info("No audio track found for comment generation")
                return None

            # Tạo file WAV tạm
            temp_audio_fd, temp_audio_path = tempfile.mkstemp(
                suffix=".wav",
                prefix="comment_audio_",
            )
            os.close(temp_audio_fd)

            print(f"   🎧 Exporting audio to: {temp_audio_path}")
            clip.audio.write_audiofile(
                temp_audio_path,
                codec="pcm_s16le",
                logger=None,
                verbose=False,
                fps=16000,
            )

            # Transcribe bằng ASRService
            print("   🧠 Transcribing audio...")
            transcript = self.asr_service.transcribe(temp_audio_path)
            if not transcript or not transcript.strip():
                print("   ℹ️ No speech detected or empty transcript.")
                return None

            print(f"   ✅ Transcript length: {len(transcript)} chars")
            return transcript

        except Exception as e:
            structured_logger.error(f"Audio extract/transcribe error for comment: {e}")
            print(f"   ❌ Audio extract/transcribe error: {e}")
            return None

        finally:
            if temp_audio_path:
                safe_remove_file(temp_audio_path)
            if clip:
                try:
                    clip.close()
                    del clip
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # FRAME / KEYFRAME HELPERS
    # ------------------------------------------------------------------

    def _extract_comment_frames_via_keyframes(
        self,
        video_path: str,
        keyframe_method: KeyframeMethod,
        sampling_fps: float,
        scene_detector_type: str,
        scene_threshold: float,
        min_scene_length: float,
    ) -> List[Image.Image]:
        """
        Dùng chung logic keyframe như VideoModerationService để lấy frame
        cho việc sinh comment (không moderate ở đây).

        Trả về:
            List[PIL.Image] với số lượng:
            - Nếu self.max_first_frames is None hoặc <= 0 → lấy ALL keyframes
            - Ngược lại → limit theo self.max_first_frames
        """
        print(f"\n   🎯 Keyframe method for comments: {keyframe_method.value}")

        # 1) Detect keyframes
        if keyframe_method == KeyframeMethod.UNIFORM:
            print(f"   ⏱️  UNIFORM SAMPLING @ {sampling_fps} fps")
            frames = self._extract_frames(video_path, sampling_fps)
            keyframes = self._frames_to_keyframes(frames)

        elif keyframe_method == KeyframeMethod.DIFFERENCE:
            print(f"   🔍 FRAME DIFFERENCE MODE")
            detector = create_keyframe_detector("difference")
            keyframes = detector.detect(video_path)

        elif keyframe_method == KeyframeMethod.SCENE:
            print(f"   🎬 SCENE DETECTION MODE")
            detector = create_keyframe_detector(
                "scene",
                detector_type=scene_detector_type,
                threshold=scene_threshold,
                min_scene_length=min_scene_length,
            )
            keyframes = detector.detect(video_path)

        else:
            raise ValueError(f"Unknown keyframe method: {keyframe_method}")

        print(f"   ✅ Total keyframes detected: {len(keyframes)}")

        # 2) Limit số keyframe dùng cho comment
        if self.max_first_frames is None or self.max_first_frames <= 0:
            selected_keyframes = keyframes
            print("   📌 max_first_frames is None/<=0 → use ALL keyframes for comments.")
        else:
            selected_keyframes = keyframes[: self.max_first_frames]
            print(
                f"   📌 Using first {len(selected_keyframes)} keyframes "
                f"(configured max_first_frames = {self.max_first_frames})"
            )

        images: List[Image.Image] = []

        for i, kf in enumerate(selected_keyframes):
            img = kf.get("image")
            if isinstance(img, Image.Image):
                images.append(img)
            else:
                # fallback nếu detector trả ndarray (BGR)
                try:
                    if hasattr(img, "shape"):
                        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        pil_img = Image.fromarray(rgb)
                        images.append(pil_img)
                except Exception:
                    continue

        return images

    def _extract_frames(
        self,
        video_path: str,
        sampling_fps: float,
    ) -> List[Dict]:
        """
        Extract frames từ video theo uniform sampling (giống VideoModerationService._extract_frames).

        Args:
            video_path: Path to input video file
            sampling_fps: Frames per second to extract

        Returns:
            List of frame dictionaries với timestamp và PIL image:
            {
                "timestamp_sec": float,
                "image": PIL.Image
            }
        """
        cap = None
        try:
            cap = cv2.VideoCapture(video_path)

            if not cap.isOpened():
                structured_logger.error("Failed to open video file for comment frames")
                return []

            frames: List[Dict] = []
            frame_count = 0
            video_fps = cap.get(cv2.CAP_PROP_FPS) or 30
            interval = max(1, int(video_fps / sampling_fps))

            structured_logger.info(
                f"[CommentFromVideosService] Extracting frames: video_fps={video_fps:.2f}, interval={interval}"
            )

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Sample frame at specified interval
                if frame_count % interval == 0:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil_image = Image.fromarray(rgb_frame)
                    timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

                    frames.append({
                        "timestamp_sec": timestamp,
                        "image": pil_image
                    })

                frame_count += 1

            structured_logger.info(
                f"[CommentFromVideosService] Extracted {len(frames)} frames from {frame_count} total frames"
            )
            return frames

        except Exception as e:
            structured_logger.error(f"Frame extraction error for comments: {e}")
            return []
        finally:
            if cap is not None:
                try:
                    cap.release()
                    del cap
                except Exception:
                    pass

    def _frames_to_keyframes(self, frames: List[Dict]) -> List[Dict]:
        """
        Convert uniform frames sang định dạng keyframe giống VideoModerationService._frames_to_keyframes.
        """
        return [
            {
                "frame_index": i,
                "timestamp": f["timestamp_sec"],
                "image": f["image"],
                "importance_score": 0.5,
                "metadata": {"method": "uniform"},
            }
            for i, f in enumerate(frames)
        ]
