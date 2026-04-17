import os
import time
from pathlib import Path
from typing import Optional, Callable

from src.schemas.models import (
    ModerationCategory,
    CATEGORY_DISPLAY_NAMES,
    TextModerationResponse,   # nhớ import thêm
    AudioModerationResponse,  # schema audio tổng
)
from src.services.text_moderation import TextModerationService
from src.services.asr_service import ASRService
from src.utils.logging_utils import structured_logger
from src.utils.config import get_settings


class AudioModerationService:
    def __init__(
        self,
        text_service: TextModerationService,
        asr_service: ASRService,
    ):
        """
        Service chỉ dùng để moderation AUDIO (file .wav/.mp3/...).
        Flow:
        1) ASR -> transcript
        2) TextModerationService.moderate(transcript)
        """
        self.text_service = text_service
        self.asr_service = asr_service
        self.settings = get_settings()
        structured_logger.info("AudioModerationService initialized successfully")

    def moderate(
        self,
        audio_path: str,
        progress_callback: Optional[Callable[[int, int], None]] = None,  # để tương thích, thực ra không dùng
        job_id: Optional[str] = None,
        enable_policy_check: Optional[bool] = None,
    ) -> AudioModerationResponse:
        """
        Moderation cho 1 file audio:
        - audio_path: đường dẫn file audio (server đã lưu sẵn).
        """
        worker_name = f"AudioMod-{job_id[:8] if job_id else 'unknown'}"
        start_time = time.time()

        self._print_header(audio_path, job_id, worker_name)

        if not audio_path or not os.path.exists(audio_path):
            structured_logger.error(f"Audio file not found: {audio_path}", worker_name=worker_name)
            return self._create_error_response("Audio file not found")

        audio_start = time.time()
        text_result, transcript = self._moderate_audio(
            audio_path=audio_path,
            worker_name=worker_name,
            enable_policy_check=enable_policy_check,
        )
        audio_time = time.time() - audio_start
        print(f"\n⏱️  Audio processing time: {audio_time:.2f}s")

        total_time = time.time() - start_time
        print(f"   🎯 Total Processing Time: {total_time:.2f}s")
        print(f"{'=' * 70}")

        self._print_final_result(text_result, transcript)

        structured_logger.info(
            "Audio moderation completed",
            worker_name=worker_name,
            total_time=total_time,
            decision=text_result.category_code,
        )

        return AudioModerationResponse(
            transcript=transcript,
            category=text_result.category,
            category_code=text_result.category_code,
            confidence=text_result.confidence,
            reasoning=text_result.reasoning,
            decision=text_result.decision,
            has_audio=bool(transcript),
        )

    # --------------------------------------------------------------------- #
    # CORE AUDIO LOGIC
    # --------------------------------------------------------------------- #

    def _moderate_audio(
        self,
        audio_path: str,
        worker_name: str,
        enable_policy_check: Optional[bool] = None,
    ) -> tuple[TextModerationResponse, str]:
        """
        1) Transcribe audio -> transcript
        2) Moderate transcript -> TextModerationResponse
        """
        print(f"\n{'=' * 70}")
        print(f"🔊 AUDIO PROCESSING")
        print(f"{'=' * 70}")

        structured_logger.info("Starting audio transcription", worker_name=worker_name)

        try:
            # 1. Transcribe
            transcription_start = time.time()
            transcript = self.asr_service.transcribe(audio_path)
            transcription_time = time.time() - transcription_start

            if not transcript:
                print("   ℹ️  No speech detected")
                safe_result = TextModerationResponse(
                    category=CATEGORY_DISPLAY_NAMES[ModerationCategory.SAFE],
                    category_code=ModerationCategory.SAFE.value,
                    confidence=1.0,
                    reasoning="No speech detected",
                )
                return safe_result, ""

            print(f"   ⏱️  Transcription time: {transcription_time:.2f}s")
            print(f"   📝 Transcript length: {len(transcript)} characters")
            preview = transcript[:500] + ("..." if len(transcript) > 500 else "")
            print(f"   📄 Preview: {preview}")

            structured_logger.info(
                "Transcription completed",
                worker_name=worker_name,
                duration=transcription_time,
                length=len(transcript),
            )

            # 2. Moderate transcript
            moderation_start = time.time()
            result = self.text_service.moderate(
                transcript,
                enable_policy_check=enable_policy_check,
            )
            moderation_time = time.time() - moderation_start

            print(f"   ⏱️  Moderation time: {moderation_time:.2f}s")
            print(f"   🎯 Result: {result.category} (confidence: {result.confidence:.0%})")
            print(f"   💭 Reasoning: {result.reasoning}")
            print(f"{'=' * 70}")

            structured_logger.info(
                "Audio moderation finished",
                worker_name=worker_name,
                category=result.category_code,
                confidence=result.confidence,
            )

            return result, transcript

        except Exception as e:
            structured_logger.error(f"Audio moderation error: {e}", worker_name=worker_name)
            print(f"   ❌ Error: {e}")
            print(f"{'=' * 70}")
            error_result = TextModerationResponse(
                category=CATEGORY_DISPLAY_NAMES[ModerationCategory.SAFE],
                category_code=ModerationCategory.SAFE.value,
                confidence=0.5,
                reasoning=f"Audio processing error: {str(e)[:80]}",
            )
            return error_result, ""

    # --------------------------------------------------------------------- #
    # ERROR & PRINT HELPERS
    # --------------------------------------------------------------------- #

    def _create_error_response(self, error_message: str) -> AudioModerationResponse:
        """
        Tạo response khi có lỗi trước khi moderation được chạy.
        """
        structured_logger.error(f"Creating audio error response: {error_message}")

        error_text = TextModerationResponse(
            category="Error",
            category_code="error",
            confidence=0.0,
            reasoning=error_message,
        )

        # ⚠️ Chỉnh lại field cho đúng schema AudioModerationResponse của Ngài
        return AudioModerationResponse(
            transcript="",
            category=error_text.category,
            category_code=error_text.category_code,
            confidence=error_text.confidence,
            reasoning=error_text.reasoning,
            has_audio=False,
        )

    def _print_header(self, audio_path: str, job_id: Optional[str], worker_name: str) -> None:
        print(f"\n{'=' * 70}")
        print(f"🎧 AUDIO MODERATION START")
        print(f"{'=' * 70}")
        print(f"   📁 File: {Path(audio_path).name}")
        print(f"   🆔 Job ID: {job_id}")
        print(f"   👷 Worker: {worker_name}")
        print(f"{'=' * 70}")

    def _print_final_result(self, result: TextModerationResponse, transcript: str) -> None:
        print(f"\n{'=' * 70}")
        print(f"✅ MODERATION RESULT: {result.category}")
        print(f"{'=' * 70}")
        print(f"   Code: {result.category_code}")
        print(f"   Confidence: {result.confidence:.0%}")
        print(f"   Reasoning: {result.reasoning}")
        print(f"   Has transcript: {'YES' if transcript else 'NO'}")
        print(f"{'=' * 70}\n")
