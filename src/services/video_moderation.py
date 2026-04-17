"""
Video content moderation service with intelligent keyframe detection.

This service provides comprehensive video moderation by:
1. Extracting and moderating audio transcripts
2. Selecting keyframes using various detection methods (uniform, difference, scene)
3. Moderating visual content in keyframes
4. Aggregating results with detailed reporting
"""
import os
import cv2
import tempfile
import time
from pathlib import Path
from PIL import Image
from typing import List, Dict, Optional, Callable
from moviepy.editor import VideoFileClip

from src.schemas.models import (
    ModerationCategory,
    CATEGORY_DISPLAY_NAMES,
    KeyframeMethod,
    TextModerationResponse,
    FrameModerationResult,
    VideoModerationSummary,
    VideoModerationResponse,
)
from src.services.text_moderation import TextModerationService
from src.services.image_moderation import ImageModerationService
from src.services.video_final_validation import FinalVideoDecision
from src.services.asr_service import ASRService
from src.services.keyframe_detectors import create_keyframe_detector
from src.utils.logging_utils import structured_logger
from src.utils.file_utils import safe_remove_file
from src.utils.keyframe_storage import KeyframeStorage
from src.utils.config import get_settings


class VideoModerationService:
    """
    Service for moderating video content with multiple keyframe detection strategies.
    
    Flow:
    1. Initialize with text, image, and ASR services
    2. Extract video metadata (duration, fps, resolution)
    3. Process audio track (extract → transcribe → moderate)
    4. Detect keyframes using selected method (uniform/difference/scene)
    5. Moderate each keyframe for visual content
    6. Save keyframes if enabled
    7. Aggregate audio + frame results into final decision
    """
    
    def __init__(
        self,
        text_service: TextModerationService,
        image_service: ImageModerationService,
        asr_service: ASRService,
        enable_final_validation: bool = True 
    ):
        """
        Initialize video moderation service.
        
        Args:
            text_service: Service for moderating text/transcripts
            image_service: Service for moderating images/frames
            asr_service: Automatic speech recognition service
        """
        self.text_service = text_service
        self.image_service = image_service
        self.asr_service = asr_service
        self.settings = get_settings()

        # Initialize final validation service
        self.enable_final_validation = enable_final_validation
        self.final_validation_service = None

        if enable_final_validation:
            from src.services.video_final_validation import VideoFinalValidationService
            
            # Use same Ollama client as text service
            import os
            from openai import OpenAI
            
            ollama_base_url = self.settings.ollama_base_url
            if not ollama_base_url.endswith('/v1'):
                ollama_base_url = f"{ollama_base_url}/v1"
            
            ollama_client = OpenAI(base_url=ollama_base_url, api_key=self.settings.ollama_api_key)
            
            self.final_validation_service = VideoFinalValidationService(
                ollama_client=ollama_client,
                text_model=self.settings.ollama_text_model
            )
            
            print(f"   ✅ Final validation: ENABLED")
        else:
            print(f"   ℹ️  Final validation: DISABLED")

        self.keyframe_storage = KeyframeStorage(
            base_dir=self.settings.keyframes_output_dir,
            organize_by_category=self.settings.keyframes_organize_by_category,
            include_safe=self.settings.keyframes_include_safe
        )
        
        structured_logger.info("VideoModerationService initialized successfully")
    
    def moderate(
        self,
        video_path: str,
        sampling_fps: float = 0.5,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        keyframe_method: KeyframeMethod = KeyframeMethod.SCENE,
        job_id: Optional[str] = None,
        scene_detector_type: str = "content",
        scene_threshold: float = 0.3,
        min_scene_length: float = 1.0,
        enable_policy_check: Optional[bool] = None
    ) -> VideoModerationResponse:
        """
        Moderate video content with intelligent frame selection.
        
        Args:
            video_path: Path to video file
            sampling_fps: Frame sampling rate (for UNIFORM method)
            progress_callback: Optional callback for progress updates (current, total)
            keyframe_method: Frame selection strategy (UNIFORM/DIFFERENCE/SCENE)
            job_id: Unique job identifier for logging/tracking
            scene_detector_type: PySceneDetect detector type (content/threshold/adaptive)
            scene_threshold: Scene change detection threshold
            min_scene_length: Minimum scene duration in seconds
            enable_policy_check: Enable/disable policy violation checks
            
        Returns:
            VideoModerationResponse with aggregated results
        """
        worker_name = f"VideoMod-{job_id[:8] if job_id else 'unknown'}"
        start_time = time.time()
        
        structured_logger.info(
            f"Starting video moderation: {Path(video_path).name}",
            worker_name=worker_name,
            method=keyframe_method.value
        )
        
        # Display processing header
        self._print_header(video_path, job_id, keyframe_method, sampling_fps, worker_name)
        
        # Validate video file
        if not video_path or not os.path.exists(video_path):
            structured_logger.error(f"Video file not found: {video_path}", worker_name=worker_name)
            return self._create_error_response("Video file not found")
        
        # Extract video metadata
        video_info = self._get_video_info(video_path)
        self._print_video_info(video_info, keyframe_method, sampling_fps)
        
        # Process audio track
        audio_start = time.time()
        audio_result = self._moderate_audio(video_path, worker_name)
        audio_time = time.time() - audio_start
        print(f"\n⏱️  Audio processing time: {audio_time:.2f}s")
        
        # Process video frames with selected keyframe method
        frame_start = time.time()
        frame_results, keyframes = self._moderate_frames_with_method(
            video_path=video_path,
            keyframe_method=keyframe_method,
            sampling_fps=sampling_fps,
            progress_callback=progress_callback,
            worker_name=worker_name,
            job_id=job_id,
            video_info=video_info,
            scene_detector_type=scene_detector_type,
            scene_threshold=scene_threshold,
            min_scene_length=min_scene_length,
            enable_policy_check=enable_policy_check
        )
        frame_time = time.time() - frame_start
        
        # Save keyframes with results if enabled
        if self.settings.save_keyframes and keyframes:
            self._save_keyframes_with_results(
                keyframes=keyframes,
                frame_results=frame_results,
                job_id=job_id,
                video_name=Path(video_path).stem,
                method=keyframe_method.value
            )
        
        # Display performance metrics
        self._print_performance_summary(
            audio_time=audio_time,
            frame_time=frame_time,
            frame_count=len(frame_results),
            video_info=video_info,
            keyframe_method=keyframe_method
        )
        
        # Aggregate audio and frame results
        response = self._aggregate_results(audio_result, frame_results)
        
        if self.enable_final_validation and self.final_validation_service:
            print(f"\n{'='*70}")
            print(f"🎯 APPLYING FINAL VALIDATION LAYER")
            print(f"{'='*70}")
            
            final_decision = self.final_validation_service.validate_video(
                frame_results=frame_results,
                audio_result=audio_result,
                video_info=video_info
            )

            # Update response with final validation
            response = self._apply_final_validation(response, final_decision)

        total_time = time.time() - start_time
        print(f"   🎯 Total Processing Time: {total_time:.2f}s")
        print(f"{'='*70}")
        
        self._print_final_result(response)
        
        structured_logger.info(
            f"Video moderation completed: {response.overall_decision}",
            worker_name=worker_name,
            total_time=total_time,
            frames_processed=len(frame_results),
            decision=response.overall_decision_code
        )
        
        return response
    
    def _apply_final_validation(
        self,
        initial_response: VideoModerationResponse,
        final_decision: FinalVideoDecision
    ) -> VideoModerationResponse:
        """
        Apply final validation decision to response.
        
        Args:
            initial_response: Initial aggregated response
            final_decision: Final LLM validation decision
            
        Returns:
            Updated VideoModerationResponse
        """
        print(f"\n   📊 Applying final validation:")
        print(f"      Initial: {initial_response.overall_decision}")
        print(f"      Final: {final_decision.decision.value.upper()}")
        
        # Map decision to category if needed
        from src.services.decision_engine import ModerationDecision
        
        if final_decision.decision == ModerationDecision.APPROVE:
            decision_display = "approve"
            decision_code = initial_response.overall_decision_code
        elif final_decision.decision == ModerationDecision.FLAG_FOR_REVIEW:
            decision_display = "flag_for_review"
            decision_code = initial_response.overall_decision_code
        else:  # DELETE
            decision_display = "delete"  # Keep original violation category
            decision_code = initial_response.overall_decision_code
        
        transcript = initial_response.transcript if initial_response.transcript else ""
        # Update response
        response = VideoModerationResponse(
            overall_decision=decision_display,
            overall_decision_code=decision_code,
            overall_confidence=final_decision.confidence,
            flagged_content=initial_response.flagged_content,
            audio_moderation=initial_response.audio_moderation,
            frame_moderation=initial_response.frame_moderation,
            summary=initial_response.summary,
            transcript=transcript,
            # NEW: Add final validation info
            final_validation={
                "applied": True,
                "decision": final_decision.decision.value,
                "confidence": final_decision.confidence,
                "reasoning": final_decision.reasoning,
                "key_violations": final_decision.key_violations,
                "temporal_analysis": final_decision.temporal_analysis,
                "severity_assessment": final_decision.severity_assessment
            }
        )
        
        print(f"      ✅ Final decision applied: {decision_display}")
        
        return response
    
    def _moderate_frames_with_method(
        self,
        video_path: str,
        keyframe_method: KeyframeMethod,
        sampling_fps: float,
        progress_callback: Optional[Callable],
        worker_name: str,
        job_id: Optional[str],
        video_info: dict,
        scene_detector_type: str,
        scene_threshold: float,
        min_scene_length: float,
        enable_policy_check: Optional[bool] = None
    ) -> tuple:
        """
        Detect and moderate keyframes using specified method.
        
        Flow:
        1. Select keyframe detection method (uniform/difference/scene)
        2. Extract keyframes from video
        3. Moderate each keyframe
        4. Return results and keyframe data
        
        Returns:
            Tuple of (frame_results, keyframes_list)
        """
        print(f"\n{'='*70}")
        
        # Detect keyframes based on method
        if keyframe_method == KeyframeMethod.UNIFORM:
            print(f"⏱️  UNIFORM SAMPLING MODE")
            print(f"{'='*70}")
            frames = self._extract_frames(video_path, sampling_fps, worker_name)
            keyframes = self._frames_to_keyframes(frames)
            
        elif keyframe_method == KeyframeMethod.DIFFERENCE:
            print(f"🔍 FRAME DIFFERENCE MODE")
            print(f"{'='*70}")
            detector = create_keyframe_detector("difference")
            keyframes = detector.detect(video_path)
            
        elif keyframe_method == KeyframeMethod.SCENE:
            print(f"🎬 SCENE DETECTION MODE")
            print(f"{'='*70}")
            detector = create_keyframe_detector(
                "scene",
                detector_type=scene_detector_type,
                threshold=scene_threshold,
                min_scene_length=min_scene_length
            )
            keyframes = detector.detect(video_path)
            
        else:
            raise ValueError(f"Unknown keyframe method: {keyframe_method}")
        
        # Moderate detected keyframes
        results = self._moderate_keyframes(
            keyframes=keyframes,
            progress_callback=progress_callback,
            worker_name=worker_name,
            method_name=keyframe_method.value,
            enable_policy_check=enable_policy_check
        )
        
        return results, keyframes
    
    def _moderate_keyframes(
        self,
        keyframes: List[Dict],
        progress_callback: Optional[Callable],
        worker_name: str,
        method_name: str,
        enable_policy_check: Optional[bool] = None
    ) -> List[FrameModerationResult]:
        """
        Moderate extracted keyframes for visual content violations.
        
        Args:
            keyframes: List of keyframe dictionaries with image data
            progress_callback: Optional progress update callback
            worker_name: Worker identifier for logging
            method_name: Keyframe detection method name
            enable_policy_check: Enable policy violation checks
            
        Returns:
            List of FrameModerationResult objects
        """
        results = []
        total_frames = len(keyframes)

        print(f"\n🔬 MODERATING {total_frames} KEYFRAMES:")
        if enable_policy_check:
            print(f"   📋 Policy Check: ENABLED")
        print(f"{'='*70}")
        
        moderation_start = time.time()
        
        for i, keyframe_data in enumerate(keyframes):
            frame_start_time = time.time()
            
            # Extract keyframe metadata
            timestamp = keyframe_data["timestamp"]
            image = keyframe_data["image"]
            frame_idx = keyframe_data["frame_index"]
            importance = keyframe_data["importance_score"]
            
            # Log progress at intervals
            if i % self.settings.log_progress_interval == 0 or i == 0:
                elapsed = time.time() - moderation_start
                if i > 0:
                    avg_time = elapsed / i
                    remaining = avg_time * (total_frames - i)
                    print(f"\n📊 Progress: {i}/{total_frames} ({i/total_frames*100:.1f}%) | "
                          f"Elapsed: {elapsed:.1f}s | ETA: {remaining:.1f}s")
                
                structured_logger.info(
                    f"Processing keyframe {i+1}/{total_frames}",
                    worker_name=worker_name,
                    timestamp=timestamp,
                    importance=importance
                )
            
            print(f"   [KF {i+1:2d}/{total_frames}] ", end="")
            print(f"t={timestamp:6.2f}s | f={frame_idx:6d} | ⭐{importance:.2f} | ", end="")
            
            # Moderate keyframe image
            moderation_result = self.image_service.moderate(
                image,
                enable_policy_check=enable_policy_check
            )

            # Create frame result
            frame_result = FrameModerationResult(
                timestamp=timestamp,
                frame_index=frame_idx,
                category=moderation_result.category,
                category_code=moderation_result.category_code,
                confidence=moderation_result.confidence,
                reasoning=moderation_result.reasoning,
                analysis=moderation_result.analysis
            )
            
            results.append(frame_result)
            
            # Display result with decision icon
            decision_icon = {
                "approve": "✅",
                "flag_for_review": "⚠️ ",
                "delete": "❌"
            }.get(moderation_result.decision, "❓")
            
            if moderation_result.category_code == "safe":
                status = f"{decision_icon} Safe"
            else:
                status = f"{decision_icon} {moderation_result.category} ({moderation_result.confidence:.0%}) [{moderation_result.decision}]"
            
            frame_time = time.time() - frame_start_time
            print(f"{status} | ⏱️ {frame_time:.2f}s")
            
            if progress_callback:
                progress_callback(i + 1, total_frames)
        
        total_moderation_time = time.time() - moderation_start
        
        print(f"\n{'='*70}")
        print(f"✅ KEYFRAME MODERATION COMPLETE")
        print(f"{'='*70}")
        print(f"   Total Keyframes: {len(results)}")
        print(f"   Moderation Time: {total_moderation_time:.2f}s")
        print(f"   Avg Time/Keyframe: {total_moderation_time/len(results):.2f}s")
        print(f"{'='*70}")
        
        structured_logger.info(
            "Keyframe moderation completed",
            worker_name=worker_name,
            total_keyframes=len(results),
            total_time=total_moderation_time
        )
        
        return results
    
    def _moderate_audio(self, audio_path: str, worker_name: str) -> TextModerationResponse:
        """
        Extract audio track, transcribe speech, and moderate transcript.
        
        Flow:
        1. Extract audio track to temporary WAV file
        2. Transcribe audio using ASR service
        3. Moderate transcript for policy violations
        4. Clean up temporary files
        
        Returns:
            TextModerationResponse with audio moderation result
        """
        print(f"\n{'='*70}")
        print(f"🔊 AUDIO PROCESSING")
        print(f"{'='*70}")
        
        structured_logger.info("Starting audio extraction", worker_name=worker_name)
        
        temp_audio_path = None
        try:
            # Extract audio track
            extraction_start = time.time()
            temp_audio_path = self._extract_audio(audio_path, worker_name)
            extraction_time = time.time() - extraction_start
            
            if not temp_audio_path:
                print(f"   ℹ️  No audio track found")
                return TextModerationResponse(
                    category=CATEGORY_DISPLAY_NAMES[ModerationCategory.SAFE],
                    category_code=ModerationCategory.SAFE.value,
                    confidence=1.0,
                    reasoning="No audio track"
                )
            
            print(f"   ⏱️  Extraction time: {extraction_time:.2f}s")
            
            # Transcribe audio
            structured_logger.info("Starting speech transcription", worker_name=worker_name)
            
            transcription_start = time.time()
            transcript = self.asr_service.transcribe(temp_audio_path)
            transcription_time = time.time() - transcription_start
            
            if not transcript:
                print(f"   ℹ️  No speech detected")
                return TextModerationResponse(
                    category=CATEGORY_DISPLAY_NAMES[ModerationCategory.SAFE],
                    category_code=ModerationCategory.SAFE.value,
                    confidence=1.0,
                    reasoning="No speech detected"
                )
            
            print(f"   ⏱️  Transcription time: {transcription_time:.2f}s")
            print(f"   📝 Transcript length: {len(transcript)} characters")
            print(f"   📄 Preview: {transcript[:500]}..." if len(transcript) > 100 else f"   📄 Text: {transcript}")
            
            structured_logger.info(
                f"Transcription completed: {len(transcript)} characters",
                worker_name=worker_name,
                duration=transcription_time
            )
            
            # Moderate transcript
            moderation_start = time.time()
            result = self.text_service.moderate(transcript)
            moderation_time = time.time() - moderation_start
            
            print(f"   ⏱️  Moderation time: {moderation_time:.2f}s")
            print(f"   🎯 Result: {result.category} (confidence: {result.confidence:.0%})")
            print(f"   💭 Reasoning: {result.reasoning}")
            print(f"{'='*70}")
            
            structured_logger.info(
                f"Audio moderation: {result.category}",
                worker_name=worker_name,
                confidence=result.confidence
            )
            
            return result
            
        except Exception as e:
            structured_logger.error(f"Audio moderation error: {e}", worker_name=worker_name)
            print(f"   ❌ Error: {e}")
            print(f"{'='*70}")
            return TextModerationResponse(
                category=CATEGORY_DISPLAY_NAMES[ModerationCategory.SAFE],
                category_code=ModerationCategory.SAFE.value,
                confidence=0.5,
                reasoning=f"Audio processing error: {str(e)[:50]}"
            )
        finally:
            if temp_audio_path:
                safe_remove_file(temp_audio_path)
    
    def _aggregate_results(
        self,
        audio_result: TextModerationResponse,
        frame_results: List[FrameModerationResult]
    ) -> VideoModerationResponse:
        """
        Aggregate audio and frame moderation results into final decision.
        
        Logic:
        1. If audio is flagged, use audio category as overall decision
        2. Aggregate flagged frames by category
        3. Calculate summary statistics
        4. Return comprehensive response
        
        Returns:
            VideoModerationResponse with aggregated decision
        """
        overall_decision = CATEGORY_DISPLAY_NAMES[ModerationCategory.SAFE]
        overall_decision_code = ModerationCategory.SAFE.value
        overall_confidence = 1.0
        flagged_content = []
        
        # Check audio violations
        if audio_result.category_code != ModerationCategory.SAFE.value:
            overall_decision = audio_result.category
            overall_decision_code = audio_result.category_code
            overall_confidence = audio_result.confidence
            flagged_content.append(f"🔊 Audio: {audio_result.category} ({audio_result.confidence:.0%})")
        
        # Aggregate flagged frames by category
        flagged_categories = {}
        for frame in frame_results:
            if frame.category_code != ModerationCategory.SAFE.value:
                if frame.category_code not in flagged_categories:
                    flagged_categories[frame.category_code] = []
                flagged_categories[frame.category_code].append(frame.timestamp)
        
        # Build flagged content list
        for cat_code, timestamps in flagged_categories.items():
            cat_display = CATEGORY_DISPLAY_NAMES[ModerationCategory(cat_code)]
            flagged_content.append(
                f"🎞️  {cat_display}: {len(timestamps)} frames @ "
                f"{', '.join(f'{t:.1f}s' for t in timestamps[:3])}"
                f"{'...' if len(timestamps) > 3 else ''}"
            )
            
            # Update overall decision if audio was safe
            if overall_decision_code == ModerationCategory.SAFE.value:
                overall_decision = cat_display
                overall_decision_code = cat_code
                
                flagged_frames = [
                    f for f in frame_results
                    if f.category_code == cat_code
                ]
                avg_conf = sum(f.confidence for f in flagged_frames) / len(flagged_frames)
                overall_confidence = round(avg_conf, 2)
        
        # Calculate summary statistics
        total_frames = len(frame_results)
        flagged_frames_count = sum(
            1 for f in frame_results
            if f.category_code != ModerationCategory.SAFE.value
        )
        
        summary = VideoModerationSummary(
            total_frames=total_frames,
            flagged_frames=flagged_frames_count,
            flagged_percentage=round(
                (flagged_frames_count / total_frames * 100) if total_frames > 0 else 0,
                1
            ),
            audio_safe=(audio_result.category_code == ModerationCategory.SAFE.value)
        )
        
        transcript = audio_result.content if audio_result.content else ""
        return VideoModerationResponse(
            overall_decision=overall_decision,
            overall_decision_code=overall_decision_code,
            overall_confidence=overall_confidence,
            flagged_content=flagged_content,
            transcript=transcript,
            audio_moderation=audio_result,
            frame_moderation=frame_results,
            summary=summary
        )
    
    def _extract_audio(self, video_path: str, worker_name: str) -> Optional[str]:
        """
        Extract audio track from video to temporary WAV file.
        
        Args:
            video_path: Path to input video file
            worker_name: Worker identifier for logging
            
        Returns:
            Path to temporary audio file, or None if no audio track exists
        """
        clip = None
        temp_audio_path = None
        
        try:
            clip = VideoFileClip(video_path)
            
            if clip.audio is None:
                structured_logger.info("No audio track found", worker_name=worker_name)
                return None
            
            # Create temporary audio file
            temp_audio_fd, temp_audio_path = tempfile.mkstemp(suffix='.wav', prefix='audio_')
            os.close(temp_audio_fd)
            
            # Export audio as WAV
            clip.audio.write_audiofile(
                temp_audio_path,
                codec='pcm_s16le',
                logger=None,
                verbose=False,
                fps=16000
            )
            
            print(f"   ✅ Audio extracted: {temp_audio_path}")
            structured_logger.info("Audio extracted successfully", worker_name=worker_name)
            return temp_audio_path
            
        except Exception as e:
            structured_logger.error(f"Audio extraction error: {e}", worker_name=worker_name)
            if temp_audio_path:
                safe_remove_file(temp_audio_path)
            return None
        finally:
            if clip:
                try:
                    clip.close()
                    del clip
                except:
                    pass
    
    def _extract_frames(
        self,
        video_path: str,
        sampling_fps: float,
        worker_name: str
    ) -> List[Dict]:
        """
        Extract frames from video at specified sampling rate (uniform sampling).
        
        Args:
            video_path: Path to input video file
            sampling_fps: Frames per second to extract
            worker_name: Worker identifier for logging
            
        Returns:
            List of frame dictionaries with timestamp and PIL image
        """
        cap = None
        try:
            cap = cv2.VideoCapture(video_path)
            
            if not cap.isOpened():
                structured_logger.error("Failed to open video file", worker_name=worker_name)
                return []
            
            frames = []
            frame_count = 0
            video_fps = cap.get(cv2.CAP_PROP_FPS) or 30
            interval = max(1, int(video_fps / sampling_fps))
            
            structured_logger.info(
                f"Extracting frames: video_fps={video_fps:.2f}, interval={interval}",
                worker_name=worker_name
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
                f"Extracted {len(frames)} frames from {frame_count} total frames",
                worker_name=worker_name
            )
            return frames
            
        except Exception as e:
            structured_logger.error(f"Frame extraction error: {e}", worker_name=worker_name)
            return []
        finally:
            if cap is not None:
                try:
                    cap.release()
                    del cap
                except:
                    pass
    
    def _save_keyframes_with_results(
        self,
        keyframes: List[Dict],
        frame_results: List[FrameModerationResult],
        job_id: Optional[str],
        video_name: str,
        method: str
    ):
        """
        Save keyframes with moderation results organized by category.
        
        Args:
            keyframes: List of keyframe dictionaries
            frame_results: List of moderation results
            job_id: Job identifier
            video_name: Name of video file
            method: Keyframe detection method name
        """
        try:
            run_folder = self.keyframe_storage.create_run_folder(
                job_id=job_id,
                method=method,
                video_name=video_name
            )
            
            # Convert frame results to dict format
            moderation_results = [
                {
                    "category": result.category,
                    "category_code": result.category_code,
                    "confidence": result.confidence,
                    "reasoning": result.reasoning
                }
                for result in frame_results
            ]
            
            # Save keyframes with results
            self.keyframe_storage.save_keyframes_with_results(
                keyframes=keyframes,
                moderation_results=moderation_results,
                run_folder=run_folder,
                video_name=video_name
            )
            
            structured_logger.info(f"Keyframes saved to {run_folder}")
            
        except Exception as e:
            print(f"⚠️  Failed to save keyframes: {e}")
            structured_logger.warning(f"Failed to save keyframes: {e}")
    
    def _frames_to_keyframes(self, frames: List[Dict]) -> List[Dict]:
        """
        Convert uniform frames to keyframe format.
        
        Args:
            frames: List of frame dictionaries from uniform sampling
            
        Returns:
            List of keyframe dictionaries with standardized format
        """
        return [
            {
                "frame_index": i,
                "timestamp": f["timestamp_sec"],
                "image": f["image"],
                "importance_score": 0.5,
                "metadata": {"method": "uniform"}
            }
            for i, f in enumerate(frames)
        ]
    
    def _get_video_info(self, video_path: str) -> dict:
        """
        Extract video metadata (duration, fps, resolution).
        
        Args:
            video_path: Path to video file
            
        Returns:
            Dictionary with video metadata
        """
        cap = None
        try:
            cap = cv2.VideoCapture(video_path)
            info = {
                'total_frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                'fps': cap.get(cv2.CAP_PROP_FPS) or 30,
                'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            }
            info['duration'] = info['total_frames'] / info['fps']
            
            structured_logger.info(
                "Video info extracted",
                duration=info['duration'],
                fps=info['fps'],
                resolution=f"{info['width']}x{info['height']}"
            )
            return info
        finally:
            if cap is not None:
                cap.release()
    
    def _create_error_response(self, error_message: str) -> VideoModerationResponse:
        """
        Create error response for failed moderation.
        
        Args:
            error_message: Description of the error
            
        Returns:
            VideoModerationResponse indicating error state
        """
        structured_logger.error(f"Creating error response: {error_message}")
        
        return VideoModerationResponse(
            overall_decision="Error",
            overall_decision_code="error",
            overall_confidence=0.0,
            flagged_content=[error_message],
            audio_moderation=TextModerationResponse(
                category="Error",
                category_code="error",
                confidence=0.0,
                reasoning=error_message
            ),
            frame_moderation=[],
            summary=VideoModerationSummary(
                total_frames=0,
                flagged_frames=0,
                flagged_percentage=0.0,
                audio_safe=False
            )
        )
    
    # ========================================================================
    # Display/Logging Helper Methods
    # ========================================================================
    
    def _print_header(
        self,
        video_path: str,
        job_id: Optional[str],
        keyframe_method: KeyframeMethod,
        sampling_fps: float,
        worker_name: str
    ):
        """Print processing header with job information."""
        method_display = {
            KeyframeMethod.UNIFORM: f"⏱️  UNIFORM SAMPLING @ {sampling_fps} fps",
            KeyframeMethod.DIFFERENCE: "🔍 FRAME DIFFERENCE ANALYSIS",
            KeyframeMethod.SCENE: "🎬 SCENE DETECTION"
        }
        
        print(f"\n{'='*70}")
        print(f"🎥 VIDEO MODERATION START")
        print(f"{'='*70}")
        print(f"   📁 File: {Path(video_path).name}")
        print(f"   🆔 Job ID: {job_id}")
        print(f"   🔧 Method: {method_display[keyframe_method]}")
        print(f"   👷 Worker: {worker_name}")
        print(f"{'='*70}")
    
    def _print_video_info(
        self,
        video_info: dict,
        method: KeyframeMethod,
        sampling_fps: float
    ):
        """Print video metadata information."""
        print(f"\n📊 VIDEO INFORMATION:")
        print(f"   Duration: {video_info['duration']:.2f}s ({video_info['duration']/60:.1f} minutes)")
        print(f"   FPS: {video_info['fps']:.2f}")
        print(f"   Resolution: {video_info['width']}x{video_info['height']}")
        print(f"   Total Frames: {video_info['total_frames']:,}")
        
        if method == KeyframeMethod.UNIFORM:
            expected = int(video_info['duration'] * sampling_fps)
            print(f"   Expected Frames to Process: {expected}")
        else:
            print(f"   Expected Frames to Process: TBD (adaptive)")
        
        print(f"{'='*70}")
    
    def _print_performance_summary(
        self,
        audio_time: float,
        frame_time: float,
        frame_count: int,
        video_info: dict,
        keyframe_method: KeyframeMethod
    ):
        """Print performance metrics and optimization statistics."""
        print(f"\n{'='*70}")
        print(f"⏱️  PERFORMANCE SUMMARY")
        print(f"{'='*70}")
        print(f"   Audio Processing: {audio_time:.2f}s")
        print(f"   Frame Processing: {frame_time:.2f}s")
        print(f"   Frames Processed: {frame_count}")
        
        if frame_count > 0:
            print(f"   Avg Time/Frame: {frame_time/frame_count:.2f}s")
        
        # Show optimization metrics for adaptive methods
        if keyframe_method != KeyframeMethod.UNIFORM:
            reduction = ((video_info['total_frames'] - frame_count) / video_info['total_frames'] * 100)
            print(f"   🎯 Frame Reduction: {reduction:.1f}% ({video_info['total_frames']:,} → {frame_count})")
            
            if frame_count > 0:
                time_saved_estimate = (video_info['total_frames'] - frame_count) * (frame_time/frame_count)
                print(f"   💰 Estimated Time Saved: {time_saved_estimate:.1f}s ({time_saved_estimate/60:.1f} min)")
    
    def _print_final_result(self, response: VideoModerationResponse):
        """Print final moderation decision and summary."""
        print(f"\n{'='*70}")
        print(f"✅ MODERATION RESULT: {response.overall_decision}")
        print(f"{'='*70}")
        print(f"   Confidence: {response.overall_confidence:.0%}")
        print(f"   Flagged Content: {len(response.flagged_content)} issues")
        if response.flagged_content:
            for flag in response.flagged_content:
                print(f"      • {flag}")
        print(f"{'='*70}\n")