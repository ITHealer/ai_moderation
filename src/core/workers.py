import threading
import time
from typing import List
from PIL import Image

from src.schemas.models import KeyframeMethod
from src.services.text_moderation import TextModerationService
from src.services.image_moderation import ImageModerationService
from src.services.video_moderation import VideoModerationService
from src.core.queue_system import QueueSystem, Task, TaskType
from src.core.job_manager import JobManager, JobStatus
from src.utils.logging_utils import structured_logger
from src.utils.file_utils import safe_remove_file


class BaseWorker(threading.Thread):
    """Base worker thread with structured logging"""
    
    def __init__(
        self,
        worker_id: int,
        queue_system: QueueSystem,
        job_manager: JobManager,
        task_type: TaskType
    ):
        super().__init__(daemon=True)
        self.worker_id = worker_id
        self.queue_system = queue_system
        self.job_manager = job_manager
        self.task_type = task_type
        self.running = False
        self.name = f"{task_type.value}-worker-{worker_id}"
        self.tasks_processed = 0
        self.tasks_failed = 0
    
    def run(self):
        """Worker main loop"""
        self.running = True
        structured_logger.info(f"Worker started", worker_name=self.name)
        print(f"✅ {self.name} started and ready to process tasks")
        
        while self.running:
            task = None
            try:
                task = self.queue_system.get_task(self.task_type, timeout=1.0)
                
                if task:
                    job_id_short = task.job_id[:8]
                    structured_logger.info(
                        f"Processing task",
                        worker_name=self.name,
                        job_id=job_id_short,
                        priority=task.priority
                    )
                    print(f"🔄 {self.name} → Processing job {job_id_short}")
                    
                    start_time = time.time()
                    self.process_task(task)
                    elapsed = time.time() - start_time
                    
                    self.tasks_processed += 1
                    self.queue_system.mark_done(task)
                    
                    structured_logger.info(
                        f"Task completed",
                        worker_name=self.name,
                        job_id=job_id_short,
                        elapsed_time=f"{elapsed:.2f}s",
                        total_processed=self.tasks_processed
                    )
                    print(f"✅ {self.name} → Job {job_id_short} completed in {elapsed:.2f}s (total: {self.tasks_processed})")
                    
            except Exception as e:
                self.tasks_failed += 1
                error_msg = str(e)[:200]
                
                structured_logger.error(
                    f"Task failed",
                    worker_name=self.name,
                    error=error_msg,
                    total_failures=self.tasks_failed
                )
                print(f"❌ {self.name} → Error: {error_msg}")
                
                if task:
                    self.job_manager.set_error(task.job_id, str(e))
                    self.queue_system.mark_failed(self.task_type)
        
        structured_logger.info(
            f"Worker stopped",
            worker_name=self.name,
            processed=self.tasks_processed,
            failed=self.tasks_failed
        )
        print(f"🔴 {self.name} stopped → Processed: {self.tasks_processed}, Failed: {self.tasks_failed}")
    
    def process_task(self, task: Task):
        """Override in subclass"""
        raise NotImplementedError
    
    def stop(self):
        """Stop worker"""
        self.running = False
    
    def get_stats(self) -> dict:
        """Get worker statistics"""
        return {
            "name": self.name,
            "running": self.running,
            "tasks_processed": self.tasks_processed,
            "tasks_failed": self.tasks_failed,
            "success_rate": f"{(self.tasks_processed / (self.tasks_processed + self.tasks_failed) * 100):.1f}%" if (self.tasks_processed + self.tasks_failed) > 0 else "N/A"
        }


class TextWorker(BaseWorker):
    """Worker for text moderation"""
    
    def __init__(
        self,
        worker_id: int,
        queue_system: QueueSystem,
        job_manager: JobManager,
        text_service: TextModerationService
    ):
        super().__init__(worker_id, queue_system, job_manager, TaskType.TEXT)
        self.text_service = text_service
    
    def process_task(self, task: Task):
        """Process text moderation task"""
        self.job_manager.update_status(task.job_id, JobStatus.PROCESSING)
        
        text_length = len(task.data)
        structured_logger.info(
            f"Text moderation started",
            worker_name=self.name,
            job_id=task.job_id[:8],
            text_length=text_length
        )
        
        try:
            result = self.text_service.moderate(task.data)
            self.job_manager.set_result(task.job_id, result.model_dump())
            self.queue_system.mark_completed(TaskType.TEXT)
            
            structured_logger.info(
                f"Text moderation completed",
                worker_name=self.name,
                job_id=task.job_id[:8],
                decision=result.decision,
                flagged_categories=len([c for c, f in result.category_scores.items() if f])
            )
            
            if task.callback:
                task.callback(result)
                
        except Exception as e:
            self.job_manager.set_error(task.job_id, str(e))
            self.queue_system.mark_failed(TaskType.TEXT)
            raise


class ImageWorker(BaseWorker):
    """Worker for image moderation"""
    
    def __init__(
        self,
        worker_id: int,
        queue_system: QueueSystem,
        job_manager: JobManager,
        image_service: ImageModerationService
    ):
        super().__init__(worker_id, queue_system, job_manager, TaskType.IMAGE)
        self.image_service = image_service
    
    def process_task(self, task: Task):
        """Process image moderation task"""
        self.job_manager.update_status(task.job_id, JobStatus.PROCESSING)
        
        image: Image.Image = task.data
        structured_logger.info(
            f"Image moderation started",
            worker_name=self.name,
            job_id=task.job_id[:8],
            image_size=f"{image.width}x{image.height}",
            image_mode=image.mode
        )
        
        try:
            result = self.image_service.moderate(image)
            self.job_manager.set_result(task.job_id, result.model_dump())
            self.queue_system.mark_completed(TaskType.IMAGE)
            
            structured_logger.info(
                f"Image moderation completed",
                worker_name=self.name,
                job_id=task.job_id[:8],
                decision=result.decision,
                flagged_categories=len([c for c, f in result.category_scores.items() if f])
            )
            
            if task.callback:
                task.callback(result)
                
        except Exception as e:
            self.job_manager.set_error(task.job_id, str(e))
            self.queue_system.mark_failed(TaskType.IMAGE)
            raise


class VideoWorker(BaseWorker):
    """Worker for video moderation"""
    
    def __init__(
        self,
        worker_id: int,
        queue_system: QueueSystem,
        job_manager: JobManager,
        video_service: VideoModerationService
    ):
        super().__init__(worker_id, queue_system, job_manager, TaskType.VIDEO)
        self.video_service = video_service
    
    def process_task(self, task: Task):
        """Process video moderation task"""
        self.job_manager.update_status(task.job_id, JobStatus.PROCESSING)
        
        temp_video_path = None
        try:
            # Unpack task data
            (
                video_path,
                sampling_fps,
                keyframe_method,
                scene_detector_type,
                scene_threshold,
                min_scene_length,
                enable_policy_check
            ) = task.data
            
            temp_video_path = video_path
            
            structured_logger.info(
                f"Video moderation started",
                worker_name=self.name,
                job_id=task.job_id[:8],
                method=keyframe_method.value,
                sampling_fps=sampling_fps,
                scene_detector=scene_detector_type,
                scene_threshold=scene_threshold,
                policy_check=enable_policy_check
            )
            print(f"🎬 {self.name} → Video processing: method={keyframe_method.value}, fps={sampling_fps}, policy_check={enable_policy_check}")
            
            def progress_callback(processed, total):
                self.job_manager.update_progress(task.job_id, processed, total)
                percentage = (processed / total * 100) if total > 0 else 0
                if processed % 10 == 0 or processed == total:
                    print(f"📊 {self.name} → Progress: {processed}/{total} frames ({percentage:.1f}%)")
            
            # Call moderate with all parameters
            result = self.video_service.moderate(
                video_path=video_path,
                sampling_fps=sampling_fps,
                progress_callback=progress_callback,
                keyframe_method=keyframe_method,
                job_id=task.job_id,
                scene_detector_type=scene_detector_type,
                scene_threshold=scene_threshold,
                min_scene_length=min_scene_length,
                enable_policy_check=enable_policy_check
            )
            
            self.job_manager.set_result(task.job_id, result.model_dump())
            self.queue_system.mark_completed(TaskType.VIDEO)
            
            structured_logger.info(
                f"Video moderation completed",
                worker_name=self.name,
                job_id=task.job_id[:8],
                total_frames=result.summary.total_frames,
                flagged_frames=result.summary.flagged_frames,
                flagged_percentage=result.summary.flagged_percentage,
                audio_safe=result.summary.audio_safe,
                decision=result.overall_decision_code
            )
            
            print(f"✅ {self.name} → Video completed: "
                  f"{result.summary.flagged_frames}/{result.summary.total_frames} frames flagged "
                  f"({result.summary.flagged_percentage:.1f}%), "
                  f"decision={result.overall_decision}")
            
            if task.callback:
                task.callback(result)
                
        except Exception as e:
            structured_logger.error(
                f"Video moderation error",
                worker_name=self.name,
                job_id=task.job_id[:8] if task else "unknown",
                error=str(e)[:200]
            )
            self.job_manager.set_error(task.job_id, str(e))
            self.queue_system.mark_failed(TaskType.VIDEO)
            raise
        finally:
            if temp_video_path:
                print(f"🗑️  {self.name} → Cleaning up video file: {temp_video_path}")
                time.sleep(0.5)
                safe_remove_file(temp_video_path, max_retries=5, retry_delay=1.0)


class WorkerPool:
    """Pool of workers for each task type"""
    
    def __init__(
        self,
        queue_system: QueueSystem,
        job_manager: JobManager,
        text_service: TextModerationService,
        image_service: ImageModerationService,
        video_service: VideoModerationService,
        num_text_workers: int = 4,
        num_image_workers: int = 8,
        num_video_workers: int = 2
    ):
        self.queue_system = queue_system
        self.job_manager = job_manager
        self.workers: List[BaseWorker] = []
        
        # Create text workers
        for i in range(num_text_workers):
            worker = TextWorker(i, queue_system, job_manager, text_service)
            self.workers.append(worker)
        
        # Create image workers
        for i in range(num_image_workers):
            worker = ImageWorker(i, queue_system, job_manager, image_service)
            self.workers.append(worker)
        
        # Create video workers
        for i in range(num_video_workers):
            worker = VideoWorker(i, queue_system, job_manager, video_service)
            self.workers.append(worker)
        
        structured_logger.info(
            f"WorkerPool initialized",
            text_workers=num_text_workers,
            image_workers=num_image_workers,
            video_workers=num_video_workers,
            total_workers=len(self.workers)
        )
    
    def start_all(self):
        """Start all workers"""
        for worker in self.workers:
            worker.start()
        
        text_count = sum(1 for w in self.workers if isinstance(w, TextWorker))
        image_count = sum(1 for w in self.workers if isinstance(w, ImageWorker))
        video_count = sum(1 for w in self.workers if isinstance(w, VideoWorker))
        
        print(f"\n{'='*70}")
        print(f"👷 WORKER POOL STARTED")
        print(f"{'='*70}")
        print(f"   📝 Text Workers:  {text_count}")
        print(f"   🖼️  Image Workers: {image_count}")
        print(f"   🎬 Video Workers: {video_count}")
        print(f"   ━━━━━━━━━━━━━━━━━━━━━━")
        print(f"   ⚡ Total:         {len(self.workers)} workers")
        print(f"{'='*70}\n")
        
        structured_logger.info(
            f"Worker pool started",
            total_workers=len(self.workers),
            text_workers=text_count,
            image_workers=image_count,
            video_workers=video_count
        )
    
    def stop_all(self):
        """Stop all workers"""
        print("\n🔴 Stopping all workers...")
        
        for worker in self.workers:
            worker.stop()
        
        for worker in self.workers:
            worker.join(timeout=5.0)
        
        # Calculate statistics
        total_processed = sum(w.tasks_processed for w in self.workers)
        total_failed = sum(w.tasks_failed for w in self.workers)
        overall_success_rate = (total_processed / (total_processed + total_failed) * 100) if (total_processed + total_failed) > 0 else 0
        
        print(f"\n{'='*70}")
        print(f"📊 WORKER STATISTICS")
        print(f"{'='*70}")
        
        for worker in self.workers:
            stats = worker.get_stats()
            print(f"   {stats['name']:<25} → "
                  f"✓ {stats['tasks_processed']:<4} "
                  f"✗ {stats['tasks_failed']:<4} "
                  f"({stats['success_rate']})")
        
        print(f"   {'─' * 68}")
        print(f"   {'TOTAL':<25} → "
              f"✓ {total_processed:<4} "
              f"✗ {total_failed:<4} "
              f"({overall_success_rate:.1f}%)")
        print(f"{'='*70}\n")
        
        structured_logger.info(
            "All workers stopped",
            total_processed=total_processed,
            total_failed=total_failed,
            success_rate=f"{overall_success_rate:.1f}%"
        )
    
    def get_stats(self) -> dict:
        """Get pool statistics"""
        workers_stats = [w.get_stats() for w in self.workers]
        total_processed = sum(w.tasks_processed for w in self.workers)
        total_failed = sum(w.tasks_failed for w in self.workers)
        
        return {
            "workers": workers_stats,
            "total_workers": len(self.workers),
            "active_workers": sum(1 for w in self.workers if w.running),
            "total_processed": total_processed,
            "total_failed": total_failed,
            "success_rate": f"{(total_processed / (total_processed + total_failed) * 100):.1f}%" if (total_processed + total_failed) > 0 else "N/A"
        }