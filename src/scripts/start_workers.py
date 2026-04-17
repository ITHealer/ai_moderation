import asyncio
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, "/app")

from src.workers.queue_workers import WorkerManager
# from src.workers.comment_workers import CommentWorkerManager
from src.utils.config import get_settings

async def main():
    """Main entry point"""
    settings = get_settings()
    
    print(f"\n{'='*70}")
    print(f"🏭 STARTING QUEUE WORKERS")
    print(f"{'='*70}")
    print(f"   Redis: {settings.redis_url_moderation}")
    print(f"   Ollama: {settings.ollama_base_url}")
    print(f"   Text Workers: {settings.num_text_queue_workers}")
    print(f"   Image/Video Workers: {settings.num_image_video_queue_workers}")
    print(f"   Policy Check: {settings.enable_policy_check_default}")
    print(f"{'='*70}\n")
    
    manager_moderation = WorkerManager(
        num_text_workers=settings.num_text_queue_workers,
        num_image_video_workers=settings.num_image_video_queue_workers
    )

    print(f"\n{'='*70}")
    print(f"🏭 STARTING QUEUE WORKERS")
    print(f"{'='*70}")
    print(f"   Redis: {settings.redis_url_moderation}")
    print(f"   Ollama: {settings.ollama_base_url}")
    print(f"   Text Workers: {settings.num_text_queue_workers}")
    print(f"   Image/Video Workers: {settings.num_image_video_queue_workers}")
    print(f"   Policy Check: {settings.enable_policy_check_default}")
    print(f"{'='*70}\n")
    
    manager_moderation = WorkerManager(
        num_text_workers=settings.num_text_queue_workers,
        num_image_video_workers=settings.num_image_video_queue_workers
    )

    # manager_comment = CommentWorkerManager(
    #     num_text_workers=1, 
    #     num_media_workers=2
    # )
    
    try:
        await asyncio.gather(
            manager_moderation.start_all(),
            # manager_comment.start_all(),
        )
    except KeyboardInterrupt:
        print("\n🛑 Shutting down...")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        await asyncio.gather(
            manager_moderation.stop_all(),
            # manager_comment.stop_all(),
        )

if __name__ == "__main__":
    asyncio.run(main())