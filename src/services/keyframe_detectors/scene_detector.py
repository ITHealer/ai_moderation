import cv2
from typing import List, Dict
from PIL import Image

try:
    from scenedetect import VideoManager, SceneManager
    from scenedetect.detectors import ContentDetector, AdaptiveDetector
    PYSCENEDETECT_AVAILABLE = True
except ImportError:
    PYSCENEDETECT_AVAILABLE = False
    print("⚠️  PySceneDetect not available. Install: pip install scenedetect[opencv]")

from .base import BaseKeyframeDetector


class SceneKeyframeDetector(BaseKeyframeDetector):
    """
    Scene-based keyframe detection using PySceneDetect.
    
    Algorithm:
    1. Detect scene boundaries using ContentDetector or AdaptiveDetector
    2. Extract one keyframe (middle frame) from each detected scene
    3. Assign importance scores based on scene duration (longer = more important)
    
    Best for: Videos with distinct scene changes, interviews, movies, TV shows
    """
    
    def __init__(
        self,
        detector_type: str = "content",
        threshold: float = 0.3,
        min_scene_length: float = 1.0
    ):
        """
        Initialize scene detector.
        
        Args:
            detector_type: "content" (pixel-based) or "adaptive" (dynamic threshold)
            threshold: Scene sensitivity (ContentDetector: 15-35, AdaptiveDetector: 2-5)
            min_scene_length: Minimum scene duration in seconds
        """
        if not PYSCENEDETECT_AVAILABLE:
            raise ImportError(
                "PySceneDetect required. Install: pip install scenedetect[opencv]"
            )
        
        super().__init__(
            detector_type=detector_type,
            threshold=threshold,
            min_scene_length=min_scene_length
        )
        self.detector_type = detector_type
        self.threshold = threshold
        self.min_scene_length = min_scene_length
    
    def get_method_name(self) -> str:
        """Get human-readable method name"""
        return f"Scene Detection ({self.detector_type.capitalize()})"
    
    def detect(self, video_path: str) -> List[Dict]:
        """
        Detect keyframes using scene change detection.
        
        Algorithm:
        1. Analyze video with PySceneDetect to find scene boundaries
        2. For each scene, extract middle frame as representative keyframe
        3. Calculate importance score based on scene duration
        
        Args:
            video_path: Path to video file
            
        Returns:
            List of keyframe dicts with frame_index, timestamp, image, importance_score
        """
        print(f"\n{'='*70}")
        print(f"🎬 SCENE-BASED KEYFRAME DETECTION")
        print(f"{'='*70}")
        
        # Get video metadata
        video_info = self._get_video_info(video_path)
        fps = video_info['fps']
        duration = video_info['duration']
        total_frames = video_info['total_frames']
        
        print(f"   📹 Video Info:")
        print(f"      Duration: {duration:.1f}s")
        print(f"      Frames: {total_frames} @ {fps:.1f} fps")
        print(f"   🎯 Detection Settings:")
        print(f"      Detector: {self.detector_type}")
        print(f"      Threshold: {self.threshold}")
        print(f"      Min Scene: {self.min_scene_length}s")
        print(f"{'='*70}")
        
        # Detect scenes
        print(f"\n🔍 Analyzing video for scene changes...")
        scenes = self._detect_scenes(video_path, fps)
        
        if not scenes:
            print(f"   ⚠️  No scenes detected, using fallback strategy")
            return self._single_keyframe_fallback(video_path)
        
        print(f"\n✅ Scene Detection Complete")
        print(f"   📊 Statistics:")
        print(f"      Total Scenes: {len(scenes)}")
        print(f"      Avg Scene Length: {duration/len(scenes):.2f}s")
        print(f"      Keyframes: {len(scenes)}")
        
        # Extract keyframes from scenes
        print(f"\n🎞️  Extracting keyframes...")
        keyframes = self._extract_keyframes_from_scenes(video_path, scenes, fps)
        
        print(f"\n📋 Scene Breakdown:")
        print(f"   {'#':<4} {'Start':<8} {'End':<8} {'Duration':<10} {'Keyframe':<15}")
        print(f"   {'-'*55}")
        
        for i, kf in enumerate(keyframes, 1):
            scene_start = kf['metadata']['scene_start']
            scene_end = kf['metadata']['scene_end']
            scene_duration = scene_end - scene_start
            kf_time = kf['timestamp']
            kf_frame = kf['frame_index']
            
            print(f"   {i:<4} {scene_start:>7.2f}s {scene_end:>7.2f}s "
                  f"{scene_duration:>9.2f}s → {kf_time:>6.2f}s (#{kf_frame})")
        
        print(f"{'='*70}\n")
        
        return keyframes
    
    def _detect_scenes(self, video_path: str, fps: float) -> List:
        """
        Detect scene boundaries using PySceneDetect.
        
        Algorithm:
        - ContentDetector: Compares pixel differences between frames
        - AdaptiveDetector: Uses rolling average for dynamic thresholding
        
        Returns:
            List of (start_timecode, end_timecode) tuples
        """
        min_scene_len_frames = max(1, int(fps * self.min_scene_length))
        
        print(f"   🔧 Min scene length: {min_scene_len_frames} frames ({self.min_scene_length}s)")
        
        video_manager = VideoManager([video_path])
        scene_manager = SceneManager()
        
        # Choose detector algorithm
        if self.detector_type == "adaptive":
            print(f"   🎯 Using AdaptiveDetector (dynamic threshold)")
            detector = AdaptiveDetector(
                adaptive_threshold=self.threshold,
                min_scene_len=min_scene_len_frames,
            )
        else:
            print(f"   🎯 Using ContentDetector (pixel difference)")
            detector = ContentDetector(
                threshold=self.threshold,
                min_scene_len=min_scene_len_frames,
            )
        
        scene_manager.add_detector(detector)
        base_timecode = video_manager.get_base_timecode()
        
        try:
            video_manager.start()
            scene_manager.detect_scenes(frame_source=video_manager)
            scene_list = scene_manager.get_scene_list(base_timecode)
            print(f"   ✅ Detected {len(scene_list)} scene changes")
        finally:
            video_manager.release()
        
        return scene_list
    
    def _extract_keyframes_from_scenes(
        self,
        video_path: str,
        scenes: List,
        fps: float
    ) -> List[Dict]:
        """
        Extract representative keyframe from each scene.
        
        Algorithm:
        1. For each scene, calculate middle frame position
        2. Extract frame at that position
        3. Assign importance score based on scene duration
           (longer scenes = more important, max importance = 1.0 for 5s+ scenes)
        
        Returns:
            List of keyframe dicts with metadata
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        keyframes = []
        
        for scene_idx, (start_tc, end_tc) in enumerate(scenes):
            start_frame = start_tc.get_frames()
            end_frame = end_tc.get_frames()
            
            # Calculate middle frame of scene
            if end_frame <= start_frame:
                key_frame_num = start_frame
            else:
                mid_offset = (end_frame - start_frame) // 2
                key_frame_num = start_frame + mid_offset
            
            # Extract frame
            cap.set(cv2.CAP_PROP_POS_FRAMES, key_frame_num)
            ret, frame = cap.read()
            
            if not ret or frame is None:
                print(f"      ⚠️  Failed to read frame {key_frame_num} for scene {scene_idx + 1}")
                continue
            
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_frame)
            
            # Calculate timestamps and duration
            timestamp = key_frame_num / fps
            scene_start_time = start_frame / fps
            scene_end_time = end_frame / fps
            scene_duration = scene_end_time - scene_start_time
            
            # Importance score: longer scenes are more important (max 1.0 at 5s)
            importance = min(1.0, scene_duration / 5.0)
            
            keyframes.append({
                "frame_index": int(key_frame_num),
                "timestamp": timestamp,
                "image": pil_image,
                "importance_score": importance,
                "metadata": {
                    "method": "scene",
                    "scene_index": scene_idx,
                    "scene_start": scene_start_time,
                    "scene_end": scene_end_time,
                    "scene_duration": scene_duration,
                    "detector_type": self.detector_type,
                    "threshold": self.threshold
                }
            })
        
        cap.release()
        print(f"      ✅ Extracted {len(keyframes)} keyframes from {len(scenes)} scenes")
        
        return keyframes
    
    def _single_keyframe_fallback(self, video_path: str) -> List[Dict]:
        """
        Fallback strategy when no scenes detected.
        
        Algorithm:
        Returns middle frame of entire video as single keyframe.
        
        Returns:
            List with single keyframe dict
        """
        print(f"   🔄 Fallback: Extracting middle frame of video")
        
        cap = cv2.VideoCapture(video_path)
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        mid_frame = total_frames // 2
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid_frame)
        ret, frame = cap.read()
        
        if not ret:
            cap.release()
            print(f"      ❌ Failed to read fallback frame")
            return []
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)
        
        cap.release()
        
        timestamp = mid_frame / fps
        print(f"      ✅ Fallback keyframe at {timestamp:.2f}s (frame #{mid_frame})")
        
        return [{
            "frame_index": int(mid_frame),
            "timestamp": float(timestamp),
            "image": pil_image,
            "importance_score": 1.0,
            "metadata": {
                "method": "single_frame_fallback",
                "reason": "no_scenes_detected"
            }
        }]