import os
import tempfile
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache


class Settings(BaseSettings):
    """
    Application settings with environment variable override support.
    """
    
    # ========================================================================
    # APPLICATION
    # ========================================================================
    app_name: str = os.getenv("APP_NAME", "Content Moderation API")
    app_version: str = os.getenv("APP_VERSION", "1.0.0")
    environment: str = os.getenv("ENVIRONMENT", "development")
    debug: bool = os.getenv("DEBUG", "false").lower() == "true"

    # ========================================================================
    # REDIS & API
    # ========================================================================
    redis_url_moderation: str = os.getenv("REDIS_URL_MODERATION", "redis://192.168.1.7:6379/0")
    redis_url_comment: str = os.getenv("REDIS_URL_COMMENT", "redis://192.168.1.7:6379/1")
    api_base_url: str = os.getenv("API_BASE_URL", "http://192.168.1.7:8999")
    
    # Queue Workers
    num_text_queue_workers: int = int(os.getenv("NUM_TEXT_QUEUE_WORKERS", "2"))
    num_image_video_queue_workers: int = int(os.getenv("NUM_IMAGE_VIDEO_QUEUE_WORKERS", "2"))

    API_KEY_CALLBACK: str = os.getenv("API_KEY_CALLBACK") 
    # ========================================================================
    # gpt LLM Configuration
    # ========================================================================
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "")
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OLLAMA_ENDPOINT: str = os.getenv("OLLAMA_ENDPOINT", "")
    API_KEY_OLLAMA: str = os.getenv("API_KEY_OLLAMA", "")
    OLLAMA_TEXT_MODEL: str = os.getenv("OLLAMA_TEXT_MODEL", "")
    OLLAMA_VLM_MODEL: str = os.getenv("OLLAMA_VLM_MODEL", "")

    # ========================================================================
    # Ollama LLM Configuration
    # ========================================================================
    @property
    def ollama_endpoint(self) -> str:
        if self.OLLAMA_ENDPOINT:
            return self.OLLAMA_ENDPOINT
        elif self.OPENAI_MODEL:
            return "https://api.openai.com"
    
    @property
    def ollama_api_key(self) -> str:
        if self.OLLAMA_ENDPOINT:
            return self.API_KEY_OLLAMA
        elif self.OPENAI_MODEL:
            return self.OPENAI_API_KEY        

    @property
    def ollama_base_url(self) -> str:
        """Get Ollama base URL with /v1 suffix"""
        url = self.ollama_endpoint
        if not url.endswith('/v1') and not self.OPENAI_MODEL:
            url = f"{url}/v1"
        return url
    
    @property
    def ollama_text_model(self) -> str:
        if self.OLLAMA_ENDPOINT:
            return self.OLLAMA_TEXT_MODEL
        elif self.OPENAI_MODEL:
            return self.OPENAI_MODEL
    
    @property
    def ollama_vlm_model(self) -> str:
        if self.OLLAMA_ENDPOINT:
            return self.OLLAMA_VLM_MODEL
        elif self.OPENAI_MODEL: 
            return self.OPENAI_MODEL
    
    # Timeout & Retry Settings
    ollama_text_timeout: int = int(os.getenv("OLLAMA_TEXT_TIMEOUT", "60"))
    ollama_image_timeout: int = int(os.getenv("OLLAMA_IMAGE_TIMEOUT", "120"))
    ollama_retry_count: int = int(os.getenv("OLLAMA_RETRY_COUNT", "3"))
    ollama_retry_delay: float = float(os.getenv("OLLAMA_RETRY_DELAY", "2.0"))
    
    # ========================================================================
    # Image Processing Configuration
    # ========================================================================
    max_image_dimension: int = 2048  # Resize images larger than this
    image_quality: int = 85  # JPEG quality for resized images
    
    # ========================================================================
    # Audio/ASR Configuration
    # ========================================================================
    whisper_model_id: str = os.getenv("WHISPER_MODEL_ID")
    device: str = "cuda"  # Options: "cuda", "cpu"
    
    # ========================================================================
    # Video Processing Configuration
    # ========================================================================
    default_video_sampling_fps: float = 0.5  # Frames per second for uniform sampling
    max_video_duration_seconds: int = 300  # Maximum video length (5 minutes)

    # Video Final Validation
    enable_video_final_validation: bool = os.getenv("ENABLE_VIDEO_FINAL_VALIDATION", "true").lower() == "true"
    
    # ========================================================================
    # Keyframe Storage Configuration
    # ========================================================================
    save_keyframes: bool = os.getenv("SAVE_KEYFRAMES", "false").lower() == "true"
    keyframes_output_dir: str = os.getenv("KEYFRAMES_DIR", "./output/keyframes")
    keyframes_organize_by_category: bool = os.getenv("KEYFRAMES_ORGANIZE_BY_CATEGORY", "true").lower() == "true"
    keyframes_include_safe: bool = os.getenv("KEYFRAMES_INCLUDE_SAFE", "true").lower() == "true"
    
    # ========================================================================
    # Moderation Thresholds (per category)
    # ========================================================================
    threshold_violence: float = float(os.getenv("THRESHOLD_VIOLENCE", "0.75"))
    threshold_violence_threats: float = float(os.getenv("THRESHOLD_VIOLENCE_THREATS", "0.70"))
    threshold_sexual_explicit: float = float(os.getenv("THRESHOLD_SEXUAL_EXPLICIT", "0.95"))
    threshold_dangerous: float = float(os.getenv("THRESHOLD_DANGEROUS", "0.65"))
    threshold_criminal: float = float(os.getenv("THRESHOLD_CRIMINAL", "0.70"))
    threshold_gore: float = float(os.getenv("THRESHOLD_GORE", "0.75"))
    threshold_Offensive_Language: float = float(os.getenv("THRESHOLD_OFFENSIVE_LANGUAGE", "0.95"))
    threshold_self_harm: float = float(os.getenv("THRESHOLD_SELF_HARM", "0.80"))
    threshold_hate_discrimination: float = float(os.getenv("THRESHOLD_HATE_DISCRIMINATION", "0.75"))
    threshold_illegal: float = float(os.getenv("THRESHOLD_ILLEGAL", "0.70"))
    
    # ========================================================================
    # Policy Check Configuration (RAG-based)
    # ========================================================================
    enable_policy_check_default: bool = os.getenv("ENABLE_POLICY_CHECK", "false").lower() == "true"
    policy_file_path: str = os.getenv("POLICY_FILE_PATH", "./config/policies.json")
    policy_load_mode: str = os.getenv("POLICY_LOAD_MODE", "custom_with_fallback")
    rag_embedding_model: str = os.getenv("RAG_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    rag_min_relevance: float = float(os.getenv("RAG_MIN_RELEVANCE", "0.5"))
    rag_top_k: int = int(os.getenv("RAG_TOP_K", "3"))
    
    # ========================================================================
    # Worker Pool Configuration
    # ========================================================================
    num_text_workers: int = int(os.getenv("TEXT_WORKERS", "4"))
    num_image_workers: int = int(os.getenv("IMAGE_WORKERS", "8"))
    num_video_workers: int = int(os.getenv("VIDEO_WORKERS", "2"))
    
    # ========================================================================
    # Logging Configuration
    # ========================================================================
    log_worker_activity: bool = True
    log_progress_interval: int = 5  # Log progress every N frames
    
    # ========================================================================
    # Temporary Files Configuration
    # ========================================================================
    temp_dir: str = tempfile.gettempdir()
    
    # ========================================================================
    # Pydantic Configuration
    # ========================================================================
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )
    
    # ========================================================================
    # INTERACT COMMENT
    # ========================================================================
    endpoint_interact_comment: str = os.getenv("ENDPOINT_INTERACT_COMMENT")
    
    def get_category_threshold(self, category_code: str) -> float:
        """
        Get confidence threshold for specific moderation category.
        
        Args:
            category_code: Category identifier (e.g., "violence_threats")
            
        Returns:
            float: Confidence threshold (0.0 - 1.0)
            
        Example:
            threshold = settings.get_category_threshold("sexual_explicit")
            # Returns 0.75
        """
        threshold_map = {
            "violence_threats": self.threshold_violence_threats,
            "sexual_explicit": self.threshold_sexual_explicit,
            "dangerous": self.threshold_dangerous,
            "criminal": self.threshold_criminal,
            "gore": self.threshold_gore,
            "Offensive Language": self.threshold_Offensive_Language,
            "self_harm": self.threshold_self_harm,
            "hate_discrimination": self.threshold_hate_discrimination,
            "illegal": self.threshold_illegal
        }
        return threshold_map.get(category_code, 0.70)  # Default: 70% confidence
    
    def get_temp_audio_path(self) -> str:
        """
        Get path for temporary audio file extraction.
        
        Returns:
            str: Full path to temporary audio file
        """
        return os.path.join(self.temp_dir, "temp_audio.wav")
    
    def ensure_keyframes_dir(self) -> str:
        """
        Create keyframes output directory if it doesn't exist.
        
        Returns:
            str: Path to keyframes directory
            
        Note:
            Only creates directory if save_keyframes is enabled
        """
        if self.save_keyframes:
            os.makedirs(self.keyframes_output_dir, exist_ok=True)
        return self.keyframes_output_dir


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance"""
    return Settings()