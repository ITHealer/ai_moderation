from enum import Enum
from typing import List, Optional, Dict, Any
from datetime import datetime
from pydantic import BaseModel, Field


# ============================================================================
# ENUMS
# ============================================================================

class ModerationCategory(str, Enum):
    """Content moderation categories"""
    SAFE = "safe"
    VIOLENCE_THREATS = "violence_threats"
    OFFENSIVE_LANGUAGE = "Offensive Language"
    SELF_HARM = "self_harm"
    ILLEGAL = "illegal"
    SEXUAL_EXPLICIT = "sexual_explicit"
    HATE_DISCRIMINATION = "hate_discrimination"
    DANGEROUS = "dangerous"
    CRIMINAL = "criminal"
    GORE = "gore"


class KeyframeMethod(str, Enum):
    """Keyframe detection methods for video moderation"""
    UNIFORM = "uniform"
    DIFFERENCE = "difference"
    SCENE = "scene"


# ============================================================================
# CATEGORY METADATA
# ============================================================================

CATEGORY_DISPLAY_NAMES = {
    ModerationCategory.SAFE: "Safe",
    ModerationCategory.VIOLENCE_THREATS: "Violence & Threats",
    ModerationCategory.OFFENSIVE_LANGUAGE: "Offensive_Language",
    ModerationCategory.SELF_HARM: "Self Harm",
    ModerationCategory.ILLEGAL: "Illegal Content",
    ModerationCategory.SEXUAL_EXPLICIT: "Sexual Explicit",
    ModerationCategory.HATE_DISCRIMINATION: "Hate & Discrimination",
    ModerationCategory.DANGEROUS: "Dangerous",
    ModerationCategory.CRIMINAL: "Criminal",
    ModerationCategory.GORE: "Gore"
}

CATEGORY_DESCRIPTIONS = {
    ModerationCategory.SAFE: "Safe content, no violations detected",
    ModerationCategory.VIOLENCE_THREATS: "Violence, threats",
    ModerationCategory.OFFENSIVE_LANGUAGE: "Vulgar language, swearing",
    ModerationCategory.SELF_HARM: "Suicide, self-harm, eating disorders",
    ModerationCategory.ILLEGAL: "Anti-state content, historical distortion (Vietnam Cybersecurity Law)",
    ModerationCategory.SEXUAL_EXPLICIT: "Nudity, sexy photos, pornographic photos",
    ModerationCategory.HATE_DISCRIMINATION: "Hate speech, discrimination based on race/religion/gender",
    ModerationCategory.DANGEROUS: "Drugs, controlled substances, drug paraphernalia, substance abuse",
    ModerationCategory.CRIMINAL: "Weapon trafficking, scams, fraud, smuggling, criminal activities",
    ModerationCategory.GORE: "Blood, graphic violence, severe injuries, accident scenes"
}


# ============================================================================
# ANALYSIS MODELS
# ============================================================================

class ImageAnalysis(BaseModel):
    """Detailed analysis for image moderation"""
    detected_elements: List[str] = Field(default_factory=list, description="Key objects detected")
    red_flags: List[str] = Field(default_factory=list, description="Concerning elements")
    context_assessment: str = Field(default="other", description="Context type")
    is_medical_professional_context: bool = Field(default=False)


# ============================================================================
# STRUCTURED OUTPUT MODELS
# ============================================================================

class TextModerationOutput(BaseModel):
    """Structured output for text moderation from LLM"""
    category: ModerationCategory = Field(description="Classification category")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score")
    reasoning: str = Field(description="Explanation for decision")


class ImageModerationOutput(BaseModel):
    """Structured output for image moderation from LLM"""
    category: ModerationCategory = Field(description="Classification category")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score")
    reasoning: str = Field(description="Explanation for decision")
    detected_elements: List[str] = Field(default_factory=list)
    red_flags: List[str] = Field(default_factory=list)
    context_assessment: str = Field(default="other")
    is_medical_professional_context: bool = Field(default=False)


# ============================================================================
# REQUEST MODELS
# ============================================================================

class TextModerationRequest(BaseModel):
    """Request model for text moderation"""
    text: str = Field(..., description="Text content to moderate", min_length=1)


class ImageModerationRequest(BaseModel):
    """Request model for image moderation"""
    image_url: Optional[str] = Field(None, description="URL to image file")
    image_base64: Optional[str] = Field(None, description="Base64 encoded image (JPEG/PNG)")


class VideoModerationRequest(BaseModel):
    """Request model for video moderation"""
    video_url: Optional[str] = Field(None, description="URL to video file")
    sampling_fps: float = Field(default=0.5, ge=0.1, le=2.0, description="Frame sampling rate (for uniform mode)")
    keyframe_method: KeyframeMethod = Field(default=KeyframeMethod.UNIFORM, description="Keyframe detection method")
    scene_detector_type: str = Field(default="content", description="Scene detector: 'content' or 'adaptive'")
    scene_threshold: float = Field(default=27.0, ge=1.0, le=100.0, description="Scene detection sensitivity")
    min_scene_length: float = Field(default=1.0, ge=0.1, le=10.0, description="Minimum scene length in seconds")


# ============================================================================
# RESPONSE MODELS
# ============================================================================

class TextModerationResponse(BaseModel):
    """Response model for text moderation with decision"""    
    category: str
    category_code: str
    confidence: float
    reasoning: str
    content: Optional[str] = None
    decision: Optional[str] = None
    threshold: Optional[float] = None
    policy_matches: Optional[List[Dict]] = None


class ImageModerationResponse(BaseModel):
    """Response model for image moderation with decision"""
    category: str
    category_code: str
    confidence: float
    reasoning: str
    analysis: Optional[ImageAnalysis] = None
    decision: Optional[str] = None
    threshold: Optional[float] = None
    policy_matches: Optional[List[Dict]] = None

class AudioModerationResponse(BaseModel):
    """Response model for text moderation with decision"""
    category: str
    category_code: str
    confidence: float
    reasoning: str
    decision: Optional[str] = None
    threshold: Optional[float] = None
    policy_matches: Optional[List[Dict]] = None

class FrameModerationResult(BaseModel):
    """Result for a single video frame"""
    timestamp: float = Field(description="Timestamp in seconds")
    frame_index: int
    category: str
    category_code: str
    confidence: float
    reasoning: str
    analysis: Optional[ImageAnalysis] = None


class VideoModerationSummary(BaseModel):
    """Summary statistics for video moderation"""
    total_frames: int
    flagged_frames: int
    flagged_percentage: float
    audio_safe: bool


class VideoModerationResponse(BaseModel):
    """Response model for video moderation"""
    overall_decision: str
    overall_decision_code: str
    overall_confidence: float
    flagged_content: List[str]    
    audio_moderation: TextModerationResponse
    frame_moderation: List[FrameModerationResult]
    summary: VideoModerationSummary
    transcript: Optional[str] = None
    final_validation: Optional[Dict[str, Any]] = None


# ============================================================================
# JOB MANAGEMENT MODELS
# ============================================================================

class JobSubmitResponse(BaseModel):
    """Response when submitting an async job"""
    job_id: str
    status: str
    message: str


class JobProgressResponse(BaseModel):
    """Job progress information"""
    processed: int
    total: int
    percentage: float


class JobStatusResponse(BaseModel):
    """Job status and result response"""
    job_id: str
    job_type: str
    status: str
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    progress: Optional[JobProgressResponse] = None
    result: Optional[dict] = None
    error: Optional[str] = None


class QueueStatsResponse(BaseModel):
    """Queue statistics response"""
    text: dict
    image: dict
    video: dict
    video_batch: dict
    keyframe: dict

class SingleVideoCommentInfo(BaseModel):
    """Thông tin comment tạo được từ 1 video."""
    video_path: str
    audio_comment: Optional[str] 
    frame_comments: List[str]
    used_frame_count: int
    transcript_preview: Optional[str] 
