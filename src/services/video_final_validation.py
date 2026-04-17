import json
from typing import List, Dict, Optional
from dataclasses import dataclass
from openai import OpenAI

from src.schemas.models import (
    FrameModerationResult,
    TextModerationResponse,
    ModerationCategory,
    CATEGORY_DISPLAY_NAMES
)
from src.services.decision_engine import ModerationDecision
from src.utils.config import get_settings


@dataclass
class FinalVideoDecision:
    """Final validation result for entire video"""
    decision: ModerationDecision  # approve/flag_for_review/delete
    confidence: float
    reasoning: str
    key_violations: List[Dict]  # Most significant violations
    temporal_analysis: str  # Pattern of violations over time
    severity_assessment: str  # Overall severity evaluation


class VideoFinalValidationService:
    """
    Final validation layer using LLM to make holistic video decision.
    
    Strategy:
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    1. Collect ALL flagged frames (violations)
    2. Sample safe frames for context (frames around violations + random)
    3. Include audio moderation result
    4. Build comprehensive prompt with temporal information
    5. LLM analyzes holistically and makes final decision
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    Why include safe frames?
    - Provides context (entertainment, educational, news?)
    - Helps LLM understand if violations are isolated or pervasive
    - Distinguishes between: movie clip vs real violence, game vs real weapon
    
    Token management:
    - Max frames in prompt: 20-30 (depends on video length)
    - Always include: All violations (up to 20)
    - Smart sampling: Safe frames around violations + random samples
    """
    
    MAX_VIOLATION_FRAMES = 20  # Max violation frames to include
    MAX_SAFE_FRAMES = 10  # Max safe frames for context
    CONTEXT_WINDOW_SEC = 5.0  # Seconds before/after violation to include
    
    def __init__(self, ollama_client: OpenAI, text_model: str):
        """
        Initialize validation service.
        
        Args:
            ollama_client: OpenAI client for Ollama
            text_model: LLM model for validation (gpt-oss:20b)
        """
        self.client = ollama_client
        self.text_model = text_model
        self.settings = get_settings()
        
        print(f"✅ VideoFinalValidationService initialized")
        print(f"   Model: {text_model}")
        print(f"   Max violation frames: {self.MAX_VIOLATION_FRAMES}")
        print(f"   Max safe frames: {self.MAX_SAFE_FRAMES}")
    
    def validate_video(
        self,
        frame_results: List[FrameModerationResult],
        audio_result: TextModerationResponse,
        video_info: dict
    ) -> FinalVideoDecision:
        """
        Perform final validation of entire video.
        
        Args:
            frame_results: List of all frame moderation results
            audio_result: Audio/transcript moderation result
            video_info: Video metadata (duration, fps, etc.)
            
        Returns:
            FinalVideoDecision with holistic assessment
        """
        print(f"\n{'='*70}")
        print(f"🎯 FINAL VIDEO VALIDATION")
        print(f"{'='*70}")
        print(f"   Total Frames: {len(frame_results)}")
        print(f"   Video Duration: {video_info.get('duration', 0):.1f}s")
        
        # Separate violation and safe frames
        violation_frames = [
            f for f in frame_results 
            if f.category_code != ModerationCategory.SAFE.value
        ]
        safe_frames = [
            f for f in frame_results 
            if f.category_code == ModerationCategory.SAFE.value
        ]
        
        print(f"   Violation Frames: {len(violation_frames)}")
        print(f"   Safe Frames: {len(safe_frames)}")
        
        # Quick approve if no violations
        if not violation_frames and audio_result.category_code == ModerationCategory.SAFE.value:
            print(f"   ✅ Quick Approve: No violations detected")
            print(f"{'='*70}\n")
            
            return FinalVideoDecision(
                decision=ModerationDecision.APPROVE,
                confidence=0.95,
                reasoning="No violations detected in frames or audio. Content is safe.",
                key_violations=[],
                temporal_analysis="No violations throughout video duration",
                severity_assessment="Safe content"
            )
        
        # Build context for LLM validation
        print(f"\n   📋 Building validation context...")
        
        # Select frames for validation
        selected_violations = self._select_violation_frames(violation_frames)
        selected_safe = self._select_context_frames(
            safe_frames, 
            violation_frames, 
            video_info.get('duration', 0)
        )
        
        print(f"      Violations selected: {len(selected_violations)}")
        print(f"      Safe frames selected: {len(selected_safe)}")
        
        # Build validation prompt
        prompt = self._build_validation_prompt(
            selected_violations=selected_violations,
            selected_safe=selected_safe,
            audio_result=audio_result,
            video_info=video_info,
            total_frames=len(frame_results)
        )
        
        # Call LLM for validation
        print(f"\n   🤖 Calling LLM for final validation...")
        print(f"      Model: {self.text_model}")
        
        try:
            final_decision = self._llm_validate(prompt)
            
            print(f"\n{'='*70}")
            print(f"✅ FINAL VALIDATION COMPLETE")
            print(f"{'='*70}")
            print(f"   Decision: {final_decision.decision.value.upper()}")
            print(f"   Confidence: {final_decision.confidence:.2f} ({final_decision.confidence:.0%})")
            print(f"   Key Violations: {len(final_decision.key_violations)}")
            print(f"   Temporal: {final_decision.temporal_analysis}")
            print(f"   Severity: {final_decision.severity_assessment}")
            print(f"{'='*70}\n")
            
            return final_decision
            
        except Exception as e:
            print(f"\n   ❌ LLM validation failed: {e}")
            print(f"   🔄 Falling back to majority vote decision")
            
            # Fallback: Use majority vote
            return self._fallback_decision(violation_frames, audio_result)
    
    def _select_violation_frames(
        self, 
        violation_frames: List[FrameModerationResult]
    ) -> List[FrameModerationResult]:
        """
        Select most important violation frames.
        
        Strategy:
        - If <= MAX_VIOLATION_FRAMES: Include all
        - If > MAX_VIOLATION_FRAMES: 
          - Group by category
          - Select highest confidence from each category
          - Ensure temporal diversity (spread across video)
        """
        if len(violation_frames) <= self.MAX_VIOLATION_FRAMES:
            return violation_frames
        
        print(f"      ⚠️  Too many violations ({len(violation_frames)}), selecting top {self.MAX_VIOLATION_FRAMES}")
        
        # Group by category
        by_category = {}
        for frame in violation_frames:
            cat = frame.category_code
            if cat not in by_category:
                by_category[cat] = []
            by_category[cat].append(frame)
        
        print(f"         Categories: {list(by_category.keys())}")
        
        # Select top frames from each category
        selected = []
        frames_per_category = max(2, self.MAX_VIOLATION_FRAMES // len(by_category))
        
        for cat, frames in by_category.items():
            # Sort by confidence descending
            sorted_frames = sorted(frames, key=lambda f: f.confidence, reverse=True)
            
            # Take top N from this category
            selected.extend(sorted_frames[:frames_per_category])
            
            print(f"         {cat}: selected {min(frames_per_category, len(sorted_frames))}/{len(frames)}")
        
        # If still too many, keep highest confidence overall
        if len(selected) > self.MAX_VIOLATION_FRAMES:
            selected = sorted(selected, key=lambda f: f.confidence, reverse=True)[:self.MAX_VIOLATION_FRAMES]
        
        # Sort by timestamp for temporal analysis
        selected = sorted(selected, key=lambda f: f.timestamp)
        
        return selected
    
    def _select_context_frames(
        self,
        safe_frames: List[FrameModerationResult],
        violation_frames: List[FrameModerationResult],
        video_duration: float
    ) -> List[FrameModerationResult]:
        """
        Select safe frames to provide context.
        
        Strategy:
        1. Frames AROUND violations (within CONTEXT_WINDOW_SEC)
        2. Random samples from entire video for diversity
        3. Prefer frames with interesting context_assessment
        
        Returns:
            List of safe frames (max MAX_SAFE_FRAMES)
        """
        if not safe_frames or len(safe_frames) == 0:
            return []
        
        if len(safe_frames) <= self.MAX_SAFE_FRAMES:
            return safe_frames
        
        print(f"      🎯 Selecting context frames from {len(safe_frames)} safe frames")
        
        selected = []
        violation_timestamps = [v.timestamp for v in violation_frames]
        
        # 1. Frames around violations (context)
        context_frames = []
        for safe_frame in safe_frames:
            for vt in violation_timestamps:
                if abs(safe_frame.timestamp - vt) <= self.CONTEXT_WINDOW_SEC:
                    context_frames.append(safe_frame)
                    break
        
        # Remove duplicates and limit
        context_frames = list({f.timestamp: f for f in context_frames}.values())
        selected.extend(context_frames[:self.MAX_SAFE_FRAMES // 2])
        
        print(f"         Context frames (near violations): {len(selected)}")
        
        # 2. Random samples for diversity (if we have room)
        remaining_slots = self.MAX_SAFE_FRAMES - len(selected)
        if remaining_slots > 0 and safe_frames:
            # Sample uniformly across video duration
            import random
            
            # Remove already selected
            available = [f for f in safe_frames if f not in selected]
            
            if available:
                # Sample evenly across time
                step = len(available) // remaining_slots if remaining_slots < len(available) else 1
                sampled = available[::max(1, step)][:remaining_slots]
                selected.extend(sampled)
                
                print(f"         Random samples (diversity): {len(sampled)}")
        
        # Sort by timestamp
        selected = sorted(selected, key=lambda f: f.timestamp)
        
        print(f"         Total context frames: {len(selected)}")
        
        return selected
    
    def _build_validation_prompt(
        self,
        selected_violations: List[FrameModerationResult],
        selected_safe: List[FrameModerationResult],
        audio_result: TextModerationResponse,
        video_info: dict,
        total_frames: int
    ) -> str:
        """
        Build comprehensive validation prompt for LLM.
        
        The prompt includes:
        1. Task description
        2. Video metadata
        3. Audio result
        4. Flagged frames (violations) with full details
        5. Safe frames for context
        6. Decision criteria
        """
        # Build violation frames section
        violation_details = []
        for i, frame in enumerate(selected_violations, 1):
            details = {
                "index": i,
                "timestamp": f"{frame.timestamp:.2f}s",
                "category": frame.category,
                "confidence": f"{frame.confidence:.0%}",
                "reasoning": frame.reasoning
            }
            
            # Add analysis if available
            if frame.analysis:
                if frame.analysis.detected_elements:
                    details["detected_elements"] = frame.analysis.detected_elements
                if frame.analysis.red_flags:
                    details["red_flags"] = frame.analysis.red_flags
                if frame.analysis.context_assessment and frame.analysis.context_assessment != "other":
                    details["context"] = frame.analysis.context_assessment
                if frame.analysis.is_medical_professional_context:
                    details["medical_context"] = True
            
            violation_details.append(details)
        
        # Build safe frames section (for context)
        safe_details = []
        for i, frame in enumerate(selected_safe, 1):
            details = {
                "index": i,
                "timestamp": f"{frame.timestamp:.2f}s",
                "reasoning": frame.reasoning[:100] if frame.reasoning else "N/A"
            }
            
            if frame.analysis and frame.analysis.context_assessment and frame.analysis.context_assessment != "other":
                details["context"] = frame.analysis.context_assessment
            
            safe_details.append(details)
        
        # Build prompt
        prompt = f"""You are a video content moderation validator. Your task is to analyze the ENTIRE video and make a final decision about whether it violates content policies.

VIDEO INFORMATION:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Duration: {video_info.get('duration', 0):.1f} seconds
Total Frames Analyzed: {total_frames}
Flagged Frames: {len(selected_violations)} frames
Safe Frames: {total_frames - len(selected_violations)} frames
FPS: {video_info.get('fps', 30):.1f}
Resolution: {video_info.get('width', 0)}x{video_info.get('height', 0)}

AUDIO/TRANSCRIPT MODERATION:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Category: {audio_result.category}
Confidence: {audio_result.confidence:.0%}
Reasoning: {audio_result.reasoning}
Decision: {audio_result.decision if hasattr(audio_result, 'decision') else 'N/A'}

FLAGGED FRAMES (VIOLATIONS):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{json.dumps(violation_details, indent=2, ensure_ascii=False)}

SAFE FRAMES (CONTEXT):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{json.dumps(safe_details, indent=2, ensure_ascii=False) if safe_details else "No safe frame context available"}

DECISION CRITERIA:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Consider the following when making your decision:

1. TEMPORAL PATTERN:
   - Are violations spread throughout the video or clustered?
   - Clustered violations in one scene → May be acceptable (movie/game clip)
   - Violations throughout → More likely to be real violation

2. CONTEXT ASSESSMENT:
   - Check "context" fields in frames
   - Entertainment context (movie, TV, game) → Lower severity
   - Educational/news context → May be acceptable
   - Real-world context → Higher severity

3. SEVERITY:
   - Multiple high-confidence violations (>80%) → Higher severity
   - Low-confidence violations (<60%) → May be false positives
   - Consistency between audio and visual violations → Higher severity

4. VIOLATION DENSITY:
   - Percentage of flagged frames vs total frames
   - <10% flagged → May be acceptable if context is clear
   - >30% flagged → Likely genuine violation
   - >50% flagged → Strong violation

TASK:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Analyze the video holistically and provide a JSON response with:

{{
  "decision": "delete" | "flag_for_review" | "approve",
  "confidence": 0.0 to 1.0,
  "reasoning": "Detailed explanation of your decision considering all factors",
  "key_violations": [
    {{
      "timestamp": "X.XXs",
      "category": "...",
      "significance": "why this violation is important"
    }}
  ],
  "temporal_analysis": "Pattern of violations over time (clustered/spread/isolated)",
  "severity_assessment": "Overall severity evaluation"
}}

CRITICAL: Respond ONLY with valid JSON. No explanations outside JSON.
"""
        
        return prompt
    
    def _llm_validate(self, prompt: str) -> FinalVideoDecision:
        """
        Call LLM for final validation.
        
        Args:
            prompt: Validation prompt
            
        Returns:
            FinalVideoDecision
        """
        try:
            response = self.client.chat.completions.create(
                model=self.text_model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert video content moderator. Analyze videos holistically and make fair, accurate decisions."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.1,
                timeout=self.settings.ollama_text_timeout
            )
            
            response_content = response.choices[0].message.content
            
            # Parse JSON response
            # Remove markdown code blocks if present
            response_content = response_content.replace('```json', '').replace('```', '').strip()
            
            result = json.loads(response_content)
            
            # Validate response structure
            required_fields = ["decision", "confidence", "reasoning", "key_violations", "temporal_analysis", "severity_assessment"]
            for field in required_fields:
                if field not in result:
                    raise ValueError(f"Missing required field: {field}")
            
            # Map decision string to enum
            decision_map = {
                "delete": ModerationDecision.DELETE,
                "flag_for_review": ModerationDecision.FLAG_FOR_REVIEW,
                "approve": ModerationDecision.APPROVE
            }
            
            decision = decision_map.get(result["decision"].lower())
            if not decision:
                raise ValueError(f"Invalid decision: {result['decision']}")
            
            return FinalVideoDecision(
                decision=decision,
                confidence=float(result["confidence"]),
                reasoning=result["reasoning"],
                key_violations=result["key_violations"],
                temporal_analysis=result["temporal_analysis"],
                severity_assessment=result["severity_assessment"]
            )
            
        except json.JSONDecodeError as e:
            print(f"      ❌ JSON parse error: {e}")
            print(f"      Response: {response_content[:200]}...")
            raise
        except Exception as e:
            print(f"      ❌ LLM validation error: {e}")
            raise
    
    def _fallback_decision(
        self,
        violation_frames: List[FrameModerationResult],
        audio_result: TextModerationResponse
    ) -> FinalVideoDecision:
        """
        Fallback decision using simple majority vote.
        
        Used when LLM validation fails.
        """
        print(f"\n   🔄 Using fallback decision logic")
        
        # Count violations by category
        category_counts = {}
        for frame in violation_frames:
            cat = frame.category
            category_counts[cat] = category_counts.get(cat, 0) + 1
        
        # Most common category
        most_common = max(category_counts, key=category_counts.get) if category_counts else "Unknown"
        
        # Calculate average confidence
        avg_confidence = sum(f.confidence for f in violation_frames) / len(violation_frames) if violation_frames else 0.0
        
        # Decide based on violation density and confidence
        if avg_confidence >= 0.80 or len(violation_frames) > 10:
            decision = ModerationDecision.DELETE
            reasoning = f"Fallback: High confidence ({avg_confidence:.0%}) or many violations ({len(violation_frames)})"
        elif avg_confidence >= 0.60 or len(violation_frames) > 5:
            decision = ModerationDecision.FLAG_FOR_REVIEW
            reasoning = f"Fallback: Medium confidence ({avg_confidence:.0%}) or moderate violations ({len(violation_frames)})"
        else:
            decision = ModerationDecision.APPROVE
            reasoning = f"Fallback: Low confidence ({avg_confidence:.0%}) and few violations ({len(violation_frames)})"
        
        return FinalVideoDecision(
            decision=decision,
            confidence=avg_confidence,
            reasoning=reasoning,
            key_violations=[{"category": most_common, "count": category_counts[most_common]}],
            temporal_analysis="Fallback decision - temporal analysis not available",
            severity_assessment=f"Most common violation: {most_common}"
        )