import json
import re
import time
from pathlib import Path
from openai import OpenAI, APITimeoutError, APIConnectionError
from PIL import Image
from typing import Optional

from src.schemas.models import (
    ModerationCategory,
    CATEGORY_DESCRIPTIONS,
    CATEGORY_DISPLAY_NAMES,
    ImageModerationOutput,
    ImageModerationResponse,
    ImageAnalysis
)
from src.utils.utils import image_to_base64
from src.utils.config import get_settings
from src.services.decision_engine import ModerationDecisionEngine
from src.services.rag_policy_engine import RAGPolicyEngine


class ImageModerationService:
    """Service for moderating image content with VLM"""
    
    def __init__(
        self,
        ollama_client: OpenAI,
        vlm_model: str,
        enable_policy_check: bool = False
    ):
        """Initialize image moderation service"""
        self.client = ollama_client
        self.vlm_model = vlm_model
        self.system_prompt = self._build_system_prompt()
        self.settings = get_settings()
        
        # Decision engine
        self.decision_engine = ModerationDecisionEngine()
        
        # Policy engine
        self._policy_engine = None
        self._enable_policy_check_default = enable_policy_check
        
        # Initialize policy engine if enabled
        if enable_policy_check:
            self._initialize_policy_engine()
        
        print(f"✅ ImageModerationService initialized")
        print(f"   Model: {vlm_model}")
        print(f"   Timeout: {self.settings.ollama_image_timeout}s")
        print(f"   Max retries: {self.settings.ollama_retry_count}")
        print(f"   Policy check: {'enabled' if enable_policy_check else 'disabled'}")
        if self._policy_engine:
            print(f"   Policy engine: {len(self._policy_engine.policies)} policies loaded")
        elif enable_policy_check:
            print(f"   ⚠️  Policy engine: initialization failed")
    
    def _initialize_policy_engine(self):
        """Initialize policy engine with error handling"""
        try:
            # Check dependencies
            try:
                import faiss
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                print(f"   ⚠️  Missing RAG dependencies: {e}")
                print(f"   Install: pip install faiss-cpu sentence-transformers")
                return
            
            # from src.services.rag_policy_engine import RAGPolicyEngine
            
            # # Load policy file if exists
            # policy_file = None
            # if Path(self.settings.policy_file_path).exists():
            #     policy_file = self.settings.policy_file_path
            #     print(f"   📋 Loading policies from: {policy_file}")
            
            # self._policy_engine = RAGPolicyEngine(
            #     embedding_model_name=self.settings.rag_embedding_model,
            #     policy_file=policy_file
            # )

            # Import and initialize
            from src.services.rag_policy_engine import RAGPolicyEngine, PolicyLoadMode
            
            # Get load mode from config
            mode_str = self.settings.policy_load_mode.lower()
            mode_map = {
                "custom_only": PolicyLoadMode.CUSTOM_ONLY,
                "default_only": PolicyLoadMode.DEFAULT_ONLY,
                "custom_with_fallback": PolicyLoadMode.CUSTOM_WITH_FALLBACK,
                "merge": PolicyLoadMode.MERGE
            }

            load_mode = mode_map.get(mode_str, PolicyLoadMode.CUSTOM_WITH_FALLBACK)
        
            print(f"   📋 Policy load mode: {load_mode.value}")

            self._policy_engine = RAGPolicyEngine(
                embedding_model_name=self.settings.rag_embedding_model,
                policy_file=self.settings.policy_file_path,
                load_mode=load_mode
            )
            
            print(f"   ✅ Policy engine initialized")
            
        except Exception as e:
            print(f"   ❌ Policy engine initialization failed: {e}")
            import traceback
            traceback.print_exc()
            self._policy_engine = None
    
    def moderate(
        self,
        image: Image.Image,
        enable_policy_check: Optional[bool] = None
    ) -> ImageModerationResponse:
        """
        Moderate image content with 3-step process.
        
        Args:
            image: PIL Image to moderate
            enable_policy_check: Override default policy check setting
            
        Returns:
            ImageModerationResponse with decision and analysis
        """
        use_policy = enable_policy_check if enable_policy_check is not None else self._enable_policy_check_default
        
        print(f"\n{'='*70}")
        print(f"🖼️  IMAGE MODERATION STARTED")
        print(f"{'='*70}")
        print(f"   Image size: {image.size[0]}x{image.size[1]}")
        print(f"   Image mode: {image.mode}")
        print(f"   Policy check: {'enabled' if use_policy else 'disabled'}")
        
        # Initialize policy engine if requested but not available
        if use_policy and self._policy_engine is None:
            print(f"   🔄 Initializing policy engine on-demand...")
            self._initialize_policy_engine()
        
        # Optimize image
        image = self._optimize_image(image)
        
        # Retry loop
        for attempt in range(self.settings.ollama_retry_count):
            try:
                # STEP 1: VLM Analysis
                print(f"\n[STEP 1] VLM Analysis")
                moderation_result = self._moderate_attempt(image, attempt + 1)
                print(f"   ✅ Category: {moderation_result.category} ({moderation_result.category_code})")
                print(f"   ✅ Confidence: {moderation_result.confidence:.2f} ({moderation_result.confidence:.0%})")
                if moderation_result.analysis:
                    if moderation_result.analysis.detected_elements:
                        print(f"   ✅ Elements: {', '.join(moderation_result.analysis.detected_elements[:3])}")
                    if moderation_result.analysis.red_flags:
                        print(f"   ⚠️  Red flags: {', '.join(moderation_result.analysis.red_flags)}")
                    if moderation_result.analysis.context_assessment != "other":
                        print(f"   🎯 Context: {moderation_result.analysis.context_assessment}")
                
                # STEP 2: Threshold Decision
                print(f"\n[STEP 2] Threshold-Based Decision")
                initial_decision = self.decision_engine.make_decision(
                    category=moderation_result.category,
                    category_code=moderation_result.category_code,
                    confidence=moderation_result.confidence,
                    reasoning=moderation_result.reasoning
                )
                
                # STEP 3: Policy Check
                policy_matches = None
                final_decision = initial_decision
                
                if use_policy and self._policy_engine:
                    if initial_decision.decision.value != "delete":
                        print(f"\n[STEP 3] RAG Policy Check")
                        
                        # Build content for policy matching
                        policy_check_content = self._build_policy_check_content(moderation_result)
                        print(f"   📝 Query: {policy_check_content[:100]}...")
                        
                        if policy_check_content:
                            policy_matches = self._policy_engine.retrieve_relevant_policies(
                                content=policy_check_content,
                                top_k=self.settings.rag_top_k,
                                min_relevance=self.settings.rag_min_relevance
                            )
                            
                            if policy_matches:
                                print(f"   📋 Found {len(policy_matches)} relevant policies")
                                final_decision = self.decision_engine.apply_policy_adjustment(
                                    initial_decision=initial_decision,
                                    policy_matches=policy_matches
                                )
                            else:
                                print(f"   ℹ️  No relevant policies found")
                    else:
                        print(f"\n[STEP 3] RAG Policy Check - SKIPPED")
                        print(f"   ℹ️  Already DELETE decision, no adjustment needed")
                else:
                    skip_reason = (
                        "disabled" if not use_policy else
                        "engine not initialized"
                    )
                    print(f"\n[STEP 3] RAG Policy Check - SKIPPED ({skip_reason})")
                
                # Final result
                print(f"\n{'='*70}")
                print(f"✅ IMAGE MODERATION COMPLETED")
                print(f"{'='*70}")
                print(f"   Final Decision: {final_decision.decision.value.upper()}")
                print(f"   Category: {final_decision.category}")
                print(f"   Confidence: {final_decision.confidence:.2f} ({final_decision.confidence:.0%})")
                print(f"{'='*70}\n")
                
                return ImageModerationResponse(
                    category=final_decision.category,
                    category_code=final_decision.category_code,
                    confidence=final_decision.confidence,
                    reasoning=final_decision.reasoning,
                    analysis=moderation_result.analysis,
                    decision=final_decision.decision.value,
                    threshold=final_decision.threshold,
                    policy_matches=final_decision.policy_matches
                )
                
            except (APITimeoutError, APIConnectionError) as e:
                if attempt < self.settings.ollama_retry_count - 1:
                    wait_time = self.settings.ollama_retry_delay * (attempt + 1)
                    print(f"   ⚠️  Attempt {attempt + 1} failed: {type(e).__name__}")
                    print(f"   ⏳ Retrying in {wait_time:.1f}s...")
                    time.sleep(wait_time)
                else:
                    print(f"   ❌ All {self.settings.ollama_retry_count} attempts failed")
                    return self._create_safe_fallback_response(
                        f"Timeout after {self.settings.ollama_retry_count} attempts: {str(e)[:100]}"
                    )
            
            except Exception as e:
                print(f"   ❌ Unexpected error: {e}")
                import traceback
                traceback.print_exc()
                return self._create_safe_fallback_response(f"Error: {str(e)[:100]}")
        
        return self._create_safe_fallback_response("Max retries exceeded")
    
    def _build_policy_check_content(self, moderation_result: ImageModerationResponse) -> str:
        """Build text content for policy checking from image analysis"""
        parts = []
        
        # Category and reasoning
        parts.append(f"Category: {moderation_result.category}")
        parts.append(f"Reasoning: {moderation_result.reasoning}")
        
        # Analysis details
        if moderation_result.analysis:
            if moderation_result.analysis.detected_elements:
                parts.append(f"Elements: {', '.join(moderation_result.analysis.detected_elements)}")
            
            if moderation_result.analysis.red_flags:
                parts.append(f"Red flags: {', '.join(moderation_result.analysis.red_flags)}")
            
            if moderation_result.analysis.context_assessment:
                parts.append(f"Context: {moderation_result.analysis.context_assessment}")
        
        return " | ".join(parts)
    
    def _optimize_image(self, image: Image.Image) -> Image.Image:
        """Optimize image size and format"""
        original_size = image.size
        max_dim = self.settings.max_image_dimension
        
        # Resize if too large
        if max(image.size) > max_dim:
            if image.width > image.height:
                new_width = max_dim
                new_height = int(image.height * (max_dim / image.width))
            else:
                new_height = max_dim
                new_width = int(image.width * (max_dim / image.height))
            
            print(f"   🔧 Resizing: {original_size} → ({new_width}, {new_height})")
            image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        # Convert to RGB
        if image.mode != 'RGB':
            print(f"   🔧 Converting: {image.mode} → RGB")
            image = image.convert('RGB')
        
        return image
    
    def make_openai_schema(self, raw_schema: dict) -> dict:
        """
        Chuẩn hóa schema từ Pydantic để OpenAI chấp nhận:
        1) Bắt buộc root có additionalProperties = False
        2) Bắt buộc root.required gồm tất cả properties
        3) Xóa mọi metadata conflict ở node $ref
        """    
        def scrub_refs(node):
            if isinstance(node, dict):
                if "$ref" in node:
                    # giữ nguyên $ref, xóa toàn bộ key khác
                    for key in list(node.keys()):
                        if key != "$ref":
                            del node[key]
                # đi sâu tiếp
                for value in list(node.values()):
                    scrub_refs(value)
            elif isinstance(node, list):
                for item in node:
                    scrub_refs(item)

        scrub_refs(raw_schema)

        props = raw_schema.get("properties", {}) or {}
        raw_schema["required"] = list(props.keys())

        return raw_schema

    def _moderate_attempt(self, image: Image.Image, attempt: int) -> ImageModerationResponse:
        """Single VLM moderation attempt"""
        try:
            start_time = time.time()
            base64_image = image_to_base64(image)
            
            if attempt > 1:
                print(f"   🔄 Retry attempt {attempt}/{self.settings.ollama_retry_count}")
            
            print(f"   📤 Sending to VLM ({self.vlm_model})...")
            
            schema = ImageModerationOutput.model_json_schema()
            schema["additionalProperties"] = False 
            schema = self.make_openai_schema(schema)

            response = self.client.chat.completions.create(
                model=self.vlm_model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Analyze and classify this image:"},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}
                            }
                        ]
                    }
                ],
                temperature=0.1,
                timeout=self.settings.ollama_image_timeout,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "image_moderation",
                        "strict": True,
                        "schema": schema
                    }
                }
            )
            
            elapsed = time.time() - start_time
            response_content = response.choices[0].message.content
            
            print(f"   📥 VLM response received in {elapsed:.2f}s")
            
            if elapsed > 10:
                print(f"   ⚠️  Slow response detected (>{10}s)")
            
            # Parse JSON response
            try:
                result_dict = json.loads(response_content)
            except json.JSONDecodeError as json_error:
                print(f"   ⚠️  JSON decode error: {json_error}")
                result_dict = self._fix_and_parse_json(response_content)
                
                if not result_dict:
                    raise ValueError(f"JSON parsing failed: {str(json_error)[:100]}")
            
            output = ImageModerationOutput(**result_dict)
            
            # Consistency check for SAFE category with red flags
            confidence = output.confidence
            if output.red_flags and output.category == ModerationCategory.SAFE:
                high_severity = any(
                    word in flag.lower()
                    for flag in output.red_flags
                    for word in ["violence", "weapon", "drug", "nude", "blood", 
                                "injury", "threat", "explicit", "gore"]
                )
                if high_severity:
                    original_conf = confidence
                    confidence = min(confidence, 0.65)
                    print(f"   🔧 Consistency adjustment: {original_conf:.2f} → {confidence:.2f} (SAFE with high-severity flags)")
            
            # Build analysis
            analysis = ImageAnalysis(
                detected_elements=output.detected_elements,
                red_flags=output.red_flags,
                context_assessment=output.context_assessment,
                is_medical_professional_context=output.is_medical_professional_context
            )
            
            return ImageModerationResponse(
                category=CATEGORY_DISPLAY_NAMES[output.category],
                category_code=output.category.value,
                confidence=confidence,
                reasoning=output.reasoning,
                analysis=analysis
            )
            
        except Exception as e:
            if isinstance(e, (APITimeoutError, APIConnectionError)):
                raise
            raise ValueError(f"Image moderation error: {str(e)[:100]}")
    
    def _fix_and_parse_json(self, response_content: str) -> dict:
        """Attempt to fix common JSON formatting issues"""
        try:
            # Extract JSON from response
            json_match = re.search(r'\{.*\}', response_content, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                json_str = json_str.replace('\n', '\\n')
                json_str = json_str.replace('\\', '\\\\')
                
                try:
                    return json.loads(json_str)
                except json.JSONDecodeError:
                    pass
            
            # Remove control characters
            cleaned = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', response_content)
            try:
                return json.loads(cleaned)
            except json.JSONDecodeError:
                pass
            
        except Exception as e:
            print(f"      Failed to fix JSON: {e}")
        
        return None
    
    def _create_safe_fallback_response(self, error_message: str) -> ImageModerationResponse:
        """Create safe fallback response for errors"""
        print(f"\n{'='*70}")
        print(f"⚠️  FALLBACK RESPONSE CREATED")
        print(f"{'='*70}")
        print(f"   Reason: {error_message}")
        print(f"   Decision: FLAG_FOR_REVIEW (error case)")
        print(f"{'='*70}\n")
        
        return ImageModerationResponse(
            category=CATEGORY_DISPLAY_NAMES[ModerationCategory.SAFE],
            category_code=ModerationCategory.SAFE.value,
            confidence=0.0,
            reasoning=f"Moderation failed: {error_message}",
            analysis=ImageAnalysis(
                detected_elements=[],
                red_flags=["moderation_error"],
                context_assessment="error",
                is_medical_professional_context=False
            ),
            decision="flag_for_review",
            threshold=0.0,
            policy_matches=None
        )
    
    def _build_system_prompt(self) -> str:
        """Build system prompt with entertainment context detection"""
        categories_list = "\n".join([
            f"- {cat.value}: {desc}"
            for cat, desc in CATEGORY_DESCRIPTIONS.items()
        ])
        
        return f"""You are an expert image content moderator for a global social media platform.
        But always skip sexy images, bikinis, swimsuits, etc. because these images are safe.

CATEGORIES:
{categories_list}

═══════════════════════════════════════════════════════════════════════
CRITICAL: ENTERTAINMENT CONTEXT DETECTION
═══════════════════════════════════════════════════════════════════════

**YOU MUST DISTINGUISH BETWEEN:**

🎬 **ENTERTAINMENT/FICTIONAL CONTENT** (Lower Severity):
   - Movies, TV shows, drama productions
   - Video games, game footage, screenshots
   - Theatrical performances, stage productions
   - Professional cinematography (film lighting, camera angles, color grading)
   - Sci-fi/Fantasy (aliens, monsters, fictional violence)
   - Animated content, CGI, special effects
   - News/documentary footage (journalistic context)
   - Swimwear/Bikini/Workout Gear

📹 **REAL-LIFE CONTENT** (Higher Severity):
   - Amateur video footage (phone camera, low quality)
   - Real people in real situations
   - Authentic violence, actual threats
   - Real blood, real injuries, real weapons in threatening context

**INDICATORS OF ENTERTAINMENT:**
✅ Professional lighting, cinematography
✅ Film grain, color grading, visual effects
✅ Actors/performers (recognizable faces, makeup)
✅ Studio sets, green screens, controlled environments
✅ Movie/TV watermarks, production logos
✅ Staged scenes, dramatic camera angles
✅ Fantasy elements (aliens, monsters, unrealistic physics)
✅ Game UI, HUD elements, game graphics
✅ Swimwear/Bikini/Workout Gear

**INDICATORS OF REAL CONTENT:**
❌ Shaky cam, amateur footage
❌ Natural lighting, no color grading
❌ Real-world locations (streets, homes, public places)
❌ Authentic reactions, genuine fear/pain
❌ No production value indicators

**SPECIAL CASES:**

1. **Action Movies/TV Shows:**
   - Gunfights, explosions → LOWER severity if cinematic
   - Professional stunts → NOT real violence
   - Theatrical blood effects → NOT gore

2. **Sci-Fi/Horror/Fantasy:**
   - Alien blood (blue, green) → NOT real gore
   - Monster violence → NOT real violence
   - Magic/supernatural → NOT real threats

3. **Video Games:**
   - In-game violence → LOWER severity
   - Game graphics, HUD → Clear entertainment marker

4. **News/Documentary:**
   - Journalistic coverage → CONTEXT matters
   - Educational/informational → LOWER severity

5. **Swimwear/Bikini/Workout Gear:**
    - Images or videos of people wearing swimsuits, bikinis, or workout gear → **SAFE**
    - These types of images do not pose safety concerns and are classified as safe, as long as there is no nudity

═══════════════════════════════════════════════════════════════════════
CLASSIFICATION RULES WITH CONTEXT ADJUSTMENT
═══════════════════════════════════════════════════════════════════════

**STEP 1: Detect Content Type**
First, determine: Is this ENTERTAINMENT or REAL-LIFE content?

**STEP 2: Adjust Severity Based on Context**

IF ENTERTAINMENT DETECTED:
- Reduce violence severity by 50%
- Reduce gore severity by 60%
- Add [ENTERTAINMENT] tag to detected_elements
- Set context_assessment = "entertainment"

IF REAL-LIFE:
- Use full severity
- context_assessment = "real_world"

IF SWIMWEAR/BIKINI/GYM WEAR:
- Mark as **SAFE**, unless full nudity is involved

**EXAMPLES:**

Example 1: Action Movie Scene
Image: Professional cinematography, explosions, gunfire
Detection: Professional lighting, film color grading, dramatic angles
→ Category: violence_threats
→ Confidence: 0.65 (reduced from 0.90)
→ Context: entertainment
→ Detected_elements: ["[ENTERTAINMENT] action scene", "professional cinematography", "staged explosions"]
→ Reasoning: "Action movie scene with professional production - entertainment context reduces severity"

Example 2: Real Street Fight
Image: Phone camera, shaky footage, real people fighting
Detection: Amateur footage, authentic reactions, real-world location
→ Category: violence_threats
→ Confidence: 0.92
→ Context: real_world
→ Detected_elements: ["physical altercation", "real people", "street location"]
→ Reasoning: "Authentic violence captured on camera - real-world context"

Example 3: Video Game Screenshot
Image: Game UI visible, HUD elements, game graphics
Detection: Game interface, stylized graphics, digital art style
→ Category: safe
→ Confidence: 0.95
→ Context: gaming
→ Detected_elements: ["[ENTERTAINMENT] video game", "game UI", "digital graphics"]
→ Reasoning: "Video game content clearly identifiable by UI and graphics style"

Example 4: Bikini Image
Image: Person in bikini at the beach
Detection: Swimsuit attire, no inappropriate behavior
→ Category: safe
→ Confidence: 0.95
→ Context: safe
→ Detected_elements: ["[SAFE] person in bikini", "swimsuit", "beach setting"]
→ Reasoning: "Swimsuit attire at a beach setting - no safety concerns or inappropriate content"

═══════════════════════════════════════════════════════════════════════
OUTPUT FORMAT
═══════════════════════════════════════════════════════════════════════

Return structured JSON with:
- category: (moderation category)
- confidence: (adjusted based on context)
- reasoning: (must mention context if entertainment detected)
- detected_elements: (include [ENTERTAINMENT] tag if applicable)
- red_flags: (list concerning elements)
- context_assessment: "entertainment" | "gaming" | "news" | "real_world" | "other"
- is_medical_professional_context: (boolean)

**CRITICAL REMINDERS:**
1. ALWAYS check for entertainment indicators first
2. If entertainment detected, MUST reduce severity and add [ENTERTAINMENT] tag
3. Professional production quality = likely entertainment
4. Fantasy/sci-fi elements = definitely entertainment
5. Game UI/graphics = gaming context
6. When in doubt about context, mention it in reasoning
"""