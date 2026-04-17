import json
from typing import List, Optional, Any

from openai import OpenAI, APITimeoutError, APIConnectionError
from PIL import Image
from pydantic import BaseModel, Field

from src.utils.config import get_settings
from src.utils.utils import image_to_base64
from src.services.image_moderation import ImageModerationService

# ==========================================================
# SCHEMA OUTPUT DÙNG CHO VLM
# ==========================================================

class OutputStructure(BaseModel):
    comments: List[str]

class CommentFromImagesService:
    """
    Service: create comment từ **1 image** mỗi lần.

    Flow:
    1) Nhận 1 PIL.Image.
    2) Gọi ImageModerationService.moderate(...) để kiểm tra hình:
       - Nếu response.decision != "approve" → không sinh comment, trả [].
    3) Nếu APPROVE → dùng VLM + image sinh 3 comments bằng target_lang.
    4) Cắt còn tối đa max_comments và trả về List[str].
    """

    def __init__(
        self,
        ollama_client: OpenAI,
        vlm_model: str,       
        image_moderation_service: ImageModerationService
    ):
        self.client = ollama_client
        self.vlm_model = vlm_model
        self.image_moderation_service = image_moderation_service
        self.settings = get_settings()

        print("✅ CommentFromImagesService initialized")
        print(f"   VLM model (comments): {vlm_model}")
        print(f"   Image timeout: {self.settings.ollama_image_timeout}s")
        print(f"   Text timeout (for comment gen): {self.settings.ollama_text_timeout}s")

    def _optimize_image(self, image: Image.Image) -> Image.Image:
        """
        Tối ưu kích thước + mode ảnh cho VLM (KHÔNG ảnh hưởng moderation).
        """
        max_dim = self.settings.max_image_dimension
        w, h = image.size
        original_size = (w, h)

        if max(original_size) > max_dim:
            if w >= h:
                new_w = max_dim
                new_h = int(h * (max_dim / w))
            else:
                new_h = max_dim
                new_w = int(w * (max_dim / h))
            print(f"   🔧 Resizing image: {original_size} → ({new_w}, {new_h})")
            image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)

        if image.mode != "RGB":
            print(f"   🔧 Converting mode: {image.mode} → RGB")
            image = image.convert("RGB")

        return image

    # ------------------------------------------------------------------
    # COMMENT SYSTEM PROMPT 
    # ------------------------------------------------------------------

    def _build_comment_system_prompt(self, target_lang: str) -> str:
        return f"""
You are a friendly social media commenter.

You will receive a single image from a user's post.
Your job is to look at the image and generate **exactly 3** short comments in {target_lang}.

Rules for comments:
- Each comment is **1–3 sentences**.
- Tone: **positive, friendly, supportive, or neutrally positive**.
- All comments MUST be written in {target_lang}.
- Comments should sound natural and human, not robotic.
- No negativity, insults, sarcasm, or conflict escalation.
- Do NOT encourage harmful behavior.
- Do NOT mention that you are an AI or that you are looking at an image.

Output ONLY a JSON object:
- Field: `comments` → an array of exactly 3 strings.
"""

    # ------------------------------------------------------------------
    # PUBLIC API: TẠO COMMENT TỪ 1 IMAGE
    # ------------------------------------------------------------------

    def generate_comments_from_image(
        self,
        image: Image.Image,
        max_comments: int = 3,
        target_lang: Optional[str] = None,
        enable_policy_check: Optional[bool] = False,
        need_moderation: Optional[bool] = True
    ) -> List[str]:
        """
        - Input: 1 PIL.Image.
        - Flow:
           1) Gọi ImageModerationService.moderate(image, enable_policy_check)
              → nhận ImageModerationResponse.
           2) Nếu response.decision != "approve" (case-insensitive) → return [].
           3) Nếu "approve" → dùng VLM sinh 3 comment bằng target_lang (schema từ OutputStructure.model_json_schema()).
           4) Cắt còn tối đa max_comments.

        Trả về:
        - List[str] các comment (có thể rỗng nếu bị reject hoặc lỗi).
        """
        print("\n" + "=" * 70)
        print("🖼️  SINGLE IMAGE → MODERATION → COMMENT GENERATION")
        print("=" * 70)

        if need_moderation:
            # 1) MODERATION CHECK
            print("[MODERATION] Moderating image...")
            try:
                moderation_resp = self.image_moderation_service.moderate(
                    image=image,
                    enable_policy_check=enable_policy_check,
                )
            except Exception as e:
                print(f"   ❌ Error when calling ImageModerationService.moderate: {e}")
                return []

            decision = (moderation_resp.decision or "").lower()
            print(f"   🔎 Moderation decision: {moderation_resp.decision}")
            print(f"   🔎 Category: {moderation_resp.category} (code={moderation_resp.category_code})")
            print(f"   🔎 Confidence: {moderation_resp.confidence}")
            print(f"   🔎 Reasoning: {moderation_resp.reasoning}")

            # Chỉ generate comment nếu decision == "approve"
            if decision != "approve":
                print("\n⚠️ Image is NOT approved for friendly comments. Skip comment generation.")
                return []

        # 2) Chuẩn bị ảnh cho VLM (tối ưu kích thước + encode base64)
        optimized = self._optimize_image(image)
        base64_image = image_to_base64(optimized)
        if not base64_image:
            print("\n⚠️ Failed to encode image for comment generation.")
            return []

        # 3) Build system prompt theo ngôn ngữ mục tiêu
        lang = target_lang 
        system_prompt = self._build_comment_system_prompt(lang)

        # 4) Lấy JSON schema từ OutputStructure.model_json_schema() + làm sạch
        schema = OutputStructure.model_json_schema()

        print("\n[COMMENT GENERATION] Generating comments for APPROVED image...")
        try:
            response = self.client.chat.completions.create(
                model=self.vlm_model,
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "Here is an image from a social media post. "
                                    "Please generate exactly 3 short, positive comments reacting to this image."
                                    f"All comments MUST be written in {target_lang}"
                                ),
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}"
                                },
                            },
                        ],
                    },
                ],
                temperature=1,
                timeout=self.settings.ollama_text_timeout,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "image_comments",
                        "strict": True,
                        "schema": schema,
                    },
                },
            )

            raw = response.choices[0].message.content
            data = json.loads(raw)

            # Parse lại bằng chính BaseModel OutputStructure
            parsed = OutputStructure(**data)
            img_comments = [c.strip() for c in parsed.comments if c.strip()]
            print(f"   ✅ Generated {len(img_comments)} comments for this image.")

        except (APITimeoutError, APIConnectionError) as e:
            print(f"   ❌ Comment generation timeout/connection error: {e}")
            return []
        except Exception as e:
            print(f"   ❌ Unexpected comment generation error: {e}")
            import traceback
            traceback.print_exc()
            return []

        if not img_comments:
            return []

        # 5) Cắt về tối đa max_comments
        if max_comments > 0:
            selected = img_comments[:max_comments]
        else:
            selected = img_comments

        print(f"\n🎯 Final comments returned: {len(selected)}")
        for i, c in enumerate(selected, 1):
            print(f"   [Comment {i}] {c}")

        return selected
