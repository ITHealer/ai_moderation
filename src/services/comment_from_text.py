import json
from typing import Optional, List
from openai import OpenAI, APITimeoutError
from pydantic import BaseModel

from src.utils.config import get_settings
from src.services.text_moderation import TextModerationService

class CommentFromContentService:
    """
    Service generates 3 short comments (1–3 sentences) from the post content.

    Pipeline:
    1) LLM evaluates: should comments be generated? (can_generate)
    - Removes overly negative, tragic, self-harming, hateful, spam, etc. content.
    2) If yes → generates exactly 3 short, positive / supportive / neutral comments.
    3) Output in JSON schema: CommentGenerationOutput.
    """

    def __init__(self, client: OpenAI, model_name: str):
        self.client = client
        self.model_name = model_name
        self.settings = get_settings()
        self.text_moderation_service = TextModerationService(ollama_client=client, text_model=model_name)

        print(f"✅ CommentFromContentService initialized")
        print(f"   Model: {model_name}")
        print(f"   Timeout: {self.settings.ollama_text_timeout}s")    

    def _build_system_prompt(self, target_lang: str) -> str:
        return f"""
    You are a friendly social media commenter.

    Your job:
    - Read the given post content.
    - Generate exactly 3 short comments reacting naturally to the content.
    - All comments MUST be written in **{target_lang}**, regardless of the original content language.

    Rules for comments:
    - Each comment should be 1–3 sentences.
    - Tone: positive, friendly, supportive, or neutrally positive.
    - Style: natural and human-like, not robotic.
    - Do NOT be aggressive, sarcastic, or negative.
    - Do NOT encourage harmful behavior or validate negative actions.
    - Do NOT repeat the original text verbatim; refer to its ideas, themes, or feelings instead.
    - The 3 comments must be clearly different from each other (different wording, angle, or detail).

    Output format:
    Return ONLY a JSON object with this shape:

    {{
    "comments": [
        "comment 1",
        "comment 2",
        "comment 3"
    ]
    }}

    - Always output exactly 3 comments in the array.
    - Do NOT include any other fields or explanations.
    """

    def generate_comments(self, content: str, target_lang: str, need_moderation: Optional[bool] = True) -> List[str]:
        """
        Sinh 3 comment từ content của post (nếu phù hợp).
        Luôn đảm bảo comments tích cực / hỗ trợ, không tiêu cực.
        """
        print(f"\n{'='*70}")
        print("💬 COMMENT GENERATION STARTED")
        print(f"{'='*70}")
        preview = content[:120] + "..." if len(content) > 120 else content
        print(f"   Content preview: {preview}")
        print(f"   Length: {len(content)} chars")
        print(f"{'='*70}")

        try:
            if need_moderation:
                result_moderation = self.text_moderation_service.moderate(text=content)
                reject = result_moderation.decision.upper() != "APPROVE"
                if reject:
                    return []

            class OutputStructure(BaseModel):
                comments: List[str]

            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": self._build_system_prompt(target_lang)},
                    {
                        "role": "user",
                        "content": (
                            "This is the content of a social media post."
                            f"Create exactly 3 short comments with the language {target_lang}.\n"
                            f"POST CONTENT:\n{content}"
                        ),
                    },
                ],
                temperature=1,  # cho comment đa dạng hơn một chút
                timeout=self.settings.ollama_text_timeout,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "comment_generation",
                        "strict": True,
                        "schema": OutputStructure.model_json_schema() ,
                    },
                },
            )

            raw = response.choices[0].message.content
            data = json.loads(raw)
            output = data.get("comments", []) or []

            print("   ✅ LLM returned structured comment generation output")
            print(f"      #comments: {len(output)}")

            return output

        except APITimeoutError as e:
            print(f"\n❌ Comment generation timeout: {e}")
            return []
        except Exception as e:
            print(f"\n❌ Comment generation error: {e}")
            import traceback

            traceback.print_exc()
            return []
