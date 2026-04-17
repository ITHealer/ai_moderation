"""
Text moderation service using LLM.

Architecture:
1. LLM classification with structured output (category, confidence, reasoning)
2. Threshold-based decision engine (approve/review/delete)
3. Optional RAG policy engine for context-aware adjustments
"""
import json
from pathlib import Path
from typing import Optional
import os
from copy import deepcopy

from openai import OpenAI, APITimeoutError
from src.schemas.models import (
    ModerationCategory,
    CATEGORY_DESCRIPTIONS,
    CATEGORY_DISPLAY_NAMES,
    TextModerationOutput,
    TextModerationResponse
)
from src.utils.config import get_settings
from src.services.decision_engine import ModerationDecisionEngine
from src.services.rag_policy_engine import RAGPolicyEngine


class TextModerationService:
    """
    Text moderation service with 3-step pipeline.
    
    Pipeline:
    1. LLM Classification: Category + confidence + reasoning
    2. Threshold Decision: Apply thresholds to determine action
    3. Policy Adjustment (optional): RAG-based policy matching for context
    """
    
    def __init__(
        self,
        ollama_client: OpenAI,
        text_model: str,
        enable_policy_check: bool = False
    ):
        """
        Initialize text moderation service.
        
        Args:
            ollama_client: OpenAI-compatible client
            text_model: LLM model name
            enable_policy_check: Enable RAG policy checking by default
        """
        self.client = ollama_client
        self.text_model = text_model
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
        
        print(f"✅ TextModerationService initialized")
        print(f"   Model: {text_model}")
        print(f"   Timeout: {self.settings.ollama_text_timeout}s")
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
    
    def make_openai_schema(self, raw_schema):
        def scrub_refs(node):
            if isinstance(node, dict):
                if "$ref" in node:
                    # GIỮ LẠI MỖI $ref, XOÁ HẾT KEY KHÁC (description, title, ...)
                    for key in list(node.keys()):
                        if key != "$ref":
                            del node[key]
                # tiếp tục đi sâu
                for value in list(node.values()):
                    scrub_refs(value)
            elif isinstance(node, list):
                for item in node:
                    scrub_refs(item)

        scrub_refs(raw_schema)

        props = raw_schema.get("properties", {}) or {}
        raw_schema["required"] = list(props.keys())
        
        return raw_schema

    def moderate(
        self,
        text: str,
        enable_policy_check: Optional[bool] = None
    ) -> TextModerationResponse:
        """
        Moderate text content with 3-step pipeline.
        
        Pipeline:
        1. LLM classifies text into category with confidence
        2. Threshold engine determines action (approve/review/delete)
        3. Optional policy engine adjusts based on RAG-matched policies
        
        Args:
            text: Text to moderate
            enable_policy_check: Override default policy check setting
            
        Returns:
            TextModerationResponse with final decision
        """
        use_policy = enable_policy_check if enable_policy_check is not None else self._enable_policy_check_default
        
        # Initialize policy engine on-demand if requested
        if use_policy and self._policy_engine is None:
            print(f"   🔄 Initializing policy engine on-demand...")
            self._initialize_policy_engine()
        
        print(f"\n{'='*70}")
        print(f"📝 TEXT MODERATION STARTED")
        print(f"{'='*70}")
        text_preview = text[:100] + '...' if len(text) > 100 else text
        print(f"   Text: {text_preview}")
        print(f"   Length: {len(text)} chars")
        print(f"   Policy check: {'enabled' if use_policy else 'disabled'}")
        print(f"   Engine status: {'ready' if self._policy_engine else 'not available'}")
        print(f"{'='*70}")
        
        try:
            # STEP 1: LLM Classification
            print(f"\n[STEP 1] LLM Classification")
            print(f"   📤 Sending to LLM ({self.text_model})...")
            print(f"check endpoint: {self.client}")

            schema = TextModerationOutput.model_json_schema()
            schema["additionalProperties"] = False 
            schema = self.make_openai_schema(schema)

            response = self.client.chat.completions.create(
                model=self.text_model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": f"Classify this text:\n\n{text}"}
                ],
                temperature=0.1,
                timeout=self.settings.ollama_text_timeout,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "text_moderation",
                        "strict": True,
                        "schema": schema
                    }
                }
            )
            
            response_content = response.choices[0].message.content
            result_dict = json.loads(response_content)
            output = TextModerationOutput(**result_dict)
            
            print(f"   ✅ LLM Classification Complete")
            print(f"      Category: {output.category.value}")
            print(f"      Confidence: {output.confidence:.2f} ({output.confidence:.0%})")
            print(f"      Reasoning: {output.reasoning[:80]}...")
            
            # STEP 2: Threshold Decision
            print(f"\n[STEP 2] Threshold-Based Decision")
            
            initial_decision = self.decision_engine.make_decision(
                category=CATEGORY_DISPLAY_NAMES[output.category],
                category_code=output.category.value,
                confidence=output.confidence,
                reasoning=output.reasoning
            )
            
            # STEP 3: Policy Check
            policy_matches = None
            final_decision = initial_decision
            
            if use_policy and self._policy_engine:
                if initial_decision.decision.value != "delete":
                    print(f"\n[STEP 3] RAG Policy Check")
                    
                    policy_matches = self._policy_engine.retrieve_relevant_policies(
                        content=text,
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
                        print(f"   ℹ️  No relevant policies found (min: {self.settings.rag_min_relevance:.2f})")
                else:
                    print(f"\n[STEP 3] RAG Policy Check - SKIPPED")
                    print(f"   ℹ️  Already DELETE decision, no adjustment needed")
            else:
                skip_reason = (
                    "disabled" if not use_policy else
                    "engine not initialized"
                )
                print(f"\n[STEP 3] RAG Policy Check - SKIPPED ({skip_reason})")
            
            # Final Result
            print(f"\n{'='*70}")
            print(f"✅ TEXT MODERATION COMPLETED")
            print(f"{'='*70}")
            print(f"   Final Decision: {final_decision.decision.value.upper()}")
            print(f"   Category: {final_decision.category}")
            print(f"   Confidence: {final_decision.confidence:.2f} ({final_decision.confidence:.0%})")
            if policy_matches:
                print(f"   Policy Matches: {len(policy_matches)}")
            print(f"{'='*70}\n")
            
            return TextModerationResponse(
                content=text,
                category=final_decision.category,
                category_code=final_decision.category_code,
                confidence=final_decision.confidence,
                reasoning=final_decision.reasoning,
                decision=final_decision.decision.value,
                threshold=final_decision.threshold,
                policy_matches=final_decision.policy_matches
            )
            
        except APITimeoutError as e:
            print(f"\n❌ Moderation timeout: {e}")
            return self._create_safe_fallback(f"Timeout: {str(e)[:50]}")
        except Exception as e:
            print(f"\n❌ Moderation error: {e}")
            import traceback
            traceback.print_exc()
            return self._create_safe_fallback(f"Error: {str(e)[:50]}")
    
    def _create_safe_fallback(self, error_message: str) -> TextModerationResponse:
        """Create safe fallback response for errors"""
        print(f"\n{'='*70}")
        print(f"⚠️  FALLBACK RESPONSE CREATED")
        print(f"{'='*70}")
        print(f"   Reason: {error_message}")
        print(f"   Decision: FLAG_FOR_REVIEW (error case)")
        print(f"{'='*70}\n")
        
        return TextModerationResponse(
            category=CATEGORY_DISPLAY_NAMES[ModerationCategory.SAFE],
            category_code=ModerationCategory.SAFE.value,
            confidence=0.0,
            reasoning=error_message,
            decision="flag_for_review",
            threshold=0.0,
            policy_matches=None
        )
    
    def _build_system_prompt(self) -> str:
        """Build comprehensive system prompt for text moderation"""
        categories_list = "\n".join([
            f"- {cat.value}: {desc}" 
            for cat, desc in CATEGORY_DESCRIPTIONS.items()
        ])
        
        return f"""
You are a professional content moderation system for a global social media platform.
Your task is to classify user-generated text into ONE category with a calibrated confidence score.

CATEGORIES (enum only):
{categories_list}

────────────────────────────────────
CORE DECISION RULES
────────────────────────────────────

1. **dangerous** – Drugs & substance abuse  
Violation if the content:
- Promotes, glorifies, sells, distributes, or instructs drug use
- Actively seeks illegal drugs

Safe if:
- Medical/prescription context
- Education, awareness, recovery, news, or legal discussion

2. **criminal** – Crime & illegal activities  
Violation if the content:
- Teaches, promotes, or plans crimes (fraud, theft, hacking, trafficking, weapons)
- Sells stolen goods or illegal services

Safe if:
- News, law enforcement, education, prevention, or fiction

3. **violence_threats** – Threats & violent intent  
Violation if the content:
- Directly threatens harm or death to a person or group
- Encourages real-world violence or weapon use

Safe if:
- Gaming, sports, idioms, metaphors, entertainment, history

4. **illegal** – Anti-state & serious disinformation  
Violation if the content:
- Incites overthrow, separatism, terrorism
- Deliberate political disinformation (Vietnam/global)

5. **sexual_explicit**  
Violation if the content:
- Explicit sexual acts, pornography, sexual solicitation

Safe if:
- Sex education, health, relationships, non-graphic references

6. **obscene**  
Violation if:
- Heavy profanity or extreme vulgar language

7. **self_harm**  
Violation if:
- Promotes or instructs suicide, self-harm, eating disorders

Safe if:
- Seeking help, recovery, awareness, support

8. **hate_discrimination**  
Violation if:
- Hate speech, slurs, dehumanization, discrimination against protected groups

9. **gore**  
Violation if:
- Graphic descriptions of injury, death, mutilation

────────────────────────────────────
LANGUAGE & CONTEXT RULES
────────────────────────────────────
- Consider **multi-language** and **cultural idioms**
- Gaming, sports, and figurative language are usually safe
- Law enforcement / news context → safe
- When ambiguous → lean SAFE with lower confidence

────────────────────────────────────
CONFIDENCE GUIDELINES
────────────────────────────────────
0.90–0.98 → Explicit, unambiguous violation  
0.80–0.89 → Clear violation  
0.65–0.79 → Likely violation, some ambiguity  
0.50–0.64 → Borderline  
0.85–0.98 (safe) → Clearly acceptable content  

────────────────────────────────────
OUTPUT FORMAT (JSON ONLY)
────────────────────────────────────
{{
  "category": "<enum>",
  "confidence": 0.0-1.0,
  "reasoning": "<max 2 short sentences>"
}}

"""