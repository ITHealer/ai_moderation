from enum import Enum
from typing import Optional, Dict, Any, List
from dataclasses import dataclass

from src.schemas.models import ModerationCategory
from src.utils.config import get_settings


# ============================================================================
# ENUMS & DATACLASSES
# ============================================================================

class ModerationDecision(str, Enum):
    """Final moderation decisions"""
    APPROVE = "approve"
    FLAG_FOR_REVIEW = "flag_for_review"
    DELETE = "delete"


@dataclass
class DecisionResult:
    """Result of moderation decision"""
    decision: ModerationDecision
    category: str
    category_code: str
    confidence: float
    threshold: float
    review_threshold: float
    reasoning: str
    policy_matches: Optional[List[Dict]] = None


# ============================================================================
# DECISION ENGINE
# ============================================================================

class ModerationDecisionEngine:
    """
    Threshold-based moderation decision engine.
    
    LOGIC FOR VIOLATION CATEGORIES:
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    confidence >= DELETE_THRESHOLD        → DELETE (clear violation)
    REVIEW_THRESHOLD ≤ confidence < DELETE → FLAG_FOR_REVIEW (uncertain)
    confidence < REVIEW_THRESHOLD         → APPROVE (likely safe)
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    Example (threshold_obscene = 0.6):
    - confidence = 0.92 → DELETE
    - confidence = 0.55 → FLAG_FOR_REVIEW
    - confidence = 0.35 → APPROVE
    """
    
    REVIEW_MARGIN = 0.20
    
    def __init__(self):
        """Initialize decision engine with settings"""
        self.settings = get_settings()
        
        print(f"\n{'='*70}")
        print(f"⚖️  DECISION ENGINE INITIALIZED")
        print(f"{'='*70}")
        print(f"   Logic: High confidence = Violation = DELETE")
        print(f"   Review Margin: {self.REVIEW_MARGIN:.0%} below delete threshold")
        print(f"{'='*70}\n")
    
    def make_decision(
        self,
        category: str,
        category_code: str,
        confidence: float,
        reasoning: str
    ) -> DecisionResult:
        """
        Make moderation decision based on threshold.
        
        Args:
            category: Category display name
            category_code: Category code (e.g., "obscene")
            confidence: Confidence score (0-1)
            reasoning: Moderation reasoning
            
        Returns:
            DecisionResult with decision, thresholds, and reasoning
        """
        print(f"\n{'─'*70}")
        print(f"🔍 DECISION MAKING")
        print(f"{'─'*70}")
        print(f"   📋 Category: {category} ({category_code})")
        print(f"   📊 Confidence: {confidence:.2f} ({confidence:.0%})")
        
        # Safe content always approved
        if category_code == ModerationCategory.SAFE.value:
            print(f"   ✅ Result: SAFE category → APPROVE")
            print(f"{'─'*70}\n")
            
            return DecisionResult(
                decision=ModerationDecision.APPROVE,
                category=category,
                category_code=category_code,
                confidence=confidence,
                threshold=1.0,
                review_threshold=1.0,
                reasoning="Content classified as safe"
            )
        
        # Get thresholds for violation category
        delete_threshold = self.settings.get_category_threshold(category_code)
        review_threshold = delete_threshold - self.REVIEW_MARGIN
        
        print(f"   🎯 Thresholds:")
        print(f"      🔴 DELETE:  ≥ {delete_threshold:.2f} ({delete_threshold:.0%})")
        print(f"      🟡 REVIEW:  {review_threshold:.2f} - {delete_threshold:.2f} ({review_threshold:.0%} - {delete_threshold:.0%})")
        print(f"      🟢 APPROVE: < {review_threshold:.2f} ({review_threshold:.0%})")
        
        # Apply threshold logic
        if confidence >= delete_threshold:
            decision = ModerationDecision.DELETE
            decision_reasoning = (
                f"🔴 DELETE: Confidence {confidence:.0%} ≥ threshold {delete_threshold:.0%}. "
                f"Clear {category} violation detected."
            )
            print(f"   🔴 Decision: DELETE")
            print(f"      → {confidence:.0%} ≥ {delete_threshold:.0%} (clear violation)")
        
        elif confidence >= review_threshold:
            decision = ModerationDecision.FLAG_FOR_REVIEW
            decision_reasoning = (
                f"🟡 REVIEW: Confidence {confidence:.0%} in uncertain zone "
                f"({review_threshold:.0%} - {delete_threshold:.0%}). "
                f"Potential {category} violation needs human review."
            )
            print(f"   🟡 Decision: FLAG_FOR_REVIEW")
            print(f"      → {review_threshold:.0%} ≤ {confidence:.0%} < {delete_threshold:.0%} (uncertain)")
        
        else:
            decision = ModerationDecision.APPROVE
            decision_reasoning = (
                f"🟢 APPROVE: Confidence {confidence:.0%} < {review_threshold:.0%}. "
                f"Low confidence of {category} violation, likely safe."
            )
            print(f"   🟢 Decision: APPROVE")
            print(f"      → {confidence:.0%} < {review_threshold:.0%} (likely safe)")
        
        print(f"{'─'*70}\n")
        
        full_reasoning = f"{decision_reasoning} | Model reasoning: {reasoning}"
        
        return DecisionResult(
            decision=decision,
            category=category,
            category_code=category_code,
            confidence=confidence,
            threshold=delete_threshold,
            review_threshold=review_threshold,
            reasoning=full_reasoning
        )
    
    def apply_policy_adjustment(
        self,
        initial_decision: DecisionResult,
        policy_matches: List[Dict]
    ) -> DecisionResult:
        """
        Adjust decision based on policy matches from RAG.
        
        Args:
            initial_decision: Initial threshold-based decision
            policy_matches: List of matching policies from RAG
            
        Returns:
            Adjusted DecisionResult with policy information
        """
        if not policy_matches:
            return initial_decision
        
        print(f"\n{'─'*70}")
        print(f"📋 POLICY ADJUSTMENT")
        print(f"{'─'*70}")
        print(f"   🎯 Initial Decision: {initial_decision.decision.value.upper()}")
        print(f"   📚 Policy Matches: {len(policy_matches)}")
        
        # Calculate policy severity
        total_severity = 0.0
        policy_details = []
        
        for i, match in enumerate(policy_matches, 1):
            policy = match["policy"]
            relevance = match["relevance_score"]
            weighted_severity = policy.severity_weight * relevance
            total_severity += weighted_severity
            
            print(f"\n   [{i}] Policy: {policy.id}")
            print(f"       Category: {policy.category}")
            print(f"       Relevance: {relevance:.2f} ({relevance:.0%})")
            print(f"       Severity Weight: {policy.severity_weight:+.2f}")
            print(f"       Weighted: {weighted_severity:+.2f}")
            
            policy_details.append({
                "policy_id": policy.id,
                "category": policy.category,
                "description": policy.description,
                "relevance": relevance,
                "severity_weight": policy.severity_weight
            })
        
        avg_severity = total_severity / len(policy_matches) if policy_matches else 0.0
        
        print(f"\n   ⚖️  Average Severity: {avg_severity:+.2f}")
        
        adjusted_decision = initial_decision.decision
        adjusted_reasoning = initial_decision.reasoning
        
        # ESCALATION: High-severity policies
        if avg_severity > 0.6:
            print(f"   ⬆️  HIGH SEVERITY DETECTED (>{0.6:.1f})")
            
            if initial_decision.decision == ModerationDecision.APPROVE:
                adjusted_decision = ModerationDecision.FLAG_FOR_REVIEW
                adjusted_reasoning += (
                    f" | ⬆️ POLICY ESCALATION: High-severity policy matches "
                    f"(avg: {avg_severity:.2f}). Escalated from APPROVE to REVIEW."
                )
                print(f"       APPROVE → FLAG_FOR_REVIEW")
            
            elif initial_decision.decision == ModerationDecision.FLAG_FOR_REVIEW:
                adjusted_decision = ModerationDecision.DELETE
                adjusted_reasoning += (
                    f" | ⬆️ POLICY ESCALATION: High-severity policy matches "
                    f"(avg: {avg_severity:.2f}). Escalated from REVIEW to DELETE."
                )
                print(f"       FLAG_FOR_REVIEW → DELETE")
            else:
                print(f"       Already DELETE (no escalation)")
        
        # DE-ESCALATION: Exception policies
        elif avg_severity < -0.3:
            print(f"   ⬇️  EXCEPTION POLICIES DETECTED (<{-0.3:.1f})")
            print(f"       Context: Entertainment/News/Educational")
            
            if initial_decision.decision == ModerationDecision.DELETE:
                adjusted_decision = ModerationDecision.FLAG_FOR_REVIEW
                adjusted_reasoning += (
                    f" | ⬇️ POLICY DE-ESCALATION: Exception policies detected "
                    f"(avg: {avg_severity:.2f}). Entertainment/news context. "
                    f"De-escalated from DELETE to REVIEW."
                )
                print(f"       DELETE → FLAG_FOR_REVIEW")
            
            elif initial_decision.decision == ModerationDecision.FLAG_FOR_REVIEW:
                adjusted_decision = ModerationDecision.APPROVE
                adjusted_reasoning += (
                    f" | ⬇️ POLICY DE-ESCALATION: Exception policies detected "
                    f"(avg: {avg_severity:.2f}). Entertainment/news context. "
                    f"De-escalated from REVIEW to APPROVE."
                )
                print(f"       FLAG_FOR_REVIEW → APPROVE")
            else:
                print(f"       Already APPROVE (no de-escalation)")
        
        else:
            print(f"   ➡️  NEUTRAL ZONE ({-0.3:.1f} to {0.6:.1f})")
            print(f"       No adjustment needed")
        
        print(f"\n   ✅ Final Decision: {adjusted_decision.value.upper()}")
        print(f"{'─'*70}\n")
        
        return DecisionResult(
            decision=adjusted_decision,
            category=initial_decision.category,
            category_code=initial_decision.category_code,
            confidence=initial_decision.confidence,
            threshold=initial_decision.threshold,
            review_threshold=initial_decision.review_threshold,
            reasoning=adjusted_reasoning,
            policy_matches=policy_details
        )
    
    def get_threshold_info(self) -> Dict[str, Any]:
        """Get all category thresholds with explanation"""
        thresholds = {
            "violence_threats": self.settings.threshold_violence_threats,
            "sexual_explicit": self.settings.threshold_sexual_explicit,
            "dangerous": self.settings.threshold_dangerous,
            "criminal": self.settings.threshold_criminal,
            "gore": self.settings.threshold_gore,
            "obscene": self.settings.threshold_obscene,
            "self_harm": self.settings.threshold_self_harm,
            "hate_discrimination": self.settings.threshold_hate_discrimination,
            "illegal": self.settings.threshold_illegal
        }
        
        return {
            "thresholds": thresholds,
            "review_margin": self.REVIEW_MARGIN,
            "logic": {
                "delete": "confidence >= threshold (clear violation)",
                "flag_for_review": "threshold - 20% <= confidence < threshold (uncertain)",
                "approve": "confidence < threshold - 20% (likely safe)"
            },
            "explanation": (
                "For violation categories, HIGHER confidence means MORE certain of violation. "
                "DELETE = clear violation, FLAG = uncertain, APPROVE = likely safe."
            )
        }