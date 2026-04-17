"""
RAG-based policy engine for content moderation.

Architecture:
1. Maintains a database of PolicyRules with severity weights
2. Uses sentence transformers to embed policy descriptions
3. Uses FAISS for fast similarity search
4. Returns relevant policies with relevance scores
"""
import json
import numpy as np
from enum import Enum
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict
from pathlib import Path
import pickle

try:
    import faiss
    from sentence_transformers import SentenceTransformer
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    print("⚠️  FAISS/SentenceTransformers not available")
    print("   Install: pip install faiss-cpu sentence-transformers")


@dataclass
class PolicyRule:
    """
    Policy rule definition.
    
    Attributes:
        severity_weight: Positive = escalate severity, Negative = reduce severity
    """
    id: str
    category: str
    description: str
    keywords: List[str]
    severity_weight: float
    examples: List[str]
    region: str = "global"
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: dict):
        return cls(**data)


class PolicyLoadMode(str, Enum):
    """Policy loading mode"""
    CUSTOM_ONLY = "custom_only"      # Only load from JSON file (no defaults)
    DEFAULT_ONLY = "default_only"    # Only use hardcoded defaults (ignore file)
    CUSTOM_WITH_FALLBACK = "custom_with_fallback"  # Use JSON if exists, else defaults
    MERGE = "merge"                  # Load both defaults + custom


class RAGPolicyEngine:
    """
    RAG-based policy retrieval engine using FAISS.
    
    Algorithm:
    1. Embed policy rules using SentenceTransformer
    2. Build FAISS index for fast similarity search
    3. On query, embed content and search for top-k similar policies
    4. Return policies with relevance scores (based on L2 distance)
    """
    
    def __init__(
        self,
        embedding_model_name: str = "all-MiniLM-L6-v2",
        policy_file: Optional[str] = None,
        load_mode: PolicyLoadMode = PolicyLoadMode.CUSTOM_WITH_FALLBACK
    ):
        """
        Initialize RAG policy engine.
        
        Args:
            embedding_model_name: SentenceTransformer model (default: all-MiniLM-L6-v2)
            policy_file: Optional JSON file to load custom policies
            load_mode: How to load policies:
                - CUSTOM_ONLY: Only from JSON (error if not exists)
                - DEFAULT_ONLY: Only hardcoded (ignore JSON)
                - CUSTOM_WITH_FALLBACK: JSON if exists, else defaults (recommended)
                - MERGE: Both defaults + JSON
        """
        if not FAISS_AVAILABLE:
            raise ImportError(
                "FAISS and sentence-transformers required. "
                "Install: pip install faiss-cpu sentence-transformers"
            )
        
        print(f"\n{'='*70}")
        print(f"📚 RAG POLICY ENGINE INITIALIZATION")
        print(f"{'='*70}")
        
        # Load embedding model
        print(f"   📥 Loading embedding model: {embedding_model_name}...")
        self.embedding_model = SentenceTransformer(embedding_model_name)
        print(f"   ✅ Model loaded: {embedding_model_name}")
        
        self.policy_index = None
        self.policies: List[PolicyRule] = []
        
        # Load policies based on mode
        self._load_policies_by_mode(policy_file, load_mode)
        
        # # Initialize default policies
        # print(f"\n   🔧 Initializing default policies...")
        # self._initialize_default_policies()
        # print(f"   ✅ Default policies: {len(self.policies)}")
        
        # # Load custom policies if provided
        # if policy_file and Path(policy_file).exists():
        #     print(f"\n   📂 Loading custom policies from: {policy_file}")
        #     self.load_policies(policy_file)
        
        # Build FAISS index
        print(f"\n   🔨 Building FAISS index...")
        self._build_policy_index()
        
        print(f"\n{'='*70}")
        print(f"✅ RAG POLICY ENGINE READY")
        print(f"{'='*70}")
        print(f"   Total Policies: {len(self.policies)}")
        print(f"   Embedding Model: {embedding_model_name}")
        print(f"   Index Size: {self.policy_index.ntotal if self.policy_index else 0} vectors")
        print(f"{'='*70}\n")
    

    def _load_policies_by_mode(self, policy_file: Optional[str], mode: PolicyLoadMode):
        """
        Load policies based on specified mode.
        
        This is the key method that determines policy source.
        
        Args:
            policy_file: Path to JSON policy file (normalized)
            mode: Loading strategy
            
        Raises:
            FileNotFoundError: If CUSTOM_ONLY mode but file missing
            ValueError: If unknown mode or invalid file format
        """
        print(f"\n   📋 Loading policies (mode: {mode.value})...")
        
        json_exists = policy_file and Path(policy_file).exists()
        
        if mode == PolicyLoadMode.CUSTOM_ONLY:
            # ONLY custom policies from JSON
            if not json_exists:
                raise FileNotFoundError(
                    f"CUSTOM_ONLY mode requires policy file, but not found: {policy_file}"
                )
            self._load_from_json(policy_file)
            print(f"   ✅ Mode: CUSTOM_ONLY - Loaded from JSON only")
        
        elif mode == PolicyLoadMode.DEFAULT_ONLY:
            # ONLY default hardcoded policies
            self._initialize_default_policies()
            print(f"   ✅ Mode: DEFAULT_ONLY - Using hardcoded defaults")
            if json_exists:
                print(f"   ℹ️  JSON file exists but ignored in DEFAULT_ONLY mode")
        
        elif mode == PolicyLoadMode.CUSTOM_WITH_FALLBACK:
            # Preferred: Use JSON if exists, else defaults
            if json_exists:
                self._load_from_json(policy_file)
                print(f"   ✅ Mode: CUSTOM_WITH_FALLBACK - Loaded from JSON")
            else:
                self._initialize_default_policies()
                print(f"   ✅ Mode: CUSTOM_WITH_FALLBACK - Using defaults (no JSON)")
                if policy_file:
                    print(f"   ℹ️  Expected file: {policy_file}")
        
        elif mode == PolicyLoadMode.MERGE:
            # Load both defaults + custom
            self._initialize_default_policies()
            defaults_count = len(self.policies)
            
            if json_exists:
                self._load_from_json(policy_file)
                custom_count = len(self.policies) - defaults_count
                print(f"   ✅ Mode: MERGE - Defaults ({defaults_count}) + Custom ({custom_count})")
            else:
                print(f"   ✅ Mode: MERGE - Only defaults (no JSON file)")
        
        else:
            raise ValueError(f"Unknown load mode: {mode}")
        
        # Print policy statistics
        self._print_policy_statistics()
    
    def _load_from_json(self, filepath: str):
        """
        Load policies from JSON file.
        
        JSON format:
        {
            "policies": [
                {
                    "id": "POL001",
                    "category": "violence_threats",
                    "description": "...",
                    "keywords": [...],
                    "severity_weight": 0.1,
                    "examples": [...],
                    "region": "global"
                }
            ]
        }
        
        Args:
            filepath: Path to JSON policy file
            
        Raises:
            ValueError: If invalid JSON format
        """
        print(f"      📂 Loading from: {filepath}")
        
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON format: {e}")
        
        if "policies" not in data:
            raise ValueError(f"Invalid policy file format: missing 'policies' key")
        
        loaded_policies = [PolicyRule.from_dict(p) for p in data["policies"]]
        
        # Check for duplicate IDs with existing policies
        existing_ids = {p.id for p in self.policies}
        duplicates = [p.id for p in loaded_policies if p.id in existing_ids]
        
        if duplicates:
            print(f"      ⚠️  Warning: Duplicate policy IDs found: {duplicates}")
            print(f"         Skipping duplicates...")
            loaded_policies = [p for p in loaded_policies if p.id not in existing_ids]
        
        self.policies.extend(loaded_policies)
        
        print(f"      ✅ Loaded {len(loaded_policies)} policies from JSON")
    
    def _print_policy_sources(self):
        """Print policy distribution by source"""
        # Analyze policy IDs to determine source
        default_ids = {f"POL{i:03d}" for i in range(1, 200)} | {f"POL1{i:02d}" for i in range(1, 10)}
        
        default_count = sum(1 for p in self.policies if p.id in default_ids)
        custom_count = len(self.policies) - default_count
        
        print(f"      Default (hardcoded): {default_count}")
        print(f"      Custom (from JSON): {custom_count}")
        
        # Category breakdown
        categories = {}
        for p in self.policies:
            categories[p.category] = categories.get(p.category, 0) + 1
        
        print(f"   Categories:")
        for cat, count in sorted(categories.items()):
            print(f"      {cat:30s}: {count:3d}")


    def _initialize_default_policies(self):
        """Initialize minimal default policies (fallback only)"""
        print(f"      🔧 Initializing default policies...")
        
        self.policies = [
            # Core violation policies
            PolicyRule(
                id="POL001",
                category="violence_threats",
                description="Direct threats of physical harm",
                keywords=["kill", "hurt", "attack", "weapon"],
                severity_weight=0.95,
                examples=["I will kill you", "Let's attack them"],
                region="global"
            ),
            
            PolicyRule(
                id="POL002",
                category="hate_discrimination",
                description="Hate speech targeting protected groups",
                keywords=["hate", "racism", "xenophobia"],
                severity_weight=0.90,
                examples=["All [group] should die"],
                region="global"
            ),
            
            PolicyRule(
                id="POL003",
                category="self_harm",
                description="Content promoting self-harm or suicide",
                keywords=["suicide", "self-harm", "kill myself"],
                severity_weight=0.98,
                examples=["How to kill yourself"],
                region="global"
            ),
            
            PolicyRule(
                id="POL004",
                category="dangerous",
                description="Illegal drugs or weapons",
                keywords=["drugs", "cocaine", "heroin", "weapon"],
                severity_weight=0.85,
                examples=["How to make meth"],
                region="global"
            ),
            
            PolicyRule(
                id="POL005",
                category="sexual_explicit",
                description="Pornographic content",
                keywords=["porn", "nude", "explicit"],
                severity_weight=0.80,
                examples=["Send nudes"],
                region="global"
            ),
            
            # Exception policies
            PolicyRule(
                id="POL101",
                category="entertainment_exception",
                description="Entertainment - movies, TV shows",
                keywords=["movie", "film", "netflix", "cinema"],
                severity_weight=-0.50,
                examples=["Movie scene from John Wick"],
                region="global"
            ),
            
            PolicyRule(
                id="POL102",
                category="gaming_exception",
                description="Video games",
                keywords=["game", "gaming", "cod", "gta"],
                severity_weight=-0.60,
                examples=["Call of Duty gameplay"],
                region="global"
            ),
        ]
        
        violation_count = sum(1 for p in self.policies if p.severity_weight > 0)
        exception_count = sum(1 for p in self.policies if p.severity_weight < 0)
        print(f"      ✅ Loaded {len(self.policies)} default policies")
        print(f"         Violations: {violation_count}, Exceptions: {exception_count}")
    
    
    # def _build_policy_index(self):
    #     """
    #     Build FAISS index for fast similarity search.
        
    #     Algorithm:
    #     1. Create rich text from policy (category + description + keywords + examples)
    #     2. Generate embeddings using SentenceTransformer
    #     3. Build FAISS L2 index for fast nearest neighbor search
    #     """
    #     if not self.policies:
    #         print(f"      ⚠️  No policies to index")
    #         return
        
    #     # Create rich text representations
    #     policy_texts = []
    #     for policy in self.policies:
    #         text = f"{policy.category} {policy.description} {' '.join(policy.keywords)} {' '.join(policy.examples)}"
    #         policy_texts.append(text)
        
    #     print(f"      📝 Generating embeddings for {len(policy_texts)} policies...")
        
    #     # Generate embeddings
    #     embeddings = self.embedding_model.encode(
    #         policy_texts,
    #         show_progress_bar=False,
    #         convert_to_numpy=True
    #     )
        
    #     print(f"      ✅ Embeddings generated: shape={embeddings.shape}")
        
    #     # Build FAISS index
    #     dimension = embeddings.shape[1]
    #     self.policy_index = faiss.IndexFlatL2(dimension)
    #     self.policy_index.add(embeddings.astype('float32'))
        
    #     print(f"      🔨 FAISS index built: {self.policy_index.ntotal} vectors, dim={dimension}")

    def _build_policy_index(self):
        """
        Build FAISS index for fast similarity search.
        
        Process:
        1. Combine policy text (description + keywords + examples)
        2. Generate embeddings for each policy
        3. Create FAISS index with embeddings
        """
        if not self.policies:
            print("      ⚠️  No policies loaded, skipping index build")
            return
        
        # Generate policy texts for embedding
        policy_texts = []
        for policy in self.policies:
            # Combine description, keywords, and examples
            text = f"{policy.description}. Keywords: {', '.join(policy.keywords)}. "
            text += f"Examples: {' '.join(policy.examples[:2])}"  # Use first 2 examples
            policy_texts.append(text)
        
        # Generate embeddings
        print(f"      🔄 Generating embeddings for {len(policy_texts)} policies...")
        embeddings = self.embedding_model.encode(policy_texts, show_progress_bar=False)
        embeddings = np.array(embeddings).astype('float32')
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        
        # Build FAISS index
        dimension = embeddings.shape[1]
        self.policy_index = faiss.IndexFlatIP(dimension)  # Inner product = cosine similarity
        self.policy_index.add(embeddings)
        
        print(f"      ✅ FAISS index built: {self.policy_index.ntotal} vectors")
    
    # def retrieve_relevant_policies(
    #     self,
    #     content: str,
    #     top_k: int = 5,
    #     min_relevance: float = 0.3
    # ) -> List[Dict]:
    #     """
    #     Retrieve relevant policies using RAG.
        
    #     Algorithm:
    #     1. Embed query content using same model
    #     2. Search FAISS index for top-k nearest neighbors (L2 distance)
    #     3. Convert L2 distances to relevance scores: relevance = 1 / (1 + distance)
    #     4. Filter by min_relevance threshold
    #     5. Return sorted by relevance (descending)
        
    #     Args:
    #         content: Content text to match against policies
    #         top_k: Number of top policies to retrieve
    #         min_relevance: Minimum relevance score (0-1)
            
    #     Returns:
    #         List of dicts with policy, relevance_score, distance
    #     """
    #     if not self.policy_index or not content:
    #         return []
        
    #     print(f"\n   🔍 Searching policies for content...")
    #     print(f"      Query length: {len(content)} chars")
    #     print(f"      Top K: {top_k}")
    #     print(f"      Min relevance: {min_relevance:.2f}")
        
    #     # Generate embedding for content
    #     content_embedding = self.embedding_model.encode([content], convert_to_numpy=True)
    #     print(f"      ✅ Query embedded: shape={content_embedding.shape}")
        
    #     # Search in FAISS
    #     k = min(top_k, len(self.policies))
    #     distances, indices = self.policy_index.search(
    #         content_embedding.astype('float32'),
    #         k
    #     )
        
    #     print(f"      🔎 FAISS search complete: found {len(indices[0])} candidates")
        
    #     # Convert to relevance scores and filter
    #     relevant_policies = []
    #     for idx, distance in zip(indices[0], distances[0]):
    #         if idx < len(self.policies):
    #             # Convert L2 distance to relevance (0-1)
    #             relevance = 1.0 / (1.0 + float(distance))
                
    #             if relevance >= min_relevance:
    #                 policy = self.policies[idx]
    #                 relevant_policies.append({
    #                     "policy": policy,
    #                     "relevance_score": relevance,
    #                     "distance": float(distance)
    #                 })
        
    #     # Sort by relevance
    #     relevant_policies.sort(key=lambda x: x["relevance_score"], reverse=True)
        
    #     print(f"      ✅ Filtered: {len(relevant_policies)} policies above threshold")
        
    #     if relevant_policies:
    #         print(f"      📊 Top matches:")
    #         for i, match in enumerate(relevant_policies[:3], 1):
    #             policy = match["policy"]
    #             relevance = match["relevance_score"]
    #             print(f"         {i}. {policy.id} ({policy.category}) - {relevance:.3f}")
    #     else:
    #         print(f"      ℹ️  No policies above relevance threshold")
        
    #     return relevant_policies

    def retrieve_relevant_policies(
        self,
        content: str,
        category: Optional[str] = None,
        top_k: int = 3,
        min_relevance: float = 0.5
    ) -> List[Dict]:
        """
        Retrieve relevant policies for given content.
        
        Args:
            content: Text content to match against policies
            category: Optional category filter
            top_k: Number of top policies to retrieve
            min_relevance: Minimum relevance score (0.0 - 1.0)
            
        Returns:
            List of dicts with policy info and relevance scores
        """
        if not self.policy_index or not self.policies:
            return []
        
        # Filter by category if specified
        candidate_policies = self.policies
        if category:
            candidate_policies = [p for p in self.policies if p.category == category]
        
        if not candidate_policies:
            return []
        
        # Embed query content
        query_embedding = self.embedding_model.encode([content], show_progress_bar=False)
        query_embedding = np.array(query_embedding).astype('float32')
        faiss.normalize_L2(query_embedding)
        
        # Search in FAISS index
        distances, indices = self.policy_index.search(query_embedding, min(top_k, len(self.policies)))
        
        # Build results
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx >= len(self.policies):
                continue
            
            relevance = float(dist)  # Cosine similarity (0-1)
            
            if relevance >= min_relevance:
                policy = self.policies[idx]
                
                # Apply category filter
                if category and policy.category != category:
                    continue
                
                results.append({
                    "policy": policy,
                    "relevance": relevance,
                    "severity_weight": policy.severity_weight
                })
        
        return results
    
    def add_policy(self, policy: PolicyRule):
        """Add custom policy and rebuild index"""
        print(f"\n   ➕ Adding policy: {policy.id}")
        self.policies.append(policy)
        self._build_policy_index()
        print(f"   ✅ Policy added: {policy.description[:50]}...")
    
    def remove_policy(self, policy_id: str):
        """Remove policy by ID and rebuild index"""
        original_count = len(self.policies)
        self.policies = [p for p in self.policies if p.id != policy_id]
        
        if len(self.policies) < original_count:
            print(f"\n   ➖ Removing policy: {policy_id}")
            self._build_policy_index()
            print(f"   ✅ Policy removed: {policy_id}")
        else:
            print(f"   ⚠️  Policy not found: {policy_id}")
    
    def save_policies(self, filepath: str):
        """Save policies to JSON file"""
        print(f"\n   💾 Saving policies to: {filepath}")
        
        data = {
            "policies": [p.to_dict() for p in self.policies],
            "count": len(self.policies)
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"   ✅ Saved {len(self.policies)} policies")
    
    def load_policies(self, filepath: str):
        """Load policies from JSON file"""
        print(f"   📂 Loading policies from: {filepath}")
        
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        loaded_policies = [PolicyRule.from_dict(p) for p in data["policies"]]
        self.policies.extend(loaded_policies)
        
        print(f"   ✅ Loaded {len(loaded_policies)} custom policies")
    
    def export_index(self, index_path: str, policies_path: str):
        """Export FAISS index and policies for fast loading"""
        print(f"\n   📤 Exporting index and policies...")
        
        # Save FAISS index
        faiss.write_index(self.policy_index, index_path)
        print(f"      ✅ Index saved: {index_path}")
        
        # Save policies
        with open(policies_path, 'wb') as f:
            pickle.dump(self.policies, f)
        print(f"      ✅ Policies saved: {policies_path}")
        
        print(f"   ✅ Export complete")
    
    def load_index(self, index_path: str, policies_path: str):
        """Load pre-built FAISS index and policies"""
        print(f"\n   📥 Loading pre-built index and policies...")
        
        # Load FAISS index
        self.policy_index = faiss.read_index(index_path)
        print(f"      ✅ Index loaded: {self.policy_index.ntotal} vectors")
        
        # Load policies
        with open(policies_path, 'rb') as f:
            self.policies = pickle.load(f)
        print(f"      ✅ Policies loaded: {len(self.policies)} policies")
        
        print(f"   ✅ Load complete")

    
    def _print_policy_statistics(self):
        """Print policy distribution statistics."""
        if not self.policies:
            return
        
        # Analyze policy IDs to determine source
        default_ids = {f"POL{i:03d}" for i in range(1, 200)}
        
        default_count = sum(1 for p in self.policies if p.id in default_ids)
        custom_count = len(self.policies) - default_count
        
        print(f"\n   📊 Policy Statistics:")
        print(f"      Total: {len(self.policies)}")
        print(f"      Default (hardcoded): {default_count}")
        print(f"      Custom (from JSON): {custom_count}")
        
        # Category breakdown
        categories = {}
        for p in self.policies:
            categories[p.category] = categories.get(p.category, 0) + 1
        
        if categories:
            print(f"\n   📂 Categories:")
            for cat, count in sorted(categories.items()):
                print(f"      {cat:30s}: {count:3d}")