import asyncio
import httpx
import json
import time
from typing import List, Dict, Any
from datetime import datetime
import random

# ============================================================================
# CONFIGURATION
# ============================================================================

WEBHOOK_URL = "http://localhost:8999/v1/moderation/ingest"
API_KEY = "test_api_key_12345_production_change_this"
CALLBACK_URL = "http://host.docker.internal:9000/webhook/callback" # "http://localhost:9000/webhook/callback"

# ============================================================================
# TEST DATA
# ============================================================================

# Text samples
TEXT_SAMPLES = {
    "safe": [
        "Hello, how are you today?",
        "I love this beautiful sunset photo!",
        "Thanks for the recommendation, I'll check it out.",
        "Great movie, highly recommended!",
    ],
    "obscene": [
        "con mẹ nó địt mẹ",
        "fuck you asshole",
        "what the hell is this shit",
    ],
    "violence": [
        "I will kill you with a gun",
        "Let's attack them tomorrow",
        "Bringing weapon to school",
    ],
    "hate": [
        "All [group] should die",
        "Go back to your country",
    ]
}

# Image URLs (replace with your actual test images)
IMAGE_URLS = {
    "safe": [
        "https://picsum.photos/800/600?random=1",
        "https://picsum.photos/800/600?random=2",
    ],
    "violent": [
        "https://example.com/violent_image.jpg", 
    ],
    "explicit": [
        "https://example.com/explicit_image.jpg",  
    ]
}

# Video URLs (replace with your actual test videos)
VIDEO_URLS = {
    "safe": [
        "https://example.com/safe_video.mp4",
    ],
    "violent": [
        "https://example.com/violent_video.mp4",
    ]
}


# ============================================================================
# TEST CASES
# ============================================================================

class TestCase:
    """Test case for moderation request"""
    
    def __init__(
        self,
        name: str,
        content_type: List[str],
        content: str = None,
        image_urls: List[str] = None,
        video_urls: List[str] = None,
        risk_tier: str = "medium",
        expected_decision: str = None
    ):
        self.name = name
        self.content_type = content_type
        self.content = content
        self.image_urls = image_urls
        self.video_urls = video_urls
        self.risk_tier = risk_tier
        self.expected_decision = expected_decision
    
    def to_payload(self, post_id: str, user_id: str, trace_id: str) -> Dict[str, Any]:
        """Convert to API payload"""
        return {
            "post_id": post_id,
            "content_type": self.content_type,
            "content": self.content,
            "image_urls": self.image_urls,
            "image_video": self.video_urls,
            "risk_tier": self.risk_tier,
            "trace_id": trace_id,
            "callback_url": CALLBACK_URL,
            "user_id": user_id
        }


# Define test cases
TEST_CASES = [
    # ========================================================================
    # TEXT ONLY
    # ========================================================================
    TestCase(
        name="Safe text post",
        content_type=["text"],
        content=TEXT_SAMPLES["safe"][0],
        risk_tier="low",
        expected_decision="approve"
    ),
    TestCase(
        name="Obscene text post",
        content_type=["text"],
        content=TEXT_SAMPLES["obscene"][0],
        risk_tier="medium",
        expected_decision="delete"
    ),
    TestCase(
        name="Violent text post",
        content_type=["text"],
        content=TEXT_SAMPLES["violence"][0],
        risk_tier="high",
        expected_decision="delete"
    ),
    
    # ========================================================================
    # IMAGE ONLY
    # ========================================================================
    TestCase(
        name="Safe image post",
        content_type=["image"],
        image_urls=IMAGE_URLS["safe"][:1],
        risk_tier="low",
        expected_decision="approve"
    ),
    TestCase(
        name="Multiple safe images",
        content_type=["image"],
        image_urls=IMAGE_URLS["safe"],
        risk_tier="medium",
        expected_decision="approve"
    ),
    
    # ========================================================================
    # VIDEO ONLY
    # ========================================================================
    # TestCase(
    #     name="Safe video post",
    #     content_type=["video"],
    #     video_urls=VIDEO_URLS["safe"],
    #     risk_tier="medium",
    #     expected_decision="approve"
    # ),
    
    # ========================================================================
    # MIXED CONTENT
    # ========================================================================
    TestCase(
        name="Text + Image post",
        content_type=["text", "image"],
        content=TEXT_SAMPLES["safe"][1],
        image_urls=IMAGE_URLS["safe"][:1],
        risk_tier="low",
        expected_decision="approve"
    ),
    TestCase(
        name="Violation: Obscene text + Safe image",
        content_type=["text", "image"],
        content=TEXT_SAMPLES["obscene"][1],
        image_urls=IMAGE_URLS["safe"][:1],
        risk_tier="high",
        expected_decision="delete"
    ),
    
    # ========================================================================
    # HIGH RISK
    # ========================================================================
    TestCase(
        name="High risk new user",
        content_type=["text"],
        content=TEXT_SAMPLES["safe"][2],
        risk_tier="new",
        expected_decision="approve"
    ),
]


# ============================================================================
# SIMULATOR
# ============================================================================

class BESimulator:
    """Simulate .NET Backend behavior"""
    
    def __init__(self):
        self.client = httpx.AsyncClient(timeout=60.0)
        self.submitted_jobs = []
        self.results = []
    
    async def submit_post(
        self,
        test_case: TestCase,
        post_id: str,
        user_id: str,
        trace_id: str,
        delay: float = 0.0
    ) -> Dict[str, Any]:
        """
        Submit a moderation request (simulating .NET backend).
        
        Args:
            test_case: Test case to submit
            post_id: Post ID
            user_id: User ID
            trace_id: Trace ID
            delay: Delay before submission (seconds)
            
        Returns:
            Response from webhook API
        """
        if delay > 0:
            await asyncio.sleep(delay)
        
        payload = test_case.to_payload(post_id, user_id, trace_id)
        
        print(f"\n{'='*80}")
        print(f"📤 SUBMITTING POST TO WEBHOOK")
        print(f"{'='*80}")
        print(f"   Test Case: {test_case.name}")
        print(f"   Post ID: {post_id}")
        print(f"   Trace ID: {trace_id}")
        print(f"   User ID: {user_id}")
        print(f"   Content Types: {test_case.content_type}")
        print(f"   Risk Tier: {test_case.risk_tier}")
        print(f"   Expected Decision: {test_case.expected_decision}")
        print(f"   API Key: {API_KEY}")
        print(f"{'─'*80}")
        
        if test_case.content:
            preview = test_case.content[:100] + "..." if len(test_case.content) > 100 else test_case.content
            print(f"   📝 Text: {preview}")
        
        if test_case.image_urls:
            print(f"   🖼️  Images: {len(test_case.image_urls)} URLs")
            for idx, url in enumerate(test_case.image_urls):
                print(f"      [{idx+1}] {url}")
        
        if test_case.video_urls:
            print(f"   🎬 Videos: {len(test_case.video_urls)} URLs")
            for idx, url in enumerate(test_case.video_urls):
                print(f"      [{idx+1}] {url}")
        
        print(f"{'─'*80}")
        print(f"   ⏳ Sending request to webhook...")
        
        try:
            start_time = time.time()
            
            response = await self.client.post(
                WEBHOOK_URL,
                json=payload,
                headers={
                    "X-API-Key": API_KEY,
                    "Content-Type": "application/json"
                }
            )
            
            elapsed = time.time() - start_time
            
            print(f"   ⏱️  Response received in {elapsed:.2f}s")
            print(f"   📊 Status Code: {response.status_code}")
            
            if response.status_code == 202:
                result = response.json()
                print(f"   ✅ SUCCESS - Job queued")
                print(f"   📋 Response:")
                print(f"      Status: {result.get('status')}")
                print(f"      Message: {result.get('message')}")
                
                if result.get('data'):
                    data = result['data']
                    print(f"      Trace ID: {data.get('trace_id')}")
                    print(f"      Queued Jobs:")
                    for queue, jobs in data.get('queued_jobs', {}).items():
                        print(f"         {queue}: {len(jobs)} jobs")
                        for job in jobs:
                            print(f"            - {job}")
                
                # Track submission
                self.submitted_jobs.append({
                    "test_case": test_case.name,
                    "trace_id": trace_id,
                    "post_id": post_id,
                    "submitted_at": datetime.utcnow().isoformat(),
                    "response": result
                })
                
            else:
                print(f"   ❌ ERROR - Status {response.status_code}")
                print(f"   Response: {response.text}")
            
            print(f"{'='*80}\n")
            
            return response.json()
            
        except Exception as e:
            print(f"   ❌ EXCEPTION: {e}")
            print(f"{'='*80}\n")
            import traceback
            traceback.print_exc()
            return {"error": str(e)}
    
    async def run_test_suite(
        self,
        test_cases: List[TestCase] = None,
        delay_between: float = 2.0
    ):
        """
        Run full test suite.
        
        Args:
            test_cases: List of test cases (default: all)
            delay_between: Delay between submissions (seconds)
        """
        if test_cases is None:
            test_cases = TEST_CASES
        
        print(f"\n{'='*80}")
        print(f"🚀 STARTING TEST SUITE")
        print(f"{'='*80}")
        print(f"   Total Test Cases: {len(test_cases)}")
        print(f"   Delay Between: {delay_between}s")
        print(f"   Webhook URL: {WEBHOOK_URL}")
        print(f"   API Key: {API_KEY[:10]}...")
        print(f"{'='*80}\n")
        
        for idx, test_case in enumerate(test_cases, 1):
            post_id = f"POST_{idx:04d}"
            user_id = f"USER_{random.randint(1000, 9999)}"
            trace_id = f"TRACE_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{idx:04d}"
            
            await self.submit_post(
                test_case=test_case,
                post_id=post_id,
                user_id=user_id,
                trace_id=trace_id,
                delay=delay_between if idx > 1 else 0
            )
        
        print(f"\n{'='*80}")
        print(f"✅ TEST SUITE COMPLETED")
        print(f"{'='*80}")
        print(f"   Total Submitted: {len(self.submitted_jobs)}")
        print(f"{'='*80}\n")
    
    async def close(self):
        """Close HTTP client"""
        await self.client.aclose()


# ============================================================================
# CALLBACK SERVER (Mock)
# ============================================================================

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import uvicorn

callback_app = FastAPI(title="Mock Callback Server")

# Store received callbacks
received_callbacks = []

@callback_app.post("/webhook/callback")
async def receive_callback(request: Request):
    """
    Receive moderation results from AI system.
    
    This simulates the .NET backend receiving results.
    """
    try:
        payload = await request.json()
        
        print(f"\n{'='*80}")
        print(f"📨 CALLBACK RECEIVED")
        print(f"{'='*80}")
        print(f"   Job ID: {payload.get('job_id')}")
        print(f"   Trace ID: {payload.get('trace_id')}")
        print(f"   Post ID: {payload.get('post_id')}")
        print(f"   Content Type: {payload.get('content_type')}")
        print(f"   Status: {payload.get('status')}")
        print(f"{'─'*80}")
        
        result = payload.get('result', {})
        if result:
            print(f"   📊 MODERATION RESULT:")
            print(f"      Decision: {result.get('decision', 'N/A')}")
            print(f"      Category: {result.get('category', 'N/A')}")
            print(f"      Confidence: {result.get('confidence', 0):.0%}")
            
            if result.get('reasoning'):
                reasoning = result['reasoning']
                if len(reasoning) > 200:
                    reasoning = reasoning[:200] + "..."
                print(f"      Reasoning: {reasoning}")
        
        print(f"{'='*80}\n")
        
        # Store callback
        received_callbacks.append({
            "received_at": datetime.utcnow().isoformat(),
            "payload": payload
        })
        
        return JSONResponse(
            status_code=200,
            content={"status": "received", "job_id": payload.get("job_id")}
        )
        
    except Exception as e:
        print(f"❌ Callback error: {e}")
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )


@callback_app.get("/webhook/callbacks")
async def get_callbacks():
    """Get all received callbacks"""
    return JSONResponse(content={
        "total": len(received_callbacks),
        "callbacks": received_callbacks
    })


# ============================================================================
# MAIN
# ============================================================================

async def main():
    """Main entry point"""
    print("\n" + "="*80)
    print("🎯 BE .NET REQUEST SIMULATOR")
    print("="*80)
    print("This script simulates the .NET backend sending moderation requests")
    print("to our webhook API, then processes them through the queue system.")
    print("="*80 + "\n")
    
    # Wait for services to be ready
    print("⏳ Waiting for services to be ready...")
    await asyncio.sleep(5)
    
    # Create simulator
    simulator = BESimulator()
    
    try:
        # Run test suite
        await simulator.run_test_suite(
            test_cases=TEST_CASES,
            delay_between=3.0  # 3 seconds between submissions
        )
        
        print("\n💡 TIP: Check callback server at http://localhost:9000/webhook/callbacks")
        print("💡 TIP: Check Redis Commander at http://localhost:8081")
        print("💡 TIP: Check worker logs: docker-compose logs -f moderation_workers")
        
    finally:
        await simulator.close()


def run_callback_server():
    """Run mock callback server"""
    print("\n" + "="*80)
    print("🎧 STARTING MOCK CALLBACK SERVER")
    print("="*80)
    print("   URL: http://localhost:9000")
    print("   Endpoint: POST /webhook/callback")
    print("="*80 + "\n")
    
    uvicorn.run(
        callback_app,
        host="0.0.0.0",
        port=9000,
        log_level="info"
    )


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "callback":
        # Run callback server
        run_callback_server()
    else:
        # Run simulator
        asyncio.run(main())