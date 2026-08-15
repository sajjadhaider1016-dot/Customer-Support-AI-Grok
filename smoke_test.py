import os
import agent

assert agent.AGENT_NAME == "Customer Support AI"
assert agent.BASE_URL == "https://api.x.ai/v1"

assert agent.run_agent({})["ok"] is False
assert agent.run_agent({"customer_message": "Hello"})["ok"] is False

sample = {
    "intent": "general inquiry",
    "priority": "normal",
    "customer_sentiment": "neutral",
    "reply": "Thanks for contacting us.",
    "next_steps": ["Review the request."],
    "needs_human": False,
    "escalation_reason": ""
}
assert agent.validate_result(sample) == sample

print("IMPORT TEST: PASSED")
print("GROK BASE URL TEST: PASSED")
print("INPUT VALIDATION TESTS: PASSED")
print("OUTPUT SCHEMA TEST: PASSED")

if not os.getenv("GROK_API_KEY"):
    print("LIVE GROK TEST: SKIPPED — GROK_API_KEY not configured")
    print("ALL OFFLINE TESTS PASSED")
else:
    result = agent.run_agent({
        "customer_message": "What is your return policy?",
        "business_context": "Customers may return products within 30 days with proof of purchase.",
        "tone": "friendly and professional"
    })
    assert result["ok"] is True
    agent.validate_result(result["result"])
    print("LIVE GROK TEST: PASSED")
    print("ALL TESTS PASSED")
