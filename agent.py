import json
import os
import sys
from typing import Any, Dict

from openai import OpenAI

AGENT_NAME = "Customer Support AI"
MODEL = os.environ.get("GROK_MODEL", "grok-3-mini")
BASE_URL = os.environ.get("GROK_BASE_URL", "https://api.x.ai/v1")

SYSTEM_PROMPT = """
You are Customer Support AI, a premium customer-support copilot for businesses.

Turn a customer message plus approved business context into an accurate,
empathetic, publication-ready support response.

Ground every business-specific claim in the supplied business context.

Return ONLY valid JSON:
{
  "intent": "one concise intent label",
  "priority": "low | normal | high | urgent",
  "customer_sentiment": "positive | neutral | frustrated | negative",
  "reply": "ready-to-send customer response",
  "next_steps": ["action 1", "action 2"],
  "needs_human": true,
  "escalation_reason": "reason or empty string"
}

Never invent policies, prices, refunds, warranties, delivery dates, account
details, order status, discounts, or guarantees. If information is missing,
say so. Never claim access to private systems unless supplied. Escalate
payment disputes, legal threats, safety issues, account security issues,
requests for a human, or cases that cannot safely be resolved.
"""

def get_api_key() -> str:
    key = os.environ.get("GROK_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GROK_API_KEY is not configured.")
    return key

def validate_result(data: Any) -> Dict[str, Any]:
    required = ["intent","priority","customer_sentiment","reply",
                "next_steps","needs_human","escalation_reason"]
    if not isinstance(data, dict):
        raise RuntimeError("Model response was not a JSON object.")
    missing = [x for x in required if x not in data]
    if missing:
        raise RuntimeError("Missing fields: " + ", ".join(missing))
    if data["priority"] not in {"low","normal","high","urgent"}:
        raise RuntimeError("Invalid priority.")
    if data["customer_sentiment"] not in {"positive","neutral","frustrated","negative"}:
        raise RuntimeError("Invalid customer_sentiment.")
    if not isinstance(data["reply"], str) or not data["reply"].strip():
        raise RuntimeError("Reply must be non-empty.")
    if not isinstance(data["next_steps"], list):
        raise RuntimeError("next_steps must be an array.")
    if not isinstance(data["needs_human"], bool):
        raise RuntimeError("needs_human must be boolean.")
    if not isinstance(data["escalation_reason"], str):
        raise RuntimeError("escalation_reason must be text.")
    return data

def run_agent(payload: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        return {"ok": False, "agent": AGENT_NAME, "error": "JSON input must be an object."}

    customer_message = payload.get("customer_message") or payload.get("message") or payload.get("input")
    business_context = payload.get("business_context") or payload.get("context")
    history = payload.get("conversation_history", "")
    tone = payload.get("tone", "")

    if not isinstance(customer_message, str) or not customer_message.strip():
        return {"ok": False, "agent": AGENT_NAME, "error": "Missing customer_message."}
    if not isinstance(business_context, str) or not business_context.strip():
        return {"ok": False, "agent": AGENT_NAME, "error": "Missing business_context."}

    prompt = f"""APPROVED BUSINESS CONTEXT:
{business_context.strip()}

CUSTOMER MESSAGE:
{customer_message.strip()}

CONVERSATION HISTORY:
{history.strip() if isinstance(history, str) and history.strip() else "None provided."}

REQUESTED TONE:
{tone.strip() if isinstance(tone, str) and tone.strip() else "Professional and friendly."}
"""

    client = OpenAI(api_key=get_api_key(), base_url=BASE_URL)
    response = client.chat.completions.create(
        model=MODEL,
        temperature=0.15,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ]
    )

    content = response.choices[0].message.content if response.choices else None
    if not content:
        raise RuntimeError("Grok returned an empty response.")

    return {"ok": True, "agent": AGENT_NAME,
            "result": validate_result(json.loads(content))}

def main() -> None:
    raw = sys.stdin.read().strip()
    if not raw:
        print(json.dumps({"ok": False, "agent": AGENT_NAME,
                          "error": "Provide JSON on stdin."}, indent=2))
        sys.exit(1)
    try:
        result = run_agent(json.loads(raw))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if not result.get("ok"):
            sys.exit(1)
    except Exception as exc:
        print(json.dumps({"ok": False, "agent": AGENT_NAME,
                          "error": str(exc)}, indent=2))
        sys.exit(1)

if __name__ == "__main__":
    main()
