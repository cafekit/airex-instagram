"""Airex Instagram DM bot: official Instagram Messaging API + Groq/Gemini."""
import asyncio
import logging
import os
from collections import defaultdict, deque

import httpx
from fastapi import FastAPI, Query, Request
from fastapi.responses import PlainTextResponse

from personality import AIREX_PERSONALITY

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("airex-ig")

VERIFY_TOKEN = os.getenv("IG_VERIFY_TOKEN", "")
ACCESS_TOKEN = os.getenv("IG_ACCESS_TOKEN", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GRAPH_URL = "https://graph.instagram.com/v21.0/me/messages"

app = FastAPI(title="Airex Instagram Bot")

# Short per-sender history (in memory; resets on restart — fine for free tier).
history: dict[str, deque] = defaultdict(lambda: deque(maxlen=12))
seen_ids: deque = deque(maxlen=2000)
seen_set: set[str] = set()

_gemini_client = None


def gemini_client():
    global _gemini_client
    if _gemini_client is None and GEMINI_API_KEY:
        from google import genai

        _gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    return _gemini_client


async def ask_gemini(sender_id: str, text: str) -> str | None:
    client = gemini_client()
    if client is None:
        log.warning("GEMINI_API_KEY missing; skipping reply")
        return None
    from google.genai import types

    contents = [
        types.Content(role=role, parts=[types.Part(text=msg)])
        for role, msg in history[sender_id]
    ]
    contents.append(types.Content(role="user", parts=[types.Part(text=text)]))
    try:
        resp = await client.aio.models.generate_content(
            model=GEMINI_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=AIREX_PERSONALITY,
                max_output_tokens=600,
            ),
        )
        answer = (resp.text or "").strip()
    except Exception as exc:  # never crash the webhook
        log.error("Gemini error: %s", exc)
        return None
    return answer or None


async def ask_groq(sender_id: str, text: str) -> str | None:
    messages = [{"role": "system", "content": AIREX_PERSONALITY}]
    for role, msg in history[sender_id]:
        messages.append(
            {"role": "assistant" if role == "model" else "user", "content": msg}
        )
    messages.append({"role": "user", "content": text})
    try:
        async with httpx.AsyncClient(timeout=30) as http:
            r = await http.post(
                GROQ_URL,
                headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                json={"model": GROQ_MODEL, "messages": messages, "max_tokens": 600},
            )
        if r.status_code != 200:
            log.error("Groq %s: %s", r.status_code, r.text[:300])
            return None
        answer = (r.json()["choices"][0]["message"]["content"] or "").strip()
    except Exception as exc:  # never crash the webhook
        log.error("Groq error: %s", exc)
        return None
    return answer or None


async def ask_llm(sender_id: str, text: str) -> str | None:
    if GROQ_API_KEY:
        answer = await ask_groq(sender_id, text)
    elif GEMINI_API_KEY:
        answer = await ask_llm(sender_id, text)
    else:
        log.warning("No GROQ_API_KEY or GEMINI_API_KEY; skipping reply")
        return None
    if not answer:
        return None
    history[sender_id].append(("user", text))
    history[sender_id].append(("model", answer))
    return answer[:1000]  # Instagram text limit is 1000 chars


async def send_reply(recipient_id: str, text: str) -> None:
    if not ACCESS_TOKEN:
        log.warning("IG_ACCESS_TOKEN missing; not sending: %s", text[:80])
        return
    payload = {"recipient": {"id": recipient_id}, "message": {"text": text}}
    try:
        async with httpx.AsyncClient(timeout=20) as http:
            r = await http.post(
                GRAPH_URL,
                params={"access_token": ACCESS_TOKEN},
                json=payload,
            )
        if r.status_code != 200:
            log.error("Graph API %s: %s", r.status_code, r.text[:300])
    except Exception as exc:
        log.error("Send failed: %s", exc)


async def handle_event(event: dict) -> None:
    sender_id = str(event.get("sender", {}).get("id", ""))
    recipient_id = str(event.get("recipient", {}).get("id", ""))
    message = event.get("message") or {}
    if not sender_id or message.get("is_echo"):
        return
    if sender_id == recipient_id:  # own message
        return
    mid = message.get("mid")
    if mid:
        if mid in seen_set:
            return
        seen_set.add(mid)
        seen_ids.append(mid)
        while len(seen_set) > 2000:
            seen_set.discard(seen_ids.popleft())
    text = (message.get("text") or "").strip()
    if not text:
        return
    answer = await ask_llm(sender_id, text)
    if answer:
        await send_reply(sender_id, answer)


@app.get("/")
async def health():
    return {"ok": True, "bot": "Airex"}


@app.get("/webhook")
async def verify(
    hub_mode: str = Query("", alias="hub.mode"),
    hub_token: str = Query("", alias="hub.verify_token"),
    hub_challenge: str = Query("", alias="hub.challenge"),
):
    if hub_mode == "subscribe" and VERIFY_TOKEN and hub_token == VERIFY_TOKEN:
        return PlainTextResponse(hub_challenge)
    return PlainTextResponse("Forbidden", status_code=403)


@app.post("/webhook")
async def webhook(request: Request):
    try:
        body = await request.json()
    except Exception:
        return {"ok": True}
    for entry in body.get("entry", []):
        for event in entry.get("messaging", []):
            asyncio.create_task(handle_event(event))
    return {"ok": True}
