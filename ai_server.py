from collections import defaultdict
import json
import os
from pathlib import Path
from threading import Lock
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
import requests

app = FastAPI(title="Cloud Coding AI API (No Ollama Needed)")

# OpenAI-compatible chat completions backend (works with OpenRouter, Groq, Together, etc.)
LLM_API_URL = os.getenv("LLM_API_URL", "https://openrouter.ai/api/v1/chat/completions")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
MODEL_NAME = os.getenv("MODEL_NAME", "openrouter/free")
SOURCES_FILE = Path(os.getenv("SOURCES_FILE", Path(__file__).parent / "sources.json"))

DEFAULT_CODING_SYSTEM_PROMPT = (
    "You are an expert software engineer and programming assistant. "
    "Write clean, idiomatic, well-tested code, explain trade-offs clearly, "
    "debug stack traces accurately, and ask before making destructive assumptions."
)

DEFAULT_GAME_SOURCES: dict[str, dict[str, str]] = {
    "number-guess": {
        "title": "Number Guessing Game",
        "genre": "CLI / Web logic game",
        "brief": (
            "Secret integer in a configurable range, high/low feedback, attempt counter, "
            "input validation, and replay loop."
        ),
    },
    "mines-3x3": {
        "title": "3x3 Mines Grid Game",
        "genre": "Grid probability & reveal game",
        "brief": (
            "3x3 tile board with hidden mines, safe-tile reveals, neighbor counts, "
            "win/loss detection, and optional safe-probability helper."
        ),
    },
    "word-guess": {
        "title": "Word Guessing Game",
        "genre": "Letter/word deduction game",
        "brief": (
            "Target word, remaining guesses, guessed-letter tracking, position hints, "
            "and clean end-state summary."
        ),
    },
}

_sources_lock = Lock()


def _save_sources(sources: dict[str, dict[str, str]]) -> None:
    SOURCES_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = SOURCES_FILE.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(sources, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(SOURCES_FILE)


def _load_sources() -> dict[str, dict[str, str]]:
    if not SOURCES_FILE.exists():
        _save_sources(DEFAULT_GAME_SOURCES)
        return dict(DEFAULT_GAME_SOURCES)
    try:
        data = json.loads(SOURCES_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except (json.JSONDecodeError, OSError):
        pass
    return dict(DEFAULT_GAME_SOURCES)


GAME_SOURCES: dict[str, dict[str, str]] = _load_sources()

# Unlimited in-memory store: session_id -> list of {"role": ..., "content": ...}
sessions: dict[str, list[dict[str, str]]] = defaultdict(list)
session_systems: dict[str, str] = {}


class SourceCreateRequest(BaseModel):
    source_id: str = Field(..., min_length=1, pattern=r"^[a-zA-Z0-9_-]+$")
    title: str = Field(..., min_length=1)
    genre: str = Field(..., min_length=1)
    brief: str = Field(..., min_length=1)
    overwrite: bool = False


class ChatRequest(BaseModel):
    session_id: str = Field(default="default", min_length=1)
    prompt: str = Field(..., min_length=1)
    source_id: str | None = None
    source_spec: str | None = None
    system: str | None = None
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)


def _headers() -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if LLM_API_KEY:
        headers["Authorization"] = f"Bearer {LLM_API_KEY}"
    return headers


def _get_system_prompt(request: ChatRequest) -> str:
    prompt = (
        request.system
        or session_systems.get(request.session_id)
        or DEFAULT_CODING_SYSTEM_PROMPT
    )
    session_systems[request.session_id] = prompt
    return prompt


def _build_source_context(request: ChatRequest) -> str:
    if request.source_id:
        with _sources_lock:
            source = GAME_SOURCES.get(request.source_id)
        if source:
            return (
                f"[Source ID: {request.source_id}]\n"
                f"Title: {source['title']}\n"
                f"Genre: {source['genre']}\n"
                f"Requirements: {source['brief']}\n"
                "Build a complete, runnable implementation matching this source_id."
            )
        custom = request.source_spec or "No registry entry; infer the game rules from the prompt."
        return (
            f"[Source ID: {request.source_id} (custom)]\n"
            f"Requirements: {custom}\n"
            "Build a complete, runnable implementation matching this source_id."
        )
    if request.source_spec:
        return f"[Source Spec]\n{request.source_spec}"
    return ""


def _build_messages(request: ChatRequest) -> list[dict[str, str]]:
    system_prompt = _get_system_prompt(request)
    source_context = _build_source_context(request)

    user_content = request.prompt
    if source_context:
        user_content = f"{source_context}\n\nUser Request:\n{request.prompt}"

    history = sessions[request.session_id]
    history.append({"role": "user", "content": user_content})
    return [{"role": "system", "content": system_prompt}, *history]


@app.get("/")
def health_check():
    with _sources_lock:
        source_ids = list(GAME_SOURCES.keys())
    return {
        "status": "online",
        "backend": LLM_API_URL,
        "model": MODEL_NAME,
        "api_key_configured": bool(LLM_API_KEY),
        "active_sessions": len(sessions),
        "source_ids": source_ids,
    }


@app.get("/sources")
def list_sources():
    with _sources_lock:
        return {"sources": dict(GAME_SOURCES)}


@app.post("/sources", status_code=201)
def register_source(request: SourceCreateRequest):
    with _sources_lock:
        if request.source_id in GAME_SOURCES and not request.overwrite:
            raise HTTPException(
                status_code=409,
                detail=f"source_id '{request.source_id}' already exists. Pass overwrite=true to replace it.",
            )
        entry = {
            "title": request.title,
            "genre": request.genre,
            "brief": request.brief,
        }
        GAME_SOURCES[request.source_id] = entry
        _save_sources(GAME_SOURCES)
    return {"status": "saved", "source_id": request.source_id, "source": entry}


@app.delete("/sources/{source_id}")
def delete_source(source_id: str):
    with _sources_lock:
        if source_id not in GAME_SOURCES:
            raise HTTPException(status_code=404, detail=f"source_id '{source_id}' not found.")
        del GAME_SOURCES[source_id]
        _save_sources(GAME_SOURCES)
    return {"status": "deleted", "source_id": source_id}


@app.get("/history/{session_id}")
def get_history(session_id: str):
    return {
        "session_id": session_id,
        "system": session_systems.get(session_id, DEFAULT_CODING_SYSTEM_PROMPT),
        "messages": sessions.get(session_id, []),
        "message_count": len(sessions.get(session_id, [])),
    }


@app.delete("/history/{session_id}")
def clear_history(session_id: str):
    sessions.pop(session_id, None)
    session_systems.pop(session_id, None)
    return {"status": "cleared", "session_id": session_id}


@app.post("/chat")
def chat(request: ChatRequest):
    if not LLM_API_KEY:
        raise HTTPException(status_code=500, detail="LLM_API_KEY environment variable is not set.")

    messages = _build_messages(request)
    history = sessions[request.session_id]

    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": request.temperature,
        "stream": False,
    }

    try:
        response = requests.post(LLM_API_URL, headers=_headers(), json=payload, timeout=300)
        response.raise_for_status()
        data = response.json()
    except Exception as e:
        history.pop()
        raise HTTPException(status_code=502, detail=str(e))

    choices = data.get("choices") or []
    reply = ""
    if choices:
        reply = (choices[0].get("message") or {}).get("content", "")
    history.append({"role": "assistant", "content": reply})

    return {
        "session_id": request.session_id,
        "source_id": request.source_id,
        "reply": reply,
        "history_length": len(history),
    }


@app.post("/chat/stream")
def chat_stream(request: ChatRequest):
    if not LLM_API_KEY:
        raise HTTPException(status_code=500, detail="LLM_API_KEY environment variable is not set.")

    messages = _build_messages(request)
    history = sessions[request.session_id]

    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": request.temperature,
        "stream": True,
    }

    def event_generator():
        chunks: list[str] = []
        try:
            with requests.post(
                LLM_API_URL, headers=_headers(), json=payload, stream=True, timeout=300
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    if line.startswith("data: "):
                        line = line[6:]
                    if line.strip() == "[DONE]":
                        break
                    data = json.loads(line)
                    choices = data.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    token = delta.get("content") or ""
                    if token:
                        chunks.append(token)
                        yield json.dumps({"token": token}) + "\n"
        except Exception as e:
            history.pop()
            yield json.dumps({"error": str(e)}) + "\n"
            return

        full_reply = "".join(chunks)
        history.append({"role": "assistant", "content": full_reply})
        yield json.dumps(
            {
                "done": True,
                "session_id": request.session_id,
                "source_id": request.source_id,
                "history_length": len(history),
            }
        ) + "\n"

    return StreamingResponse(event_generator(), media_type="application/x-ndjson")


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
