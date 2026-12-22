"""
LLM client: builds the course-assistant prompt from a question and its retrieved chunks, and sends it to
the language model.

DEV PROTOTYPE: the default model is a small local model served by Ollama (settings.DEV_LLM_MODEL), used only to
see the chatbot working end to end. The formal LLM is chosen in notebook 04 and will replace this backend;
the prompt-building part stays the same.

Cloud models (settings.DEV_CLOUD_MODELS) can be picked in the sidebar: deepseek-flash, the model selected in notebook 04 and the
app's default (settings.DEV_DEFAULT_ANSWER_MODEL, 2026-11-28), through DeepSeek's OpenAI-compatible API; claude-sonnet-5-5, the second
cloud model (2026-12-22), through the Anthropic API; and gemini-3.8-flash and gemma-4-31b-it through the Google Gemini API. They get exactly the same prompt from build_messages(), through cloud_generate()
below, with the notebook 04 request settings, and nothing they do touches the notebook 04 caches.
"""

import json
import os
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import requests
from dotenv import dotenv_values

from config import settings
from src.core.retriever import RetrievedChunk
from src.core.timeouts import RequestTimedOut


def spelling_hint(corrections: list[tuple[str, str]] | None) -> str:
    """The one hint line for (typed, corrected) word pairs, or "" when there are none."""
    if not corrections:
        return ""
    typos = "; ".join(settings.SPELLING_HINT_TYPO.format(typed=t, corrected=c) for t, c in corrections)
    return settings.SPELLING_HINT_TEMPLATE.format(typos=typos, meant=" ".join(c for _, c in corrections))


def build_messages(question: str, chunks: list[RetrievedChunk],
                   corrections: list[tuple[str, str]] | None = None) -> list[dict]:
    """Build the chat messages: the system instructions, then the context excerpts and the question.
    corrections are the (typed, corrected) word pairs from search_text.spelling_corrections; when there are any, one hint
    line follows the question, which is still sent exactly as typed. Without them the messages are exactly as before the
    hint existed."""
    context = "\n\n".join(
        settings.CONTEXT_CHUNK_TEMPLATE.format(chunk_id=c.chunk_id, source_name=c.source_name,
                                               section=c.section, text=c.text)
        for c in chunks
    )
    line = spelling_hint(corrections)
    hint = f"\n{line}" if line else ""
    user_message = (f"Context excerpts from the course materials:\n\n{context}\n\n"
                    f"Student question: {question}{hint}\n\n{settings.ANSWER_REMINDER}")
    return [{"role": "system", "content": settings.SYSTEM_PROMPT},
            {"role": "user", "content": user_message}]


def _request_body(messages: list[dict], stream: bool, model: str | None = None) -> dict:
    """Ollama /api/chat request body with the generation settings from settings.py.
    model defaults to settings.DEV_LLM_MODEL. Models in settings.DEV_LLM_THINK_OFF_MODELS get "think": false (thinking off);
    every other model's body has no "think" field."""
    body = {
        "model": model or settings.DEV_LLM_MODEL,
        "messages": messages,
        "stream": stream,
        "keep_alive": settings.DEV_LLM_KEEP_ALIVE,
        "options": {"temperature": settings.LLM_TEMPERATURE, "num_ctx": settings.DEV_LLM_NUM_CTX},
    }
    if body["model"] in settings.DEV_LLM_THINK_OFF_MODELS:
        body["think"] = False
    return body


def generate(question: str, chunks: list[RetrievedChunk], model: str | None = None,
             corrections: list[tuple[str, str]] | None = None) -> str:
    """Return the full answer in one piece (used for scripted tests)."""
    response = requests.post(f"{settings.OLLAMA_BASE_URL}/api/chat",
                             json=_request_body(build_messages(question, chunks, corrections=corrections), stream=False, model=model),
                             timeout=settings.DEV_LLM_TIMEOUT_SECONDS)
    response.raise_for_status()
    return response.json()["message"]["content"]


def stream_generate(question: str, chunks: list[RetrievedChunk], model: str | None = None,
                    corrections: list[tuple[str, str]] | None = None,
                    transform: Callable[[list[dict]], list[dict]] | None = None) -> Iterator[str]:
    """Yield the answer piece by piece as the model writes it, so the interface can show it immediately.
    Stops at settings.DEV_LLM_MAX_ANSWER_TOKENS, or as soon as the model writes the same line (of at least
    settings.DEV_LLM_REPEAT_MIN_CHARS characters) settings.DEV_LLM_REPEAT_LINE_LIMIT times, and then adds a
    short note saying why it stopped. corrections: the spelling hint pairs (see build_messages). transform, when given,
    is applied to the built messages (coach mode appends its instruction this way); the default sends them as built."""
    messages = build_messages(question, chunks, corrections=corrections)
    body = _request_body(transform(messages) if transform else messages, stream=True, model=model)
    body["options"]["num_predict"] = settings.DEV_LLM_MAX_ANSWER_TOKENS
    line_counts: dict[str, int] = {}
    current_line = ""
    with requests.post(f"{settings.OLLAMA_BASE_URL}/api/chat", json=body,
                       stream=True, timeout=settings.DEV_LLM_TIMEOUT_SECONDS) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            part = json.loads(line)
            text = part.get("message", {}).get("content", "")
            if text:
                yield text
                # Repetition guard: count every finished, long-enough line (whitespace-insensitive).
                current_line += text
                *finished, current_line = current_line.split("\n")
                for done_line in finished:
                    key = " ".join(done_line.split())
                    if len(key) >= settings.DEV_LLM_REPEAT_MIN_CHARS:
                        line_counts[key] = line_counts.get(key, 0) + 1
                        if line_counts[key] >= settings.DEV_LLM_REPEAT_LINE_LIMIT:
                            yield settings.ANSWER_REPEAT_NOTE
                            return            # closing the request makes Ollama stop generating
            if part.get("done"):
                if part.get("done_reason") == "length":
                    yield settings.ANSWER_CUT_NOTE
                break


def complete(messages: list[dict], max_tokens: int, timeout: float, temperature: float = 0.0) -> str:
    """Send arbitrary chat messages and return the reply text (used by the intent classifier).
    max_tokens caps the length of the output; errors are raised to the caller."""
    body = _request_body(messages, stream=False)
    body["options"].update({"temperature": temperature, "num_predict": max_tokens})
    response = requests.post(f"{settings.OLLAMA_BASE_URL}/api/chat", json=body, timeout=timeout)
    response.raise_for_status()
    return response.json()["message"]["content"]


# ---------------------------------------------------------------------------
# Cloud generation: DeepSeek (OpenAI-compatible API), Claude (Anthropic API) and the Google Gemini API
# ---------------------------------------------------------------------------

@dataclass
class CloudAnswer:
    """One finished cloud answer and what it took."""
    text: str
    input_tokens: int
    output_tokens: int               # includes any billed reasoning tokens
    reasoning_tokens: int
    latency_seconds: float           # the successful request only, as in the notebook 04 runner
    retries: int                     # failed attempts before the successful one
    retry_wait_seconds: float        # time spent in back-off between those attempts
    cost_usd_list: float             # tokens x list price; a free-tier request is not actually billed


class CloudError(Exception):
    """The cloud model could not answer. str(error) is a complete message for the student and never holds the key."""


@dataclass
class _Reply:
    """What one successful API call returned."""
    text: str
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    finish: str


_google_clients: dict[str, object] = {}
_openai_clients: dict[tuple[str, str], object] = {}
_anthropic_clients: dict[str, object] = {}


def is_cloud_model(model: str | None) -> bool:
    """True for the models served by a cloud API rather than by Ollama."""
    return model in settings.DEV_CLOUD_MODELS


def _provider(model: str) -> str:
    """The API key name in settings.API_KEY_ENV_VARS that this cloud model uses, e.g. "google" or "deepseek"."""
    return settings.DEV_CLOUD_MODELS[model]["key"]


def _host(model: str) -> str:
    return settings.DEV_CLOUD_HOSTS[_provider(model)]


def cloud_host(model: str) -> str | None:
    """The provider a cloud model sends questions to (e.g. "DeepSeek"), or None for a local model."""
    return _host(model) if is_cloud_model(model) else None


def _key_name(model: str) -> str:
    return settings.API_KEY_ENV_VARS[_provider(model)]


def _api_key(provider: str) -> str | None:
    """A key from .env, read each time so that a key added while the app runs is picked up. Never logged or displayed."""
    name = settings.API_KEY_ENV_VARS[provider]
    return dotenv_values(settings.PROJECT_ROOT / ".env").get(name) or os.environ.get(name) or None


def _google_api_key() -> str | None:
    return _api_key("google")


def _key_for(model: str) -> str | None:
    """The key this cloud model needs (the Google one through _google_api_key, which the tests replace)."""
    provider = _provider(model)
    return _google_api_key() if provider == "google" else _api_key(provider)


def _google_client(key: str):
    """One SDK client per key, created on first use. The SDK's own retries stay off, as in the notebook 04 runner."""
    if key not in _google_clients:
        from google import genai
        _google_clients[key] = genai.Client(api_key=key,
                                            http_options={"timeout": settings.NB04_REQUEST_TIMEOUT_SECONDS * 1000})
    return _google_clients[key]


def _google_contents(messages: list[dict]):
    """The Gemini "contents" for everything after the system message. A single message stays a plain string, exactly as in the
    notebook 04 request; with conversation history every turn is sent in order (assistant turns as "model"), so the CURRENT
    question, which is last, is the one answered. (Before 2026-11-28 only messages[1] was sent: on a follow-up that was the
    first earlier question.)"""
    turns = messages[1:]
    if len(turns) == 1:
        return turns[0]["content"]
    return [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]} for m in turns]


def _closed_schema(schema):
    """A JSON schema as the Anthropic API needs it: every object says "additionalProperties": false. The input is not changed."""
    if isinstance(schema, list):
        return [_closed_schema(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    closed = {k: _closed_schema(v) for k, v in schema.items()}
    return {**closed, "additionalProperties": False} if schema.get("type") == "object" else closed


def _cloud_request(model: str, messages: list[dict], max_tokens: int | None = None, json_output: bool | dict = False) -> dict:
    """The SDK call's arguments, built the same way as notebook 04's (providers.build_request; a test holds them equal for a
    single-turn prompt). A model that cannot turn thinking off gets a reasoning allowance on top of the answer cap, so that
    reasoning cannot take answer tokens. max_tokens and json_output are for app features that need JSON (the quiz, the study plan);
    with their defaults the request is the chat request, unchanged. json_output may be the JSON schema of the reply: Claude has no
    plain JSON mode and needs it (output_config, structured outputs); the other APIs only switch their JSON mode on."""
    config = settings.DEV_CLOUD_MODELS[model]
    budget = (max_tokens or settings.DEV_LLM_MAX_ANSWER_TOKENS) + config["reasoning_allowance_tokens"]
    if config["api"] == "openai_compatible":
        request = {"model": config["model_id"], "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
                   config["max_tokens_param"]: budget}
        if config["temperature"] is not None:
            request["temperature"] = config["temperature"]
        request.update(config["request_options"])          # DeepSeek: extra_body {"thinking": {"type": "disabled"}}
        if json_output:
            request["response_format"] = {"type": "json_object"}
        return request
    if config["api"] == "anthropic":                       # the system text is its own field; no temperature (a 400 on this model)
        request = {"model": config["model_id"], "system": messages[0]["content"],
                   "messages": [{"role": m["role"], "content": m["content"]} for m in messages[1:]], "max_tokens": budget,
                   **config["request_options"]}            # thinking {"type": "between_tools"} = off
        if isinstance(json_output, dict):
            request["output_config"] = {"format": {"type": "json_schema", "schema": _closed_schema(json_output)}}
        return request
    request = {"model": config["model_id"], "contents": _google_contents(messages),
               "config": {"system_instruction": messages[0]["content"], "temperature": config["temperature"],
                          "max_output_tokens": budget,
                          "thinking_config": {"thinking_level": config["request_options"]["thinking_level"]}}}
    if json_output:
        request["config"]["response_mime_type"] = "application/json"
    return request


def _send_google(key: str, request: dict) -> _Reply:
    """Make one API call. Thinking tokens are reported apart and billed as output."""
    response = _google_client(key).models.generate_content(**request)
    usage = response.usage_metadata
    thoughts = usage.thoughts_token_count or 0
    finish = response.candidates[0].finish_reason.name if response.candidates else "NO_CANDIDATES"
    return _Reply(text=response.text or "", input_tokens=usage.prompt_token_count or 0,
                  output_tokens=(usage.candidates_token_count or 0) + thoughts, reasoning_tokens=thoughts, finish=finish)


_OPENAI_FINISH = {"stop": "STOP", "length": "MAX_TOKENS", "content_filter": "SAFETY"}


def _send_openai(model: str, key: str, request: dict) -> _Reply:
    """Make one call to an OpenAI-compatible API (DeepSeek). The SDK's own retries stay off, as in the notebook 04 runner."""
    config = settings.DEV_CLOUD_MODELS[model]
    client_key = (key, config["base_url"])
    if client_key not in _openai_clients:
        from openai import OpenAI
        _openai_clients[client_key] = OpenAI(api_key=key, base_url=config["base_url"], max_retries=0,
                                             timeout=settings.NB04_REQUEST_TIMEOUT_SECONDS)
    response = _openai_clients[client_key].chat.completions.create(**request)
    choice, usage = response.choices[0], response.usage
    details = getattr(usage, "completion_tokens_details", None)
    reasoning = getattr(details, "reasoning_tokens", 0) or 0
    return _Reply(text=choice.message.content or "", input_tokens=usage.prompt_tokens or 0,
                  output_tokens=usage.completion_tokens or 0, reasoning_tokens=reasoning,
                  finish=_OPENAI_FINISH.get(choice.finish_reason, str(choice.finish_reason).upper()))


_ANTHROPIC_FINISH = {"end_turn": "STOP", "max_tokens": "MAX_TOKENS", "refusal": "SAFETY"}


def _send_anthropic(key: str, request: dict) -> _Reply:
    """Make one call to the Anthropic API (Claude). The SDK's own retries stay off, as in the notebook 04 runner. Only text blocks are
    read; thinking, if any, is billed inside output_tokens. A refusal is a normal reply with its own stop reason."""
    if key not in _anthropic_clients:
        from anthropic import Anthropic
        _anthropic_clients[key] = Anthropic(api_key=key, max_retries=0, timeout=settings.NB04_REQUEST_TIMEOUT_SECONDS)
    response = _anthropic_clients[key].messages.create(**request)
    return _Reply(text="".join(b.text for b in response.content if b.type == "text"), input_tokens=response.usage.input_tokens or 0,
                  output_tokens=response.usage.output_tokens or 0, reasoning_tokens=0,
                  finish=_ANTHROPIC_FINISH.get(response.stop_reason, str(response.stop_reason).upper()))


def _send(model: str, key: str, request: dict) -> _Reply:
    """One call to the model's own API."""
    api = settings.DEV_CLOUD_MODELS[model]["api"]
    if api == "openai_compatible":
        return _send_openai(model, key, request)
    if api == "anthropic":
        return _send_anthropic(key, request)
    return _send_google(key, request)


def _classify_error(error: Exception) -> tuple[str, int | None, float | None]:
    """Sort an SDK error by its HTTP status: (kind, status, retry_after_seconds). kind is "rate_limited", "temporary",
    "invalid_key", "timeout" or "other". The status is read because the message text may not be safe to show."""
    status = getattr(error, "code", None) or getattr(error, "status_code", None)
    status = status if isinstance(status, int) else None
    name = type(error).__name__.lower()
    if status == 429:
        headers = getattr(getattr(error, "response", None), "headers", None) or {}
        try:
            return "rate_limited", status, float(headers.get("retry-after"))
        except (TypeError, ValueError):
            return "rate_limited", status, None
    if status in (401, 403) or (status == 400 and "api key" in str(error).lower().replace("_", " ")):
        return "invalid_key", status, None
    if status is None and "timeout" in name:
        return "timeout", status, None
    if (status is not None and status >= 500) or (status is None and "connect" in name):
        return "temporary", status, None
    return "other", status, None


def _wait_for_call(work: Callable[[], _Reply], limit: float, tick: Callable[[], None]) -> _Reply:
    """Run one request in a background thread and call tick() on this thread while it runs, so that the interface can show the
    elapsed time. Raises RequestTimedOut at the limit; the abandoned thread cannot be killed but its result is ignored."""
    outcome: dict = {}

    def run():
        try:
            outcome["value"] = work()
        except BaseException as error:      # handed to the waiting caller below
            outcome["error"] = error

    start = time.perf_counter()
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    while True:
        thread.join(settings.DEV_CLOUD_STATUS_TICK_SECONDS)
        if not thread.is_alive():
            break
        if time.perf_counter() - start >= limit:
            raise RequestTimedOut(time.perf_counter() - start)
        tick()
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


def _call_with_retries(model: str, key: str, request: dict, on_status: Callable[[str], None]) -> tuple[_Reply, float, int, float]:
    """One answer: retry 503s, connection failures and 429s with the notebook 04 runner's back-off. Returns the reply, the
    latency of the successful request, the number of retries and the time spent waiting. Anything else raises CloudError."""
    total = settings.DEV_CLOUD_BACKOFF_MAX_RETRIES + 1
    begun, waited = time.perf_counter(), 0.0

    def elapsed() -> int:
        return int(time.perf_counter() - begun)

    def show_waiting() -> None:
        on_status(settings.DEV_CLOUD_MSG_WAITING.format(model=model, elapsed=elapsed(), host=_host(model)))

    for attempt in range(total):
        show_waiting()
        start = time.perf_counter()
        try:
            reply = _wait_for_call(lambda: _send(model, key, request), settings.NB04_REQUEST_TIMEOUT_SECONDS, show_waiting)
            return reply, time.perf_counter() - start, attempt, waited
        except RequestTimedOut:
            raise CloudError(settings.DEV_CLOUD_MSG_TIMEOUT.format(
                model=model, seconds=settings.NB04_REQUEST_TIMEOUT_SECONDS)) from None
        except CloudError:
            raise
        except Exception as error:
            kind, status, retry_after = _classify_error(error)
        if kind == "invalid_key":
            raise CloudError(settings.DEV_CLOUD_MSG_INVALID_KEY.format(model=model, status=status, host=_host(model),
                                                                      key_name=_key_name(model))) from None
        if kind == "timeout":
            raise CloudError(settings.DEV_CLOUD_MSG_TIMEOUT.format(
                model=model, seconds=settings.NB04_REQUEST_TIMEOUT_SECONDS)) from None
        if kind == "other":
            detail = f"HTTP {status}" if status else "connection or client error"
            raise CloudError(settings.DEV_CLOUD_MSG_OTHER.format(model=model, detail=detail)) from None
        if attempt == total - 1:
            message = settings.DEV_CLOUD_MSG_RATE_LIMITED if kind == "rate_limited" else settings.DEV_CLOUD_MSG_OVERLOADED
            raise CloudError(message.format(model=model, attempts=total, host=_host(model))) from None
        wait = retry_after if retry_after is not None else min(settings.NB04_BACKOFF_BASE_SECONDS * 2 ** attempt,
                                                               settings.NB04_BACKOFF_MAX_SECONDS)
        reason = "rate limit" if kind == "rate_limited" else "high demand"
        wait_start = time.perf_counter()
        while (remaining := wait - (time.perf_counter() - wait_start)) > 0:
            on_status(settings.DEV_CLOUD_MSG_RETRYING.format(model=model, reason=reason, remaining=int(remaining) + 1,
                                                             attempt=attempt + 2, attempts=total, elapsed=elapsed()))
            time.sleep(min(settings.DEV_CLOUD_STATUS_TICK_SECONDS, remaining))
        waited += wait
    raise AssertionError("unreachable: the last attempt returns or raises")


def _cut_at_repeated_line(text: str) -> tuple[str, bool]:
    """The repetition guard of stream_generate, applied to a finished answer: cut just after a line of at least
    DEV_LLM_REPEAT_MIN_CHARS characters appears for the DEV_LLM_REPEAT_LINE_LIMIT-th time. Returns the text and whether it was cut."""
    counts: dict[str, int] = {}
    position = 0
    for line in text.splitlines(keepends=True):
        position += len(line)
        if not line.endswith(("\n", "\r")):      # same as the streamed guard: only finished lines count
            continue
        key = " ".join(line.split())
        if len(key) >= settings.DEV_LLM_REPEAT_MIN_CHARS:
            counts[key] = counts.get(key, 0) + 1
            if counts[key] >= settings.DEV_LLM_REPEAT_LINE_LIMIT:
                return text[:position].rstrip(), True
    return text, False


def _apply_answer_guards(reply: _Reply) -> str:
    """The same runaway guards as local answers: the repetition guard and the answer-token cap, each with its short note.
    A model with a reasoning allowance can run past the cap, so its text is cut in proportion to its token count."""
    text, repeated = _cut_at_repeated_line(reply.text)
    if repeated:
        return text + settings.ANSWER_REPEAT_NOTE
    answer_tokens = reply.output_tokens - reply.reasoning_tokens
    if answer_tokens > settings.DEV_LLM_MAX_ANSWER_TOKENS:
        keep = int(len(text) * settings.DEV_LLM_MAX_ANSWER_TOKENS / answer_tokens)
        return text[:keep].rsplit(" ", 1)[0].rstrip() + settings.ANSWER_CUT_NOTE
    return text + settings.ANSWER_CUT_NOTE if reply.finish == "MAX_TOKENS" else text


def cloud_generate(question: str, chunks: list[RetrievedChunk], model: str,
                   on_status: Callable[[str], None] | None = None,
                   corrections: list[tuple[str, str]] | None = None,
                   transform: Callable[[list[dict]], list[dict]] | None = None) -> CloudAnswer:
    """Answer with a cloud model, from the same prompt as a local answer. on_status(text) is called on the calling thread
    about twice a second with a line for the student (waiting, or retrying), so a slow reply does not look like a hang.
    Raises CloudError, whose text can be shown as it is, for a missing or rejected key, overload, timeout or an empty reply."""
    key = _key_for(model)
    if not key:
        raise CloudError(settings.DEV_CLOUD_MSG_MISSING_KEY.format(model=model, key_name=_key_name(model)))
    messages = build_messages(question, chunks, corrections=corrections)
    request = _cloud_request(model, transform(messages) if transform else messages)
    reply, latency, retries, waited = _call_with_retries(model, key, request, on_status or (lambda text: None))
    if not reply.text.strip():
        raise CloudError(settings.DEV_CLOUD_MSG_BLOCKED.format(model=model, finish=reply.finish))
    config = settings.DEV_CLOUD_MODELS[model]
    cost = (reply.input_tokens * config["input_usd_per_m"] + reply.output_tokens * config["output_usd_per_m"]) / 1_000_000
    return CloudAnswer(text=_apply_answer_guards(reply), input_tokens=reply.input_tokens, output_tokens=reply.output_tokens,
                       reasoning_tokens=reply.reasoning_tokens, latency_seconds=round(latency, 1), retries=retries,
                       retry_wait_seconds=waited, cost_usd_list=cost)


def cloud_complete(model: str, messages: list[dict], max_tokens: int, json_output: bool | dict = False,
                   on_status: Callable[[str], None] | None = None) -> CloudAnswer:
    """Send prepared messages to a cloud model and return the raw text, with the same key handling, retries, timeout and cost
    as cloud_generate. json_output: True, or the reply's JSON schema (see _cloud_request). No answer guards (cut notes would break JSON): the caller parses and checks the text. Raises CloudError."""
    key = _key_for(model)
    if not key:
        raise CloudError(settings.DEV_CLOUD_MSG_MISSING_KEY.format(model=model, key_name=_key_name(model)))
    request = _cloud_request(model, messages, max_tokens=max_tokens, json_output=json_output)
    reply, latency, retries, waited = _call_with_retries(model, key, request, on_status or (lambda text: None))
    if not reply.text.strip():
        raise CloudError(settings.DEV_CLOUD_MSG_BLOCKED.format(model=model, finish=reply.finish))
    config = settings.DEV_CLOUD_MODELS[model]
    cost = (reply.input_tokens * config["input_usd_per_m"] + reply.output_tokens * config["output_usd_per_m"]) / 1_000_000
    return CloudAnswer(text=reply.text, input_tokens=reply.input_tokens, output_tokens=reply.output_tokens,
                       reasoning_tokens=reply.reasoning_tokens, latency_seconds=round(latency, 1), retries=retries,
                       retry_wait_seconds=waited, cost_usd_list=cost)


def local_complete_json(messages: list[dict], model: str, max_tokens: int, schema: dict) -> str:
    """Ollama structured output: the reply is JSON in the given schema (Ollama's "format"). Thinking stays off for the models in
    DEV_LLM_THINK_OFF_MODELS, as for chat. Errors are raised to the caller."""
    body = _request_body(messages, stream=False, model=model)
    body["options"]["num_predict"] = max_tokens
    body["format"] = schema
    response = requests.post(f"{settings.OLLAMA_BASE_URL}/api/chat", json=body, timeout=settings.DEV_LLM_TIMEOUT_SECONDS)
    response.raise_for_status()
    return response.json()["message"]["content"]


def check_backend(model: str | None = None) -> tuple[bool, str]:
    """Check that the chosen model can be used. A cloud model only needs its key in .env; this makes no API call, because it
    runs on every page refresh. A local model needs the Ollama server running, with both the answer model (default
    settings.DEV_LLM_MODEL) and the intent classifier's model (settings.DEV_LLM_MODEL) downloaded."""
    model = model or settings.DEV_LLM_MODEL
    if is_cloud_model(model):
        if _key_for(model):
            return True, settings.DEV_CLOUD_MSG_BACKEND.format(model=model, host=_host(model))
        return False, settings.DEV_CLOUD_MSG_MISSING_KEY.format(model=model, key_name=_key_name(model))
    try:
        tags = requests.get(f"{settings.OLLAMA_BASE_URL}/api/tags", timeout=5).json()
    except requests.RequestException:
        return False, f"Ollama is not running at {settings.OLLAMA_BASE_URL}. Start the Ollama app and reload."
    names = {m["name"] for m in tags.get("models", [])}
    for needed in dict.fromkeys([model, settings.DEV_LLM_MODEL]):
        if needed not in names:
            return False, f"Model {needed} is not downloaded. Run: ollama pull {needed}"
    return True, f"Ollama is running with {model}."
