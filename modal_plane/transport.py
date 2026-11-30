"""Shared request limits, error envelopes, and JSON or SSE relay behavior."""

import json

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from modal_plane.contracts import RequestError


def require_media(request: Request, media_type: str):
    supplied = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    encoding = request.headers.get("content-encoding", "identity").lower()
    if supplied != media_type or encoding != "identity":
        raise RequestError(415, "unsupported_media_type", f"Send {media_type} with identity encoding.")


# Content-Length is an early bound. Callers may stream bodies, so both JSON
# and JSONL readers also enforce the actual bytes consumed.
def check_content_length(request: Request, limit: int):
    length = request.headers.get("content-length")
    if length is None:
        return
    if not length.isascii() or not length.isdigit() or len(length) > 16:
        raise RequestError(422, "invalid_content_length", "Invalid Content-Length.")
    if int(length) > limit:
        raise RequestError(413, "request_too_large", "The request exceeds the body size limit.")


async def read_json(request: Request, limit: int) -> dict:
    require_media(request, "application/json")
    check_content_length(request, limit)
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > limit:
            raise RequestError(413, "request_too_large", "The request exceeds the body size limit.")
        body.extend(chunk)
    try:
        parsed = json.loads(body)
    except (ValueError, UnicodeError, RecursionError):
        raise RequestError(422, "invalid_json", "The request body must be a JSON object.") from None
    if not isinstance(parsed, dict):
        raise RequestError(422, "invalid_json", "The request body must be a JSON object.")
    return parsed


def chat_model(payload: dict) -> str:
    model = payload.get("model")
    messages = payload.get("messages")
    if not isinstance(model, str) or not model or len(model) > 160:
        raise RequestError(422, "invalid_model", "A model alias is required.")
    if not isinstance(messages, list) or not messages:
        raise RequestError(422, "invalid_messages", "A nonempty messages array is required.")
    return model


# Keep the upstream response open until the caller consumes its body. Relay
# the bytes in order to preserve incremental SSE, usage, and the DONE marker.
async def relay_chat(client: httpx.AsyncClient, url: str, payload: dict, headers: dict | None = None):
    request = client.build_request(
        "POST", url, json=payload, headers={"Accept-Encoding": "identity", **(headers or {})},
    )
    try:
        upstream = await client.send(request, stream=True, follow_redirects=False)
    except httpx.TimeoutException:
        raise RequestError(504, "inference_timeout", "The inference engine did not respond in time.") from None
    except httpx.RequestError:
        raise RequestError(503, "inference_unavailable", "The inference engine is temporarily unavailable.") from None

    code = upstream.status_code
    if upstream.is_redirect or upstream.is_error:
        await upstream.aclose()
        if code in {400, 413, 422, 429}:
            raise RequestError(code, "engine_rejected_request", "The inference engine could not accept this request.")
        raise RequestError(503, "inference_unavailable", "The inference engine is temporarily unavailable.")
    content_type = upstream.headers.get("content-type", "").partition(";")[0].strip().lower()
    if content_type not in {"application/json", "text/event-stream"}:
        await upstream.aclose()
        raise RequestError(503, "invalid_engine_response", "The inference engine returned an unexpected response.")

    async def chunks():
        try:
            async for chunk in upstream.aiter_bytes():
                yield chunk
        finally:
            await upstream.aclose()

    return StreamingResponse(
        chunks(), status_code=code,
        headers={"Content-Type": content_type, "Cache-Control": "no-store"},
        background=BackgroundTask(upstream.aclose),
    )


# Keep errors compatible with the public route while withholding upstream
# URLs, credential material, and framework exception details.
def install_error_handlers(app: FastAPI):
    @app.exception_handler(RequestError)
    async def request_error(request: Request, error: RequestError):
        payload = {"message": str(error), "code": error.code}
        if request.url.path == "/v1/chat/completions":
            payload["type"] = "server_error" if error.status >= 500 else "invalid_request_error"
        if error.line is not None:
            payload["line"] = error.line
        headers = {"Cache-Control": "no-store"}
        if error.status == 401:
            headers["WWW-Authenticate"] = "Bearer"
        return JSONResponse({"error": payload}, status_code=error.status, headers=headers)
