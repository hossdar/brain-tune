"""Public SaaS HTTP routes for uploads, asynchronous jobs, and chat."""

import asyncio
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.requests import ClientDisconnect

from modal_plane.config import CHAT_BYTES, UPLOAD_BYTES
from modal_plane.contracts import (
    PUBLIC_JOB_FIELDS, ConversationTrainingData, RequestError, StartJob, TenantKeys, request_identity,
)
from modal_plane.datasets import stage_jsonl
from modal_plane.transport import (
    chat_model, check_content_length, install_error_handlers, read_json, relay_chat, require_media,
)


logger = logging.getLogger(__name__)
JOB_BODY_BYTES = 16 * 1024
LEGACY_JOB_DEFAULTS = {"training_data": ConversationTrainingData().model_dump(mode="json")}


@dataclass(frozen=True)
class PublicSettings:
    keys: TenantKeys
    public_origin: str | None
    model_origins: dict[str, str]
    enabled_sft: frozenset[str]
    proxy_headers: dict[str, str]


# Copy only contract fields out of the durable record. That record also holds
# execution IDs, validation evidence, and publication state for the worker.
def format_job(job: dict, origin: str | None) -> dict:
    response = {field: job[field] for field in PUBLIC_JOB_FIELDS if job.get(field) is not None}
    response["status_url"] = f"/jobs/{job['job_id']}/status"
    if job["state"] == "ready" and origin:
        response["inference_base_url"] = f"{origin}/v1"
    return response


def create_public_app(settings: PublicSettings, store, dispatch, *, recover=None, engine_transport=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(120, connect=10, pool=5),
            limits=httpx.Limits(max_connections=40, max_keepalive_connections=8),
            transport=engine_transport,
        ) as client:
            app.state.engine_client = client
            yield

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    install_error_handlers(app)

    async def recover_job(job):
        if recover is not None:
            try:
                await recover(job)
            except Exception:
                logger.warning("Could not resume supervision for job %s", job["job_id"])

    @app.get("/")
    async def service_status():
        return {"service": "brain-tune-sft", "status": "ok"}

    # Authenticate before reading the body. The temporary file is scoped to a
    # request and becomes referenceable only after storage commits it.
    @app.post("/datasets", status_code=201)
    async def upload_dataset(request: Request):
        tenant = settings.keys.authenticate(request.headers.get("authorization", ""), "sft:write")
        require_media(request, "application/x-ndjson")
        check_content_length(request, UPLOAD_BYTES)
        dataset_id = str(uuid4())
        try:
            async with asyncio.timeout(120), store.upload_slot(tenant.id):
                with TemporaryDirectory() as directory:
                    path = Path(directory) / "dataset.jsonl"
                    metadata = await stage_jsonl(request.stream(), path)
                    metadata["dataset_id"] = dataset_id
                    await store.commit_dataset(tenant.id, dataset_id, path, metadata)
        except TimeoutError:
            raise RequestError(504, "upload_timeout", "The upload did not finish within its deadline.") from None
        except ClientDisconnect:
            raise RequestError(400, "upload_interrupted", "The upload was interrupted.") from None
        return metadata

    # The job record is the idempotency claim. If dispatch is interrupted
    # after creation, reconciliation can enqueue that same job later.
    @app.post("/jobs/start", status_code=202)
    async def start_job(request: Request):
        tenant = settings.keys.authenticate(request.headers.get("authorization", ""), "sft:write")
        key = request.headers.get("idempotency-key", "")
        if not key.strip() or len(key) > 128:
            raise RequestError(422, "invalid_idempotency_key", "Supply an Idempotency-Key of up to 128 characters.")
        payload = await read_json(request, JOB_BODY_BYTES)
        try:
            parameters = StartJob.model_validate(payload).model_dump(mode="json")
        except ValidationError:
            raise RequestError(422, "invalid_job_parameters", "The job parameters did not pass validation.") from None

        job_id = request_identity(tenant.id, key)
        existing = await store.get_job(job_id)
        if existing is None:
            base = parameters["base_model"]
            if not settings.public_origin or base not in settings.enabled_sft or base not in settings.model_origins:
                raise RequestError(503, "training_unavailable", "Training for this base is unavailable.")
            dataset = await store.get_dataset(tenant.id, parameters["dataset_id"])
            if dataset is None:
                raise RequestError(404, "dataset_not_found", "Dataset not found.")
            if dataset["dataset_sha256"] != parameters["dataset_sha256"]:
                raise RequestError(422, "dataset_digest_mismatch", "The requested digest differs from the upload.")
            existing, created = await store.create_job({
                **parameters,
                "tenant_id": tenant.id,
                "job_id": job_id,
                "state": "accepted",
                "heartbeat_at": datetime.now(UTC).isoformat(),
            })
        else:
            created = False

        if existing is None or existing["tenant_id"] != tenant.id or any(
            existing.get(field, LEGACY_JOB_DEFAULTS.get(field)) != value
            for field, value in parameters.items()
        ):
            raise RequestError(409, "idempotency_conflict", "This key is already in use for another request.")
        if created:
            try:
                await dispatch(job_id)
            except Exception:
                logger.warning("Job dispatch was interrupted for %s; a subsequent request can resume it", job_id)
        else:
            await recover_job(existing)
        return format_job(existing, settings.public_origin)

    # Polling reads the latest tenant-owned snapshot. Each request is independent
    # of the worker running the training job.
    @app.get("/jobs/{job_id}/status")
    async def job_status(job_id: UUID, request: Request):
        tenant = settings.keys.authenticate(request.headers.get("authorization", ""), "sft:read")
        job = await store.get_job(str(job_id))
        if job is None or job["tenant_id"] != tenant.id:
            raise RequestError(404, "job_not_found", "Job not found.")
        await recover_job(job)
        return JSONResponse(format_job(job, settings.public_origin), headers={"Cache-Control": "no-store"})

    # Resolve tenant ownership before creating an upstream connection. A ready
    # registry entry picks the private engine and keeps proxy keys server-side.
    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        authorization = request.headers.get("authorization", "")
        tenant = settings.keys.authenticate(authorization, "inference:invoke")
        payload = await read_json(request, CHAT_BYTES)
        alias = chat_model(payload)
        adapter = await store.get_adapter(tenant.id, alias)
        if not adapter or not adapter.get("ready") or adapter.get("tenant_id") != tenant.id:
            raise RequestError(404, "model_not_found", "Model not found.")
        origin = settings.model_origins.get(adapter["base_model"])
        if origin is None or not settings.proxy_headers:
            raise RequestError(503, "inference_unavailable", "The inference engine is temporarily unavailable.")
        return await relay_chat(
            request.app.state.engine_client, f"{origin}/v1/chat/completions",
            payload, {**settings.proxy_headers, "Authorization": authorization},
        )

    return app
