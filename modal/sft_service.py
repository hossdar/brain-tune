"""Modal CPU entry points for the public API, SFT control, and cache warming."""

import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import modal

from modal_plane.api import PublicSettings, create_public_app
from modal_plane.config import (
    HF_CACHE, HF_VOLUME, MODEL_CACHE_TIMEOUT, MODELS, SFT_APP, SFT_WORKER_TIMEOUT,
    enabled_models, https_origin,
)
from modal_plane.contracts import TenantKeys, needs_supervision
from modal_plane.storage import ModalStore


app = modal.App(SFT_APP)
source = Path(__file__).resolve().parents[1] / "modal_plane" / "models.toml"
base_image = modal.Image.debian_slim(python_version="3.12")
# Keep the public CPU container small. The worker image includes Dojo and
# uses the Modal client's in-container identity for run operations.
api_image = (
    base_image.pip_install("fastapi==0.162.7", "httpx==0.28.1", "anyio==4.16.0")
    .add_local_python_source("modal_plane")
    .add_local_file(source, "/root/modal_plane/models.toml")
)
worker_image = (
    base_image.pip_install("modal-dojo==0.1.3", "safetensors==0.8.0")
    .add_local_python_source("modal_plane")
    .add_local_file(source, "/root/modal_plane/models.toml")
)
hf_volume = modal.Volume.from_name(HF_VOLUME)
training_cache = hf_volume.with_mount_options(read_only=True)
keys_secret = modal.Secret.from_name("sft-saas-keys")
relay_secret = modal.Secret.from_name("sft-relay")
worker_secrets = [
    keys_secret, relay_secret, modal.Secret.from_name("sft-publisher"),
    modal.Secret.from_name("sft-dojo-sdk"),
]
# Publish the same deployment setting that inference uses to serve adapters.
training_env = {"ENABLED_LORA_MODELS": os.getenv("ENABLED_LORA_MODELS", "qwen3-0.6b")}


# Both the relay and worker use the same origin allowlist. The readiness URL
# comes from deployment configuration so caller-supplied Host headers cannot
# change the address returned to SDK clients.
def settings():
    canonical = os.getenv("PUBLIC_SAAS_ORIGIN")
    raw_origins = json.loads(os.getenv("INFERENCE_ORIGINS_JSON", "{}"))
    if raw_origins.keys() - MODELS.keys():
        raise ValueError("The inference origin allowlist contains an unknown base")
    proxy_key = os.getenv("INFERENCE_PROXY_KEY")
    proxy_secret = os.getenv("INFERENCE_PROXY_SECRET")
    proxy_headers = {"Modal-Key": proxy_key, "Modal-Secret": proxy_secret} if proxy_key and proxy_secret else {}
    model_origins = {slug: https_origin(value) for slug, value in raw_origins.items()}
    training_models = enabled_models("ENABLED_LORA_MODELS", "qwen3-0.6b") & model_origins.keys()
    return PublicSettings(
        TenantKeys(os.environ["SAAS_KEYS_JSON"]),
        https_origin(canonical) if canonical else None,
        model_origins,
        training_models if canonical and proxy_headers else frozenset(),
        proxy_headers,
    )


def model_cache_marker(base_model: str) -> Path:
    return Path(HF_CACHE) / ".sft-ready" / base_model / MODELS[base_model].revision


def ensure_model_cached(base_model: str) -> None:
    # A snapshot directory can be visible while some weights are still being
    # downloaded. Only the writer can mark this revision ready after Dojo returns.
    marker = model_cache_marker(base_model)
    if marker.is_file():
        return

    training_cache.reload()
    if not marker.is_file():
        prewarm_model.remote(base_model)
        training_cache.reload()


@app.function(
    image=worker_image, cpu=2, memory=4096,
    max_containers=4, min_containers=0, scaledown_window=60, timeout=SFT_WORKER_TIMEOUT,
    secrets=worker_secrets, volumes={HF_CACHE: training_cache}, env=training_env,
)
def run_customer_sft(job_id: str):
    from modal_plane.training import process_job

    process_job(
        ModalStore(), job_id, settings(), os.environ["MODAL_ORIGIN_SECRET"],
        max_updates=int(os.getenv("MAX_SFT_UPDATES", "3000")), prepare_model=ensure_model_cached,
    )


@app.function(
    image=api_image, cpu=2, memory=1024, min_containers=0, max_containers=4,
    scaledown_window=60, timeout=150, secrets=[keys_secret, relay_secret], env=training_env,
)
@modal.concurrent(max_inputs=12, target_inputs=8)
@modal.asgi_app(label="sft-api")
def control_plane():
    store = ModalStore()

    async def enqueue(job_id):
        await supervise_sft_job.spawn.aio(job_id)

    async def recover(job):
        if not needs_supervision(job) or time.time() - datetime.fromisoformat(job["heartbeat_at"]).timestamp() < 60:
            return
        owner = await store.claims.get.aio(f"supervisor:{job['job_id']}")
        if not owner:
            await enqueue(job["job_id"])

    return create_public_app(settings(), store, enqueue, recover=recover)


# Recovery runs only for an accepted job. The separate input can still close
# an overdue Dojo run if the training worker is lost or stuck during launch.
@app.function(
    image=worker_image, cpu=0.25, memory=1024, min_containers=0, max_containers=4,
    scaledown_window=2, timeout=2 * SFT_WORKER_TIMEOUT + 180, retries=2, secrets=worker_secrets,
)
def supervise_sft_job(job_id: str):
    from modal_plane.training import reconcile_job

    store = ModalStore()
    key = f"supervisor:{job_id}"
    owner = modal.current_function_call_id()
    # Modal retries share a call ID. Concurrent caller retries get their own ID
    # and leave the existing supervisor in charge.
    if not store.claims.put(key, owner, skip_if_exists=True) and store.claims.get(key) != owner:
        return

    worker_call = None

    def enqueue_worker(job_id):
        nonlocal worker_call
        if worker_call is not None:
            try:
                worker_call.get(timeout=0)
            except TimeoutError:
                return  # The earlier input is still queued or running.
        worker_call = run_customer_sft.spawn(job_id)

    try:
        while (job := store.jobs.get(job_id)) is not None and needs_supervision(job):
            reconcile_job(store, enqueue_worker, job, now=time.time())
            time.sleep(15)
    finally:
        store.claims.pop(key, None)


# The worker starts this cache writer when an accepted job needs its pinned
# snapshot. Keep writes serial so simultaneous jobs reuse one download.
# Deployment passes this flag when the environment has the optional Hub Secret.
hf_secrets = [modal.Secret.from_name("huggingface-secret")] if os.getenv("SFT_USE_HUGGINGFACE_SECRET") == "1" else []


@app.function(
    image=worker_image, cpu=2, memory=4096, timeout=MODEL_CACHE_TIMEOUT,
    min_containers=0, max_containers=1, scaledown_window=60,
    secrets=hf_secrets, volumes={HF_CACHE: hf_volume},
    env={"HF_HOME": HF_CACHE, "HF_HUB_CACHE": f"{HF_CACHE}/hub"},
)
def prewarm_model(base_model: str = "qwen3-0.6b"):
    from modal_plane.recipes import dojo_model

    hf_volume.reload()
    marker = model_cache_marker(base_model)
    if not marker.is_file():
        dojo_model(base_model).download()
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
        hf_volume.commit()
    return {"base_model": base_model, "revision": MODELS[base_model].revision}
