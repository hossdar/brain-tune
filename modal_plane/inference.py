"""Private inference routes, vLLM process supervision, and adapter registration."""

import asyncio
import hmac
import os
import secrets
import shutil
import signal
import subprocess
import time
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen

import httpx
from fastapi import FastAPI, Request
from modal.exception import Error as ModalError
from pydantic import ValidationError

from modal_plane.artifacts import ArtifactRef, verify_copy
from modal_plane.config import CHAT_BYTES, HF_CACHE, ModelSpec
from modal_plane.contracts import RequestError, TenantKeys
from modal_plane.transport import chat_model, install_error_handlers, read_json, relay_chat


ENGINE_URL = "http://127.0.0.1:8000"
ADAPTER_MOUNT = Path("/adapters")
MAX_ACTIVE_ADAPTERS = 16


# Bind vLLM to loopback. The Modal ASGI wrapper owns auth and adapter
# registration, while the engine receives the selected model's arguments.
def engine_command(spec: ModelSpec, snapshot: str, *, lora: bool = True) -> list[str]:
    command = [
        "vllm", "serve", snapshot, "--host", "127.0.0.1", "--port", "8000",
        "--served-model-name", spec.slug, "--tensor-parallel-size", str(spec.tensor_parallel),
        "--max-model-len", str(spec.max_model_len),
        "--max-num-batched-tokens", str(spec.max_batched_tokens),
        "--gpu-memory-utilization", "0.90",
        "--enable-chunked-prefill", "--disable-log-requests", "--no-enable-prefix-caching",
    ]
    command.extend(spec.vllm_args)
    if lora:
        command += ["--enable-lora", "--max-loras", "16", "--max-cpu-loras", "64", "--max-lora-rank", "64"]
    return command


class EngineProcess:
    def __init__(self, spec: ModelSpec, *, lora: bool):
        self.spec = spec
        self.lora = lora
        self.process = None

    def start(self):
        from huggingface_hub import snapshot_download

        snapshot = snapshot_download(
            self.spec.repo, revision=self.spec.revision, cache_dir=f"{HF_CACHE}/hub", local_files_only=True,
        )
        # The child process only serves the selected model. Withhold tenant,
        # publisher, and SDK credentials from its environment.
        env = dict(os.environ)
        for name in ("SAAS_KEYS_JSON", "MODAL_ORIGIN_SECRET", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"):
            env.pop(name, None)
        env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = str(self.lora)
        self.process = subprocess.Popen(
            engine_command(self.spec, snapshot, lora=self.lora),
            env=env, start_new_session=True,
        )
        deadline = time.monotonic() + 540
        try:
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise RuntimeError(f"vLLM exited during startup ({self.process.returncode})")
                try:
                    with urlopen(f"{ENGINE_URL}/health", timeout=2) as response:
                        if response.status == 200:
                            return
                except (TimeoutError, URLError):
                    time.sleep(1)
            raise RuntimeError("vLLM did not become healthy before the startup deadline")
        except BaseException:
            self.stop()
            raise

    def stop(self):
        if self.process is None:
            return
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(self.process.pid, sig)
            except ProcessLookupError:
                break
            try:
                self.process.wait(timeout=10)
                break
            except subprocess.TimeoutExpired:
                continue
        self.process.poll()


class AdapterLoader:
    def __init__(self, spec, volume, local_root: Path, mount: Path = ADAPTER_MOUNT):
        self.spec = spec
        self.volume = volume
        self.local_root = local_root
        self.mount = mount
        self.lock = asyncio.Lock()
        self.prepared: dict[str, tuple[Path, dict]] = {}
        self.registered: set[str] = set()

    # One lock per replica serializes reload, verification, and registration.
    # A retry reuses the checked local files even if vLLM lost the response.
    async def ensure(self, ref: ArtifactRef, client: httpx.AsyncClient) -> dict:
        async with self.lock:
            if ref.path in self.registered:
                return self.prepared[ref.path][1]

            retrying = ref.path in self.prepared
            if not retrying:
                if len(self.prepared) >= MAX_ACTIVE_ADAPTERS:
                    raise RequestError(429, "adapter_capacity", "The inference engine has reached its adapter limit.")
                directory = self.local_root / f"{ref.job_id}-{secrets.token_hex(4)}"
                directory.mkdir()
                try:
                    await self.volume.reload.aio()
                    manifest = await asyncio.to_thread(verify_copy, self.mount, ref, directory, self.spec.slug)
                    if any(
                        candidate["engine_alias"] == manifest["engine_alias"]
                        for _, candidate in self.prepared.values()
                    ):
                        raise ValueError("This alias already identifies a different artifact")
                except (ValueError, KeyError, OSError, ModalError):
                    await asyncio.to_thread(shutil.rmtree, directory)
                    raise RequestError(503, "adapter_verification_failed", "The adapter failed verification.") from None
                self.prepared[ref.path] = directory, manifest

            directory, manifest = self.prepared[ref.path]
            payload = {"lora_name": manifest["engine_alias"], "lora_path": str(directory)}
            if retrying:
                # Reuse the exact verified files if a previous registration lost its response.
                payload["load_inplace"] = True
            try:
                response = await client.post(f"{ENGINE_URL}/v1/load_lora_adapter", json=payload)
                response.raise_for_status()
            except httpx.HTTPError:
                raise RequestError(503, "adapter_load_failed", "The adapter could not be registered.") from None

            self.registered.add(ref.path)
            return manifest


def create_private_app(
    spec: ModelSpec, keys: TenantKeys, secret: str, store, adapter_volume, *,
    lora: bool, engine_transport=None, adapter_mount: Path = ADAPTER_MOUNT,
):
    if not secret:
        raise ValueError("A publication secret is required")

    @asynccontextmanager
    async def lifespan(app):
        with TemporaryDirectory() as directory:
            app.state.adapters = AdapterLoader(spec, adapter_volume, Path(directory), adapter_mount)
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(120, connect=5, pool=5),
                limits=httpx.Limits(max_connections=48, max_keepalive_connections=8),
                transport=engine_transport,
            ) as client:
                app.state.engine_client = client
                yield

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    install_error_handlers(app)

    @app.get("/healthz")
    async def health(request: Request):
        keys.authenticate(request.headers.get("authorization", ""), "inference:invoke")
        try:
            response = await request.app.state.engine_client.get(f"{ENGINE_URL}/health", timeout=2)
            response.raise_for_status()
        except httpx.HTTPError:
            raise RequestError(503, "engine_unavailable", "The inference engine is unavailable.") from None
        return {"model": spec.slug, "state": "ready"}

    @app.get("/v1/models")
    async def models(request: Request):
        tenant = keys.authenticate(request.headers.get("authorization", ""), "inference:invoke")
        data = [{"id": spec.slug, "object": "model"}]
        async for (tenant_id, alias), record in store.adapters.items.aio():
            if tenant_id == tenant.id and record.get("ready") and record["base_model"] == spec.slug:
                data.append({"id": alias, "object": "model"})
        return {"object": "list", "data": data}

    # The publisher may probe a committed artifact before the tenant alias
    # becomes ready. Only the internal credential authorizes this route.
    @app.post("/internal/adapters/verify")
    async def verify(request: Request):
        supplied = request.headers.get("x-origin-verify", "")
        if not hmac.compare_digest(supplied.encode(), secret.encode()):
            raise RequestError(403, "publisher_denied", "Publication credentials are required.")
        if not lora:
            raise RequestError(503, "adapter_unavailable", "Adapters are disabled on this origin.")
        payload = await read_json(request, 4096)
        try:
            ref = ArtifactRef.model_validate(payload)
        except ValidationError:
            raise RequestError(422, "invalid_artifact", "A valid adapter reference is required.") from None

        client = request.app.state.engine_client
        manifest = await request.app.state.adapters.ensure(ref, client)
        try:
            probe = await client.post(
                f"{ENGINE_URL}/v1/chat/completions",
                json={
                    "model": manifest["engine_alias"], "max_tokens": 8,
                    "messages": [{"role": "user", "content": "Say hello."}],
                },
            )
            probe.raise_for_status()
            if not probe.json().get("choices"):
                raise ValueError("Empty completion")
        except (ValueError, httpx.HTTPError):
            raise RequestError(503, "adapter_probe_failed", "The adapter failed its live completion check.") from None
        return {"model_alias": manifest["alias"], "artifact_version": ref.version}

    # Recheck tenant and base at the private origin. Fresh replicas load
    # ready adapters lazily from the same committed artifact version.
    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        tenant = keys.authenticate(request.headers.get("authorization", ""), "inference:invoke")
        payload = await read_json(request, CHAT_BYTES)
        model = chat_model(payload)
        if model != spec.slug:
            record = await store.get_adapter(tenant.id, model)
            if (
                not lora or not record or not record.get("ready") or record["base_model"] != spec.slug
                or record["tenant_id"] != tenant.id
            ):
                raise RequestError(404, "model_not_found", "Model not found.")
            ref = ArtifactRef.model_validate(record["artifact"])
            manifest = await request.app.state.adapters.ensure(ref, request.app.state.engine_client)
            payload["model"] = manifest["engine_alias"]
        return await relay_chat(request.app.state.engine_client, f"{ENGINE_URL}/v1/chat/completions", payload)

    return app
