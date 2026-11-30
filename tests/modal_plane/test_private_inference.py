"""Exercise the private vLLM wrapper against a local committed adapter fixture."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import numpy as np
from fastapi.testclient import TestClient
from safetensors.numpy import save_file

from modal_plane.artifacts import CONFIG, MANIFEST, WEIGHTS, ArtifactRef, make_manifest
from modal_plane.config import MODELS
from modal_plane.contracts import TenantKeys
from modal_plane.inference import create_private_app


QWEN = "qwen3-0.6b"
GLM = "glm-5.3-flash"


class PrivateInferenceTest(unittest.TestCase):
    def test_qwen_registration_retries_the_same_artifact_after_response_loss(self):
        keys = TenantKeys(json.dumps({
            hashlib.sha256(b"qwen-key").hexdigest(): {"tenant_id": "tenant", "scopes": ["inference:invoke"]},
        }))
        volume = SimpleNamespace(reload=SimpleNamespace(aio=AsyncMock()))
        load_requests = []
        completions = []

        # Simulate a lost response after registration begins, then preserve
        # the same private path and artifact across the publisher's retry.
        def engine(request):
            if request.url.path == "/health":
                return httpx.Response(503)
            if request.url.path == "/v1/load_lora_adapter":
                payload = json.loads(request.content)
                load_requests.append(payload)
                self.assertTrue((Path(payload["lora_path"]) / WEIGHTS).is_file())
                if len(load_requests) == 1:
                    raise httpx.ReadTimeout("Response lost", request=request)
                return httpx.Response(200)
            self.assertEqual(request.url.path, "/v1/chat/completions")
            completions.append(json.loads(request.content))
            return httpx.Response(200, json={"choices": [{"message": {"content": "Hello"}}]})

        with TemporaryDirectory() as work:
            root = Path(work)
            exported = root / "export"
            exported.mkdir()
            layer = "base_model.model.model.layers.0.self_attn.q_proj"
            save_file({
                f"{layer}.lora_A.weight": np.ones((32, 4), dtype=np.float16),
                f"{layer}.lora_B.weight": np.ones((4, 32), dtype=np.float16),
            }, str(exported / WEIGHTS))
            (exported / CONFIG).write_text(json.dumps({"peft_type": "LORA", "r": 32, "lora_alpha": 64}))
            manifest = make_manifest(exported, {
                "tenant_id": "tenant", "job_id": str(uuid4()), "adapter_name": "demo", "base_model": QWEN,
            })
            ref = ArtifactRef.model_validate(manifest["artifact"])
            remote = root / ref.path.lstrip("/")
            remote.parent.mkdir(parents=True)
            exported.rename(remote)
            (remote / MANIFEST).write_text(json.dumps(manifest))
            # Serve an already published alias after the internal probe and
            # then simulate a registry record for the wrong base.
            store = SimpleNamespace(get_adapter=AsyncMock(return_value={**manifest, "ready": True}))
            api = create_private_app(
                MODELS[QWEN], keys, "publisher", store, volume,
                lora=True, engine_transport=httpx.MockTransport(engine), adapter_mount=root,
            )
            with TestClient(api) as client:
                publisher = {"X-Origin-Verify": "publisher"}
                caller = {"Authorization": "Bearer qwen-key"}
                publish_route = "/internal/adapters/verify"
                self.assertEqual(client.get("/healthz", headers=caller).status_code, 503)
                self.assertEqual(client.post(publish_route, json=manifest["artifact"]).status_code, 403)
                first = client.post(publish_route, headers=publisher, json=manifest["artifact"])
                self.assertEqual(first.status_code, 503, first.text)
                second = client.post(publish_route, headers=publisher, json=manifest["artifact"])
                self.assertEqual(second.status_code, 200, second.text)
                self.assertEqual(second.json()["model_alias"], manifest["alias"])
                self.assertEqual(load_requests[0]["lora_path"], load_requests[1]["lora_path"])
                self.assertTrue(load_requests[1]["load_inplace"])

                chat = {"model": manifest["alias"], "messages": [{"role": "user", "content": "Hello"}]}
                self.assertEqual(client.post("/v1/chat/completions", headers=caller, json=chat).status_code, 200)
                self.assertEqual(completions[-1]["model"], manifest["engine_alias"])
                store.get_adapter.return_value = {**manifest, "base_model": GLM, "ready": True}
                self.assertEqual(client.post("/v1/chat/completions", headers=caller, json=chat).status_code, 404)
                self.assertEqual(len(completions), 2)
                volume.reload.aio.assert_awaited_once()
