"""Exercise the caller's HTTP contract with isolated storage and engine fakes."""

import hashlib
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from modal_plane.api import PublicSettings, create_public_app
from modal_plane.contracts import TenantKeys


QWEN = "qwen3-0.6b"
GLM = "glm-5.3-flash"
PUBLIC = "https://sft.example.test"
TENANT = {"Authorization": "Bearer alice"}
OTHER = {"Authorization": "Bearer bob"}
ROW = b'{"messages":[{"role":"user","content":"Fix?"},{"role":"assistant","content":"Yes."}]}\n'


# This double lets routes run as real HTTP handlers. It preserves tenant
# lookup and conditional job creation without connecting to a Modal workspace.
class MemoryStore:
    def __init__(self):
        self.datasets = {}
        self.jobs = {}
        self.adapters = {}

    @asynccontextmanager
    async def upload_slot(self, tenant):
        yield

    async def commit_dataset(self, tenant, dataset_id, path, metadata):
        self.datasets[tenant, dataset_id] = dict(metadata, raw=path.read_bytes())

    async def get_dataset(self, tenant, dataset_id):
        return self.datasets.get((tenant, dataset_id))

    async def create_job(self, record):
        job_id = record["job_id"]
        created = job_id not in self.jobs
        return self.jobs.setdefault(job_id, record), created

    async def get_job(self, job_id):
        return self.jobs.get(job_id)

    async def get_adapter(self, tenant, alias):
        return self.adapters.get((tenant, alias))


class PublicAPITest(unittest.TestCase):
    def setUp(self):
        scopes = ["sft:write", "sft:read", "inference:invoke"]
        keys = TenantKeys(json.dumps({
            hashlib.sha256(key.encode()).hexdigest(): {"tenant_id": key, "scopes": scopes}
            for key in ("alice", "bob")
        }))
        config = PublicSettings(
            keys, PUBLIC, {QWEN: "https://qwen.example.test", GLM: "https://glm.example.test"},
            frozenset({QWEN, GLM}), {"Modal-Key": "proxy-key", "Modal-Secret": "proxy-secret"},
        )
        self.store = MemoryStore()
        self.dispatched = []
        self.engine_calls = []

        async def dispatch(job_id):
            self.dispatched.append(job_id)

        # Capture the private request so tests can verify routing, proxy auth,
        # and the original SSE options. Only this fake serves a response.
        def upstream(request):
            self.engine_calls.append((str(request.url), dict(request.headers), json.loads(request.content)))
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=b'data: {"choices":[],"usage":{"completion_tokens":3}}\n\ndata: [DONE]\n\n',
            )

        self.client = TestClient(
            create_public_app(config, self.store, dispatch, engine_transport=httpx.MockTransport(upstream)),
        )
        self.addCleanup(self.client.__exit__, None, None, None)
        self.client.__enter__()

    def upload(self, content=ROW, headers=TENANT):
        return self.client.post(
            "/datasets", headers={**headers, "Content-Type": "application/x-ndjson"}, content=content,
        )

    def test_support_fixture_upload_preserves_the_system_user_and_assistant_turns(self):
        # Upload the same production-shaped example documented in the PRD.
        fixture = Path(__file__).resolve().parents[1] / "fixtures" / "support.jsonl"
        content = fixture.read_bytes()
        upload = self.upload(content)
        self.assertEqual(upload.status_code, 201, upload.text)
        dataset_id = upload.json()["dataset_id"]
        self.assertEqual(upload.json()["row_count"], 13)
        original = self.store.datasets["alice", dataset_id]["raw"]
        self.assertEqual(original, content)
        first = json.loads(original.splitlines()[0])["messages"]
        self.assertEqual([turn["role"] for turn in first], ["system", "user", "assistant"])
        self.assertEqual(first[1]["content"], "Order #5521 is late. Where is it?")
        self.assertFalse(self.dispatched)

    def test_upload_start_replay_poll_and_infer(self):
        upload = self.upload(iter([ROW[:19], ROW[19:]]))
        self.assertEqual(upload.status_code, 201, upload.text)
        dataset = upload.json()
        self.assertEqual(dataset["dataset_sha256"], hashlib.sha256(ROW).hexdigest())
        self.assertEqual(dataset["row_count"], 1)
        self.assertEqual(self.store.datasets["alice", dataset["dataset_id"]]["raw"], ROW)
        payload = {
            "base_model": QWEN, "dataset_id": dataset["dataset_id"],
            "dataset_sha256": dataset["dataset_sha256"], "adapter_name": "support",
        }
        headers = {**TENANT, "Idempotency-Key": "first"}
        result = self.client.post("/jobs/start", headers=headers, json=payload)
        self.assertEqual(result.status_code, 202, result.text)
        job = result.json()
        del self.store.jobs[job["job_id"]]["training_data"]  # Record created before mappings were supported.
        again = self.client.post("/jobs/start", headers=headers, json=payload)
        self.assertEqual(again.status_code, 202, again.text)
        self.assertEqual(again.json()["job_id"], job["job_id"])
        mismatch = self.client.post("/jobs/start", headers=headers, json={**payload, "epochs": 2})
        self.assertEqual(mismatch.status_code, 409)
        denied = self.client.get(job["status_url"], headers=OTHER)
        self.assertEqual(denied.status_code, 404)
        self.assertEqual(self.dispatched, [job["job_id"]])

        # Advance the stored worker snapshot before each poll. Callers use
        # the same status route for live training and the ready alias.
        record = self.store.jobs[job["job_id"]]
        record.update(state="training", completed_updates=3, total_updates=8, loss=0.52)
        status = self.client.get(job["status_url"], headers=TENANT).json()
        self.assertEqual((status["completed_updates"], status["total_updates"]), (3, 8))
        self.assertNotIn("tenant_id", status)
        self.assertNotIn("dataset_sha256", status)

        record.update(state="ready", model_alias="ft-alice-support")
        self.store.adapters["alice", "ft-alice-support"] = {
            "tenant_id": "alice", "base_model": QWEN, "ready": True,
        }
        ready = self.client.get(job["status_url"], headers=TENANT).json()
        self.assertEqual(ready["inference_base_url"], f"{PUBLIC}/v1")
        completion = {
            "model": ready["model_alias"], "messages": [{"role": "user", "content": "Hi"}],
            "stream": True, "stream_options": {"include_usage": True},
        }
        reply = self.client.post("/v1/chat/completions", headers=TENANT, json=completion)
        self.assertEqual(reply.headers["content-type"], "text/event-stream")
        self.assertTrue(reply.content.endswith(b"data: [DONE]\n\n"))
        origin, sent_headers, sent_payload = self.engine_calls[0]
        self.assertEqual(origin, "https://qwen.example.test/v1/chat/completions")
        self.assertEqual(sent_headers["modal-secret"], "proxy-secret")
        self.assertEqual(sent_payload, completion)

    # Launch four identical HTTP requests and require one dispatch. The
    # request hash and durable create operation work together on replays.
    def test_concurrent_replays_dispatch_one_launch(self):
        dataset = self.upload().json()
        request = {
            "base_model": QWEN, "dataset_id": dataset["dataset_id"],
            "dataset_sha256": dataset["dataset_sha256"], "adapter_name": "support",
        }
        headers = {**TENANT, "Idempotency-Key": "simultaneous"}

        def start(_):
            return self.client.post("/jobs/start", headers=headers, json=request)

        with ThreadPoolExecutor(max_workers=4) as executor:
            results = list(executor.map(start, range(4)))
        self.assertTrue(all(result.status_code == 202 for result in results))
        ids = {result.json()["job_id"] for result in results}
        self.assertEqual(len(ids), 1)
        self.assertEqual(self.dispatched, list(ids))

    def test_mixed_json_values_and_training_mapping_replay(self):
        raw = b'{"data":{"question":"How many?","answer":3}}\r\n[1,2]\n"text"\n42\nfalse\nnull'
        upload = self.upload(iter([raw[:20], raw[20:]]))
        self.assertEqual(upload.status_code, 201, upload.text)
        dataset = upload.json()
        self.assertEqual(dataset["row_count"], 6)
        self.assertEqual(dataset["dataset_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(self.store.datasets["alice", dataset["dataset_id"]]["raw"], raw)
        request = {
            "base_model": QWEN, "dataset_id": dataset["dataset_id"],
            "dataset_sha256": dataset["dataset_sha256"], "adapter_name": "records",
        }
        mapping = {"mode": "record_completion", "prompt": "Generate an example record."}
        headers = {**TENANT, "Idempotency-Key": "records"}
        invalid = {"mode": "prompt_completion", "prompt_path": "data.question", "completion_path": "/data/answer"}
        response = self.client.post("/jobs/start", headers=headers, json={**request, "training_data": invalid})
        self.assertEqual(response.status_code, 422, response.text)
        self.assertFalse(self.dispatched)

        response = self.client.post("/jobs/start", headers=headers, json={**request, "training_data": mapping})
        self.assertEqual(response.status_code, 202, response.text)
        job_id = response.json()["job_id"]
        self.assertEqual(self.store.jobs[job_id]["training_data"], mapping)
        replay = self.client.post("/jobs/start", headers=headers, json={**request, "training_data": mapping})
        self.assertEqual(replay.status_code, 202, replay.text)
        self.assertEqual(replay.json()["job_id"], job_id)
        changed = self.client.post("/jobs/start", headers=headers, json=request)
        self.assertEqual(changed.status_code, 409)
        self.assertEqual(self.dispatched, [job_id])

    def test_invalid_and_cross_tenant_uploads_do_not_reach_launcher(self):
        self.assertEqual(self.upload(headers={}).status_code, 401)
        for invalid in (b'{"incomplete":\n', b"NaN\n", b"\xff\n", b"\n"):
            with self.subTest(invalid=invalid):
                upload = self.upload(ROW + invalid)
                self.assertEqual(upload.status_code, 422, upload.text)
                self.assertEqual(upload.json()["error"]["line"], 2)
        self.assertEqual(self.upload(b"x" * (256 * 1024 + 1)).status_code, 413)
        dataset = self.upload().json()
        request = {
            "base_model": GLM, "dataset_id": dataset["dataset_id"],
            "dataset_sha256": dataset["dataset_sha256"], "adapter_name": "support",
        }
        headers = {**OTHER, "Idempotency-Key": "first"}
        self.assertEqual(self.client.post("/jobs/start", headers=headers, json=request).status_code, 404)
        self.assertEqual(self.client.post("/jobs/start", headers=headers, json={**request, "steps": 2}).status_code, 422)
        self.assertFalse(self.dispatched)

    def test_glm_route_and_unknown_alias(self):
        alias = "ft-bob-glm"
        self.store.adapters["bob", alias] = {"tenant_id": "bob", "base_model": GLM, "ready": True}
        chat = {"model": alias, "messages": [{"role": "user", "content": "Hi"}]}
        self.assertEqual(self.client.post("/v1/chat/completions", headers=TENANT, json=chat).status_code, 404)
        self.assertFalse(self.engine_calls)
        self.assertEqual(self.client.post("/v1/chat/completions", headers=OTHER, json=chat).status_code, 200)
        self.assertEqual(self.engine_calls[0][0], "https://glm.example.test/v1/chat/completions")
