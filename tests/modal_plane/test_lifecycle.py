"""Check SaaS job transitions around the installed Dojo TrainingRun API."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import httpx
from modal_dojo import TrainingRun

from modal_plane.config import MODELS
from modal_plane.contracts import RequestError
from modal_plane.training import configure_dojo_dashboard, find_dojo_run, process_job


# The in-memory table mirrors the conditional put used for work and launch
# claims. The tests can therefore exercise the worker without a workspace.
class Table(dict):
    def put(self, key, value, *, skip_if_exists=False):
        if skip_if_exists and key in self:
            return False
        self[key] = value
        return True


class Store:
    def __init__(self, job):
        self.jobs = Table({job["job_id"]: job})
        self.claims = Table()
        self.adapters = Table()
        self.states = []

    def update_job(self, job, **updates):
        job.update(updates)
        if "state" in updates:
            self.states.append(updates["state"])


class LifecycleTest(unittest.TestCase):
    def test_rejected_training_mapping_does_not_claim_or_launch_training(self):
        job_id = str(uuid4())
        job = {"job_id": job_id, "base_model": "qwen3-0.6b", "state": "accepted"}
        store = Store(job)
        with (
            patch("modal_plane.training.configure_dojo_dashboard"),
            patch("modal_plane.training.preflight", side_effect=RequestError(422, "invalid_training_row", "Bad row", line=2)),
            patch("modal_plane.training.make_sft_config") as recipe,
        ):
            process_job(store, job_id, SimpleNamespace(enabled_sft={job["base_model"]}), "publisher", max_updates=10)
        self.assertEqual((job["state"], job["error_code"], job["error_line"]), ("rejected", "invalid_training_row", 2))
        self.assertNotIn(f"launch:{job_id}", store.claims)
        recipe.assert_not_called()

    def test_publication_failure_retries_committed_adapter_without_retraining(self):
        model = MODELS["qwen3-0.6b"]
        job_id = str(uuid4())
        job = {
            "job_id": job_id, "tenant_id": "test", "base_model": model.slug,
            "dataset_sha256": "a" * 64, "adapter_name": "support", "epochs": 1, "state": "accepted",
        }
        settings = SimpleNamespace(
            enabled_sft={model.slug}, model_origins={model.slug: "https://engine.example.test"},
            proxy_headers={"Modal-Key": "key", "Modal-Secret": "secret"},
        )
        store = Store(job)
        # Use the real SDK run/result methods. Stub the network-facing wait,
        # progress lookup, and teardown rather than replacing the lifecycle.
        run = TrainingRun(
            training_run_id="dojo-generated", framework="miles", config={},
            modal_app_id="ap-local", function_call_id="fc-local",
            metadata={"framework_progress": {"current": 2, "total": 3, "phase": "optimizer_step"}},
            metrics={"train/loss": 0.5},
        )
        manifest = {
            "artifact": {"tenant_id": "test", "job_id": job_id, "version": "b" * 64},
            "tenant_id": "test", "alias": f"ft-test-support-{job_id}", "base_model": model.slug,
            "base_revision": model.revision, "rank": model.lora_rank, "checkpoint_iteration": 2,
            "checksums": {"adapter_model.safetensors": "c" * 64},
        }

        def preflight(_store, record, directory, max_updates, *, prepare_model=None):
            _store.update_job(record, state="queued")
            return directory / "train.jsonl"

        def export(completed_run, *_args):
            self.assertIs(completed_run, run)
            close.assert_called_once_with(run)
            return manifest

        # The first publication fails after the artifact commits. The next
        # attempt must use the same manifest and leave the Dojo launch count at one.
        failed_probe = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(503)))
        successful_probe = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(
            200, json={"model_alias": manifest["alias"], "artifact_version": manifest["artifact"]["version"]},
        )))
        with (
            patch("modal_plane.training.configure_dojo_dashboard"),
            patch("modal_plane.training.preflight", side_effect=preflight),
            patch("modal_plane.training.make_sft_config") as recipe,
            patch.object(TrainingRun, "wait", autospec=True, side_effect=[TimeoutError(), run]),
            patch.object(TrainingRun, "close", autospec=True) as close,
            patch.object(TrainingRun, "from_id", return_value=run),
            patch("modal_plane.training.copy_committed_peft", side_effect=export) as exporter,
            patch("modal_plane.training.httpx.Client", side_effect=[failed_probe, successful_probe]),
        ):
            recipe.return_value.launch.return_value = run
            process_job(store, job_id, settings, "publisher", max_updates=10)
            self.assertEqual(job["state"], "publish_failed")
            self.assertFalse(store.adapters)
            process_job(store, job_id, settings, "publisher", max_updates=10)
            process_job(store, job_id, settings, "publisher", max_updates=10)
            self.assertEqual(job["state"], "ready")
            self.assertEqual(job["receipt"]["dojo_run_id"], run.training_run_id)
            self.assertEqual(job["receipt"]["checkpoint_iteration"], 2)
            self.assertEqual(job["receipt"]["completed_updates"], 1)
            self.assertEqual(job["receipt"]["loss"], 0.5)
            self.assertEqual(recipe.call_args.kwargs["group_id"], f"sft-{job_id}")
            self.assertTrue(store.adapters["test", manifest["alias"]]["ready"])
            recipe.return_value.launch.assert_called_once()
            exporter.assert_called_once()
        self.assertEqual(store.states, [
            "validating", "queued", "launching", "training", "exporting",
            "publishing", "publish_failed", "publishing", "ready",
        ])


    def test_worker_configures_the_protected_dojo_dashboard_before_launch(self):
        # The worker receives its own dashboard settings through its secret.
        # Patch the SDK's write so the test leaves the local Dojo config alone.
        with (
            patch.dict(os.environ, {
                "SFT_DOJO_DASHBOARD_ORIGIN": "https://dojo.example.test",
                "MODAL_KEY": "test-key",
                "MODAL_SECRET": "test-secret",
            }),
            patch("modal_dojo.common.config.save_dashboard_url") as save,
        ):
            configure_dojo_dashboard()
            save.assert_called_once_with("https://dojo.example.test", proxy_auth=True)
            with patch.dict(os.environ, {"MODAL_SECRET": ""}):
                with self.assertRaisesRegex(ValueError, "proxy credentials"):
                    configure_dojo_dashboard()

    def test_lost_launch_response_finds_only_the_matching_dojo_group(self):
        records = [
            {"training_run_id": "different", "metadata": {"group_id": "sft-other"}},
            {"training_run_id": "dojo-generated", "metadata": {"group_id": "sft-tenant-job"}},
        ]
        with (
            patch("modal_plane.training.vol_get_summary_items", return_value=records),
            patch.object(TrainingRun, "from_id") as from_id,
        ):
            self.assertIs(find_dojo_run({"dojo_group_id": "sft-tenant-job"}), from_id.return_value)
            from_id.assert_called_once_with("dojo-generated")
            with self.assertRaises(LookupError):
                find_dojo_run({"dojo_group_id": "sft-absent"})
