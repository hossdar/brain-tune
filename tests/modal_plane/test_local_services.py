"""Check model pins, dataset preparation, and adapter validation without GPUs."""

import hashlib
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import numpy as np
from modal.cli.import_refs import import_app_from_ref, parse_import_ref
from modal_dojo import TrainConfig
from safetensors.numpy import save_file

from modal_plane.artifacts import CONFIG, MANIFEST, WEIGHTS, ArtifactRef, adapter_candidates, make_manifest, verify_copy
from modal_plane.config import MODELS
from modal_plane.contracts import PromptCompletionTrainingData, RecordCompletionTrainingData, RequestError
from modal_plane.datasets import prepare_training_data
from modal_plane.inference import engine_command
from modal_plane.recipes import TrainingDataset, dojo_model, make_sft_config
from modal_plane.training import staging_steps


QWEN = "qwen3-0.6b"
GLM = "glm-5.3-flash"
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "support.jsonl"


class LocalServicesTest(unittest.TestCase):
    def test_modal_deployment_references_register_the_expected_local_services(self):
        # Use Modal's deployment importer and fail the test if any client
        # connection is attempted during module loading.
        with (
            patch.dict(os.environ, {"ENABLED_INFERENCE_MODELS": f"{QWEN},{GLM}"}),
            patch("modal.client._Client.from_env", side_effect=AssertionError("Unexpected Modal connection")),
        ):
            inference = import_app_from_ref(parse_import_ref("modal/inference_service.py", command="deploy"))
            training = import_app_from_ref(parse_import_ref("modal/sft_service.py", command="deploy"))

        self.assertEqual(inference.name, "modal-inference")
        self.assertEqual(training.name, "modal-dojo-sft")
        self.assertEqual(set(inference._local_state.web_endpoints), {"QwenServer.serve", "GLMServer.serve"})
        self.assertEqual(training._local_state.web_endpoints, ["control_plane"])
        self.assertIn("run_customer_sft", training._local_state.functions)

    def test_recipe_modes_and_engine_flags(self):
        for slug, staging in ((QWEN, (1, 2)), (GLM, (1,))):
            for steps in staging:
                config = make_sft_config(slug, TrainingDataset(FIXTURE), steps=steps, group_id="fixture")
                args = config.recipe.cli_args(model=config.model)
                self.assertEqual(args[args.index("--num-rollout") + 1], str(steps))
                self.assertEqual(args[args.index("--loss-type") + 1], "sft_loss")
                self.assertIs(type(config), TrainConfig)
                self.assertEqual(config.group_id, "fixture")
            config = make_sft_config(slug, TrainingDataset(FIXTURE), epochs=3)
            self.assertEqual(config.recipe.effective_num_epoch(), 3)
            command = engine_command(MODELS[slug], "snapshot", lora=True)
            self.assertEqual(command[command.index("--host") + 1], "127.0.0.1")
            self.assertIn("--enable-lora", command)
            self.assertIn("--no-enable-prefix-caching", command)
            if slug == QWEN:
                self.assertEqual(config.recipe.megatron_to_hf_mode, "bridge")
                self.assertEqual(config.recipe.gpu_type, "H100")
                self.assertEqual(config.recipe.actor_num_nodes, 1)
                self.assertEqual(config.recipe.lora_rank, 32)
                self.assertEqual(command[command.index("--dtype") + 1], "bfloat16")
            else:
                self.assertEqual(config.recipe.megatron_to_hf_mode, "raw")
                self.assertEqual(config.recipe.gpu_type, "H200")
                self.assertEqual(config.recipe.actor_num_nodes, 2)
                self.assertEqual(config.recipe.actor_num_gpus_per_node, 8)
                self.assertEqual(config.recipe.lora_rank, 16)
                self.assertEqual(command[command.index("--kv-cache-dtype") + 1], "fp8")
        with self.assertRaisesRegex(ValueError, "Unsupported SFT model"):
            make_sft_config("unregistered-model", TrainingDataset(FIXTURE))
        with self.assertRaises(ValueError):
            make_sft_config(GLM, TrainingDataset(FIXTURE), steps=2)
        with self.assertRaises(ValueError):
            make_sft_config(QWEN, TrainingDataset(FIXTURE), steps=10)

    def test_weight_warmup_uses_the_dojo_model_downloader(self):
        spec = MODELS[QWEN]
        with patch("huggingface_hub.snapshot_download", return_value="fixture") as download:
            dojo_model(QWEN).download()
        download.assert_called_once_with(repo_id=spec.repo, revision=spec.revision)

    def test_preflight_validates_digest_and_holds_out_last_row(self):
        raw = FIXTURE.read_bytes()
        # A predictable tokenizer isolates digest and split behavior from
        # downloads. Compare the normalized messages with the source fixture.
        tokenizer = SimpleNamespace(apply_chat_template=lambda *args, **kwargs: [1, 2, 3])
        digest = hashlib.sha256(raw).hexdigest()
        with TemporaryDirectory() as directory:
            training, holdout = Path(directory) / "train.jsonl", Path(directory) / "holdout.jsonl"
            report = prepare_training_data(FIXTURE, training, holdout, tokenizer, MODELS[QWEN], digest)
            self.assertEqual(report, {"training_rows": 12, "holdout_rows": 1, "tokens_per_epoch": 36})
            lines = training.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 12)
            self.assertEqual(json.loads(lines[0]), json.loads(raw.splitlines()[0]))
            self.assertEqual(json.loads(holdout.read_text()), json.loads(raw.splitlines()[-1]))
            with self.assertRaises(RequestError) as error:
                prepare_training_data(FIXTURE, training, holdout, tokenizer, MODELS[QWEN], "0" * 64)
            self.assertEqual(error.exception.code, "dataset_digest_mismatch")
        with patch.dict(os.environ, {
            "SFT_ENVIRONMENT_KIND": "staging", "SFT_STAGING_UPDATES": "2",
            "SFT_FIXTURE_TENANT": "demo", "SFT_FIXTURE_SHA256": digest,
        }):
            self.assertEqual(staging_steps({"tenant_id": "demo", "dataset_sha256": digest}), 2)
            self.assertIsNone(staging_steps({"tenant_id": "different", "dataset_sha256": digest}))

    def test_preflight_maps_nested_records_to_dojo_messages(self):
        record = '{"task":{"items":[{"cue~/name":"Write café"}]},"result":{"value":1e9999,"ok":true}}'
        raw = ((record + "\n") * 11).encode("utf-8")
        tokenizer = SimpleNamespace(apply_chat_template=lambda *args, **kwargs: [1, 2, 3])
        mapping = PromptCompletionTrainingData(
            mode="prompt_completion", prompt_path="/task/items/0/cue~0~1name", completion_path="/result",
        )
        with TemporaryDirectory() as directory:
            source, training, holdout = (Path(directory) / item for item in ("raw", "train", "holdout"))
            source.write_bytes(raw)
            prepare_training_data(
                source, training, holdout, tokenizer, MODELS[QWEN], hashlib.sha256(raw).hexdigest(),
                training_data=mapping,
            )
            expected = [
                {"role": "user", "content": "Write café"},
                {"role": "assistant", "content": '{"value":1e9999,"ok":true}'},
            ]
            self.assertEqual(next(TrainingDataset(training).rows())["messages"], expected)
            self.assertEqual(json.loads(holdout.read_text(encoding="utf-8"))["messages"], expected)
            invalid = (record + "\n{}\n").encode("utf-8")
            source.write_bytes(invalid)
            with self.assertRaises(RequestError) as error:
                prepare_training_data(
                    source, training, holdout, tokenizer, MODELS[QWEN], hashlib.sha256(invalid).hexdigest(),
                    training_data=mapping,
                )
            self.assertEqual((error.exception.code, error.exception.line), ("invalid_training_row", 2))

    def test_preflight_preserves_the_complete_json_line_as_a_target(self):
        lines = [b' {"item" : "washer"} ', b"[1, 2]", b'"text"', b"true", b"27", b"null"] * 2
        raw = b"\r\n".join(lines)
        tokenizer = SimpleNamespace(apply_chat_template=lambda *args, **kwargs: [1, 2, 3])
        mapping = RecordCompletionTrainingData(mode="record_completion", prompt="Generate a sample record.")
        with TemporaryDirectory() as directory:
            source, training, holdout = (Path(directory) / item for item in ("raw", "train", "holdout"))
            source.write_bytes(raw)
            prepare_training_data(
                source, training, holdout, tokenizer, MODELS[GLM], hashlib.sha256(raw).hexdigest(),
                training_data=mapping,
            )
            rows = list(TrainingDataset(training).rows()) + [json.loads(holdout.read_text(encoding="utf-8"))]
            self.assertEqual([row["messages"][1]["content"] for row in rows], [line.decode() for line in lines])
            self.assertTrue(all(row["messages"][0]["content"] == mapping.prompt for row in rows))

    # Create a tiny valid SafeTensors pair, then exercise the same manifest
    # and copy validation used by a private replica.
    def test_adapter_is_validated_for_its_base_and_digest(self):
        with TemporaryDirectory() as directory:
            mount = Path(directory) / "volume"
            local = Path(directory) / "local"
            local.mkdir()
            temporary = Path(directory) / "export"
            temporary.mkdir()
            layer = "base_model.model.model.layers.0.self_attn.q_proj"
            save_file({
                f"{layer}.lora_A.weight": np.ones((32, 4), dtype=np.float16),
                f"{layer}.lora_B.weight": np.ones((4, 32), dtype=np.float16),
            }, str(temporary / WEIGHTS))
            (temporary / CONFIG).write_text(json.dumps({
                "peft_type": "LORA", "r": 32, "lora_alpha": 64,
                "base_model_name_or_path": MODELS[QWEN].repo,
            }))
            job = {"tenant_id": "demo", "job_id": str(uuid4()), "base_model": QWEN, "adapter_name": "support"}
            manifest = make_manifest(temporary, job)
            ref = ArtifactRef.model_validate(manifest["artifact"])
            target = mount / ref.path.lstrip("/")
            target.parent.mkdir(parents=True)
            temporary.rename(target)
            (target / MANIFEST).write_text(json.dumps(manifest))
            self.assertEqual(verify_copy(mount, ref, local, QWEN)["alias"], manifest["alias"])
            with self.assertRaises(ValueError):
                verify_copy(mount, ref, local, GLM)
            (target / CONFIG).write_text("{}")
            with self.assertRaisesRegex(ValueError, "checksum"):
                verify_copy(mount, ref, local, QWEN)

    def test_only_complete_checkpoints_at_the_requested_run_root_are_used(self):
        paths = [
            f"run/iter_001/adapter/{CONFIG}", f"run/iter_001/adapter/{WEIGHTS}",
            f"run/iter_002/adapter/{CONFIG}", f"unrelated/iter_003/adapter/{WEIGHTS}",
        ]
        self.assertEqual(
            adapter_candidates([SimpleNamespace(path=path) for path in paths], "/run"),
            [(1, "/run/iter_001/adapter")],
        )
