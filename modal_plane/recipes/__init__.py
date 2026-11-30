"""Application recipe selection and a documented Dojo DatasetConfig adapter."""

from pathlib import Path
import json
import shlex

from modal_dojo import DatasetConfig, TrainConfig

from modal_plane.config import GLOBAL_BATCH_SIZE, MODELS
from modal_plane.recipes import glm_5_3_flash, qwen3_0_6b


# Keep selection explicit. Model-specific modules configure the SDK recipe,
# and the shared factory verifies the Dojo and serving revisions agree.
MODEL_RECIPES = {
    qwen3_0_6b.SLUG: qwen3_0_6b,
    glm_5_3_flash.SLUG: glm_5_3_flash,
}


def dojo_model(base_model: str):
    if base_model not in MODEL_RECIPES:
        raise ValueError(f"Unsupported SFT model: {base_model}")
    model = MODEL_RECIPES[base_model].DOJO_MODEL()
    spec = MODELS[base_model]
    if model.model_name != spec.repo or model.revision != spec.revision:
        raise ValueError("Dojo base model differs from the serving pin")
    return model


# The pinned Miles example logger includes raw conversation text. Disable
# that example at image build time and fail if the upstream marker changes.
def disable_training_sample_logs() -> str:
    patch = """
from pathlib import Path
path = Path("/root/miles/miles/rollout/sft_rollout.py")
source = path.read_text()
old = "SAMPLE_PRINTED = False"
assert source.count(old) == 1, "Review the pinned Miles SFT example logger"
path.write_text(source.replace(old, "SAMPLE_PRINTED = True"))
"""
    return "python3 -c " + shlex.quote(patch)


# CPU preflight maps each supported input mode to the message rows that Miles
# consumes. The SDK materializes these prepared rows and runs GPU training.
class TrainingDataset(DatasetConfig):
    def __init__(self, path: Path):
        self.path = path

    def input_key(self) -> str:
        return "messages"

    def label_key(self) -> None:
        return None

    def rows(self):
        with self.path.open(encoding="utf-8") as source:
            for line in source:
                yield json.loads(line)


def make_sft_config(
    base_model: str,
    dataset: DatasetConfig,
    *,
    epochs: int = 1,
    steps: int | None = None,
    group_id: str | None = None,
) -> TrainConfig:
    model = dojo_model(base_model)
    spec = MODELS[base_model]
    if steps is not None and steps not in spec.staging_updates:
        raise ValueError("Unsupported staging update count")
    if not 1 <= epochs <= 3:
        raise ValueError("Expected one to three epochs")

    # Dojo accepts a step horizon for staging and an epoch horizon for a
    # customer job. Both share the same SFT and checkpoint policy.
    horizon = {"num_rollout": steps} if steps is not None else {"num_epoch": epochs}
    common = dict(
        loss_type="sft_loss",
        save_interval=steps,
        rollout_batch_size=GLOBAL_BATCH_SIZE,
        global_batch_size=GLOBAL_BATCH_SIZE,
        micro_batch_size=1,
        use_dynamic_batch_size=False,
        max_retries=0,
        capture_trace=False,
        image_run_commands=[disable_training_sample_logs()],
        **horizon,
    )
    recipe = MODEL_RECIPES[base_model].build_recipe(spec, **common)
    return TrainConfig(dataset=dataset, model=model, recipe=recipe, group_id=group_id)
