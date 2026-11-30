"""Qwen3-0.6B SFT using the Miles Bridge adapter path."""

from modal_dojo import MilesRecipe, Qwen3_0_6B

from modal_plane.config import ModelSpec


SLUG = "qwen3-0.6b"
DOJO_MODEL = Qwen3_0_6B


# The Qwen lane applies rank-32 LoRA to attention and MLP using one H100.
# Miles Bridge supplies the trainer and the Qwen loss-mask implementation.
def build_recipe(spec: ModelSpec, **settings) -> MilesRecipe:
    return MilesRecipe(
        **settings,
        actor_num_nodes=1,
        actor_num_gpus_per_node=1,
        gpu_type="H100",
        megatron_to_hf_mode="bridge",
        loss_mask_type="qwen3",
        lora_rank=spec.lora_rank,
        lora_alpha=spec.lora_alpha,
        lora_dropout=0.0,
        target_modules="attn,mlp",
        lr=2e-4,
        max_tokens_per_gpu=spec.max_training_tokens,
        extra_config={"seq_length": spec.max_training_tokens},
    )
