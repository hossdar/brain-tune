"""GLM-5.3-Flash SFT using Dojo's distributed native Miles preset."""

from modal_dojo import GLM_5_3_Flash_LoRA, GLM_5_3_Flash_LoRA_Recipe

from modal_plane.config import ModelSpec


SLUG = "glm-5.3-flash"
DOJO_MODEL = GLM_5_3_Flash_LoRA


# Preserve the packaged native Miles preset and its multi-node topology.
# Align its model and response bounds with the shorter initial SFT limit.
def build_recipe(
    spec: ModelSpec, **settings,
) -> GLM_5_3_Flash_LoRA_Recipe:
    context = spec.max_training_tokens
    prompt_cap = min(4096, context // 4)
    return GLM_5_3_Flash_LoRA_Recipe(
        **settings,
        lora_rank=spec.lora_rank,
        lora_alpha=spec.lora_alpha,
        sglang_max_lora_rank=spec.lora_rank,
        use_rollout_routing_replay=False,
        seq_length=context,
        max_tokens_per_gpu=context,
        rollout_max_prompt_len=prompt_cap,
        rollout_max_context_len=context,
        rollout_max_response_len=context - prompt_cap,
        sglang_context_length=context,
    )
