"""Modal deployment definitions for the private vLLM origins."""

import os
from pathlib import Path

import modal

from modal_plane.config import INFERENCE_APP, ADAPTER_VOLUME, HF_CACHE, HF_VOLUME, MODELS, VLLM_IMAGE, enabled_models
from modal_plane.contracts import TenantKeys
from modal_plane.inference import ADAPTER_MOUNT, EngineProcess, create_private_app
from modal_plane.storage import ModalStore


# Image and resource handles are declared at import. Modal resolves them at
# deployment. The TOML pin is mounted explicitly alongside the Python source.
app = modal.App(INFERENCE_APP)
source = Path(__file__).resolve().parents[1] / "modal_plane" / "models.toml"
image = (
    modal.Image.from_registry(
        VLLM_IMAGE,
        setup_dockerfile_commands=[
            # Use the image's existing Python and vLLM dependencies. Modal
            # discovers the interpreter through the unversioned command.
            "RUN ln -sf /usr/bin/python3 /usr/local/bin/python",
            # Modal starts the ASGI worker, which starts vLLM on loopback.
            "ENTRYPOINT []",
        ],
    )
    .add_local_python_source("modal_plane")
    .add_local_file(source, "/root/modal_plane/models.toml")
)
model_cache = modal.Volume.from_name(HF_VOLUME).with_mount_options(read_only=True)
adapter_volume = modal.Volume.from_name(ADAPTER_VOLUME).with_mount_options(read_only=True)
enabled = enabled_models("ENABLED_INFERENCE_MODELS", "qwen3-0.6b")
lora_enabled = enabled_models("ENABLED_LORA_MODELS", "qwen3-0.6b")


# Each model gets its own resources and autoscaling window. A separate GPU
# origin lets the small Qwen lane run without starting the GLM replica.
def resources(slug):
    spec = MODELS[slug]
    return {
        "image": image,
        "gpu": spec.gpu,
        "cpu": spec.cpu,
        "memory": spec.memory_mib,
        "volumes": {HF_CACHE: model_cache, ADAPTER_MOUNT: adapter_volume},
        "secrets": [modal.Secret.from_name("sft-saas-keys"), modal.Secret.from_name("sft-publisher")],
        "env": {
            "ENABLED_INFERENCE_MODELS": ",".join(sorted(enabled)),
            "ENABLED_LORA_MODELS": ",".join(sorted(lora_enabled)),
        },
        "min_containers": 0,
        "max_containers": 1,
        "scaledown_window": spec.idle_seconds,
        "startup_timeout": 600,
        "timeout": 3600,
    }


def private_api(slug):
    return create_private_app(
        MODELS[slug], TenantKeys(os.environ["SAAS_KEYS_JSON"]), os.environ["MODAL_ORIGIN_SECRET"],
        ModalStore(), adapter_volume, lora=slug in lora_enabled,
    )


# The selected origins are registered at deployment. Keeping these as named
# Modal classes gives each engine its own endpoint and container lifecycle.
if "qwen3-0.6b" in enabled:
    @app.cls(**resources("qwen3-0.6b"))
    @modal.concurrent(max_inputs=MODELS["qwen3-0.6b"].max_inputs, target_inputs=MODELS["qwen3-0.6b"].target_inputs)
    class QwenServer:
        @modal.enter()
        def start(self):
            self.engine = EngineProcess(MODELS["qwen3-0.6b"], lora="qwen3-0.6b" in lora_enabled)
            self.engine.start()

        @modal.asgi_app(label="sft-qwen-origin", requires_proxy_auth=True)
        def serve(self):
            return private_api("qwen3-0.6b")

        @modal.exit()
        def stop(self):
            self.engine.stop()


if "glm-5.3-flash" in enabled:
    @app.cls(**resources("glm-5.3-flash"))
    @modal.concurrent(max_inputs=MODELS["glm-5.3-flash"].max_inputs, target_inputs=MODELS["glm-5.3-flash"].target_inputs)
    class GLMServer:
        @modal.enter()
        def start(self):
            self.engine = EngineProcess(MODELS["glm-5.3-flash"], lora="glm-5.3-flash" in lora_enabled)
            self.engine.start()

        @modal.asgi_app(label="sft-glm-origin", requires_proxy_auth=True)
        def serve(self):
            return private_api("glm-5.3-flash")

        @modal.exit()
        def stop(self):
            self.engine.stop()
