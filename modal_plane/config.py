"""Shared model pins and environment-specific resource names."""

from dataclasses import dataclass
from pathlib import Path
import os
import tomllib
from urllib.parse import urlsplit


@dataclass(frozen=True)
class ModelSpec:
    slug: str
    repo: str
    revision: str
    gpu: str
    cpu: int
    memory_mib: int
    tensor_parallel: int
    max_model_len: int
    max_batched_tokens: int
    max_inputs: int
    target_inputs: int
    idle_seconds: int
    lora_rank: int
    lora_alpha: int
    max_training_tokens: int
    staging_updates: list[int]
    vllm_args: list[str]


# Deployment, recipe selection, and artifact checks use the same pins. Read
# this file at import so a bad local configuration fails before any GPU work.
with Path(__file__).with_name("models.toml").open("rb") as config_file:
    _config = tomllib.load(config_file)

MODELS = {slug: ModelSpec(slug=slug, **data) for slug, data in _config["models"].items()}
VLLM_IMAGE = _config["vllm_image"]
INFERENCE_APP = "modal-inference"
SFT_APP = "modal-dojo-sft"
HF_CACHE = "/root/.cache/huggingface"
# Dojo mounts this name and path. The serving app reads those same snapshots.
HF_VOLUME = "huggingface-cache"
DATASET_VOLUME = "customer-sft-datasets"
ADAPTER_VOLUME = "customer-lora-adapters"
DATASETS_DICT = "sft-datasets"
JOBS_DICT = "sft-jobs"
CLAIMS_DICT = "sft-claims"
ADAPTERS_DICT = "sft-adapters"

UPLOAD_BYTES = 64 * 1024**2
UPLOAD_LINE_BYTES = 256 * 1024
CHAT_BYTES = 8 * 1024**2
GLOBAL_BATCH_SIZE = 4
MAX_JOB_SECONDS = 4 * 60 * 60
MODEL_CACHE_TIMEOUT = 2 * 60 * 60
# A cold model download can precede the full Dojo run. Reconciliation uses the
# same limit as the Modal worker before reclaiming an interrupted job.
SFT_WORKER_TIMEOUT = MODEL_CACHE_TIMEOUT + MAX_JOB_SECONDS + 600


def enabled_models(name: str, default: str = "") -> frozenset[str]:
    values = frozenset(value.strip() for value in os.getenv(name, default).split(",") if value.strip())
    if values - MODELS.keys():
        raise ValueError(f"Unknown model in {name}")
    return values


# Configured origins are HTTPS bases. The relay appends its fixed API paths
# so URLs supplied by a caller cannot become upstream targets.
def https_origin(value: str) -> str:
    url = urlsplit(value)
    if (
        url.scheme != "https"
        or not url.hostname
        or url.username is not None
        or url.password is not None
        or url.path not in {"", "/"}
        or url.query
        or url.fragment
    ):
        raise ValueError("Expected an HTTPS service origin")
    return f"https://{url.netloc}"
