"""Validation and immutable manifests for committed PEFT adapters."""

import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from uuid import UUID

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from safetensors import safe_open

from modal_plane.config import MODELS
from modal_plane.contracts import HEX_DIGEST, SLUG_PATTERN, adapter_alias


WEIGHTS = "adapter_model.safetensors"
CONFIG = "adapter_config.json"
MANIFEST = "manifest.json"
ARTIFACT_FILES = (WEIGHTS, CONFIG)
MAX_WEIGHTS_BYTES = 2 * 1024**3
MAX_METADATA_BYTES = 256 * 1024


class ArtifactRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tenant_id: str = Field(pattern=SLUG_PATTERN)
    job_id: UUID
    version: str = Field(pattern=HEX_DIGEST)

    @property
    def path(self) -> str:
        return f"/{self.tenant_id}/{self.job_id}/{self.version}"


def file_digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


# Safetensors entries describe the byte offsets and dtype of each matrix.
# Inspect floating-point exponent bits in bounded chunks, including BF16,
# to reject nonfinite values without allocating full tensors.
def ensure_finite_weights(path: Path):
    exponent = {"F32": ("<u4", 0x7F800000), "F16": ("<u2", 0x7C00), "BF16": ("<u2", 0x7F80)}
    with path.open("rb") as file:
        header_size = int.from_bytes(file.read(8), "little")
        if header_size > 4 * 1024**2:
            raise ValueError("Unexpected safetensors header size")
        header = json.loads(file.read(header_size))
        data_start = file.tell()
        for key, tensor in header.items():
            if key == "__metadata__":
                continue
            dtype = tensor["dtype"]
            if dtype not in exponent:
                raise ValueError("Unsupported LoRA tensor dtype")
            word, mask = exponent[dtype]
            start, end = tensor["data_offsets"]
            file.seek(data_start + start)
            remaining = end - start
            while remaining:
                chunk = file.read(min(remaining, 1024**2))
                if not chunk or np.any((np.frombuffer(chunk, dtype=word) & mask) == mask):
                    raise ValueError("Adapter weights contain invalid or nonfinite values")
                remaining -= len(chunk)


# An adapter must fit the chosen recipe and the paired LoRA matrix shapes.
# Inspect only the PEFT config and SafeTensors, before registration is tried.
def validate_peft(directory: Path, base_model: str) -> int:
    spec = MODELS[base_model]
    config_path = directory / CONFIG
    weights_path = directory / WEIGHTS
    if config_path.stat().st_size > MAX_METADATA_BYTES or weights_path.stat().st_size > MAX_WEIGHTS_BYTES:
        raise ValueError("Adapter file exceeds its size limit")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if (
        config.get("peft_type") != "LORA" or config.get("r") != spec.lora_rank
        or config.get("lora_alpha") != spec.lora_alpha or config.get("bias", "none") != "none"
        or config.get("use_dora") or config.get("rank_pattern") or config.get("modules_to_save")
    ):
        raise ValueError("Adapter settings do not match the selected LoRA recipe")
    source = config.get("base_model_name_or_path") or spec.repo
    if source != spec.repo and not str(source).replace("\\", "/").endswith(f"/snapshots/{spec.revision}"):
        raise ValueError("Adapter configuration refers to a different base")

    with safe_open(weights_path, framework="numpy") as weights:
        keys = set(weights.keys())
        matrices = {key[:-len(".lora_A.weight")] for key in keys if key.endswith(".lora_A.weight")}
        if not matrices or len(keys) != 2 * len(matrices):
            raise ValueError("Adapter must contain complete LoRA A/B pairs")
        for layer in matrices:
            left = weights.get_slice(f"{layer}.lora_A.weight").get_shape()
            right = weights.get_slice(f"{layer}.lora_B.weight").get_shape()
            if len(left) != 2 or len(right) != 2 or left[0] != spec.lora_rank or right[1] != spec.lora_rank:
                raise ValueError("Unexpected LoRA matrix shape")
    ensure_finite_weights(weights_path)
    return len(keys)


def make_manifest(directory: Path, job: dict) -> dict:
    spec = MODELS[job["base_model"]]
    tensors = validate_peft(directory, spec.slug)
    checksums = {name: file_digest(directory / name) for name in ARTIFACT_FILES}
    # The version binds the weight and config checksums. Retrying publication
    # can identify the same immutable payload on any inference replica.
    version = hashlib.sha256((checksums[WEIGHTS] + checksums[CONFIG]).encode()).hexdigest()
    alias = adapter_alias(job)
    return {
        "artifact": {"tenant_id": job["tenant_id"], "job_id": job["job_id"], "version": version},
        "tenant_id": job["tenant_id"],
        "base_model": spec.slug,
        "base_revision": spec.revision,
        "alias": alias,
        "engine_alias": alias,
        "rank": spec.lora_rank,
        "tensor_count": tensors,
        "checksums": checksums,
    }


def verify_copy(mount: Path, ref: ArtifactRef, local: Path, base_model: str) -> dict:
    import shutil

    source = mount / ref.path.lstrip("/")
    manifest_path = source / MANIFEST
    if manifest_path.stat().st_size > MAX_METADATA_BYTES:
        raise ValueError("Adapter manifest exceeds its size limit")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    spec = MODELS[base_model]
    alias = manifest["alias"]
    prefix = f"ft-{ref.tenant_id}-"
    suffix = f"-{ref.job_id}"
    adapter_name = alias.removeprefix(prefix).removesuffix(suffix)
    if (
        ArtifactRef.model_validate(manifest["artifact"]) != ref
        or manifest["tenant_id"] != ref.tenant_id
        or manifest["base_model"] != spec.slug
        or manifest["base_revision"] != spec.revision
        or manifest["rank"] != spec.lora_rank
        or alias != manifest["engine_alias"]
        or alias != f"{prefix}{adapter_name}{suffix}"
        or not re.fullmatch(SLUG_PATTERN, adapter_name)
    ):
        raise ValueError("Adapter manifest does not match the requested base or artifact")
    # Copy verified artifacts off the mounted Volume. A later Volume reload
    # can then make new adapters visible without an engine holding its files.
    for name in ARTIFACT_FILES:
        max_bytes = MAX_WEIGHTS_BYTES if name == WEIGHTS else MAX_METADATA_BYTES
        if (source / name).stat().st_size > max_bytes:
            raise ValueError("Adapter file exceeds its size limit")
        shutil.copyfile(source / name, local / name)
        if file_digest(local / name) != manifest["checksums"][name]:
            raise ValueError("Adapter checksum failed")
    expected_version = hashlib.sha256(
        (manifest["checksums"][WEIGHTS] + manifest["checksums"][CONFIG]).encode()
    ).hexdigest()
    if ref.version != expected_version:
        raise ValueError("Adapter version does not match its contents")
    return manifest


# Only use complete PEFT pairs inside the run's committed checkpoint root.
# Native checkpoint formats require a separately qualified conversion path.
def adapter_candidates(entries, checkpoint_root: str) -> list[tuple[int, str]]:
    root = PurePosixPath(checkpoint_root)
    files = {}
    for entry in entries:
        path = PurePosixPath("/" + entry.path.lstrip("/"))
        if path.name in ARTIFACT_FILES and path.is_relative_to(root):
            files.setdefault(path.parent, set()).add(path.name)
    results = []
    for folder, names in files.items():
        relative = folder.relative_to(root)
        if not relative.parts:
            continue
        match = re.fullmatch(r"iter_(\d+)", relative.parts[0])
        if match and names == set(ARTIFACT_FILES) and len(relative.parts) <= 3:
            results.append((int(match[1]), str(folder)))
    return sorted(results, reverse=True)
