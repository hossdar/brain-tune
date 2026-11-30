"""Public request validation, tenant identities, and deterministic storage keys."""

import hashlib
import hmac
import json
import re
from dataclasses import dataclass
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator


SLUG_PATTERN = r"^[a-z0-9][a-z0-9-]{0,31}$"
HEX_DIGEST = r"^[a-f0-9]{64}$"
BaseModelSlug = Literal["qwen3-0.6b", "glm-5.3-flash"]
TERMINAL_STATES = frozenset({"ready", "rejected", "failed", "publish_failed", "cancelled"})
PUBLIC_JOB_FIELDS = (
    "job_id", "base_model", "state", "completed_updates", "total_updates",
    "loss", "heartbeat_at", "error_code", "error_line", "model_alias",
)


def retryable_publication(job: dict) -> bool:
    return job["state"] == "publish_failed" and bool(job.get("manifest")) and job.get("publish_attempts", 0) < 3


def needs_supervision(job: dict) -> bool:
    return job["state"] not in TERMINAL_STATES or retryable_publication(job)


class RequestError(Exception):
    def __init__(self, status: int, code: str, message: str, *, line: int | None = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.line = line


JsonPointer = Annotated[str, Field(pattern=r"^(?:/(?:[^~/]|~[01])*)*$")]


class ConversationTrainingData(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["conversation"] = "conversation"
    messages_path: JsonPointer = "/messages"


class PromptCompletionTrainingData(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["prompt_completion"]
    prompt_path: JsonPointer
    completion_path: JsonPointer


class RecordCompletionTrainingData(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["record_completion"]
    prompt: str

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Supply a nonempty instruction")
        value.encode("utf-8")
        return value


TrainingData = Annotated[
    ConversationTrainingData | PromptCompletionTrainingData | RecordCompletionTrainingData,
    Field(discriminator="mode"),
]
TRAINING_DATA_ADAPTER = TypeAdapter(TrainingData)


# The public training horizon is expressed in epochs. Internal fixture
# controls and GPU recipe parameters are excluded by the request schema.
class StartJob(BaseModel):
    model_config = ConfigDict(extra="forbid")
    base_model: BaseModelSlug
    dataset_id: UUID
    dataset_sha256: str = Field(pattern=HEX_DIGEST)
    adapter_name: str = Field(pattern=SLUG_PATTERN)
    epochs: int = Field(default=1, strict=True, ge=1, le=3)
    training_data: TrainingData = Field(default_factory=ConversationTrainingData)


@dataclass(frozen=True)
class Tenant:
    id: str
    scopes: frozenset[str]


class TenantKeys:
    """The secret maps SHA-256 digests of high-entropy SaaS keys to tenant scopes."""

    def __init__(self, raw_config: str):
        config = json.loads(raw_config)
        self.keys = {}
        for digest, entry in config.items():
            if not re.fullmatch(HEX_DIGEST, digest) or not re.fullmatch(SLUG_PATTERN, entry["tenant_id"]):
                raise ValueError("Invalid SaaS key configuration")
            scopes = entry["scopes"]
            if not isinstance(scopes, list) or any(not isinstance(scope, str) for scope in scopes):
                raise ValueError("Invalid SaaS key scopes")
            self.keys[digest] = Tenant(entry["tenant_id"], frozenset(scopes))

    def authenticate(self, authorization: str, scope: str) -> Tenant:
        scheme, _, value = authorization.partition(" ")
        if scheme.lower() != "bearer" or not value or len(value) > 512:
            raise RequestError(401, "invalid_api_key", "A valid SaaS API key is required.")
        digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
        tenant = next(
            (tenant for key, tenant in self.keys.items() if hmac.compare_digest(key, digest)),
            None,
        )
        if tenant is None:
            raise RequestError(401, "invalid_api_key", "A valid SaaS API key is required.")
        if scope not in tenant.scopes:
            raise RequestError(403, "insufficient_scope", "This API key does not grant that action.")
        return tenant


# A tenant-scoped stable ID lets concurrent retries address one job record.
# The original idempotency key is not stored in the job or exposed in status.
def request_identity(tenant_id: str, key: str) -> str:
    digest = hashlib.sha256(f"{tenant_id}\0{key}".encode()).digest()
    return str(UUID(bytes=digest[:16], version=4))


def dataset_path(tenant_id: str, dataset_id: str) -> str:
    return f"/{tenant_id}/{UUID(dataset_id)}/dataset.jsonl"


def adapter_alias(job: dict) -> str:
    return f"ft-{job['tenant_id']}-{job['adapter_name']}-{job['job_id']}"
