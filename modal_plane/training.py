"""SaaS job coordination around the installed Dojo training lifecycle."""

import json
import logging
import math
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import modal
from modal.exception import Error as ModalError
from modal_dojo import TrainingRun
from modal_dojo.common.run import TrainingRunStatus, checkpoint_location
from modal_dojo.common.run_summary import build_run_summary
from modal_dojo.common.checkpoint import volume_relative_path
from modal_dojo.utils.metadata import MetadataStore, vol_get_summary_items

from modal_plane.artifacts import ARTIFACT_FILES, MANIFEST, ArtifactRef, adapter_candidates, make_manifest
from modal_plane.config import (
    ADAPTER_VOLUME, GLOBAL_BATCH_SIZE, HF_CACHE, MAX_JOB_SECONDS, MODELS, SFT_WORKER_TIMEOUT, https_origin,
)
from modal_plane.contracts import TRAINING_DATA_ADAPTER, RequestError, dataset_path, retryable_publication
from modal_plane.datasets import prepare_training_data
from modal_plane.recipes import TrainingDataset, make_sft_config


logger = logging.getLogger(__name__)
MAX_EXPORT_BYTES = 2 * 1024**3


def update(store, job, state=None, **fields):
    if state is not None:
        fields["state"] = state
    store.update_job(job, heartbeat_at=datetime.now(UTC).isoformat(), **fields)


def read_to_file(volume, remote_path: str, path: Path, *, max_bytes: int):
    count = 0
    with path.open("wb") as output:
        for chunk in volume.read_file(remote_path):
            count += len(chunk)
            if count > max_bytes:
                raise ValueError("Volume file exceeds the allowed size")
            output.write(chunk)


# Validate against the actual pinned tokenizer and bound the requested
# horizon on CPU before creating a paid launch claim. Keep train and holdout
# snapshots together so retries operate on the same validated split.
def preflight(store, job, directory: Path, max_updates: int, *, prepare_model=None):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    from modal_plane.config import UPLOAD_BYTES

    spec = MODELS[job["base_model"]]
    raw, training, holdout = (directory / name for name in ("source.jsonl", "train.jsonl", "holdout.jsonl"))
    read_to_file(
        store.dataset_volume, dataset_path(job["tenant_id"], job["dataset_id"]), raw, max_bytes=UPLOAD_BYTES,
    )
    if prepare_model is not None:
        prepare_model(spec.slug)
    tokenizer_dir = snapshot_download(spec.repo, revision=spec.revision, cache_dir=f"{HF_CACHE}/hub", local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    mapping = TRAINING_DATA_ADAPTER.validate_python(job["training_data"]) if "training_data" in job else None
    report = prepare_training_data(raw, training, holdout, tokenizer, spec, job["dataset_sha256"], training_data=mapping)
    estimated_updates = math.ceil(report["training_rows"] / GLOBAL_BATCH_SIZE) * job["epochs"]
    if estimated_updates > max_updates:
        raise RequestError(422, "update_limit", "The requested training horizon exceeds the job limit.")

    prefix = f"/{job['tenant_id']}/{job['job_id']}/validated"
    with store.dataset_volume.batch_upload(force=True) as batch:
        batch.put_file(training, f"{prefix}/train.jsonl")
        batch.put_file(holdout, f"{prefix}/holdout.jsonl")
    update(store, job, "queued", validation=report)
    return training


def wait_for_dojo(store, job, run: TrainingRun, *, deadline: float) -> TrainingRun:
    """Wait through Dojo and mirror its progress into the caller's job record."""
    while (remaining := deadline - time.time()) > 0:
        try:
            return run.result(timeout=min(5, remaining))
        except TimeoutError:
            try:
                snapshot = TrainingRun.from_id(run.training_run_id)
            except (OSError, ModalError):
                # A status lookup failure does not determine the outcome of the run.
                continue
            if snapshot.status in {TrainingRunStatus.FAILED, TrainingRunStatus.CANCELLED, TrainingRunStatus.STOPPED}:
                raise RuntimeError("Dojo run did not finish successfully") from None
            progress = build_run_summary(snapshot.model_dump()).framework_progress
            fields = {}
            if progress is not None:
                fields["dojo_phase"] = progress.phase
                if progress.total is not None:
                    fields["total_updates"] = progress.total
                if progress.current is not None:
                    fields["completed_updates"] = max(job.get("completed_updates", 0), progress.current - 1)
            loss = snapshot.metrics.get("train/loss", snapshot.metrics.get("loss"))
            if isinstance(loss, (int, float)) and not isinstance(loss, bool):
                if not math.isfinite(loss):
                    raise ValueError("The trainer reported nonfinite loss")
                fields["loss"] = loss
            update(store, job, **fields)
    raise TimeoutError("The job exceeded its runtime limit")


# Dojo owns checkpoint creation. Publication copies a complete PEFT pair
# from its run record and verifies it before assigning a tenant alias.
def copy_committed_peft(run: TrainingRun, job, directory: Path, target_volume) -> dict:
    location = checkpoint_location(run)
    if location is None:
        raise ValueError("Dojo did not report its checkpoint location")
    checkpoint_dir, volume_name, mount_path = location
    checkpoint_root = "/" + volume_relative_path(checkpoint_dir, mount_path).lstrip("/")
    source = modal.Volume.from_name(volume_name)
    candidates = adapter_candidates(source.listdir(checkpoint_root, recursive=True), checkpoint_root)
    if not candidates:
        raise ValueError("Dojo did not commit a compatible PEFT adapter")
    iteration, candidate = candidates[0]
    for name in ARTIFACT_FILES:
        read_to_file(source, f"{candidate}/{name}", directory / name, max_bytes=MAX_EXPORT_BYTES)
    manifest = make_manifest(directory, job)
    manifest["checkpoint_iteration"] = iteration
    (directory / MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    artifact = ArtifactRef.model_validate(manifest["artifact"])
    with target_volume.batch_upload() as batch:
        for name in (*ARTIFACT_FILES, MANIFEST):
            batch.put_file(directory / name, f"{artifact.path}/{name}")
    return manifest


# Keep the probe and public readiness separate. A failed probe leaves the
# artifact available for a publication retry without another training run.
def publish(store, job, settings, publisher_secret: str):
    manifest = job["manifest"]
    update(store, job, "publishing", publish_attempts=job.get("publish_attempts", 0) + 1, error_code=None)
    if not publisher_secret or not settings.proxy_headers:
        raise ValueError("Publisher credentials are not configured")
    origin = settings.model_origins[job["base_model"]]
    with httpx.Client(timeout=httpx.Timeout(120, connect=10)) as client:
        response = client.post(
            f"{origin}/internal/adapters/verify",
            json=manifest["artifact"],
            headers={**settings.proxy_headers, "X-Origin-Verify": publisher_secret},
        )
        response.raise_for_status()
        result = response.json()
        if result.get("model_alias") != manifest["alias"] or result.get("artifact_version") != manifest["artifact"]["version"]:
            raise ValueError("Live adapter probe returned a different artifact")
    store.adapters.put((job["tenant_id"], manifest["alias"]), {**manifest, "ready": True})
    receipt = {
        field: job[field]
        for field in (
            "job_id", "base_model", "dojo_run_id", "modal_app_id", "modal_call_id",
            "dataset_sha256", "epochs", "validation", "completed_updates", "total_updates", "loss",
        )
        if field in job
    }
    receipt.update(
        state="ready", base_revision=manifest["base_revision"], rank=manifest["rank"],
        checkpoint_iteration=manifest["checkpoint_iteration"], checksums=manifest["checksums"],
        model_alias=manifest["alias"], publication_verified_at=datetime.now(UTC).isoformat(),
    )
    update(store, job, "ready", model_alias=manifest["alias"], receipt=receipt)


def configure_dojo_dashboard():
    from modal_dojo.common.config import save_dashboard_url

    # Dashboard setup is performed in the target workspace beforehand. The SDK
    # consults this local config from inside the worker, separate from the dev PC.
    origin = https_origin(os.getenv("SFT_DOJO_DASHBOARD_ORIGIN", ""))
    if not os.getenv("MODAL_KEY", "").strip() or not os.getenv("MODAL_SECRET", "").strip():
        raise ValueError("Dojo Dashboard proxy credentials are required")
    save_dashboard_url(origin, proxy_auth=True)


def process_job(store, job_id: str, settings, publisher_secret: str, *, max_updates: int, prepare_model=None):
    # The work claim serializes workers for this job. The durable launch claim
    # preserves the one-launch guarantee even after the work claim is released.
    work_claim, launch_claim = f"work:{job_id}", f"launch:{job_id}"
    if not store.claims.put(work_claim, time.time(), skip_if_exists=True):
        return

    job = None
    run = None
    glm_slot = False
    launch_unconfirmed = False
    try:
        job = store.jobs.get(job_id)
        if job is None:
            return
        # A retryable publication state can bypass dataset and GPU work.
        # The manifest identifies the existing immutable adapter.
        if retryable_publication(job):
            publish(store, job, settings, publisher_secret)
            return
        if job["state"] not in {"accepted", "queued"} or store.claims.get(launch_claim):
            return
        if job["base_model"] not in settings.enabled_sft:
            update(store, job, "rejected", error_code="training_unavailable")
            return
        if job["base_model"] == "glm-5.3-flash":
            glm_slot = store.claims.put("slot:glm-training", job_id, skip_if_exists=True)
            if not glm_slot:
                update(store, job, "queued")
                return

        update(store, job, "validating")
        configure_dojo_dashboard()
        with TemporaryDirectory() as work:
            directory = Path(work)
            data = preflight(store, job, directory, max_updates, prepare_model=prepare_model)
            group_id = f"sft-{job_id}"
            config = make_sft_config(
                job["base_model"], TrainingDataset(data), epochs=job["epochs"],
                steps=staging_steps(job), group_id=group_id,
            )
            deadline = time.time() + MAX_JOB_SECONDS
            if not store.claims.put(launch_claim, True, skip_if_exists=True):
                return
            update(store, job, "launching", deadline=deadline, dojo_group_id=group_id)
            launch_unconfirmed = True
            run = config.launch(show_output=False)
            launch_unconfirmed = False
            update(
                store, job, "training", dojo_run_id=run.training_run_id,
                modal_app_id=run.modal_app_id, modal_call_id=run.function_call_id,
            )
            completed = wait_for_dojo(store, job, run, deadline=deadline)
            run = None  # TrainingRun.result() stopped the successful Dojo app.
            update(store, job, "exporting")
            manifest = copy_committed_peft(completed, job, directory, modal.Volume.from_name(ADAPTER_VOLUME))
            update(store, job, manifest=manifest, publish_attempts=0)
            publish(store, job, settings, publisher_secret)
    except RequestError as error:
        update(store, job, "rejected", error_code=error.code, error_line=error.line)
    except TimeoutError:
        if job is not None:
            update(store, job, "cancelled", error_code="runtime_limit")
    except Exception as error:
        if job is not None:
            state = job["state"]
            logger.warning("Job %s failed during %s (%s)", job_id, state, type(error).__name__)
            if launch_unconfirmed:
                update(store, job, error_code="launch_unconfirmed")
            else:
                terminal = "publish_failed" if state == "publishing" else "failed"
                update(store, job, terminal, error_code=f"{state}_failed")
    finally:
        try:
            if run is not None:
                run.close()
        finally:
            if glm_slot and not launch_unconfirmed:
                store.claims.pop("slot:glm-training", None)
            store.claims.pop(work_claim, None)


# Restrict deterministic proof lengths to the synthetic fixture in staging.
# Production and other datasets continue to use the caller's epoch count.
def staging_steps(job: dict) -> int | None:
    steps = os.getenv("SFT_STAGING_UPDATES")
    if (
        steps is None or os.getenv("SFT_ENVIRONMENT_KIND") != "staging"
        or job["tenant_id"] != os.getenv("SFT_FIXTURE_TENANT")
        or job["dataset_sha256"] != os.getenv("SFT_FIXTURE_SHA256")
    ):
        return None
    return int(steps)


def find_dojo_run(job) -> TrainingRun:
    if run_id := job.get("dojo_run_id"):
        return TrainingRun.from_id(run_id)
    # The launch may have succeeded before the SaaS worker received the run ID.
    group_id = job["dojo_group_id"]
    records = vol_get_summary_items(MetadataStore.TRAINING_RUNS_SUMMARY) or []
    runs = [summary for record in records if (summary := build_run_summary(record)).group_id == group_id]
    if len(runs) != 1:
        raise LookupError("Dojo launch could not be attributed to a unique run")
    return TrainingRun.from_id(runs[0].training_run_id)


# Recover one submitted job. If Dojo may have accepted a launch, find that
# existing run and release its capacity before changing the job state.
def reconcile_job(store, enqueue, job, *, now: float):
    job_id = job["job_id"]
    work_claim, launch_claim = f"work:{job_id}", f"launch:{job_id}"
    started = store.claims.get(work_claim)
    working = bool(started)
    state = job["state"]
    if (
        isinstance(started, (int, float)) and not isinstance(started, bool)
        and now > started + SFT_WORKER_TIMEOUT + 60
    ):
        # The enclosing Modal function's hard timeout has elapsed.
        store.claims.pop(work_claim, None)
        working = False
        if state in {"accepted", "validating", "queued"} and not store.claims.get(launch_claim):
            if store.claims.get("slot:glm-training") == job_id:
                store.claims.pop("slot:glm-training", None)
            update(store, job, "accepted")
            state = "accepted"
        elif state in {"exporting", "publishing"}:
            if store.claims.get("slot:glm-training") == job_id:
                store.claims.pop("slot:glm-training", None)
            state = "publish_failed" if job.get("manifest") else "failed"
            update(store, job, state, error_code="worker_interrupted")
    if not working and (
        (state in {"accepted", "queued"} and not store.claims.get(launch_claim))
        or retryable_publication(job)
    ):
        enqueue(job_id)
    elif state in {"launching", "training"} and now > job.get("deadline", float("inf")):
        try:
            configure_dojo_dashboard()
            run = find_dojo_run(job)
            if run.function_call_id:
                run.function_call.cancel(terminate_containers=True)
            if run.modal_app_id:
                run.close()
                if not working and store.claims.get("slot:glm-training") == job_id:
                    store.claims.pop("slot:glm-training", None)
            if not working:
                update(store, job, "cancelled", error_code="runtime_limit")
        except Exception as error:
            # A failed lookup cannot establish whether the paid launch happened.
            logger.warning("Overdue job %s still needs reconciliation (%s)", job_id, type(error).__name__)

