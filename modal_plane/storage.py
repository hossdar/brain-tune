"""Storage operations shared by the public API and the CPU training worker."""

from contextlib import asynccontextmanager
from pathlib import Path

import anyio
import modal

from modal_plane.config import ADAPTERS_DICT, CLAIMS_DICT, DATASET_VOLUME, DATASETS_DICT, JOBS_DICT
from modal_plane.contracts import RequestError, dataset_path


class ModalStore:
    def __init__(self):
        self.datasets = modal.Dict.from_name(DATASETS_DICT)
        self.jobs = modal.Dict.from_name(JOBS_DICT)
        self.claims = modal.Dict.from_name(CLAIMS_DICT)
        self.adapters = modal.Dict.from_name(ADAPTERS_DICT)
        self.dataset_volume = modal.Volume.from_name(DATASET_VOLUME)

    # Modal Dict's conditional write is shared across API replicas. Hold this
    # slot only while consuming and committing an upload for this tenant.
    @asynccontextmanager
    async def upload_slot(self, tenant_id: str):
        key = f"upload:{tenant_id}"
        if not await self.claims.put.aio(key, True, skip_if_exists=True):
            raise RequestError(429, "upload_limit", "An upload is already in progress for this tenant.")
        try:
            yield
        finally:
            with anyio.CancelScope(shield=True):
                await self.claims.pop.aio(key, None)

    # Volume durability comes first. Publishing the metadata afterward keeps
    # jobs from resolving uploads that have not finished committing.
    async def commit_dataset(self, tenant_id: str, dataset_id: str, path: Path, metadata: dict):
        remote_path = dataset_path(tenant_id, dataset_id)
        async with self.dataset_volume.batch_upload.aio() as batch:
            batch.put_file(path, remote_path)
        await self.datasets.put.aio((tenant_id, dataset_id), metadata)

    async def get_dataset(self, tenant_id: str, dataset_id: str):
        return await self.datasets.get.aio((tenant_id, dataset_id))

    # A racing request reads the winner's record. The API compares the stored
    # parameters with the replay and dispatches training only for the winner.
    async def create_job(self, record: dict):
        job_id = record["job_id"]
        created = await self.jobs.put.aio(job_id, record, skip_if_exists=True)
        return (record if created else await self.jobs.get.aio(job_id)), created

    async def get_job(self, job_id: str):
        return await self.jobs.get.aio(job_id)

    async def get_adapter(self, tenant_id: str, alias: str):
        return await self.adapters.get.aio((tenant_id, alias))

    def update_job(self, record: dict, **fields):
        record.update(fields)
        self.jobs.put(record["job_id"], record)
