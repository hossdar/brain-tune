# Modal Inference and Dojo SFT

**Product requirements document** · **Draft for review** · **2026-11-29**

A SaaS caller uses one HTTPS host and one tenant API key to upload a training dataset, fine-tune Qwen3-0.6B or GLM-5.3-Flash, and call the resulting model. The job status response supplies the model alias and OpenAI-compatible inference base URL once the adapter has passed a live completion check. Qwen3-0.6B is the first delivery milestone. [Implementation plan](Modal-Inference-and-Dojo-SFT-Implementation-Plan.md)

## Product requirements

| ID | Feature | Caller outcome |
| --- | --- | --- |
| F1 | Self-service dataset upload | The caller POSTs JSONL with one valid JSON value per line and receives a committed dataset ID and SHA-256 digest. |
| F2 | Model-selectable SFT | The caller chooses a base model, supplies a dataset reference and adapter name, and selects one to three epochs. The default is one epoch. |
| F3 | Asynchronous job tracking | Job submission returns a job ID promptly. The caller polls that job for its state, available training progress and any safe error details. Retrying the same submission with its original idempotency key returns the original job. |
| F4 | Automatic adapter publication | When training finishes, the service releases the training GPUs, exports and verifies the LoRA adapter, commits it to storage and loads it into the matching inference engine. |
| F5 | Fine-tuned chat inference | A ready job returns `model_alias` and `inference_base_url`. The caller uses those values with the original SaaS key to request JSON or streamed chat completions. |
| F6 | Tenant isolation | The service derives ownership from the authenticated tenant. Dataset, job and adapter references resolve only within that tenant. Workspace credentials and private engine URLs stay inside Modal. |
| F7 | On-demand GPU capacity | The two inference engines scale to zero when idle. Dojo GPUs are allocated for individual training jobs and released when a job finishes or is stopped. |
| F8 | On-demand Dojo Dashboard | The private CPU web function receives live SFT progress. It starts on a request and scales to zero when idle. |

## Model offering

| | Qwen3-0.6B | GLM-5.3-Flash |
| --- | --- | --- |
| Caller’s `base_model` value | `qwen3-0.6b` | `glm-5.3-flash` |
| Base weights | `Qwen/Qwen3-0.6B` | `zai-org/GLM-5.3-Flash` |
| Dojo SFT recipe | Miles Bridge LoRA, rank 32, alpha 64, one H100 | Miles native LoRA, rank 16, alpha 32, two nodes with eight H200s each |
| Initial training limit per example | 4,096 tokens. Enable up to 8,192 after the boundary check passes. | 4,096 tokens. The 32,768-token training target is deferred. |
| Private vLLM engine | One L4, BF16, tensor parallelism 1 | Four B300s, FP8 base weights, text-only serving, tensor parallelism 4 |
| Inference context | 32,768 tokens including generation | 131,072 tokens including generation |
| Inference idle window | 60 seconds, warm floor zero | 180 seconds, warm floor zero |
| Staging evidence | One proof update, then a separate two-update smoke run | One proof update, reusing a verified converted checkpoint when available |

Customer job update counts depend on the validated dataset, effective batch size and requested epochs. The staging update counts apply to the internal proof fixture. Each inference engine starts with at most one replica. A continuously warm GLM configuration requires a separate budget decision. [Model settings and staging limits](Modal-Inference-and-Dojo-SFT-Implementation-Plan.md)

## Services and ownership

| Service | Responsibility |
| --- | --- |
| Public CPU SaaS API | Runs in `modal-dojo-sft`. Authenticates tenant keys, accepts uploads and job requests, returns status, and relays public chat traffic. |
| CPU job launcher and reconciler | Validate the committed dataset, enforce quotas and deadlines, launch via Dojo, and project its progress into the SaaS status API. A Dojo group ID links interrupted launches to their run records. |
| Private Dojo Dashboard | Accepts Dojo progress updates and serves the Dashboard page. Summary compaction and orphaned-run reconciliation are available as on-demand CPU functions. Their schedules are disabled. |
| Ephemeral Dojo GPU job | Uses the installed Modal Dojo package to run the selected Miles recipe on the pinned base and validated dataset. Dojo commits its training checkpoint and releases the GPU run at completion or stop. |
| Adapter exporter and publisher | Validates the committed PEFT weights and configuration, commits an immutable version, and requests a live probe before exposing the ready alias. |
| Private vLLM origins | Run separately for Qwen and GLM in `modal-inference`. Enforce model and tenant boundaries, recover committed adapters on fresh replicas, and serve the completion. |
| Modal storage and state | Volumes hold pinned base weights, uploaded datasets, checkpoints and committed adapters. Modal Dict records tenant dataset references, jobs, idempotency claims and ready aliases. |

A Modal Dict stores records by key and shares them across containers. The status endpoint reads a job record by its job ID, and chat looks up a ready adapter by tenant and alias. A Dict record expires after seven days without reads or writes. Under the current implementation, an expired alias or job record can return `404` even while its files remain in a Volume. [Storage examples](Modal-Deployment-Prerequisites.md#dicts) · [Dict entry lifetime](https://modal.com/docs/sdk/py/latest/Dict)

### Inference image specification

| Setting | Required behavior |
| --- | --- |
| Base image | Qwen and GLM share the Linux amd64 `vllm/vllm-openai:v0.34.0` image pinned by digest. [Image pin](../modal_plane/models.toml) |
| Python interpreter | `/usr/local/bin/python` points to the image's existing `/usr/bin/python3`. Modal can discover `python` on `PATH` and use the Python environment that ships with the image. |
| Startup | The image declares `ENTRYPOINT []`. Modal starts the ASGI worker, which launches `vllm serve` on `127.0.0.1:8000` for the selected model. |

### Dojo Dashboard scaling specification

| Setting | Staging and production baseline | Behavior |
| --- | --- | --- |
| `min_containers` | `0` | The web function starts on an HTTP request, such as a training update or someone opening the private Dashboard. It can reach zero containers when idle. |
| `scaledown_window` | `60` seconds | The `-DashboardIdleSeconds` deployment flag sets the maximum time a container can stay idle after the last request finishes. [Dashboard deployment step](Modal-Deployment-Prerequisites.md#when-ready-to-deploy) |

The public SFT API and its CPU worker and cache writer use a 60-second idle window with a zero warm floor. Recovery is scoped to accepted jobs. A per-job CPU supervisor handles interrupted work, overdue runs and publication retries, then exits. A status poll or exact replay can resume interrupted dispatch. The apps remain deployed and reachable while their container counts fall to zero.

### Dojo integration and current qualification

During validation, the worker uses Dojo 0.1.3’s model classes and `download()` if the selected revision is missing from the shared Hugging Face cache. The download runs on CPU. Later jobs reuse the committed weights and tokenizer. The worker uses a `DatasetConfig` adapter to supply validated tenant rows and `TrainConfig.launch()` and `TrainingRun.result()` for the GPU run. The SaaS layer publishes job status and tenant-owned adapter aliases from those results. Qwen’s settings use the Miles Bridge recipe. GLM uses Dojo’s packaged native Miles preset. [Dojo training SDK](https://dojo.modal.dev/guides/training)

The PEFT publisher accepts complete adapter pairs and verifies their model identity and checksums. A lost registration response retries the same verified files. Live GPU qualification is pending. GLM publication remains gated on its SFT loss mask, native-checkpoint compatibility and a successful vLLM completion. [Implementation status](Modal-Inference-and-Dojo-SFT-Implementation-Plan.md)

## Conceptual architecture

```mermaid
flowchart TB
    subgraph CallerSide["Caller side"]
        C["SaaS caller or OpenAI-compatible SDK"]
    end

    subgraph ModalSide["Modal side"]
        subgraph Public["Public CPU SaaS API"]
            U["Dataset upload"]
            A["SFT jobs and status"]
            H["Chat relay"]
        end
        J["CPU SFT worker"]
        D["Dojo GPU run"]
        R["Tenant job and adapter state"]
        V["Modal Volumes"]
        P["Adapter publisher"]
        E["Private Qwen and GLM vLLM origins"]
    end

    C -->|"1. Upload JSONL"| U
    U -->|"2. Commit validated upload"| V
    C -->|"3. Start an SFT job"| A
    A <-->|"4. Claim the job"| R
    A -->|"5. Dispatch CPU validation"| J
    J -->|"6. Launch the Dojo recipe"| D
    D <-->|"7. Read weights and checkpoint"| V
    D -->|"8. Return the completed run"| J
    J -->|"9. Publish the completed adapter"| P
    P -->|"10. Commit the adapter version"| V
    P <-->|"11. Register and probe"| E
    P -->|"12. Record the ready alias"| R
    C <-->|"13. Poll progress and readiness"| A
    C <-->|"14. Request chat completion"| H
    H <-->|"15. Relay to the selected engine"| E
```

### Numbered architecture legend

1. The caller sends `POST /datasets` and a tenant bearer key.
2. The API hashes and validates the upload, commits it, and returns HTTP `201` with its dataset reference.
3. The caller sends `POST /jobs/start` with the dataset reference, model choice, and idempotency key.
4. The API reserves an idempotency key, records the job, and returns HTTP `202` and a `status_url`.
5. The CPU worker validates the job and dataset before GPU admission.
6. The worker uses `TrainConfig.launch()` with the chosen model recipe and a Dojo group ID.
7. Dojo reads pinned weights from the shared cache and commits its training checkpoint.
8. The worker uses `TrainingRun.result()` to consume the outcome and close the successful Dojo run.
9. The publisher takes the committed PEFT pair from the run and checks the base revision, shapes, and checksums.
10. The publisher stores the verified pair and its manifest under an immutable artifact version.
11. The publisher registers the adapter and runs a completion on the matching private vLLM origin.
12. The successful probe makes the alias available to its tenant.
13. Each authenticated `GET /jobs/{job_id}/status` returns the latest snapshot. The ready response includes the alias and base URL.
14. The caller sends `POST /v1/chat/completions` on the same SaaS host with its alias and bearer key.
15. The relay applies tenant ownership, selects Qwen or GLM, and returns JSON or SSE from the private origin.


## Sequence from upload to a ready model

The [job submission contract](#job-submission) defines the requests and fields shown in this workflow.

```mermaid
sequenceDiagram
    box Caller side
        participant C as SaaS caller
    end
    box Modal side
        participant A as Public CPU API
        participant V as Modal Volumes
        participant J as CPU job worker
        participant D as Dojo GPU job
        participant P as Adapter publisher
        participant E as Private vLLM origin
    end

    C->>A: 1. POST /datasets with bearer key and JSONL
    A->>A: 2. Validate rows and compute SHA-256
    alt Upload accepted
        A->>V: 3. Commit dataset and tenant metadata
        A-->>C: 4. 201 dataset_id and dataset_sha256
        C->>A: 5. POST /jobs/start with base_model and Idempotency-Key
        A-->>C: 6. 202 job_id and status_url
        A->>J: 7. Dispatch CPU preflight
        C->>A: 8. GET /jobs/{job_id}/status
        A-->>C: 9. 200 current state
        alt CPU preflight passes
            J->>D: 10. Start the selected recipe with TrainConfig.launch
            D-->>J: 11. Provide run progress and metrics
            C->>A: 12. GET /jobs/{job_id}/status while training
            A-->>C: 13. 200 latest training snapshot
            alt Dojo run succeeds
                D->>V: 14. Commit the training checkpoint
                D-->>J: 15. Return the result and release training GPUs
                J->>P: 16. Export and publish the adapter
                P->>V: 17. Commit the verified artifact
                P->>E: 18. POST /internal/adapters/verify
                C->>A: 19. GET /jobs/{job_id}/status after publication
                alt Adapter probe passes
                    A-->>C: 20. 200 ready with model_alias and inference_base_url
                else Publication fails
                    A-->>C: 21. 200 publish_failed with safe error code
                end
            else Run fails or reaches its deadline
                C->>A: 22. GET /jobs/{job_id}/status for the outcome
                A-->>C: 23. 200 failed or cancelled
            end
        else CPU preflight rejects the job
            C->>A: 24. GET /jobs/{job_id}/status after validation
            A-->>C: 25. 200 rejected with safe error code
        end
    else Upload rejected
        A-->>C: 26. 413 for size or 422 for invalid data
    end
```

### Numbered sequence legend

1. The caller authenticates with its SaaS key and streams JSONL to the upload endpoint.
2. The API checks byte and row limits, validates roles, and hashes the original upload.
3. The API durably stores the dataset and its tenant ownership.
4. Only a committed upload yields a dataset ID, digest, row count, and byte count.
5. The caller selects Qwen or GLM and submits the dataset ID, digest, adapter name, and optional epochs.
6. The API claims the request once and returns the job reference. An exact retry returns the same job.
7. The worker verifies the digest, tokenizes under the selected base, creates the holdout, and checks job quotas.
8. The caller starts polling with the same key.
9. The latest snapshot can show accepted, validating, or queued while CPU checks or scheduling proceed.
10. Dojo creates the ephemeral GPU run and correlates it to the SaaS job using its group ID.
11. The worker mirrors Dojo progress, completed updates, and available loss in the SaaS job record.
12. Polling continues while the GPU job is starting or training.
13. The response gives the current state, heartbeat, and available update count and loss.
14. Dojo saves the checkpoint on durable storage.
15. The worker consumes the completed run through TrainingRun.result().
16. The publisher reads the committed PEFT pair and builds a manifest.
17. Weights, config, and checksums become an immutable adapter version.
18. The publisher uses internal credentials. The matching origin registers the adapter and runs a completion.
19. The caller continues polling as the adapter moves through exporting and publishing.
20. The verified alias is ready for chat on the public SaaS host.
21. The caller sees a publication failure. A retry can use the committed artifact.
22. The caller polls the accepted job after training ends with an error or deadline.
23. The response reports the job outcome and a safe error code.
24. The caller checks the accepted job’s status.
25. The job terminates during CPU validation before GPU admission.
26. The caller corrects the upload using the response. Invalid rows include their line number.

The ready alias requires a successful live probe. Publication retries reuse an already committed adapter.

## Sequence for fine-tuned chat inference

```mermaid
sequenceDiagram
    box Caller side
        participant C as SaaS caller
    end
    box Modal side
        participant A as Public CPU API
        participant R as Ready alias registry
        participant E as Private Qwen or GLM origin
        participant V as Adapter Volume
    end

    C->>A: 1. POST /v1/chat/completions with bearer key and model alias
    A->>A: 2. Authenticate tenant and validate chat request
    alt Tenant key or scope denied
        A-->>C: 3. 401 or 403 with OpenAI-compatible error
    else Tenant authorized
        A->>R: 4. Find ready alias for the authenticated tenant
        alt Alias is ready and belongs to the tenant
            A->>E: 5. Relay with Modal proxy authentication
            opt Fresh replica needs this adapter
                E->>V: 6. Reload and read matching committed adapter
                V-->>E: 7. Return verified configuration and weights
                E->>E: 8. Register the immutable adapter
            end
            alt JSON response
                E-->>A: 9. 200 OpenAI-compatible completion JSON
                A-->>C: 10. 200 application/json
            else Streaming response
                E-->>A: 11. 200 SSE data and final usage when requested
                A-->>C: 12. 200 text/event-stream with chunks and DONE
            end
        else Alias unavailable to this tenant
            A-->>C: 13. 404 with OpenAI-compatible error
        end
    end
```

### Numbered sequence legend

1. The caller appends `/chat/completions` to the job’s `inference_base_url` and puts `model_alias` in `model`.
2. The API checks the inference scope and request size before reaching the registry or a GPU.
3. The caller receives an authentication or authorization error without GPU work.
4. The registry maps the caller’s alias to its committed artifact and selected base.
5. The CPU relay selects the matching private origin and attaches server-side credentials.
6. The origin reads the artifact for the expected base revision and checks its manifest.
7. The origin copies the checked PEFT pair locally.
8. A replacement replica registers the adapter. An ambiguous load can retry with the same verified files.
9. The private engine returns the generated completion.
10. The SaaS relay returns the nonstreaming response.
11. The private engine emits completion chunks, optional usage, and the final marker.
12. The relay forwards SSE in order and closes its upstream stream on caller disconnect.
13. Unknown, unpublished, and cross-tenant aliases return the same error without GPU work.

The SaaS API selects the origin. The caller uses one public host and one SaaS key across both models.


## Public HTTP vocabulary

Let `origin` be the deployed SaaS HTTPS origin, for example `https://<sft-control-host>.modal.run`. Dataset, job and chat endpoints use `Authorization: Bearer <saas-api-key>`. The status response’s `inference_base_url` is the same origin with `/v1` appended.

| Method and path | Request | Success |
| --- | --- | --- |
| `GET /` | Open the public SaaS origin. No bearer key is required. | `200 OK` with `{"service":"brain-tune-sft","status":"ok"}`. This confirms the CPU API responds. |
| `POST /datasets` | Raw UTF-8 JSONL with `Content-Type: application/x-ndjson` | `201 Created` with `dataset_id`, `dataset_sha256`, `row_count` and `size_bytes` |
| `POST /jobs/start` | JSON with `base_model`, `dataset_id`, `dataset_sha256`, `adapter_name` and optional `epochs` and `training_data`. Set the `Idempotency-Key` header. | `202 Accepted` with `job_id`, `base_model`, `state` and `status_url` |
| `GET /jobs/{job_id}/status` | Poll the returned `status_url` with the bearer key | `200 OK` with job state and available progress. A ready job includes `model_alias` and `inference_base_url`. |
| `POST /v1/chat/completions` | JSON with `model` set to the returned alias and a `messages` array. Set `stream` to `true` for SSE. | `200 OK` with an OpenAI-compatible JSON completion or `text/event-stream` |

### Dataset upload

Use the [upload request in the caller contract](#upload-the-dataset) to obtain the dataset ID and digest for job submission.

### Job submission

#### Upload the dataset

Send the file as the raw body of `POST /datasets` on the public SFT origin. Use the caller's SaaS key with `sft:write` scope.

```http
POST /datasets
Authorization: Bearer <SAAS_API_KEY>
Content-Type: application/x-ndjson
```

Each physical line must contain one valid UTF-8 JSON value. Objects, arrays, strings, numbers, booleans and `null` are valid. The upload limit is 64 MiB and the line limit is 256 KiB. The API checks syntax and commits the original bytes. It returns `201 Created` with `dataset_id`, `dataset_sha256`, `row_count` and `size_bytes`. Keep the ID and digest for the job request.

#### Submit a training job

Use the same public SFT origin and a SaaS key with `sft:write` scope.

```http
POST /jobs/start
Authorization: Bearer <SAAS_API_KEY>
Content-Type: application/json
Idempotency-Key: <unique-key-for-this-job>
```

| JSON field | Type | Required | Default | Contract |
| --- | --- | --- | --- | --- |
| `base_model` | String | Yes | — | `qwen3-0.6b` or `glm-5.3-flash`. The selected model must be enabled for training in this deployment. |
| `dataset_id` | UUID string | Yes | — | Use the ID returned by `POST /datasets` for the same tenant. |
| `dataset_sha256` | String | Yes | — | Use the 64-character lowercase hexadecimal digest returned by the upload. |
| `adapter_name` | String | Yes | — | Choose 1–32 characters. Use ASCII lowercase letters (`a–z`), digits (`0–9`), and hyphens. Start with a letter or digit. `inventory-qa` and `support-v1` are valid. `Inventory_QA` and `-inventory` are invalid. |
| `epochs` | Integer | No | `1` | Allowed values are `1`, `2` and `3`. |
| `training_data` | Object | No | `conversation` using `/messages` | Defines how Brain Tune turns each uploaded JSONL row into a training input and its expected answer. See the [object definition](#training-data-object) and the [table by dataset shape](#training-data-by-dataset-shape). |

#### Training data object

`training_data` is a JSON object inside the `POST /jobs/start` request body. It applies to every row of the uploaded dataset. Brain Tune uses it to prepare each example and passes the prepared examples to the existing Dojo trainer. The mode values belong to the Brain Tune API.

The whole object is optional. If omitted, Brain Tune uses `{"mode":"conversation","messages_path":"/messages"}`. If supplied, it must be an object with an explicit `mode`. The API rejects `null`, an empty object, unknown modes, and fields outside the chosen mode.

| Object field | Type | When to supply it | Default | What it does |
| --- | --- | --- | --- | --- |
| `mode` | String | Required whenever `training_data` is supplied | — | Selects `prompt_completion`, `record_completion`, or `conversation`. |
| `prompt_path` | JSON Pointer string | Required for `prompt_completion` | — | Selects the model's input from each row. |
| `completion_path` | JSON Pointer string | Required for `prompt_completion` | — | Selects the expected answer from each row. The resulting text must be nonblank. |
| `prompt` | Nonblank string | Required for `record_completion` | — | The instruction the caller writes once. Brain Tune uses it as the input for every row and the original JSON line, excluding the line ending, as the answer. |
| `messages_path` | JSON Pointer string | Optional for `conversation` | `/messages` | Selects the message array from each row. For an array at `/dialogue`, use `{"mode":"conversation","messages_path":"/dialogue"}`. |

| Value | What the caller supplies |
| --- | --- |
| `prompt_completion` | Two paths that select the input and expected answer from each row. |
| `record_completion` | One instruction the caller writes. The entire JSONL row is the expected answer. |
| `conversation` | A message array in each row, at `/messages` by default. For standard ChatML, omit the entire `training_data` field to use this default. |

#### Training data by dataset shape

| What's in your JSONL file? | What to send in the job request | What the model learns |
| --- | --- | --- |
| Each row has separate input and answer fields, such as `{"question":"How many washers are in stock?","quantity":42}`. | `"training_data": {"mode":"prompt_completion","prompt_path":"/question","completion_path":"/quantity"}` | The model sees `How many washers are in stock?` and learns to answer `42`. Both values come from the same row. |
| Each row is a complete answer you want the model to produce, such as `{"product":"washer","quantity":42}`. | `"training_data": {"mode":"record_completion","prompt":"Generate an inventory record as JSON."}` | The model sees the instruction and learns to produce the complete row. You or your application write the instruction once, and Brain Tune pairs it with each row. |
| Each row already has a ChatML `messages` array with user and assistant turns. | **Omit `training_data`** or send `"training_data": {"mode":"conversation"}`. | The model sees the conversation context and learns to produce the existing assistant replies. |

The [complete requests below](#complete-request-examples) show where `training_data` goes.

Field paths use JSON Pointer. `/task/question` selects the nested `question` field, `/items/0` selects the first element of `items`, and `""` selects the entire JSON value. Escape `~` as `~0` and `/` as `~1` inside property names. In `prompt_completion`, strings become text and other selected values are serialized as JSON text. The answer must contain nonblank text.

In `conversation`, a message array can begin with one `system` turn. After that, `user` and `assistant` turns alternate, the last turn is `assistant`, and each assistant reply contains nonblank text.

The JSON body limit is 16 KiB. Extra fields in the job body or in `training_data` are rejected. Use a nonblank `Idempotency-Key` of at most 128 characters. Reuse it with the same job parameters for a retry. An identical submission by the same tenant returns the original job. Changing any parameter, including the training mode or mapping, returns `409 idempotency_conflict`. Use a fresh key for a separate job.

#### Complete request examples

Each upload example shows one line. A runnable job needs at least eleven valid rows because the worker holds out the last row. Replace the sample dataset ID and digest in each job body with the values from that upload.

**Train on fields from each row with `prompt_completion`.**

```jsonl
{"task":{"question":"How many washers are in stock?"},"result":{"quantity":42}}
```

```json
{
  "base_model": "qwen3-0.6b",
  "dataset_id": "db0f9db5-d89b-4cb7-ab39-a2c37c1fd48a",
  "dataset_sha256": "abababababababababababababababababababababababababababababababab",
  "adapter_name": "inventory-qa",
  "epochs": 1,
  "training_data": {
    "mode": "prompt_completion",
    "prompt_path": "/task/question",
    "completion_path": "/result"
  }
}
```

The example pairs `How many washers are in stock?` with `{"quantity":42}`.

**Train on the entire row with `record_completion`.**

```jsonl
{"product":"washer","quantity":42}
```

```json
{
  "base_model": "qwen3-0.6b",
  "dataset_id": "93b19fe7-8ef7-4d53-83fa-87ddf1614ed1",
  "dataset_sha256": "cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd",
  "adapter_name": "inventory-records",
  "training_data": {
    "mode": "record_completion",
    "prompt": "Generate an example inventory record as JSON."
  }
}
```

The caller writes `Generate an example inventory record as JSON.` once. The target for this example is `{"product":"washer","quantity":42}`.

**Train on an existing ChatML file with the default `conversation` mode.**

```jsonl
{"messages":[{"role":"system","content":"Answer customer support questions politely."},{"role":"user","content":"Order #5521 is late. Where is it?"},{"role":"assistant","content":"I'll check the shipping status for your order and get back to you."}]}
```

```json
{
  "base_model": "qwen3-0.6b",
  "dataset_id": "9411bda9-87f4-4372-b4dd-8240df637d51",
  "dataset_sha256": "efefefefefefefefefefefefefefefefefefefefefefefefefefefefefefefef",
  "adapter_name": "support-v1"
}
```

The existing user turn supplies the input and the existing assistant reply supplies the target.

#### Track the job and use the adapter

For a new submission, `202 Accepted` confirms that Brain Tune recorded the job. GPU training starts after CPU validation. The response has this shape.

```json
{
  "job_id": "bba28121-1908-4e67-a5ef-2fad97783ec1",
  "base_model": "qwen3-0.6b",
  "state": "accepted",
  "status_url": "/jobs/bba28121-1908-4e67-a5ef-2fad97783ec1/status"
}
```

Poll with `GET <status_url>` on the same origin using a SaaS key with `sft:read` scope.

| When | What the caller receives |
| --- | --- |
| Job request contains an invalid field | `422 invalid_job_parameters` before queueing. This includes an invalid `adapter_name` or a malformed `training_data` object. |
| Idempotency key is blank or longer than 128 characters | `422 invalid_idempotency_key` before queueing. |
| Job body reuses a key with different parameters | `409 idempotency_conflict`. |
| CPU validation cannot prepare a row using the chosen mode | The status endpoint returns `200` with `state: "rejected"`, `error_code: "invalid_training_row"` and the one-based `error_line`. No GPU training starts for that job. |
| CPU validation finds a prepared row beyond the model's token limit | Job status reports `rejected`, `row_token_limit` and the source line. |

After training and successful publication, `ready` status includes `model_alias` and `inference_base_url`. The base URL is the public SFT origin with `/v1` appended. Brain Tune constructs the alias as `ft-<tenant>-<adapter_name>-<job_id>`. The tenant comes from the caller's API key and the job ID comes from the service. You can reuse the adapter name across jobs because their IDs differ.

For the inventory question example, tenant `acme` receives a ready response like this.

```json
{
  "job_id": "bba28121-1908-4e67-a5ef-2fad97783ec1",
  "base_model": "qwen3-0.6b",
  "state": "ready",
  "status_url": "/jobs/bba28121-1908-4e67-a5ef-2fad97783ec1/status",
  "model_alias": "ft-acme-inventory-qa-bba28121-1908-4e67-a5ef-2fad97783ec1",
  "inference_base_url": "https://example--sft-api.modal.run/v1"
}
```

Send `POST /chat/completions` at the returned `inference_base_url` with `Content-Type: application/json` and a SaaS bearer key for the same tenant with `inference:invoke` scope. Copy the returned alias into `model`.

```json
{
  "model": "ft-acme-inventory-qa-bba28121-1908-4e67-a5ef-2fad97783ec1",
  "messages": [
    {"role": "user", "content": "How many washers are in stock?"}
  ]
}
```

### Job status and readiness

Poll `status_url` from the accepted response with the same SaaS key. The caller can poll every few seconds while the job is active. Each poll returns `200 OK` with the latest snapshot, including failures that happened after admission. Short stages can pass between polls. The normal state progression is `accepted → validating → queued → launching → training → exporting → publishing → ready`.

| State or field | Meaning |
| --- | --- |
| `accepted`, `validating`, `queued` | The request has a job ID. CPU checks and scheduling determine when it can run. |
| `launching`, `training` | Dojo is starting or updating the adapter. The response reports completed updates, the total when known, measured loss when available, and a heartbeat. Progress percentages require a known update total. |
| `exporting`, `publishing` | The job is verifying the artifact and testing live serving. |
| `ready` | The job exposes its tenant-scoped `model_alias` and public `inference_base_url`. |
| `rejected`, `failed`, `publish_failed`, `cancelled` | The job reports a sanitized error code when applicable. A failed publication can retry from its committed adapter. |

Example status for a ready Qwen job. The hostname below is illustrative.

```json
{
  "job_id": "bba28121-1908-4e67-a5ef-2fad97783ec1",
  "base_model": "qwen3-0.6b",
  "state": "ready",
  "model_alias": "ft-tenant7-support-v1-bba28121-1908-4e67-a5ef-2fad97783ec1",
  "inference_base_url": "https://<sft-control-host>.modal.run/v1"
}
```

### Chat completions

Use the [ready alias and inference request in the caller contract](#track-the-job-and-use-the-adapter). For an OpenAI-compatible client, set the base URL to `inference_base_url` and pass the returned `model_alias` as `model`.

Set `stream: true` to receive incremental SSE events and `stream_options: {"include_usage": true}` to request the final usage event. The SaaS API relays the stream through `data: [DONE]` and closes the upstream connection on caller disconnect. Use `stream: false` for a JSON response. Chat request bodies are capped at 8 MiB and must fit the selected engine's context window.

### HTTP errors

| Status | Caller-facing meaning |
| --- | --- |
| `401 Unauthorized` | SaaS bearer key is missing or invalid. |
| `403 Forbidden` | The key has insufficient scope for the requested action. |
| `404 Not Found` | The referenced dataset, job or ready alias is unavailable to the authenticated tenant. |
| `409 Conflict` | An existing idempotency key was submitted with different job parameters. |
| `413 Content Too Large` | The upload or chat request exceeds the configured limit. |
| `415 Unsupported Media Type` | The request uses a different media type from the route’s declared format. |
| `422 Unprocessable Content` | The dataset or request fields failed validation. For invalid upload rows, include the line number. |
| `429 Too Many Requests` | The tenant reached a request-level concurrency or admission limit. |
| `5xx` | The service returns a sanitized infrastructure or upstream error. |

Chat errors use an OpenAI-compatible `error` object. An asynchronous SFT failure is reported as a job state on the status endpoint. Access denials, invalid uploads and failed SFT preflight schedule zero GPU work.

## Private Modal HTTP vocabulary

| Sender and receiver | Method and path | Contract |
| --- | --- | --- |
| SaaS API → selected vLLM origin | `POST /v1/chat/completions` | The relay attaches `Modal-Key` and `Modal-Secret` from server-side secrets and forwards the tenant bearer credential. The private origin enforces the base and alias match. |
| Adapter publisher → selected vLLM origin | `POST /internal/adapters/verify` | An internal request carries Modal Proxy Auth, `X-Origin-Verify` and the committed artifact ID. The origin verifies the artifact, registers it and runs a probe completion. |
| Private origin → loopback vLLM | `POST /v1/load_lora_adapter` | The origin constructs `lora_name` and `lora_path` from the verified internal alias and local artifact copy. |

## Deployment prerequisites

Run workspace setup to create the target environment’s Volumes, Dicts, and Secrets. Deploy the Dashboard through `deploy-modal.ps1 -Target Dashboard`. The deployment sets `min_containers=0` and uses `-DashboardIdleSeconds` for the idle window. Rerun workspace setup to create `sft-dojo-sdk` when it is missing and to register the project apps' endpoint URLs after they deploy. Use separate environments for staging and production. Qwen qualifies first. [Windows deployment steps](Modal-Deployment-Prerequisites.md#when-ready-to-deploy)

Step 4 of the Windows deployment enables Qwen3-0.6B training after workspace setup links the API and private inference URLs and configures proxy authentication. The deployment script’s `-LoraModels` setting selects the models that serve adapters on inference and accept jobs on the SFT API. It defaults to `qwen3-0.6b`. [Start a Qwen training job](Modal-Deployment-Prerequisites.md#start-a-qwen-training-job)

## Release acceptance

1. [ ] **Self-service upload and admission.** A tenant key uploads valid JSONL, receives a committed reference, and starts an SFT job. Upload and job validation run on CPU and prevent duplicate GPU launches on request retries.
2. [ ] **Qwen first.** The one-update proof and two-update smoke produce verified execution receipts. The caller can use the ready job’s alias and base URL with the same SaaS key. Verify a fresh replica can load the saved adapter.
3. [ ] **GLM proof.** The single-update proof produces a verified export that loads on the 4× B300 origin. Verify public alias inference, SSE usage and the 131,072-token request envelope with the same saved adapter.
4. [ ] **Tenant and model isolation.** A second tenant receives `404` for another tenant’s dataset, job and alias. A Qwen adapter routes only to Qwen, and a GLM adapter routes only to GLM. Failed publication remains recoverable from its committed artifact.
5. [ ] **Production verification.** Both approved Modal apps are deployed. Verify the SaaS upload and chat contract using synthetic test adapters promoted from staging. Record the app versions, public base URL, staging SFT receipts and observed production completions. [Implementation and rollout plan](Modal-Inference-and-Dojo-SFT-Implementation-Plan.md)

