# Brain Tune SFT — Modal Inference and Dojo SFT

Product requirements · Version 1.0 · Proposed for approval

## 1. Product definition

1.1. Build a Modal-hosted SaaS API that fine-tunes on customer JSONL datasets and serves the resulting tenant-owned LoRA model through an OpenAI-compatible chat endpoint.

1.2. Release **Qwen3-0.6B first**. Give **GLM-5.3-Flash** its own training recipe, inference origin, execution receipt and release gate. Deploy each model to the target Modal account when its gate is approved. Qwen release proceeds independently of GLM.

1.3. The caller is an application or developer with a tenant API key. The caller uploads data, chooses an available model, follows progress, and uses the resulting alias through one public HTTPS origin. Customer onboarding requires no Modal workspace access.

1.4. Scope covers Modal inference, ephemeral Dojo SFT, storage, progress, artifact publishing and the Windows deployment entry points. Cloudflare, customer UI, billing, model marketplaces, live customer callbacks and always-on GPU reservations are outside this release.

1.5. Success means a caller can upload a valid dataset, complete a Qwen job, and obtain a chat response using the returned alias and URL. The GLM lane must meet the same contract before its release. A valid job retry must cause at most one GPU training launch.

## 2. Features

| ID | Feature | Required caller outcome |
| --- | --- | --- |
| F01 | Self-service data upload | POST UTF-8 JSONL with one valid JSON value per line and receive a committed dataset ID, SHA-256 digest, row count and byte count. |
| F02 | Model and training selection | Choose `qwen3-0.6b` or `glm-5.3-flash` when available, specify the training mode and dataset reference, name the adapter and choose one to three epochs. |
| F03 | Asynchronous execution | Receive `202 Accepted`, a job ID and a status URL. Replay a submission safely using its idempotency key. |
| F04 | Stage-by-stage progress | Poll a durable record for validation, queueing, launch, training updates, export, publication and terminal outcomes. |
| F05 | Verified publication | Receive a ready alias and a public inference base URL after the correct private engine verifies and serves the committed adapter. |
| F06 | Fine-tuned chat | Use the original SaaS key and the returned alias for normal JSON completions or Server-Sent Events (SSE). |
| F07 | Tenant isolation | Restrict access to the authenticated tenant's datasets, jobs and adapters. Keep private URLs and service credentials inside Modal. |
| F08 | On-demand compute | Bring up inference GPUs on demand and allocate training GPUs per job. Cache pinned weights across jobs. |
| F09 | Per-recipe execution receipts | Produce independently verifiable Qwen and GLM run records with inputs, settings, run evidence, artifact checks and serving results. |
| F10 | Windows deployment | Provide one workspace setup entry point and one deployment entry point with named targets, clear prerequisites and a local record of generated secrets. |

## 3. Product specifications

### 3.1. Public HTTP contract

3.1.1. The deployed `sft-api` URL is the public HTTPS origin. The public service name is `brain-tune-sft`. Modal app and private endpoint names serve as infrastructure identifiers.

| ID | Method and path | Input and authorization | Success |
| --- | --- | --- | --- |
| H01 | `GET /` | Public health response | `200` with `{"service":"brain-tune-sft","status":"ok"}` |
| H02 | `POST /datasets` | `sft:write` bearer key. Raw JSONL with `Content-Type: application/x-ndjson` | `201` with `dataset_id`, `dataset_sha256`, `row_count`, `size_bytes` |
| H03 | `POST /jobs/start` | `sft:write` bearer key. JSON with `base_model`, `dataset_id`, `dataset_sha256`, `adapter_name`, optional `epochs` and `training_data`, and `Idempotency-Key` header | `202` with `job_id`, `base_model`, `state`, `status_url` |
| H04 | `GET /jobs/{job_id}/status` | `sft:read` bearer key | `200` with latest status. `ready` includes `model_alias` and `inference_base_url` |
| H05 | `POST /v1/chat/completions` | `inference:invoke` bearer key. OpenAI-compatible JSON with `model` set to the ready alias | `200` with JSON or SSE |

3.1.2. Derive tenant ownership from the API key. The [SFT caller contract](#32-sft-caller-contract) defines all dataset, job submission and inference inputs.

3.1.3. Use `401` for invalid keys, `403` for missing scope, `404` for unavailable tenant-scoped resources, `409` for conflicting replays, `413` for size limits, `415` for unsupported media types, `422` for invalid data or job parameters, `429` for rate or concurrency limits where enforced, and `503 training_unavailable` when the selected model cannot accept jobs. Send a machine-readable error code and safe message. Include the failing JSONL line when available.

3.1.4. The root health response confirms that the public CPU API responds. For an admission check without a GPU, send a valid Qwen job request with a fresh UUID for a dataset that has never been uploaded. `404 dataset_not_found` confirms auth and model admission passed and the request stopped before job creation. A real job reaching `ready` and a working completion with its alias constitute end-to-end evidence.

### 3.2. SFT caller contract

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

#### Training preflight and horizon

3.2.1. Authenticate before consuming the upload body. Stream to CPU staging storage, cancel unfinished writes on disconnect or timeout, and return `201` after the original bytes and tenant metadata are committed.

3.2.2. Before launch, verify the committed digest, resolve the selected mapping, and tokenize the prepared examples with the base model's pinned template. Commit immutable job-scoped train and holdout snapshots before handing data to Dojo.

3.2.3. For both recipes, start with an effective global batch of four, a microbatch of one, and a preflight update budget of `ceil(training_rows / 4) × epochs`. Make the budget configurable on the worker with `MAX_SFT_UPDATES`, initially `3000`. Enforce the stricter of the budget and the actual configured trainer horizon. Allow an update-count override only for the designated synthetic fixture in a staging release.

### 3.3. Model and capacity specifications

| ID | Setting | Qwen3-0.6B | GLM-5.3-Flash |
| --- | --- | --- | --- |
| M01 | Caller slug | `qwen3-0.6b` | `glm-5.3-flash` |
| M02 | Base repository | `Qwen/Qwen3-0.6B` | `zai-org/GLM-5.3-Flash` |
| M03 | Immutable revision | `c1899de289a04d12100db370d81485cdf75e47ca` | `eb9eb208eb0d988989d07a6a12d0fdeb5f52574a` |
| M04 | SFT framework | Dojo Miles Bridge, Qwen3 assistant mask | Dojo packaged native Miles LoRA preset, GLM assistant mask gate |
| M05 | SFT topology | 1× H100 | 2 nodes × 8 H200, with one 8× H200 node for first-use base conversion if the converted checkpoint is absent |
| M06 | LoRA baseline | Rank 32, alpha 64, attention and MLP, learning rate `2e-4`, dropout `0` | Rank 16, alpha 32, attention and dense/shared MLP, preset exclusions for routed experts and `kv_b_proj`, learning rate `1e-5`, dropout `0`, SGLang LoRA rank 16 |
| M07 | Training example limit | 4,096 tokens | 4,096 tokens |
| M08 | Private inference | 1× L4, BF16, TP1, 4 CPU, 16 GiB RAM | 4× B300, official FP8 weights, FP8 KV cache, text-only, TP4, 16 CPU, 64 GiB RAM |
| M09 | Prompt plus generated tokens | 32,768 | 131,072 |
| M10 | vLLM max batched tokens | 4,096 | 16,384 |
| M11 | Modal concurrent inputs, max/target | 12 / 8 | 40 / 28 |
| M12 | Inference idle window | 60 seconds | 180 seconds |
| M13 | Initial model admission | Enabled by the standard Qwen deployment after endpoint linking | Explicitly included in the release's model list after GLM approval |

3.3.1. Set each private inference origin to zero minimum and one maximum GPU replica at launch. Train only within ephemeral Dojo runs. Limit simultaneous GLM training to one job. Production has zero reserved 24×7 GPUs. Raise a warm floor or a quota only through a separate capacity decision.

3.3.2. Start vLLM in a managed subprocess on `127.0.0.1:8000`; allow up to 540 seconds for its health probe within a 600-second startup budget. Enable chunked prefill and start at 90% GPU memory utilization. Disable vLLM request logging, GPU and CPU memory snapshots, and shared prefix caching in the initial release. Qualify tenant-isolated caching before changing that setting.

3.3.3. Mount the same environment-scoped `huggingface-cache` Volume in the SFT and inference apps. On the first accepted job that needs a revision, a single on-demand CPU writer uses Dojo's model downloader and commits the weights and tokenizer. A per-revision completion marker must become visible only after the download completes. Concurrent jobs share the result. Validation and inference read the committed cache, and later jobs reuse it. Reserve up to two hours for the cold download separately from the training deadline. A manual cache command is unnecessary for the product workflow.

3.3.4. Run the private Dojo Dashboard web function with zero minimum containers and a configurable idle window, default 60 seconds. The deployment script exposes `-DashboardIdleSeconds` (2–1,200 seconds). Authenticated Dashboard requests and Dojo progress events can wake the web function. Deploy the Dojo compaction and reconciliation functions with their schedules disabled and keep them available for explicit maintenance. Give the SFT API, worker and cache writer a 60-second idle window and zero minimum containers. An idle environment must have zero live project containers while its app records remain deployed.

3.3.5. Use Dojo's `sft_loss`, disable dynamic batching and trace capture, and set automatic trainer retries to zero. For GLM's initial 4,096-token training window, configure the native rollout with up to 1,024 prompt tokens and 3,072 response tokens, a 4,096-token sequence and routing replay disabled. Preserve the preset's image initialization commands when adding project-specific logging controls. A Qwen increase to 8,192 training tokens and a GLM increase to 32,768 training tokens each require their own boundary evidence and budget approval.

### 3.4. Job progress, recovery and output

3.4.1. Persist the following states and emit a heartbeat on status changes and progress updates. A caller polls `status_url` every few seconds with the same tenant key. A poll may skip short-lived stages.

| ID | State | Meaning |
| --- | --- | --- |
| J01 | `accepted` | Job and deduplication identity are durable. |
| J02 | `validating` | CPU worker checks the snapshot, prepares the pinned cache if needed, tokenizes and enforces the update budget. |
| J03 | `queued` | Validated snapshots are committed or the job is waiting for its model slot. |
| J04 | `launching` | A durable launch claim exists and the worker is obtaining Dojo run identifiers. |
| J05 | `training` | Dojo is running. Project completed updates, total updates when known, finite loss when available, and `heartbeat_at`. Keep framework phase in operator telemetry. |
| J06 | `exporting` | Read the committed checkpoint and verify the LoRA artifact. |
| J07 | `publishing` | The private origin registers and probes the exact artifact. |
| J08 | `ready` | Return `model_alias`, `inference_base_url` and the status URL. |
| J09 | `rejected`, `failed`, `publish_failed`, `cancelled` | Report a safe error code, plus an input line when available. Retry publication from the committed artifact up to three attempts. |

3.4.2. Start one CPU supervisor for each accepted job. It checks that job for interrupted work, publication retries and overdue Dojo runs and exits once the job reaches a final outcome. A status request or exact submission replay can resume interrupted dispatch. Use separate retriable worker and durable billable-launch claims. Store the Dojo group, run, Modal app and function call IDs as soon as they are known. Reconcile ambiguous launches by looking up the existing run. Enforce a four-hour Dojo execution deadline and give the enclosing CPU worker two extra hours for cold cache work and ten minutes for cleanup. Close completed or stopped runs and verify GPU release. Publication retries reuse the existing adapter and do not train again.

3.4.3. On Dojo success, verify the final committed adapter's owner, model revision, shapes, rank, finite tensors and file digests. Commit `adapter_model.safetensors`, `adapter_config.json` and `manifest.json` under an immutable `/<tenant>/<job_id>/<artifact_version>/` path. Prefer a compatible PEFT pair. Qualify model-specific export for Bridge or GLM native checkpoints, including GLM shard reassembly and tensor mapping if needed. Treat incompatible checkpoints as errors and keep their aliases unavailable.

3.4.4. Expose the [ready alias](#track-the-job-and-use-the-adapter) after a live probe returns the expected alias and artifact version. Use the same version on retry. Each fresh inference replica must reload the committed Volume, copy verified files to local disk and lazily register the adapter. Coalesce concurrent loads of the same version. Start with a maximum of 16 active adapters per engine and 64 in vLLM's CPU adapter cache. Apply backpressure at capacity and avoid evicting adapters with in-flight requests.

3.4.5. A ready response sets `inference_base_url` to the public `sft-api` origin plus `/v1`. Use the returned alias as `model`. Support SSE chunks, the requested final usage event and `data: [DONE]`. Disconnect upstream when the caller disconnects. Cap chat bodies at 8 MiB. Resolve the ready alias within the authenticated tenant before contacting an engine.

3.4.6. Treat Modal Dict records as expiring metadata with a seven-day inactivity baseline. Document this retention in the API release contract. Preserve immutable Volume artifacts independently. A release that promises longer-lived job or alias lookup must furnish durable metadata or recovery before making that promise.

### 3.5. Private HTTP and trust boundaries

| ID | Hop | Contract |
| --- | --- | --- |
| P01 | Public API → private model origin | `POST /v1/chat/completions` with the tenant bearer key and server-side `Modal-Key` / `Modal-Secret`. Resolve model origin from trusted configuration. |
| P02 | CPU publisher → private model origin | `POST /internal/adapters/verify` with Modal Proxy Auth, `X-Origin-Verify` and the committed artifact reference. Verify a real completion before acknowledging. |
| P03 | Model origin → local vLLM | `GET /health`, `POST /v1/load_lora_adapter`, and `POST /v1/chat/completions` on loopback. Resolve adapter names and paths from the verified manifest. |
| P04 | Dojo → private Dashboard | Use the SDK's authenticated progress and run-status protocol. Dashboard traffic and the public status polling path have separate credentials. |
| P05 | Authorized diagnostic client → model origin | `GET /healthz` uses Modal Proxy Auth and a tenant key with `inference:invoke`. Use public `GET /` for the SaaS API health check. |

3.5.1. Keep training rows, credential values, service headers and private URLs out of caller errors and ordinary logs. Disable any trainer example logging that prints raw conversations. Limit the Hub token to the cache writer when directly configuring the SaaS app. Use scoped Modal identities and restrict write mounts to the relevant service functions.

## 4. Workflows

### 4.1. Conceptual architecture

```mermaid
flowchart LR
    C[Caller application]
    subgraph M[Target Modal environment]
        A[Public Brain Tune SFT API]
        S[Customer Volumes and Dicts]
        W[CPU SFT worker and publisher]
        H[Shared Hugging Face cache]
        T[Ephemeral Dojo training app]
        D[Private Dojo Dashboard]
        R[Job reconciler]
        I[Separate private Qwen and GLM vLLM origins]
    end
    C <-->|1. Upload, job status, chat| A
    A <-->|2. Store data and resolve tenant records| S
    A -->|3. Dispatch job ID| W
    W <-->|4. Prepare and reuse pinned weights| H
    W <-->|5. Launch, observe, collect checkpoint| T
    T -->|6. Report Dojo progress| D
    W -->|7. Commit adapter and job updates| S
    W -->|8. Publish to selected private origin| I
    A <-->|9. Relay chat to selected origin| I
    R <-->|10. Recover work and enforce deadlines| S
```

**Architecture legend**

1. The caller uses one public URL and its SaaS key for upload, status and chat.
2. The API stores committed datasets, job records and ready aliases by tenant.
3. The API dispatches the durable job ID to the CPU worker.
4. The worker ensures that the selected immutable revision is in the shared cache.
5. The worker delegates the GPU lifecycle to the installed Dojo SDK and obtains the checkpoint reference.
6. The private Dashboard receives Dojo progress and supplies internal run status.
7. The worker persists status and commits verified adapter files.
8. The publisher sends the artifact to the one origin that matches the base.
9. The API relays tenant-authorized chat to the origin bound to the ready alias.
10. The reconciler revisits interrupted dispatches, expired execution deadlines and pending publication retries.

### 4.2. Upload, training and publication

The [SFT caller contract](#32-sft-caller-contract) defines the requests and fields shown in this workflow.

```mermaid
sequenceDiagram
    participant C as Caller
    participant A as Public API
    participant S as Modal storage
    participant W as CPU worker
    participant T as Dojo run
    participant I as Selected private origin
    C->>A: 1. POST /datasets with JSONL and bearer key
    A->>S: 2. Validate, hash and commit tenant dataset
    A-->>C: 3. 201 with dataset ID and digest
    C->>A: 4. POST /jobs/start with model and idempotency key
    A->>S: 5. Check admission and reserve durable job ID
    A-->>C: 6. 202 with job ID and status URL
    A->>W: 7. Dispatch job ID
    W->>S: 8. Prepare cache and validate, tokenize and split data
    W->>T: 9. Claim launch and run selected recipe
    loop While job is active
        T-->>W: 10. Progress and checkpoint status via Dojo
        W->>S: 11. Record stage, updates, loss and heartbeat
        C->>A: 12. GET status_url with bearer key
        A-->>C: 13. 200 with current snapshot
    end
    alt Training completes
        T-->>W: 14. Return committed checkpoint and release GPUs
        W->>S: 15. Verify and commit immutable adapter
        W->>I: 16. POST /internal/adapters/verify
        I-->>W: 17. Return verified alias and version
        W->>S: 18. Register ready alias and execution receipt
    else Job fails or expires
        W->>S: 19. Record safe failure and close allocated run
    end
    C->>A: 20. GET status_url
    A-->>C: 21. 200 with ready alias and base URL or failure state
```

**Upload and training legend**

1. The caller uploads JSONL to the public API.
2. The API validates and commits the bytes and metadata.
3. The caller receives the upload reference.
4. The caller selects a base and submits the upload reference with its idempotency key.
5. The API checks tenant ownership, digest, model availability and replay rules before creating a record.
6. The caller can begin polling as soon as the API acknowledges the submission.
7. The API dispatches independently of the HTTP request. The reconciler can recover dispatch after acceptance.
8. The CPU worker prepares a missing pinned cache revision and commits train and holdout snapshots after preflight.
9. The CPU worker claims the billable launch and delegates training to Dojo.
10. The worker reads Dojo stage, update counters and observed loss when available.
11. The worker persists the public progress snapshot and heartbeat.
12. The caller polls the status URL with its SaaS key.
13. The API returns the latest tenant-owned state, including intermediate stages.
14. The completed Dojo run supplies its committed checkpoint and closes its GPUs.
15. The worker verifies and commits the immutable PEFT artifact.
16. The publisher requests a live probe from the matching private origin.
17. The origin confirms the exact alias and artifact version after serving the probe.
18. The worker marks the alias ready and records its receipt. On publication failure it can retry the same artifact.
19. A terminal training failure records the safe reason and releases allocated capacity.
20. The caller polls for the outcome.
21. The API returns `ready` with its public base URL and alias, or the applicable terminal state and safe error.

### 4.3. Fine-tuned inference and replica recovery

```mermaid
sequenceDiagram
    participant C as Caller
    participant A as Public API
    participant R as Ready registry
    participant I as Selected private origin
    participant V as Adapter Volume
    participant E as Loopback vLLM
    C->>A: 1. POST /v1/chat/completions with ready alias
    A->>R: 2. Resolve tenant and alias
    alt Ready alias belongs to tenant
        A->>I: 3. Relay request with Modal Proxy Auth
        opt Adapter absent from replica
            I->>V: 4. Read committed artifact, copy and verify
            I->>E: 5. POST /v1/load_lora_adapter
        end
        I->>E: 6. POST /v1/chat/completions
        E-->>I: 7. Return completion or SSE stream
        I-->>A: 8. Forward response
        A-->>C: 9. Return completion or SSE stream
    else Alias unavailable to caller
        A-->>C: 10. 404 tenant-scoped alias unavailable
    end
```

**Inference legend**

1. The caller uses the returned alias and public inference base URL.
2. The API resolves the ready record under the authenticated tenant.
3. The API sends the request to the registered base's protected origin.
4. A fresh replica refreshes the Volume view, stages the immutable files and verifies checksums.
5. The origin loads the verified adapter into loopback vLLM.
6. The origin relays chat using the mapped adapter name.
7. vLLM generates a regular response or incremental SSE events.
8. The private origin forwards the response to the public API.
9. The public API delivers the response and closes upstream on caller disconnect.
10. An unavailable alias returns `404` before any private GPU call.

## 5. Technical stack and project layout

**Modal is the hosting and infrastructure platform.** Use it to run the public FastAPI service, scale the private vLLM inference endpoints, schedule CPU and GPU functions, and provide storage, secrets and private endpoint authentication. **Modal Dojo is the training SDK running on Modal.** Use the installed `modal-dojo` package to select the Qwen or GLM Miles recipe, launch ephemeral training runs, report progress through the private Dojo Dashboard, and retrieve committed checkpoints. The SaaS application owns tenant authentication, dataset validation, job status and adapter publication. [Modal (modal.com)](https://modal.com/) · [Modal Dojo (dojo.modal.dev)](https://dojo.modal.dev/)

**Use the project-installed skills before implementing or changing this stack.** Read `modal` for Modal SDK work and `modal-infrastructure` for deployment, images, scaling and resources. Read `agent-driven-training` for the Dojo run lifecycle and `model-support` for model or recipe changes. Consult `modal-dojo-overview` when the work depends on Dojo internals. Use the skills in `.agents/skills` alongside the pinned SDKs to check which APIs and CLI options the release supports before writing code or scripts.

### 5.1. Version and runtime baseline

| ID | Layer | Required version and configuration |
| --- | --- | --- |
| T01 | Windows deployment tooling | PowerShell, Python 3.12 in `.venv`, local Modal and Dojo executables from the same virtual environment |
| T02 | Modal apps and SDK | `modal==1.6.1`, the version required by Dojo 0.1.3. Use environment-specific resources and rolling deployment. |
| T03 | Modal Image Builder | Select `2025.06` for this release tuple. Treat `2026.10` and its Modal `1.6.3` minimum as an upgrade gate for the SDK, Dojo and images together. |
| T04 | Fine-tuning SDK | `modal-dojo==0.1.3` with its packaged Miles recipe types, model downloader, Dashboard and run lifecycle. Freeze resolved trainer dependencies and framework revisions when producing release evidence. |
| T05 | Public API image | Debian slim, Python 3.12, `fastapi==0.162.7`, `httpx==0.28.1`, `anyio==4.16.0`. Initial resources 2 CPU, 1 GiB, zero minimum, four maximum, concurrency 12/8 and request timeout 150 seconds. |
| T06 | CPU SFT image | Debian slim, Python 3.12, `modal-dojo==0.1.3`, `safetensors==0.8.0`. Worker uses 2 CPU, 4 GiB, zero minimum and four maximum containers. Cache writer uses one container maximum. |
| T07 | Private vLLM image | Linux `amd64` image `vllm/vllm-openai:v0.34.0`, pinned to `sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1`. Use the image's bundled Python, CUDA and PyTorch environment. |
| T08 | Persistence | Modal Volumes for files and Modal Dicts for tenant-scoped metadata, claims and alias lookup. Let Dojo manage its own run checkpoint and metadata infrastructure. |
| T09 | Qwen training image | Use Dojo's Miles Bridge runtime `modalresearch/miles:dojo-dev-202609151226-1@sha256:40ebcf16b3f21ed844264bf939f0ffd12ed7e61859b2d4d5cf5ac831a6348cdc`. |
| T10 | GLM training image | Use native preset image `modalresearch/miles:dojo-dev-202610180955@sha256:4f64debc50ac1977d30caf44d9c1d76a494e3a6b46830bfd7f5d801934e019b9`, Miles `24bd5fb7166a185f309399e52f43b100e4369203` and SGLang `3a938213c1b349e1a8df0b5fdc57ef36a41c743b`. |

### 5.2. Planned project structure

```text
modal/
  inference_service.py        Model-specific GPU classes, mounts and protected ASGI entry points
  sft_service.py              Public API, CPU worker, cache writer and per-job supervision
modal_plane/
  models.toml                 Revisions, GPU topology, token limits, rank and serving settings
  config.py                   Load model pins and shared service limits
  api.py                      Public routes and response projection
  contracts.py                Request models, authorization scopes and job identities
  datasets.py                 Streaming validation, hashing, tokenization and holdout split
  training.py                 SDK integration, progress, deadlines and publication workflow
  inference.py                vLLM process lifecycle and adapter registration
  artifacts.py                PEFT validation, checksums and immutable manifests
  storage.py                  Volume and Dict operations
  transport.py                HTTP validation, sanitized errors and SSE relay
  recipes/
    __init__.py               Shared Dojo dataset adapter and recipe selection
    qwen3_0_6b.py              Qwen Miles Bridge recipe
    glm_5_3_flash.py           GLM native Miles recipe
scripts/
  setup-modal-workspace.ps1   Windows workspace setup entry point
  setup_modal_workspace.py    Workspace metadata, resource creation and credential report
  deploy-modal.ps1            Dashboard, Inference, Sft and Both targets
  deploy_dojo_dashboard.py    Narrow Dashboard deployment-time autoscaling configuration
  modal-smoke.ps1             Explicit local validation entry point with no GPU calls
tests/
  fixtures/support.jsonl      Synthetic support conversations
  modal_plane/                CPU contract, authorization, lifecycle and workspace tests
```

5.2.1. Keep the PowerShell entry points thin and put Modal SDK operations in their Python modules. Keep image definitions beside their app entry points. Use one model settings registry and one Dojo recipe selector, with model-specific configurations in separate modules.

### 5.3. Implementation samples

5.3.1. Make Python discoverable in the serving image and let Modal start the ASGI worker. The worker then starts and supervises the bundled vLLM process.

```python
image = modal.Image.from_registry(
    VLLM_IMAGE,
    setup_dockerfile_commands=[
        "RUN ln -sf /usr/bin/python3 /usr/local/bin/python",
        "ENTRYPOINT []",
    ],
)
```

5.3.2. Use Dojo for training. The SaaS worker owns tenant admission, validated dataset preparation and the launcher claim. The recipe factory binds the selected Dojo model to its pinned revision and passes `num_epoch=epochs` for customer jobs.

```python
config = make_sft_config(
    base_model=job["base_model"],
    dataset=TrainingDataset(validated_jsonl),
    epochs=job["epochs"],
    group_id=f"sft-{job['job_id']}",
)
# Reserve the durable launch claim before calling the installed SDK.
run = config.launch(show_output=False)
completed_run = wait_for_dojo(store, job, run, deadline=deadline)
```

5.3.3. The [SFT caller contract](#32-sft-caller-contract) includes the complete [request examples](#complete-request-examples) and the [ready response and inference request](#track-the-job-and-use-the-adapter).

## 6. Deployment prerequisites and behavior

### 6.1. Account and access

6.1.1. A release maintainer must have an authenticated Modal CLI profile with access to the target workspace and environment, permission to create project resources and deploy apps, and approval for the model's GPU quota and spend. The Windows setup script uses the active profile. The deploy script requires an explicit profile and environment. Use distinct environments for development or staging and production. Budget for 20 simultaneous GLM GPUs if training and inference overlap, or schedule them sequentially.

6.1.2. Install the pinned Dojo SDK in the local Python 3.12 virtual environment. The install supplies the matching Modal SDK and both CLI executables. In the target environment's Modal settings, select `2025.06` under **Image Builder Version** before building an app or launching a Dojo build.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install 'modal-dojo==0.1.3'
.\.venv\Scripts\modal-dojo.exe skills install
```

6.1.3. Use a Modal proxy token pair with access to the target environment. If Dojo already knows a valid pair, reuse it. Otherwise save the pair at the prompts from `.\.venv\Scripts\modal-dojo.exe set-proxy-auth`. The Modal CLI profile credential authorizes deployment. The proxy pair authenticates HTTP calls to the private origins and Dashboard. SaaS callers use their own bearer keys.

6.1.4. Both pinned weight revisions are public. Workspace setup may prompt for an optional Hugging Face token. The maintainer can paste the token they already have or press Enter. Preserve a previously configured token and use it for authenticated Hub access.

### 6.2. Environment resources and Secrets

| ID | Resource | Purpose |
| --- | --- | --- |
| R01 | Volume `huggingface-cache` | Pinned base weights and tokenizers shared by training and inference. |
| R02 | Volume `customer-sft-datasets` | Committed customer uploads and job-scoped train and holdout snapshots. |
| R03 | Volume `customer-lora-adapters` | Immutable verified adapter files and manifests. |
| R04 | Dict `sft-datasets` | Dataset ownership, digest, byte size and row count. A Dict stores shared records by key. |
| R05 | Dict `sft-jobs` | Status, progress, run IDs, artifact state and receipt fields. |
| R06 | Dict `sft-claims` | Idempotent dispatch, exclusive paid launch and concurrency locks. |
| R07 | Dict `sft-adapters` | Ready aliases keyed by tenant and bound to an immutable artifact. |

| ID | Secret | Who supplies it and what uses it |
| --- | --- | --- |
| S01 | `sft-saas-keys` | Setup generates a starter key locally and stores its SHA-256 hash, tenant and scopes as `SAAS_KEYS_JSON`. Preserve existing tenant mappings. The caller uses the original key. |
| S02 | `sft-publisher` | Setup generates `MODAL_ORIGIN_SECRET` locally. The publisher sends it as `X-Origin-Verify` to the private adapter verification route. |
| S03 | `sft-relay` | Setup copies the saved Dojo proxy pair to `INFERENCE_PROXY_KEY` and `INFERENCE_PROXY_SECRET`. It discovers the deployed URLs and writes `INFERENCE_ORIGINS_JSON` as a model-to-origin map and `PUBLIC_SAAS_ORIGIN` as the public API origin. Origins are absolute HTTPS URLs with no endpoint path. |
| S04 | `sft-dojo-sdk` | After Dashboard deployment, setup records `SFT_DOJO_DASHBOARD_ORIGIN`, `MODAL_ENVIRONMENT`, and the Dojo HTTP proxy pair under `MODAL_KEY` and `MODAL_SECRET`. The SFT worker uses these values to attach the SDK to the private Dashboard and retrieve progress. |
| S05 | `huggingface-secret` | Optional `HF_TOKEN` pasted into the Windows setup prompt for the weight download. |
| S06 | `_training-gym-modal-creds` | Native Dojo setup provisions `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` from the selected Modal profile for the Dashboard's Modal SDK calls. The project setup script leaves this Dojo-owned resource to the Dashboard deployment. |

6.2.1. Generate project secrets on Windows, save them with Modal SDK operations, and discover endpoint URLs from deployment metadata. Keep workspace setup on the local machine with no remote container calls. Make it safe to run again and preserve existing credentials. At the end of every run, write a private credential report under `%LOCALAPPDATA%\ModalSft\<environment-id>\workspace-secrets.md`. Include the actual values setup generated or saved, the recovered starter SaaS key when available, and the names of retained Secrets whose values setup cannot recover locally. Store starter-key recovery material under Windows DPAPI. Print the report path to the console.

### 6.3. Windows deployment flow

1. Set the profile and environment and run workspace setup. It creates the project Volumes, Dicts and eligible Secrets.
2. Deploy the native private Dojo Dashboard with the selected idle window and disabled maintenance schedules. Run workspace setup to discover the Dashboard endpoint and create `sft-dojo-sdk`. Preserve the SDK's authentication and callable maintenance functions. Fail deployment if the pinned SDK no longer accepts these registration settings.
3. Deploy private Qwen inference and the SFT API using the original deployment script. Both URLs must be visible in the release output. The script also provides a local plan mode and an explicit workspace check mode.
4. Run workspace setup to save both URLs, then deploy the SFT API so it reads the linked origins. The existing `-LoraModels` setting defaults to Qwen and controls both adapter-serving inference and SFT admission. Qwen training is ready to accept requests once these linked settings are present. Leave relay settings as generated by setup.
5. After GLM release approval, deploy the inference target with both model slugs in `-InferenceModels` and `-LoraModels`. Refresh the linked URLs through setup, then deploy the SFT target with both slugs in `-LoraModels`. A caller selects the model in each request.

Example for a Qwen staging environment. Replace `sft-staging` with the environment authorized for the release.

```powershell
$env:MODAL_PROFILE = & .\.venv\Scripts\modal.exe profile current
$env:MODAL_ENVIRONMENT = 'sft-staging'
$target = @{ Profile = $env:MODAL_PROFILE; Environment = $env:MODAL_ENVIRONMENT }

.\scripts\setup-modal-workspace.ps1
.\scripts\deploy-modal.ps1 @target -Target Dashboard -Mode Deploy -DashboardIdleSeconds 60
.\scripts\setup-modal-workspace.ps1
.\scripts\deploy-modal.ps1 @target -Target Both -Mode Deploy
.\scripts\setup-modal-workspace.ps1
.\scripts\deploy-modal.ps1 @target -Target Sft -Mode Deploy
```

## 7. Deliverables

1. **D01 — Modal apps.** Deployable CPU API, SFT worker, cache writer, reconciler, protected Dojo Dashboard and independent Qwen and GLM inference origins.
2. **D02 — Caller contract.** Upload, job submission, stage polling, JSON and SSE chat, documented error codes and ready alias handling. Include a valid synthetic dataset and request examples.
3. **D03 — Both training recipes.** Versioned Qwen Bridge and GLM native recipe settings, pinned model revisions, dataset adapter, safe artifact export and live publication probe.
4. **D04 — Windows deployment.** Workspace setup, private credential report, one deployment entry point, explicit environment selection and deployment-time Dashboard idle setting.
5. **D05 — Per-recipe receipts.** Produce one for each model's qualified run. Store a receipt for every completed job for operator diagnosis. Keep Dojo and Modal run identifiers internal. The caller receives tenant-safe job status, alias and URL.
6. **D06 — Release evidence.** CPU test results, approved run and spend evidence, app versions and URLs, capacity settings, and a known-good rollback target for each released lane.

### 7.1. Receipt requirements

| ID | Evidence | Qwen receipt | GLM receipt |
| --- | --- | --- | --- |
| E01 | Run identity and inputs | Job ID, Dojo run ID, Modal app and call IDs, model revision, dataset digest, training and holdout row counts | Same, plus first-use conversion app ID if used |
| E02 | Recipe and horizon | `qwen-miles-bridge-lora-sft`, 1× H100, rank 32, alpha 64, configured epochs or staging updates, observed updates and token limit | `glm-miles-native-lora-sft`, 2×8 H200, rank 16, alpha 32, the same horizon and token fields |
| E03 | Execution | Start and finish times, finite loss observations, step timing, GPU release, observed spend and safe failure code if any | Same for the full distributed run |
| E04 | Artifact | Checkpoint iteration, artifact version and file checksums, immutable alias, publication and restart recovery results | Same, plus native export mapping version when conversion is required |
| E05 | Serving | Ready URL, one holdout result, alias response, context and stream evidence | Same, including TP4 B300, GLM context and adapter compatibility evidence |

## 8. Gate criteria

1. [ ] **G01 — Build and workspace.** An authorized Windows maintainer can create resources and deploy with the pinned workspace settings. The vLLM image exposes a discoverable Python executable. Each protected endpoint rejects unauthorized calls. With requests and jobs quiescent, verify zero live containers for all three apps and no timer wakeups across a half-hour boundary. The Dashboard web function uses the chosen idle window. The setup report records generated values and the local caller key.
2. [ ] **G02 — CPU API and isolation.** After approval, verify upload bounds and JSONL errors, auth and tenant isolation, committed digests, the exact-replay contract under concurrency, the four-hour run deadline, safe failure status and reuse of the committed artifact for publication retries. A rejected job and an unavailable alias must schedule zero GPUs. Record public root health separately from admission evidence.
3. [ ] **G03 — Qwen qualification.** With approval, run a maximum of **one paid Qwen staging job**, using the synthetic fixture and **two optimizer updates**. Use that run as proof and smoke coverage. Cap staging training at 20 H100 minutes and serving checks at 45 L4 minutes. Confirm exact updates, finite loss, frozen base weights, nonzero adapter changes, checkpoint commit, training GPU release and a complete Qwen receipt. Reuse the same adapter for a public completion, SSE usage, the 32,768-token context envelope and fresh-replica recovery. Any additional paid Qwen run requires approval.
4. [ ] **G04 — GLM qualification.** The PRD allocates **zero GLM staging smoke runs**. Keep GLM out of the production model list until approved qualification evidence covers the actual native recipe, assistant loss mask, compatible PEFT export, TP4 B300 serving, 131,072-token envelope, streaming, fresh-replica recovery and GPU release. Accept equivalent reproducible evidence on the exact pins or obtain explicit approval for any paid qualification. Require the independent GLM receipt before release.
5. [ ] **G05 — Publish to the target Modal account.** Promote Qwen after G01–G03 pass. Promote GLM after its gate passes. Record app versions, public URL, approved model list, model and Dashboard idle settings, the applicable receipts and rollback target. Validate the current deployed API using an authenticated admission check. Confirm the ready-alias contract with qualified evidence. Keep all GPU warm floors at zero.
