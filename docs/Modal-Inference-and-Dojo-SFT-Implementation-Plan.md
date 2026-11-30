# Modal inference and Dojo SFT implementation plan

**Status** — Draft for review and approval · **Scope** — PRD sections 4.1 and 4.4 · **Date** — 2026-11-29

Deploy two Modal apps after approval. `modal-inference` runs separate private GLM and Qwen vLLM engines. `modal-dojo-sft` is the public SaaS host for dataset upload, job status and OpenAI-compatible inference using the published model alias. Qwen3-0.6B is the first delivery milestone. Prove its entire path from SaaS upload to an authenticated completion against the new adapter and issue its receipt before scheduling GLM training. The final release includes both model choices. [Platform PRD](GLM-5.3-Flash-Platform-PRD.md)

## Local implementation status

The [inference app](../modal/inference_service.py) and [SFT app](../modal/sft_service.py) are shared entry points for both models. The [Qwen3-0.6B recipe](../modal_plane/recipes/qwen3_0_6b.py) and [GLM-5.3-Flash recipe](../modal_plane/recipes/glm_5_3_flash.py) each live in a model-specific module. [Model settings](../modal_plane/models.toml) pin each base revision and define its vLLM arguments. The local smoke script compiles both apps and runs offline tests for upload, job status, admission, chat routing, adapter validation and both recipe configurations. Cloud deployment, GPU validation and live adapter compatibility remain pending. The exporter accepts complete PEFT artifacts. GLM native-shard export and the pinned SFT loss-mask behavior still require validation before enabling the GLM lane.

## Dojo and SaaS responsibilities

- **Modal Dojo 0.1.3.** The SFT app uses the package’s model classes and `download()` to populate the shared cache when validation needs an uncached revision. It uses a `DatasetConfig` adapter for validated tenant JSONL and Miles recipes for training settings. A standard `TrainConfig.launch()` starts the run and `TrainingRun.result()` waits and closes the successful run. Dojo supplies the training progress, model checkpoints and GPU lifecycle. [Dojo training SDK](https://dojo.modal.dev/guides/training)
- **Product integration.** The SaaS app owns authentication, dataset validation and storage, job admission and idempotency, the public progress response, and publishing verified PEFT files under a tenant alias. It uses Dojo’s `group_id` to recover a launch whose response was lost. The two private vLLM origins register committed files and serve the tenant alias through the public relay.

Use the [Windows workspace setup guide](Modal-Deployment-Prerequisites.md#start-here) for the Dojo CLI commands, the PowerShell setup script, and the purpose of each Modal resource.

## Decisions for approval

| ID | Implementation baseline | Release evidence |
| --- | --- | --- |
| D1 | Deliver Qwen first. Serve BF16 on 1× L4, TP1, with 32,768 context. | Verify the Qwen base, SFT receipt, adapter load and restart recovery in staging before starting the GLM GPU proof. |
| D2 | GLM serves the official FP8 checkpoint on 4× B300, TP4, text-only, with 131,072 combined prompt and generation tokens. | The base and SFT adapter serve at the target context, and both origins reject cross-base registration. |
| D3 | Qwen uses a project-defined Miles Bridge LoRA recipe on 1× H100 at rank 32. GLM uses Dojo’s native Miles recipe on 2×8 H200 at rank 16, with an 8-GPU first-time base conversion. | Qwen runs a one-update proof and a two-update smoke. GLM runs one proof update. Each must export, serve and release its GPUs. |
| D4 | SaaS upload, SFT job and inference routes accept tenant bearer tokens on the same host. Private serving and publication routes use Modal Proxy Auth and scoped service credentials. Volumes hold immutable inputs and artifacts. Modal Dict holds dataset metadata, job state and the adapter registry. | Prove self-service upload, inference with the returned alias and URL, tenant isolation, replay safety and recovery after a replica restarts. |
| D5 | Start with one replica maximum per inference engine and a warm floor of zero. Raise the GLM warm floor only if cold-start results and the approved budget justify it. | Confirm cold client behavior, spend and the tested rollback targets. |

Approve D1–D5, target workspace and environments, and the per-lane staging spend limits in Task 0.3. GLM training at the PRD’s single-B300 topology and rank 32 needs separate validation. The proposed two-node topology and rank match Dojo 0.1.3’s shipped GLM preset. [Dojo SFT configuration](https://dojo.modal.dev/guides/recipe#supervised-fine-tuning) · [Miles GLM native LoRA](https://github.com/radixark/miles/pull/3098)

## Phase 0 — Lock the account, dependencies, and spend

1. [ ] **0.1 — Confirm the Modal target.** Use `modal profile current`, `modal environment list` and `modal app list --env <env> --json` against the selected workspace. Use approved environments or provision `sft-staging` and `sft-prod`. Verify payment, B300 capacity and 16-H200 multi-node scheduling. The published Starter limit is 10 concurrent GPUs. Allow at least 20 GPUs if GLM serving and training overlap, or sequence them. Deploy the Dojo Dashboard using Task 0.5. Confirm the CPU launcher can use that dashboard configuration and the expected checkpoint volumes. [GPU allocation](https://modal.com/docs/guide/gpu) · [Multi-node clusters](https://modal.com/docs/guide/multi-node-clusters) · [Modal plans](https://modal.com/pricing)
2. [ ] **0.2 — Establish the reproducible build.** Use Python 3.12, `modal-dojo==0.1.3` and `modal==1.6.1` for the driver. Pin FastAPI, HTTPX and the lockfile independently of the vLLM GPU runtime. Use the candidate registry digest below. Gate the image on a Linux amd64 cold pull, CUDA 13/B300 compatibility, model architecture, `vllm serve --help`, Python/Rust frontend behavior and LoRA route availability. Record the tested versions and digest. [vLLM 0.34.0 release](https://github.com/vllm-project/vllm/releases/tag/v0.34.0) · [vLLM GLM recipe](https://github.com/vllm-project/vllm/blob/main/recipes/models/zai-org/GLM-5.3-Flash.yaml)
3. [ ] **0.3 — Budget Qwen first and price the single GLM proof separately.** Allow Qwen up to 20 minutes on 1× H100 for each of the one-update proof and two-update smoke, plus up to 45 minutes on L4 for staging inference. That is about **$3.23 GPU-only**. Allow GLM one 16× H200 proof of up to 60 minutes and up to 45 minutes on 4× B300 for staging inference. With a verified converted checkpoint, total staging GPU cost is about **$97** at those time limits, including Qwen. If GLM requires first-time conversion, one 8× H200 attempt of up to 120 minutes adds about **$73**, for about **$170 total GPU-only**. Price CPU, RAM, storage and any plan upgrade separately. Confirm the GLM lane fits the approved budget before scheduling it. Use elapsed time limits and stop associated detached runs when they expire. A continuously warm 4× B300 replica would cost about **$682/day GPU-only**. [Modal rates](https://modal.com/pricing)
4. [ ] **0.4 — Create the code and resource layout.** Use `modal/inference_service.py` and `modal/sft_service.py` as deployment entry points, `modal_plane/` for shared code and `tests/modal_plane/` for acceptance tests. Add `scripts/modal-smoke.ps1` and a small synthetic fixture with separate holdout rows. Create or verify three environment-local Volumes (`huggingface-cache`, `customer-sft-datasets`, `customer-lora-adapters`) and the dataset, job, admission and adapter Dicts. Use separate Secrets for caller authentication, publication, and the relay and Dojo settings. The worker uses Modal's in-container identity. The Hugging Face Secret is optional for the public model revisions. Inspect existing names and mount permissions before provisioning. [Modal Volumes](https://modal.com/docs/guide/volumes) · [Modal Proxy Tokens](https://modal.com/docs/guide/webhook-proxy-auth)
5. [ ] **0.5 — Deploy the Dashboard with scale-to-zero.** Run `deploy-modal.ps1 -Target Dashboard -Mode Deploy -DashboardIdleSeconds 60` with the target profile and environment. The deployment sets `dojo-dashboard.fastapi_app` to `min_containers=0` with the requested `scaledown_window`, and disables the `compact_summaries` and `reconcile` schedules. Run `.\scripts\setup-modal-workspace.ps1` to create `sft-dojo-sdk` if needed. Record zero live containers at idle and verify no timer starts a container across a half-hour boundary. [PRD scaling specification](Modal-Inference-and-Dojo-SFT.md#dojo-dashboard-scaling-specification) · [Windows deployment steps](Modal-Deployment-Prerequisites.md#when-ready-to-deploy)

### Inference image specification

Use the digest-pinned `vllm_image` for both origins. Pass these directives in `setup_dockerfile_commands` to `modal.Image.from_registry`. [Image declaration](../modal/inference_service.py) · [Image pin](../modal_plane/models.toml) · [Modal external image requirements](https://modal.com/docs/guide/existing-images)

~~~dockerfile
RUN ln -sf /usr/bin/python3 /usr/local/bin/python
ENTRYPOINT []
~~~

The symlink lets Modal discover the existing Python interpreter and keeps the vLLM dependencies bundled with the image. Clearing the entrypoint lets Modal start its ASGI worker. The worker starts `vllm serve` on `127.0.0.1:8000` through the existing engine supervisor. [Engine startup](../modal_plane/inference.py)

Candidate `modal_plane/models.toml`.

```toml
[images]
vllm = "vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1"
dojo = "0.1.3"
modal = "1.6.1"

[models."glm-5.3-flash"]
repo = "zai-org/GLM-5.3-Flash"
revision = "eb9eb208eb0d988989d07a6a12d0fdeb5f52574a"
inference_gpu = "B300:4"
tensor_parallel = 4
max_model_len = 131072
max_train_tokens = 4096
training_recipe = "glm-miles-native-lora-sft"

[models."qwen3-0.6b"]
repo = "Qwen/Qwen3-0.6B"
revision = "c1899de289a04d12100db370d81485cdf75e47ca"
inference_gpu = "L4"
tensor_parallel = 1
max_model_len = 32768
max_train_tokens = 8192
training_recipe = "qwen-miles-bridge-lora-sft"
```


## Phase 1 — Build and stabilize the inference app

1. [ ] **1.1 — Load each engine from the shared cache.** During the first SFT job that needs a pinned HF snapshot, the worker calls one CPU cache writer and waits for it to commit the complete revision. Inference mounts the cache read-only and resolves weights locally when the trained adapter is published. Start vLLM in a new subprocess group from `@modal.enter()`. Poll loopback `/health` with a deadline and fail promptly if the child exits. On shutdown, terminate, wait with a deadline, then kill and reap the group. Start with GPU and CPU snapshots disabled. Revisit snapshots after measuring restart and warm-up behavior. [Modal memory snapshots](https://modal.com/docs/guide/memory-snapshots)
2. [ ] **1.2 — Apply the GLM baseline.** Set `gpu="B300:4"`, `cpu=16`, `memory=65536`, `scaledown_window=180`, and `@modal.concurrent(max_inputs=40, target_inputs=28)`. Start at 0.90 GPU memory utilization, FP8 KV cache, chunked prefill, and 16,384 batched tokens. Enable prefix caching for tenant traffic after proving server-injected cache salting through the selected frontend. Compare against caching disabled. Begin with the base engine and add LoRA in Phase 4. [GLM model card](https://huggingface.co/zai-org/GLM-5.3-Flash) · [vLLM settings](https://docs.vllm.ai/en/stable/cli/serve/)
3. [ ] **1.3 — Add the Qwen engine in the same Modal app.** Use `gpu="L4"`, 4 CPU, 16 GiB RAM, `scaledown_window=60` and `@modal.concurrent(max_inputs=12, target_inputs=8)`. Use 4,096 batched tokens, a distinct model cache path and a separate vLLM process. Register each serving class from an environment-specific `ENABLED_INFERENCE_MODELS` setting at deploy time. Start staging with `qwen3-0.6b` so GLM image and model boot requirements cannot hold up the Qwen slice. Each enabled origin accepts its base and registered adapters for that revision. [Qwen model card](https://huggingface.co/Qwen/Qwen3-0.6B)
4. [ ] **1.4 — Bound and authenticate the OpenAI paths.** Expose `GET /healthz`, `GET /v1/models` and `POST /v1/chat/completions` through `@modal.asgi_app(requires_proxy_auth=True)`. Derive the tenant from a server-controlled credential map and compare secret digests in constant time. Filter aliases by ownership before resolving them. Cap request bodies at 8 MiB and pass only required headers to loopback. Suppress prompt and response logging. With a valid Modal proxy token, missing or invalid app credentials receive 403. Missing or invalid Modal proxy tokens are rejected by Modal with 401. Accept tenant keys as `Authorization: Bearer <key>` for OpenAI SDK interoperability. Require a separate `X-Origin-Verify` value for the publisher. The public SaaS relay attaches Modal proxy tokens server-side and forwards the authenticated tenant bearer credential to the matching origin over TLS. Keep workspace proxy tokens and publication credentials in service secrets or the release test runner. [Modal Proxy Tokens](https://modal.com/docs/guide/webhook-proxy-auth) · [vLLM LoRA management](https://docs.vllm.ai/en/stable/features/lora/)
5. [ ] **1.5 — Verify transport behavior.** Use one lifespan-scoped `httpx.AsyncClient` per replica with bounded connection/read deadlines and bounded pools. Preserve nonstreaming JSON, incremental SSE deltas, final usage and `[DONE]`. Close the upstream response on success, errors and disconnect. Retry only before emission when the operation is safe to replay. Test both proxy hops against Modal’s documented 150-second HTTP behavior with cold start, long prefill and a stream in progress. Record the client deadline and supported request duration. Approve a temporary warm floor if scale-to-zero fails the intended client envelope. [Modal webhook timeouts](https://modal.com/docs/guide/webhook-timeouts)

Candidate engine command builder. Verify the flags against the pinned image before staging.

```python
def engine_command(model, snapshot, *, lora=False, prefix_cache=False):
    glm = model.slug == "glm-5.3-flash"
    args = [
        "vllm", "serve", str(snapshot),
        "--host", "127.0.0.1", "--port", "8000",
        "--served-model-name", model.slug,
        "--tensor-parallel-size", str(model.tensor_parallel),
        "--max-model-len", str(model.max_model_len),
        "--max-num-batched-tokens", "16384" if glm else "4096",
        "--gpu-memory-utilization", "0.90",
        "--enable-chunked-prefill", "--disable-log-requests",
        "--enable-prefix-caching" if prefix_cache else "--no-enable-prefix-caching",
    ]
    args += ["--language-model-only", "--kv-cache-dtype", "fp8"] if glm else [
        "--dtype", "bfloat16",
    ]
    if lora:
        args += [
            "--enable-lora", "--max-loras", "16",
            "--max-cpu-loras", "64", "--max-lora-rank", "64",
        ]
    return args
```

Set `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True` only for the qualified loopback engine. Keep upstream content alive until the final downstream chunk.

```python
async def relay_chat(client, payload):
    request = client.build_request(
        "POST", "/v1/chat/completions", json=payload,
        headers={"Accept-Encoding": "identity"},
    )
    upstream = await client.send(request, stream=True)
    if upstream.is_error:
        await upstream.aclose()
        return sanitized_openai_error(upstream.status_code)

    async def chunks():
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        finally:
            await upstream.aclose()

    return StreamingResponse(
        chunks(), status_code=upstream.status_code,
        headers={"Content-Type": upstream.headers["Content-Type"],
                 "Cache-Control": "no-store"},
        background=BackgroundTask(upstream.aclose),
    )
```

## Phase 2 — Build the self-service upload, SFT and inference API

1. [ ] **2.1 — Expose the SaaS routes.** Run the SaaS API as a CPU-only `@modal.asgi_app()`. Expose `GET /` for a browser-readable CPU status response. It returns `{"service":"brain-tune-sft","status":"ok"}`. On the same host, expose `POST /datasets`, `POST /jobs/start`, `GET /jobs/{job_id}/status` and `POST /v1/chat/completions` with the caller's SaaS bearer key and applicable scopes. Verify the credential and tenant before reading the body. Resolve tenant scopes from a server-controlled key registry. Workspace, Volume and publication credentials stay server-side. Cap concurrent uploads per tenant. GPU scheduling stays behind validated job admission.
2. [ ] **2.2 — Stream, validate and commit the upload.** Accept the raw UTF-8 JSONL body with `Content-Type: application/x-ndjson`. Stream to a temporary file while computing SHA-256 over the original bytes. Apply a 64 MiB file limit, a 256 KiB per-line limit, and require one valid JSON value per line. Reject oversized bodies with 413 and return sanitized line-numbered 422 errors for invalid rows. Give each complete upload a server-minted dataset UUID. Commit it to `/<tenant>/<dataset_id>/dataset.jsonl` in `customer-sft-datasets`. Return 201 with `dataset_id`, `dataset_sha256`, `row_count` and `size_bytes` after the commit and tenant metadata write succeed. Clean up partial files on failure or disconnect. Budget 120 seconds for upload and commit, test the deployed ingress limit below Modal’s 150-second HTTP timeout, and configure the effective size ceiling from those tests. [Modal Volumes](https://modal.com/docs/guide/volumes) · [Modal HTTP timeouts](https://modal.com/docs/guide/webhook-timeouts)
3. [ ] **2.3 — Validate the model and launch automatically.** Require `base_model`, `dataset_id`, `dataset_sha256`, `adapter_name` and an `Idempotency-Key` on `POST /jobs/start`. Accept one to three epochs, default one. Reject unknown request fields, including internal update overrides. Return 404 for another tenant’s dataset. Reserve tenant and idempotency key atomically with `Dict.put(..., skip_if_exists=True)`. Return 202 with a server-minted job ID. An exact replay returns that ID, and changed inputs under the same key return 409. The CPU worker verifies the committed digest, tokenizes with the selected base, applies its enabled length limit and retains at least ten training rows after the holdout split. Write an immutable job-scoped training snapshot. Submit to the Dojo queue automatically after validation and quota checks. Use the existing `-LoraModels` deployment setting for SFT admission and inference adapter support. Qwen is the default. An admitted base must also have its private origin linked and relay authentication configured. Persist an independent per-job billable launch claim, `launching` state and the Dojo run/app/call IDs. The CPU launcher owns stage-specific Modal SDK credentials and the Dojo dashboard config. [Modal Dict API](https://modal.com/docs/reference/modal.Dict)
4. [ ] **2.4 — Expose status and reconcile runs.** Use `accepted → validating → queued → launching → training → exporting → publishing → ready`. Terminal states include `rejected`, `failed`, `publish_failed` and `cancelled`. Callers can poll the returned `status_url` every few seconds with the same SaaS key. Each poll returns the latest snapshot, so short stages can pass between polls. Return completed updates, the total when known, measured loss when available, heartbeat and a sanitized error code. Report a percentage only when the total is known. Include `model_alias` and `inference_base_url` when ready. Set `inference_base_url` to the configured public SaaS host plus `/v1`. Use the canonical deployment URL supplied by the release configuration. Keep job admission disabled until the canonical URL and private relay targets are configured. Unknown and cross-tenant job IDs return 404. The CPU reconciler recovers failed dispatch before a launch claim, investigates ambiguous launches against Dojo records, and stops detached jobs on timeout. Retry publication from the committed artifact. Verify stopped jobs release their GPUs. [Modal async job pattern](https://modal.com/docs/guide/webhook-timeouts)

5. [ ] **2.5 — Route fine-tuned inference on the SaaS host.** Authenticate the tenant and inference scope, cap the chat body at 8 MiB, and look up `model` in the shared ready-adapter registry under that tenant. Return an OpenAI-shaped 404 for unknown, unpublished or cross-tenant aliases. Select the private Qwen or GLM origin using the registry’s base and a server-configured allowlist. Attach the origin’s Modal proxy credentials from a service secret and forward to `/v1/chat/completions`. Keep one bounded HTTP client in the relay lifespan and preserve JSON and SSE, including usage and `[DONE]`. Close both streams on disconnect. Convert upstream redirects and failures to public errors without exposing private service URLs. Invalid aliases and denied requests schedule zero GPU work. [Modal Proxy Tokens](https://modal.com/docs/guide/webhook-proxy-auth) · [Modal HTTP timeouts](https://modal.com/docs/guide/webhook-timeouts)

Persist the job's `training_data` with its other idempotent inputs. `prompt_completion` uses two JSON Pointers to select the prompt and target fields. `record_completion` pairs the supplied `prompt` with the original row as the target. `conversation` reads the specified `messages_path` and defaults to `/messages` for older requests or job records. The CPU preflight resolves the selected mapping and reports any invalid row with its source line number before launch. It keeps the final prepared example for holdout evaluation. [Conversation fixture](../tests/fixtures/support.jsonl)

Candidate upload handler. The staging helper owns streaming limits, per-line validation, tempfile cleanup and the Volume commit. Its return value comes from committed metadata.

```python
@web_app.post("/datasets", status_code=201)
async def upload_dataset(request: Request):
    tenant = await authenticate_tenant(request.headers, scope="sft:write")
    require_ndjson(request.headers)
    return await stage_committed_dataset(
        tenant_id=tenant.id,
        chunks=request.stream(),
        max_bytes=64 * 1024**2,
        max_line_bytes=256 * 1024,
        deadline_seconds=120,
    )
```

The caller uploads once, then submits the returned reference. This example expects rows such as `{"task":{"question":"How many washers are in stock?"},"result":{"quantity":42}}`. Use the same key for identical retries.

```powershell
$jobApi = "https://<sft-control-origin>"
$headers = @{ Authorization = "Bearer $env:SAAS_API_KEY" }
$dataset = Invoke-RestMethod -Method Post -Uri "$jobApi/datasets" `
  -Headers $headers -ContentType 'application/x-ndjson' -InFile '.\training.jsonl'

$jobKey = [guid]::NewGuid().ToString()  # Save and reuse for retries.
$headers['Idempotency-Key'] = $jobKey
$payload = @{
  base_model = 'qwen3-0.6b'
  dataset_id = $dataset.dataset_id
  dataset_sha256 = $dataset.dataset_sha256
  adapter_name = 'inventory-v1'
  epochs = 1
  training_data = @{
    mode = 'prompt_completion'
    prompt_path = '/task/question'
    completion_path = '/result'
  }
}
Invoke-RestMethod -Method Post -Uri "$jobApi/jobs/start" `
  -Headers $headers -ContentType 'application/json' -Body ($payload | ConvertTo-Json -Depth 4)
```

Once job status is `ready`, use its returned `inference_base_url` as the OpenAI SDK base URL and `model_alias` as the request’s model. The base URL already includes `/v1`. For example, this sends the request through the same SaaS host as the upload.

```powershell
# $ready comes from GET /jobs/<job_id>/status after state becomes "ready".
$chatHeaders = @{ Authorization = "Bearer $env:SAAS_API_KEY" }
$chat = @{
  model = $ready.model_alias
  messages = @(@{ role = 'user'; content = 'Hello' })
}
Invoke-RestMethod -Method Post -Uri "$($ready.inference_base_url)/chat/completions" `
  -Headers $chatHeaders -ContentType 'application/json' -Body ($chat | ConvertTo-Json -Depth 4)
```

## Phase 3 — Implement both Dojo LoRA SFT recipes

1. [ ] **3.1 — Connect prepared examples to Dojo.** Reuse the `DatasetConfig` whose `input_key()` returns `"messages"`, `label_key()` returns `None` and `rows()` streams the normalized snapshot. The CPU preflight converts each supported training mode into the message rows that Miles consumes. Avoid cross-tenant materialization caches. The CPU launcher must reach the dataset and the account’s Dojo configuration. Evaluate against an external holdout because Dojo SFT rejects `eval_dataset`. [Dojo SFT configuration](https://dojo.modal.dev/guides/recipe#supervised-fine-tuning)
2. [ ] **3.2 — Build Qwen rank-32 SFT.** The documented `Qwen3_0_6B_Recipe` uses Slime SFT. Implement the LoRA variant with Dojo `MilesRecipe` in Bridge mode. Keep the embeddings and LM head frozen and train attention and dense MLP adapters, with rank 32, alpha 64, BF16 compute, `qwen3` loss masking and 4,096 proof tokens. Verify the pinned image builds the matching Bridge provider and emits or can export a PEFT adapter. [Qwen SFT recipe](https://dojo.modal.dev/guides/recipe#supervised-fine-tuning) · [Miles Bridge support](https://github.com/radixark/miles/blob/main/docs/advanced/lora.md)
3. [ ] **3.3 — Build GLM rank-16 SFT.** Start from `GLM_5_3_Flash_LoRA_Recipe` with rank 16, alpha 32, BF16 compute and the preset’s frozen FP8 source, TP8/EP16 and native module exclusions. Preserve the pinned Miles image and refs. Cold-probe the conversion and verify its completion marker. Test the exact GLM template in the pinned SFT runtime with one- and multi-turn fixture rows. The upstream GLM LoRA run validates RL, while the SFT mask generator exposes Qwen-derived modes. If the default mask fails the fixture, add a GLM-only pin-checked patch to `miles.rollout.sft_rollout` selecting a dedicated mask generator. Compare against the original token stream, require assistant targets and the intended terminator, mask system/user spans, and preserve the SFT return contract and timing hooks. Pass these checks before GPU launch. [Upstream GLM LoRA run](https://github.com/radixark/miles/pull/3098) · [Pinned SFT entrypoint](https://raw.githubusercontent.com/radixark/miles/24bd5fb7166a185f309399e52f43b100e4369203/miles/rollout/sft_rollout.py) · [Pinned mask implementation](https://raw.githubusercontent.com/radixark/miles/24bd5fb7166a185f309399e52f43b100e4369203/miles/utils/mask_utils.py)
4. [ ] **3.4 — Prove each recipe within the staging budget.** Run a Qwen one-update proof and a separate two-update smoke. Once those pass, run one GLM proof update against a verified converted checkpoint if available. Reuse the resulting adapters for the staging and production inference checks. Use synthetic rows that cover two complete update batches and retain a held-out example. Require the expected update count, finite SFT loss, nonzero adapter deltas, frozen base, committed save and step timing. Compare one deterministic held-out completion with the pinned base and record both outputs. Qwen may qualify its 8,192-token cap by including a boundary row in the two-update run. GLM starts at 4,096 training tokens and its 32,768-token training target moves to a later budget. Calculate and enforce the effective maximum update count for every customer run, with a four-hour job deadline at most.
5. [ ] **3.5 — Record and monitor the run.** Capture Dojo run ID, app ID, function-call ID, exact recipe, token budget, timing and terminal state. Monitor with `modal-dojo run get <run-id> --verbose --json`, `run params` and `run logs --tail 200`. Keep private prompts and labels out of traces and receipts. Stop on non-finite loss, a missed deadline or exhausted budget, and confirm the cluster releases its GPUs. Preserve committed artifacts for diagnosis.

The [shared recipe selector](../modal_plane/recipes/__init__.py) dispatches explicitly by `base_model` and checks the recipe’s model ID and revision against the serving pin. [Qwen uses Miles Bridge](../modal_plane/recipes/qwen3_0_6b.py) and [GLM uses Dojo’s native Miles preset](../modal_plane/recipes/glm_5_3_flash.py). `steps` is an internal staging override scoped to the synthetic fixture. Qwen accepts one or two updates. GLM accepts one. Customer mode uses `num_epoch` and a server-calculated update cap. Confirm the final-save policy, gradient scope and precision on the pinned trainer.

## Phase 4 — Export, publish, and verify both adapters

1. [ ] **4.1 — Export the correct committed checkpoint.** Locate `iter_*/adapter` from the run’s checkpoint root, enumerate committed saves and match the final recorded update. Dojo 0.1.3’s `TrainingRun.latest_checkpoint()` skips native Miles LoRA saves. Prefer an already exported PEFT pair. For Qwen, export through the pinned Bridge provider where needed. For GLM native shards, reuse the pinned Miles adapter mapping in a CPU exporter and implement checked TP shard reassembly, matching replica validation and A/B projection mapping for KDA, DSA and dense/shared MLP. Dojo 0.1.3’s bundled native-to-PEFT converter is DeepSeek V4.1-specific. Verify base-weight shapes, target modules, rank, scaling, tensor finiteness and adapter-specific output. An unmapped, missing or incompatible tensor fails the export. [Miles LoRA checkpoint formats](https://github.com/radixark/miles/blob/main/docs/advanced/lora.md) · [Native GLM implementation](https://github.com/radixark/miles/pull/3098)
2. [ ] **4.2 — Commit an immutable artifact.** Publish under `/<tenant>/<job_id>/<artifact_version>/` with `adapter_model.safetensors`, `adapter_config.json`, and `manifest.json` containing owner, base/revision, job ID, tensor count, rank and file checksums. Stage locally, close writers, commit, and reread from a fresh reader. Expose `ft-<tenant>-<adapter-name>-<job-id>` and bind it to a single immutable adapter version for that job. The replica retries registration only for the same verified version, and a new job gets a new alias. Resolve server-controlled paths from verified manifests.
3. [ ] **4.3 — Register and recover adapters.** Call protected `POST /internal/adapters/verify` on the matching model origin with a committed artifact ID. Per replica, coalesce identical loads and serialize Volume reload and copy. Close all mounted file handles before `reload()`, then copy and verify on local SSD before vLLM loads it. On an ambiguous load response, retry registration with the same verified local files and `load_inplace`. Mark the registry ready only after an authenticated adapter completion succeeds. Before each adapter request, check the ready registry and lazily register the adapter on a new replica. Bound active adapters to 16 per engine initially. Cap disk usage and drain active requests before retiring a local adapter. [Modal Volume reload semantics](https://modal.com/docs/guide/volumes) · [vLLM runtime LoRA management](https://docs.vllm.ai/en/stable/features/lora/)
4. [ ] **4.4 — Gate GLM on observed vLLM compatibility.** vLLM lists GLM’s text backbone as LoRA-capable. The tuned GLM recipe documents configurations without LoRA. Test the actual Dojo adapter on TP4 B300 with concurrent base traffic, 131,072-token admission, SSE and fresh-replica recovery. Diagnose any failure at the export mapping, frontend route, target module or FP8 kernel. If the runtime cannot load a supported target set, prepare a scoped retraining option or a pinned SGLang compatibility option for approval. Keep the job in `publish_failed` until the live probe succeeds. [vLLM model support](https://github.com/vllm-project/vllm/blob/main/docs/models/supported_models.md) · [vLLM GLM recipe](https://github.com/vllm-project/vllm/blob/main/recipes/models/zai-org/GLM-5.3-Flash.yaml) · [SGLang GLM recipe](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx)

Loopback registration uses a verified server-side path.

```python
async def register_adapter(engine, verified):
    response = await engine.post(
        "/v1/load_lora_adapter",
        json={
            "lora_name": verified.engine_alias,
            "lora_path": str(verified.local_dir),
        },
    )
    response.raise_for_status()
    await probe_adapter_completion(engine, verified.engine_alias)
```

Save **one execution receipt per recipe per run**. These are the required receipt fields. Record observed values in staging and reference those receipts from the production release record. Record production adapter publication and inference checks alongside them.

| Receipt field | Qwen3-0.6B | GLM-5.3-Flash |
| --- | --- | --- |
| Recipe | `qwen-miles-bridge-lora-sft` | `glm-miles-native-lora-sft` |
| Training topology / rank / alpha | 1× H100 / 32 / 64 | 2×8 H200 / 16 / 32 |
| IDs and inputs | Job ID, Dojo run ID, Modal app and call IDs, base revision, dataset digest, train/holdout row counts | Same fields plus cold conversion app ID when applicable |
| Run evidence | Requested and observed updates, initial/final finite loss, step/substep timing, GPU release and spend | Same fields for the GLM cluster |
| Artifact and inference | Checkpoint iteration, file digests, protected origin, external alias, holdout and fresh-replica results | Same fields plus native export mapping version when applicable |
| Outcome | Terminal state, timestamps, safe failure code if applicable | Same fields |

## Phase 5 — Validate, deploy, and hand over on Modal

1. [ ] **5.1 — Pass local and CPU checks.** Compile/import both apps. Test raw JSONL upload with a SaaS key, authentication before body consumption, streamed size and line limits, disconnect cleanup, commit-before-201, tenant ownership, and valid job submission with the returned dataset ID and digest. Test cross-tenant rejection, concurrent idempotency retries, checksum mismatch, model selection, template/mask correctness and corrupt adapters. Test the public chat route with ready, unpublished and cross-tenant aliases, including the SaaS key’s inference scope, correct origin selection, JSON, SSE and disconnect cleanup. Verify that unsuccessful uploads, failed preflight and denied chat requests schedule zero GPUs.
2. [ ] **5.2 — Qualify Qwen end to end in staging.** Enable the Qwen inference origin and stage the CPU SFT app. Upload the fixture using a tenant bearer token, start the one-update proof and then the two-update smoke through the job API, and verify the receipts. Use the same SaaS key and the returned base URL and alias for an authenticated public completion. Reuse the adapter for the 32,768-token envelope check and reload on a fresh L4 replica, within Task 0.3’s time limits. Record the release settings and receipt so Qwen can be promoted independently.
3. [ ] **5.3 — Qualify GLM with the single proof artifact.** After Qwen passes, enable the GLM origin and publish credentials. Submit the synthetic dataset through the same SaaS routes, run one GLM proof update, and verify its receipt and export, then call the public chat route with the same SaaS key and returned base URL and alias. Use the same artifact to verify SSE usage and `[DONE]`, both cross-base denials, one 131,072-token admission including generation allowance, and base traffic while registering the adapter. Record cold and warm time-to-first-token from those requests. Defer the GLM load sweep and any additional SFT validation runs to a separate budget.
4. [ ] **5.4 — Deploy both apps to the approved production environment.** Promote the tested images, code and settings after each base’s staging receipt passes. Capture previous versions where present. Deploy inference before training. In production, verify SaaS authentication and one fixture upload on CPU. Promote the checksum-verified synthetic test adapters into the production Volume under a dedicated test tenant and write a synthetic production job record for each verified adapter. Verify both private base routes and each adapter through the public SaaS chat route, using the production status response’s alias and base URL. Use the staging receipts as the training evidence for promotion. If GLM is blocked, present the verified Qwen release for a Qwen-only promotion decision. Record app IDs, tags, private engine URLs, the public SaaS base URL, receipts, spend and rollback versions. Enable caller admission for each verified recipe.
5. [ ] **5.5 — Prove rollback.** Pause admissions before replacing a failing controller. Restore the last verified deployment with `modal app rollback <app> <version> --env <env>` where available, or redeploy the retained release and pins. On a first release, stop the failed app through the release operator and keep its traffic closed. Withdraw a broken adapter’s registry pointer and retain the artifact and job state. Recheck base access and infer against the last known-good alias through the public SaaS route. [Modal app rollback CLI](https://modal.com/docs/cli/latest/app)

Use Task 0.5 to deploy the production Dashboard. Use the [workspace prerequisites](Modal-Deployment-Prerequisites.md) and [deployment script](../scripts/deploy-modal.ps1) to deploy the project apps.

For an authorized staging proof, edit `sft-dojo-sdk` in the staging environment. Set `SFT_ENVIRONMENT_KIND=staging`, `SFT_STAGING_UPDATES=1` for either proof or `2` for the Qwen smoke, and `SFT_FIXTURE_TENANT` to the caller's tenant ID. Set `SFT_FIXTURE_SHA256` to the lowercase SHA-256 of the exact [fixture](../tests/fixtures/support.jsonl) uploaded. The optional `MAX_SFT_UPDATES` defaults to 3,000.

```powershell
& .\scripts\deploy-modal.ps1 -Profile 'your-configured-profile' -Environment sft-staging -Mode Plan
```

**Release is complete** when both apps are deployed to the approved production environment, both base choices have a verified SFT receipt and a tenant-scoped alias callable through the public SaaS route, and warm-floor and spend settings match the approval.
