# Product Requirements Document (PRD): GLM-5.3-Flash Serverless Inference & No-Code Fine-Tuning Platform

**Document Version:** 1.0  
**Target Audience:** AI Coding Agent / Full-Stack & ML Infrastructure Engineers  
**Core Stack:** Modal (4× B300 GPUs, vLLM, Modal Dojo), Cloudflare (Workers, Hono, AI Gateway, KV, D1, R2)

The current upload and job contract supersedes this draft's ChatML-only upload proposal. [Current SFT caller contract](Modal-Inference-and-Dojo-SFT-PRD.md#32-sft-caller-contract)

---

## 1. Executive Summary & Business Model

### 1.1 Product Vision
Build a high-margin, serverless LLM inference and no-code Supervised Fine-Tuning (SFT) platform powered by **GLM-5.3-Flash** (`THUDM/glm-5-3-flash`) hosted on **Modal** (`4 × B300` GPUs) and fronted by **Cloudflare's edge stack**.

### 1.2 Phased Go-To-Market Strategy
1. **Phase 1 — API Aggregator Launch (e.g., OpenRouter):** Expose an OpenAI-compatible, 128k-context inference endpoint to bootstrap immediate token volume and saturate continuous batching queues without frontend acquisition overhead.
2. **Phase 2 — Self-Serve Developer & Business Portal:** Launch a web portal offering:
   - Direct pay-as-you-go API access with prepaid credit balances and Zero-Data-Retention (ZDR) toggles.
   - A **no-code JSONL upload workflow** enabling non-technical business users to fine-tune domain-specific LoRA adapters via **Modal Dojo** and deploy them instantaneously onto the shared 4× B300 cluster via **vLLM Multi-LoRA**.

### 1.3 Unit Economics & Pricing Targets
- **Base Compute Burn (24/7 ceiling):** 4 × B300 GPUs at `$0.001972/sec` per GPU (`$28.40/hr` / `$681.52/day` raw GPU + CPU/RAM overhead ≈ **`$800/day`** target ceiling, mitigated by idle `scaledown_window`).
- **Base Inference Pricing:** **`$0.15` / 1M input tokens** and **`$0.50` / 1M output tokens** (Break-even at ~2.46B–3.64B tokens/day depending on I/O mix).
- **Fine-Tuned Inference Pricing (`ft-*` models):** **`$0.30` / 1M input tokens** and **`$1.00` / 1M output tokens** (2× base rate on shared VRAM with zero additional idle GPU burn).
- **SFT Training Pricing:** **`$5.00` / 1M trained tokens** (`tokens_per_epoch × epochs`), subject to a **`$1.00` minimum job floor**.

---

## 2. System Architecture Overview

```text
[Customers / OpenRouter / No-Code Web Portal]
                     │
                     ▼
   ┌───────────────────────────────────┐
   │  Cloudflare Edge Layer            │
   │  - Edge Proxy Worker (Auth/Bill)  │
   │  - Hono Portal API (R2 Upload)    │
   │  - Cloudflare AI Gateway (Logs)   │
   │  - KV (Keys) | D1 (SQL) | R2      │
   └─────────────────┬─────────────────┘
                     │ HTTPS + X-Origin-Verify Header
                     ▼
   ┌───────────────────────────────────┐
   │  Modal GPU Compute Plane          │
   │  1. Inference: 4x B300 vLLM       │
   │     - 128k Context + Prefix Cache │
   │     - Multi-LoRA Runtime Loading  │
   │  2. Training: 1x B300 Modal Dojo  │
   │     - Ephemeral LoRA SFT Jobs     │
   └─────────────────┬─────────────────┘
                     │ Shared Persistence
                     ▼
   ┌───────────────────────────────────┐
   │  Modal Volumes                    │
   │  - hf-model-cache                 │
   │  - customer-sft-datasets          │
   │  - customer-lora-adapters         │
   └───────────────────────────────────┘
```

---

## 3. Repository Structure

The Coding Agent should scaffold the repository using the following monorepo layout:

```text
glm-platform/
├── modal/
│   ├── serve_glm_vllm.py          # Production 4x B300 Multi-LoRA vLLM inference server
│   └── train_glm_dojo.py          # Ephemeral 1x B300 Modal Dojo SFT worker + HTTP trigger
├── cloudflare/
│   ├── proxy-worker/
│   │   ├── src/
│   │   │   └── index.ts           # Edge inference proxy, SSE usage sniffer, D1 cron rollup
│   │   ├── schema.sql             # D1 database schema (users, usage_logs, daily_metrics)
│   │   └── wrangler.toml          # KV, D1, AI Gateway, and Cron bindings
│   └── portal-api/
│       ├── src/
│       │   ├── index.ts           # Main Hono application
│       │   └── routes/
│       │       └── finetune.ts    # Streaming JSONL validator, token quoter, R2 uploader
│       └── wrangler.toml          # R2, D1, KV, and Modal webhook bindings
└── README.md
```

---

## 4. Component Specifications & Reference Implementations

### 4.1 Modal Inference Service (`modal/serve_glm_vllm.py`)

#### Functional Requirements
- **Hardware:** `gpu="B300:4"`, `cpu=16`, `memory=65536` (64 GB RAM).
- **Context & Batching:** `--max-model-len 131072` (128k minimum), `--enable-prefix-caching`, `--enable-chunked-prefill`, `--max-num-batched-tokens 16384`.
- **Cold-Start & Autoscaling:** `enable_memory_snapshot=True` on `@modal.enter(snap=True)`, `scaledown_window=180`, `min_containers=1` (configurable to `0` off-peak), `@modal.concurrent(max_inputs=40, target_inputs=28)`.
- **Multi-LoRA Runtime Serving:** `--enable-lora`, `--max-loras 16`, `--max-cpu-loras 64`, `--max-lora-rank 64`, with `VLLM_ALLOW_RUNTIME_LORA_UPDATING="True"`.
- **Security & Zero-Data-Retention:** vLLM binds strictly to `127.0.0.1:8000` with `--disable-log-requests`. Public traffic enters through a FastAPI ASGI wrapper that validates the `X-Origin-Verify` header using `secrets.compare_digest` before proxying SSE streams via `httpx`.
- **Dynamic Volume Reload:** Whenever `/v1/load_lora_adapter` is invoked, call `lora_adapters_vol.reload()` prior to forwarding to vLLM so newly committed Dojo checkpoints appear immediately.

#### Reference Code (`modal/serve_glm_vllm.py`)
```python
import os
import modal

vllm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "vllm>=0.6.4",
        "huggingface_hub[hf_transfer]>=0.26.0",
        "fastapi[standard]>=0.115.0",
        "httpx>=0.27.0",
    )
    .env({
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True",
    })
)

app = modal.App("glm-5-3-flash-vllm")

hf_cache_vol = modal.Volume.from_name("hf-model-cache", create_if_missing=True)
lora_adapters_vol = modal.Volume.from_name("customer-lora-adapters", create_if_missing=True)

MODEL_ID = "THUDM/glm-5-3-flash"
SERVED_MODEL_NAME = "glm-5.3-flash"
VLLM_PORT = 8000
ADAPTERS_DIR = "/adapters"


@app.cls(
    image=vllm_image,
    gpu="B300:4",
    cpu=16,
    memory=65536,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        ADAPTERS_DIR: lora_adapters_vol,
    },
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("cloudflare-origin-secret"),
    ],
    scaledown_window=180,
    min_containers=1,
    enable_memory_snapshot=True,
    timeout=3600,
)
@modal.concurrent(
    max_inputs=40,
    target_inputs=28,
)
class VLLMServer:
    @modal.enter(snap=True)
    def start_engine(self):
        import subprocess
        import time
        import urllib.request

        cmd = [
            "python", "-m", "vllm.entrypoints.openai.api_server",
            "--model", MODEL_ID,
            "--served-model-name", SERVED_MODEL_NAME,
            "--tensor-parallel-size", "4",
            "--max-model-len", "131072",
            "--gpu-memory-utilization", "0.90",
            "--enable-prefix-caching",
            "--enable-chunked-prefill",
            "--max-num-batched-tokens", "16384",
            "--dtype", "bfloat16",
            "--port", str(VLLM_PORT),
            "--host", "127.0.0.1",
            "--disable-log-requests",
            "--enable-lora",
            "--max-loras", "16",
            "--max-cpu-loras", "64",
            "--max-lora-rank", "64",
        ]

        self.process = subprocess.Popen(cmd)

        health_url = f"http://127.0.0.1:{VLLM_PORT}/health"
        for _ in range(180):
            try:
                with urllib.request.urlopen(health_url, timeout=2) as res:
                    if res.status == 200:
                        print("vLLM Multi-LoRA Engine is healthy and ready.")
                        break
            except Exception:
                time.sleep(1)
        else:
            raise RuntimeError("vLLM server failed to start within 180 seconds.")

    @modal.asgi_app()
    def serve(self):
        import secrets
        import httpx
        from fastapi import FastAPI, HTTPException, Request
        from fastapi.responses import StreamingResponse

        web_app = FastAPI()
        expected_secret = os.environ["MODAL_ORIGIN_SECRET"]
        client = httpx.AsyncClient(base_url=f"http://127.0.0.1:{VLLM_PORT}", timeout=600.0)

        @web_app.api_route("/{path:path}", methods=["GET", "POST", "OPTIONS"])
        async def proxy(request: Request, path: str):
            incoming_secret = request.headers.get("X-Origin-Verify", "")
            if not secrets.compare_digest(incoming_secret, expected_secret):
                raise HTTPException(status_code=403, detail="Direct access forbidden")

            if path == "v1/load_lora_adapter":
                lora_adapters_vol.reload()

            url = httpx.URL(path=f"/{path}", query=request.url.query.encode("utf-8"))
            body = await request.body()

            req = client.build_request(
                method=request.method,
                url=url,
                headers={"Content-Type": request.headers.get("Content-Type", "application/json")},
                content=body,
            )
            upstream_resp = await client.send(req, stream=True)

            async def stream_generator():
                try:
                    async for chunk in upstream_resp.aiter_bytes():
                        yield chunk
                finally:
                    await upstream_resp.aclose()

            return StreamingResponse(
                stream_generator(),
                status_code=upstream_resp.status_code,
                media_type=upstream_resp.headers.get("content-type"),
            )

        return web_app

    @modal.exit()
    def stop_engine(self):
        if hasattr(self, "process"):
            self.process.terminate()
            self.process.wait()
```

---

### 4.2 Cloudflare Edge Inference Proxy & Billing Worker (`cloudflare/proxy-worker/`)

#### Functional Requirements
- **API Key Validation:** Look up `key:<apiKey>` in Cloudflare KV (`API_KEYS_KV`) for sub-millisecond edge authentication and credit balance verification.
- **Admin Endpoint Protection:** Reject any public request targeting `load_lora_adapter` or `unload_lora_adapter` with HTTP `403`.
- **Multi-Tenant Adapter Isolation:** For any model starting with `ft-`, verify `model.startsWith("ft-" + userRecord.userId + "-")` so tenants cannot access another user's private adapter.
- **Stream Usage Extraction:** Automatically inject `stream_options: { include_usage: true }` on streaming requests and parse the final SSE chunk inside a `TransformStream` (`ctx.waitUntil`) without delaying TTFT or chunk delivery.
- **ZDR Support:** If `userRecord.zdr === true`, attach `cf-aig-skip-cache: true` and `cf-aig-collect-log: false` before forwarding through Cloudflare AI Gateway.
- **Tiered Billing & Daily Rollup:** Log every request to Cloudflare D1 (`usage_logs`), applying `$0.15/$0.50` per 1M tokens for base requests and `$0.30/$1.00` per 1M tokens for `ft-*` requests. Run a daily cron (`5 0 * * *`) to aggregate P&L into `daily_metrics` against the `$800/day` target and purge logs older than 30 days.

#### Database Schema (`cloudflare/proxy-worker/schema.sql`)
```sql
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    balance_usd REAL NOT NULL DEFAULT 0.0,
    zdr_enabled INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS usage_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    api_key TEXT NOT NULL,
    model_name TEXT NOT NULL DEFAULT 'glm-5.3-flash',
    is_finetuned INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_usage_created_at ON usage_logs(created_at);
CREATE INDEX IF NOT EXISTS idx_usage_user_id ON usage_logs(user_id);
CREATE INDEX IF NOT EXISTS idx_usage_finetuned ON usage_logs(is_finetuned, created_at);

CREATE TABLE IF NOT EXISTS daily_metrics (
    day TEXT PRIMARY KEY,
    total_requests INTEGER NOT NULL DEFAULT 0,
    total_input_tokens INTEGER NOT NULL DEFAULT 0,
    total_output_tokens INTEGER NOT NULL DEFAULT 0,
    total_revenue_usd REAL NOT NULL DEFAULT 0.0,
    target_cost_usd REAL NOT NULL DEFAULT 800.0,
    net_margin_usd REAL NOT NULL DEFAULT -800.0
);
```

#### Reference Code (`cloudflare/proxy-worker/src/index.ts`)
```typescript
const PRICING = {
  base: {
    inputPerMillion: 0.15,
    outputPerMillion: 0.50,
  },
  finetuned: {
    inputPerMillion: 0.30,
    outputPerMillion: 1.00,
  },
};

export interface Env {
  API_KEYS_KV: KVNamespace;
  BILLING_DB: D1Database;
  AI_GATEWAY_BASE_URL: string;
  MODAL_ORIGIN_SECRET: string;
}

export default {
  async fetch(request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
    if (request.method === "OPTIONS") {
      return new Response(null, {
        headers: {
          "Access-Control-Allow-Origin": "*",
          "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
          "Access-Control-Allow-Headers": "Content-Type, Authorization",
        },
      });
    }

    const url = new URL(request.url);

    if (
      url.pathname.includes("load_lora_adapter") ||
      url.pathname.includes("unload_lora_adapter")
    ) {
      return jsonError("Unauthorized management endpoint", 403);
    }

    const authHeader = request.headers.get("Authorization") || "";
    const apiKey = authHeader.replace("Bearer ", "").trim();

    if (!apiKey) {
      return jsonError("Missing Authorization header", 401);
    }

    const userRecord = await env.API_KEYS_KV.get<{
      userId: string;
      balance: number;
      zdr?: boolean;
    }>(`key:${apiKey}`, { type: "json" });

    if (!userRecord || userRecord.balance <= 0) {
      return jsonError("Invalid API key or insufficient balance", 403);
    }

    let bodyObj: any;
    let isStream = false;
    let requestedModel = "glm-5.3-flash";
    let isFineTuned = false;

    if (request.method === "POST") {
      try {
        bodyObj = await request.json();
        requestedModel = (bodyObj.model || "glm-5.3-flash").trim();
        isFineTuned = requestedModel.startsWith("ft-");
        isStream = Boolean(bodyObj.stream);

        if (isFineTuned && !requestedModel.startsWith(`ft-${userRecord.userId}-`)) {
          return jsonError("Access denied to requested fine-tuned model", 403);
        }

        if (isStream) {
          bodyObj.stream_options = {
            ...(bodyObj.stream_options || {}),
            include_usage: true,
          };
        }
      } catch {
        return jsonError("Invalid JSON payload", 400);
      }
    }

    const targetUrl = `${env.AI_GATEWAY_BASE_URL}${url.pathname}`;

    const proxyHeaders = new Headers();
    proxyHeaders.set("Content-Type", "application/json");
    proxyHeaders.set("X-Origin-Verify", env.MODAL_ORIGIN_SECRET);

    if (userRecord.zdr === true) {
      proxyHeaders.set("cf-aig-skip-cache", "true");
      proxyHeaders.set("cf-aig-collect-log", "false");
    }

    const upstreamResponse = await fetch(targetUrl, {
      method: request.method,
      headers: proxyHeaders,
      body: bodyObj ? JSON.stringify(bodyObj) : null,
    });

    if (!upstreamResponse.ok) {
      return new Response(upstreamResponse.body, {
        status: upstreamResponse.status,
        headers: { "Content-Type": "application/json" },
      });
    }

    if (!isStream) {
      const responseData: any = await upstreamResponse.json();
      if (responseData.usage) {
        ctx.waitUntil(
          recordUsage(
            env,
            userRecord.userId,
            apiKey,
            requestedModel,
            isFineTuned,
            responseData.usage
          )
        );
      }
      return new Response(JSON.stringify(responseData), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }

    const { readable, writable } = new TransformStream();
    ctx.waitUntil(
      pipeAndTrackStream(
        upstreamResponse.body!,
        writable,
        env,
        userRecord.userId,
        apiKey,
        requestedModel,
        isFineTuned
      )
    );

    return new Response(readable, {
      status: 200,
      headers: {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
      },
    });
  },

  async scheduled(event: ScheduledEvent, env: Env, ctx: ExecutionContext): Promise<void> {
    await env.BILLING_DB.prepare(`
      INSERT INTO daily_metrics (
        day,
        total_requests,
        total_input_tokens,
        total_output_tokens,
        total_revenue_usd,
        target_cost_usd,
        net_margin_usd
      )
      SELECT
        date('now', '-1 day') AS day,
        COUNT(*) AS total_requests,
        COALESCE(SUM(input_tokens), 0) AS total_input_tokens,
        COALESCE(SUM(output_tokens), 0) AS total_output_tokens,
        COALESCE(SUM(cost_usd), 0.0) AS total_revenue_usd,
        800.0 AS target_cost_usd,
        COALESCE(SUM(cost_usd), 0.0) - 800.0 AS net_margin_usd
      FROM usage_logs
      WHERE created_at >= datetime('now', '-1 day', 'start of day')
        AND created_at < datetime('now', 'start of day')
      ON CONFLICT(day) DO UPDATE SET
        total_requests = excluded.total_requests,
        total_input_tokens = excluded.total_input_tokens,
        total_output_tokens = excluded.total_output_tokens,
        total_revenue_usd = excluded.total_revenue_usd,
        net_margin_usd = excluded.net_margin_usd;
    `).run();

    await env.BILLING_DB.prepare(`
      DELETE FROM usage_logs
      WHERE created_at < datetime('now', '-30 days');
    `).run();
  },
};

async function pipeAndTrackStream(
  readable: ReadableStream,
  writable: WritableStream,
  env: Env,
  userId: string,
  apiKey: string,
  modelName: string,
  isFineTuned: boolean
) {
  const writer = writable.getWriter();
  const reader = readable.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalUsage: any = null;

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      await writer.write(value);

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("
");
      buffer = lines.pop() || "";

      for (const line of lines) {
        if (line.startsWith("data: ") && line !== "data: [DONE]") {
          try {
            const parsed = JSON.parse(line.slice(6));
            if (parsed.usage) {
              finalUsage = parsed.usage;
            }
          } catch {
            // Ignore partial JSON frames
          }
        }
      }
    }
  } finally {
    await writer.close();
    if (finalUsage) {
      await recordUsage(env, userId, apiKey, modelName, isFineTuned, finalUsage);
    }
  }
}

async function recordUsage(
  env: Env,
  userId: string,
  apiKey: string,
  modelName: string,
  isFineTuned: boolean,
  usage: { prompt_tokens?: number; completion_tokens?: number }
) {
  const inputTokens = usage.prompt_tokens || 0;
  const outputTokens = usage.completion_tokens || 0;

  const rate = isFineTuned ? PRICING.finetuned : PRICING.base;
  const costUsd =
    (inputTokens * rate.inputPerMillion + outputTokens * rate.outputPerMillion) /
    1_000_000;

  await env.BILLING_DB.prepare(
    `INSERT INTO usage_logs (
      user_id,
      api_key,
      model_name,
      is_finetuned,
      input_tokens,
      output_tokens,
      cost_usd,
      created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'))`
  )
    .bind(
      userId,
      apiKey,
      modelName,
      isFineTuned ? 1 : 0,
      inputTokens,
      outputTokens,
      costUsd
    )
    .run();
}

function jsonError(message: string, status: number): Response {
  return new Response(JSON.stringify({ error: { message, status } }), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}
```

---

### 4.3 No-Code Portal Backend — Hono Dataset Validator & Quoter (`cloudflare/portal-api/src/routes/finetune.ts`)

#### Functional Requirements
- **Memory-Safe Streaming Validation:** Stream uploaded `.jsonl` files via `TextDecoderStream` to stay under the Cloudflare Worker 128 MB RAM limit.
- **Schema Verification:** Ensure every line parses as valid ChatML JSON containing a `messages` array (`system`, `user`, `assistant`) with at least one non-empty `assistant` turn and a minimum of 10 valid examples.
- **Upfront Price Calculation:** Estimate tokens (`~3.6 chars/token` + role overhead), multiply by `epochs`, and calculate the upfront quote at `$5.00 / 1M tokens` with a `$1.00` minimum floor.
- **R2 Staging:** Store validated uploads in Cloudflare R2 (`DATASETS_R2`) for zero-egress transfer to Modal upon payment confirmation.

#### Reference Code (`cloudflare/portal-api/src/routes/finetune.ts`)
```typescript
import { Hono } from "hono";

type Bindings = {
  DATASETS_R2: R2Bucket;
  BILLING_DB: D1Database;
  MODAL_TRIGGER_URL: string;
  MODAL_ORIGIN_SECRET: string;
};

type Variables = {
  userId: string;
};

const app = new Hono<{ Bindings: Bindings; Variables: Variables }>();

const TRAINING_PRICE_PER_1M_TOKENS = 5.0;
const MIN_TRAINING_EXAMPLES = 10;
const MAX_SEQ_LENGTH = 32768;

app.post("/api/finetune/validate-and-quote", async (c) => {
  const formData = await c.req.formData();
  const file = formData.get("file");
  const epochs = Math.min(10, Math.max(1, Number(formData.get("epochs") || 3)));
  const userId = c.get("userId");

  if (!(file instanceof File)) {
    return c.json({ error: "Missing .jsonl file upload" }, 400);
  }

  if (!file.name.endsWith(".jsonl")) {
    return c.json({ error: "File must have a .jsonl extension" }, 400);
  }

  const reader = file.stream().pipeThrough(new TextDecoderStream()).getReader();

  let buffer = "";
  let lineNumber = 0;
  let validExamples = 0;
  let totalTokensPerEpoch = 0;
  let oversizedExamples = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += value;
    const lines = buffer.split("
");
    buffer = lines.pop() || "";

    for (const rawLine of lines) {
      lineNumber++;
      const trimmed = rawLine.trim();
      if (!trimmed) continue;

      const validation = validateSftLine(trimmed);
      if (!validation.valid) {
        return c.json({ valid: false, error: `Line ${lineNumber}: ${validation.error}` }, 400);
      }

      validExamples++;
      totalTokensPerEpoch += validation.estimatedTokens;
      if (validation.estimatedTokens > MAX_SEQ_LENGTH) {
        oversizedExamples++;
      }
    }
  }

  if (buffer.trim()) {
    lineNumber++;
    const validation = validateSftLine(buffer.trim());
    if (!validation.valid) {
      return c.json({ valid: false, error: `Line ${lineNumber}: ${validation.error}` }, 400);
    }
    validExamples++;
    totalTokensPerEpoch += validation.estimatedTokens;
  }

  if (validExamples < MIN_TRAINING_EXAMPLES) {
    return c.json(
      {
        valid: false,
        error: `Dataset needs at least ${MIN_TRAINING_EXAMPLES} valid examples (found ${validExamples}).`,
      },
      400
    );
  }

  const totalTrainedTokens = totalTokensPerEpoch * epochs;
  const estimatedCostUsd = Number(
    Math.max(1.0, (totalTrainedTokens / 1_000_000) * TRAINING_PRICE_PER_1M_TOKENS).toFixed(2)
  );

  const uploadId = crypto.randomUUID();
  const r2Key = `uploads/${userId}/${uploadId}.jsonl`;
  await c.env.DATASETS_R2.put(r2Key, file.stream(), {
    httpMetadata: { contentType: "application/jsonl" },
  });

  return c.json({
    valid: true,
    upload_id: uploadId,
    r2_key: r2Key,
    summary: {
      valid_examples: validExamples,
      tokens_per_epoch: totalTokensPerEpoch,
      epochs,
      total_trained_tokens: totalTrainedTokens,
      oversized_examples_truncated: oversizedExamples,
      quoted_price_usd: estimatedCostUsd,
    },
  });
});

function validateSftLine(
  line: string
): { valid: boolean; error?: string; estimatedTokens: number } {
  let obj: any;
  try {
    obj = JSON.parse(line);
  } catch {
    return { valid: false, error: "Invalid JSON syntax.", estimatedTokens: 0 };
  }

  if (!Array.isArray(obj.messages) || obj.messages.length < 2) {
    return {
      valid: false,
      error: 'Each line must contain a "messages" array with at least 2 turns.',
      estimatedTokens: 0,
    };
  }

  let hasAssistantReply = false;
  let charCount = 0;

  for (const msg of obj.messages) {
    if (!msg || typeof msg.role !== "string" || typeof msg.content !== "string") {
      return {
        valid: false,
        error: 'Every message must have string "role" and "content" fields.',
        estimatedTokens: 0,
      };
    }

    if (!["system", "user", "assistant"].includes(msg.role)) {
      return {
        valid: false,
        error: `Unsupported role "${msg.role}". Use system, user, or assistant.`,
        estimatedTokens: 0,
      };
    }

    if (msg.role === "assistant" && msg.content.trim().length > 0) {
      hasAssistantReply = true;
    }

    charCount += msg.content.length + 16;
  }

  if (!hasAssistantReply) {
    return {
      valid: false,
      error: 'Must include at least one non-empty "assistant" message to train on.',
      estimatedTokens: 0,
    };
  }

  const estimatedTokens = Math.ceil(charCount / 3.6);
  return { valid: true, estimatedTokens };
}

export default app;
```

---

### 4.4 Modal Dojo Ephemeral SFT Training Worker (`modal/train_glm_dojo.py`)

#### Functional Requirements
- **Ephemeral Compute:** Run on `gpu="B300:1"` (`cpu=8`, `memory=32768`) with `\$0` idle cost.
- **HTTPS Trigger & Status Polling:** Expose a lightweight CPU-only `@modal.fastapi_endpoint()` trigger so the Hono backend can download the staged R2 dataset into `customer-sft-datasets`, spawn `run_customer_sft.spawn(...)`, and poll `{job_id}_status.json` from `customer-lora-adapters` over HTTPS without running a separate Python microservice.
- **LoRA Configuration:** Train with `lora_r=32` (`<= --max-lora-rank 64`), `lora_alpha=64`, `max_seq_length=32768`, `bf16=True`.
- **Automatic Hot-Deploy:** Upon completion, commit the adapter weights (`adapter_model.safetensors` + `adapter_config.json`) to `/adapters/{user_id}/{adapter_name}` and POST to `${VLLM_INTERNAL_URL}/v1/load_lora_adapter` with `X-Origin-Verify`.

#### Reference Code (`modal/train_glm_dojo.py`)
```python
import json
import os
import secrets
import time
import modal

dojo_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "git+https://github.com/modal-projects/modal-dojo.git",
        "torch>=2.4.0",
        "transformers>=4.46.0",
        "peft>=0.13.0",
        "datasets>=3.0.0",
        "accelerate>=1.0.0",
        "httpx>=0.27.0",
        "fastapi[standard]>=0.115.0",
        "huggingface_hub[hf_transfer]>=0.26.0",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

app = modal.App("glm-5-3-flash-dojo-sft")

hf_cache_vol = modal.Volume.from_name("hf-model-cache", create_if_missing=True)
datasets_vol = modal.Volume.from_name("customer-sft-datasets", create_if_missing=True)
lora_adapters_vol = modal.Volume.from_name("customer-lora-adapters", create_if_missing=True)

MODEL_ID = "THUDM/glm-5-3-flash"
DATASETS_DIR = "/datasets"
ADAPTERS_DIR = "/adapters"


@app.function(
    image=dojo_image,
    gpu="B300:1",
    cpu=8,
    memory=32768,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        DATASETS_DIR: datasets_vol,
        ADAPTERS_DIR: lora_adapters_vol,
    },
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("cloudflare-origin-secret"),
        modal.Secret.from_name("vllm-endpoint-secret"),
    ],
    timeout=14400,
)
def run_customer_sft(
    job_id: str,
    user_id: str,
    adapter_name: str,
    jsonl_filename: str,
    epochs: int = 3,
    lora_rank: int = 32,
    learning_rate: float = 2e-4,
):
    import httpx
    from dojo import SFTTrainer, TrainConfig

    datasets_vol.reload()

    dataset_path = f"{DATASETS_DIR}/{user_id}/{jsonl_filename}"
    output_dir = f"{ADAPTERS_DIR}/{user_id}/{adapter_name}"
    status_file = f"{ADAPTERS_DIR}/{user_id}/{job_id}_status.json"
    os.makedirs(output_dir, exist_ok=True)

    def update_ui_status(state: str, progress_pct: int, current_loss: float = None, error: str = None):
        payload = {
            "job_id": job_id,
            "user_id": user_id,
            "model_alias": f"ft-{user_id}-{adapter_name}",
            "state": state,
            "progress_pct": progress_pct,
            "current_loss": current_loss,
            "error": error,
            "updated_at": int(time.time()),
        }
        with open(status_file, "w") as f:
            json.dump(payload, f)
        lora_adapters_vol.commit()

    try:
        update_ui_status("initializing", 5)

        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Uploaded dataset not found at {dataset_path}")

        config = TrainConfig(
            model_name_or_path=MODEL_ID,
            dataset_path=dataset_path,
            output_dir=output_dir,
            use_lora=True,
            lora_r=lora_rank,
            lora_alpha=lora_rank * 2,
            lora_dropout=0.05,
            num_train_epochs=epochs,
            learning_rate=learning_rate,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,
            max_seq_length=32768,
            bf16=True,
            logging_steps=5,
            save_strategy="epoch",
        )

        def on_step_log(metrics: dict):
            pct = min(90, max(10, int(metrics.get("progress", 0.1) * 85) + 10))
            loss = metrics.get("loss")
            update_ui_status("training", pct, current_loss=loss)

        trainer = SFTTrainer(config=config, on_log=on_step_log)
        trainer.train()

        trainer.save_adapter(output_dir)
        lora_adapters_vol.commit()

        update_ui_status("deploying", 95)

        vllm_url = os.environ["VLLM_INTERNAL_URL"]
        origin_secret = os.environ["MODAL_ORIGIN_SECRET"]
        served_adapter_alias = f"ft-{user_id}-{adapter_name}"

        resp = httpx.post(
            f"{vllm_url}/v1/load_lora_adapter",
            headers={
                "Content-Type": "application/json",
                "X-Origin-Verify": origin_secret,
            },
            json={
                "lora_name": served_adapter_alias,
                "lora_path": output_dir,
            },
            timeout=60.0,
        )
        resp.raise_for_status()

        update_ui_status("ready", 100)
        return {"status": "ready", "model": served_adapter_alias}

    except Exception as exc:
        update_ui_status("failed", 0, error=str(exc))
        raise


@app.function(
    image=dojo_image,
    volumes={
        DATASETS_DIR: datasets_vol,
        ADAPTERS_DIR: lora_adapters_vol,
    },
    secrets=[modal.Secret.from_name("cloudflare-origin-secret")],
)
@modal.asgi_app()
def control_plane():
    import httpx
    from fastapi import FastAPI, HTTPException, Request
    from pydantic import BaseModel

    web_app = FastAPI()
    expected_secret = os.environ["MODAL_ORIGIN_SECRET"]

    def verify_secret(request: Request):
        incoming = request.headers.get("X-Origin-Verify", "")
        if not secrets.compare_digest(incoming, expected_secret):
            raise HTTPException(status_code=403, detail="Unauthorized")

    class StartJobRequest(BaseModel):
        job_id: str
        user_id: str
        adapter_name: str
        dataset_url: str  # Short-lived presigned R2 URL from Hono backend
        epochs: int = 3
        lora_rank: int = 32

    @web_app.post("/jobs/start")
    async def start_job(payload: StartJobRequest, request: Request):
        verify_secret(request)
        user_dir = f"{DATASETS_DIR}/{payload.user_id}"
        os.makedirs(user_dir, exist_ok=True)
        filename = f"{payload.job_id}.jsonl"
        dest_path = f"{user_dir}/{filename}"

        async with httpx.AsyncClient(timeout=120.0) as client:
            res = await client.get(payload.dataset_url)
            res.raise_for_status()
            with open(dest_path, "wb") as f:
                f.write(res.content)

        datasets_vol.commit()

        call = run_customer_sft.spawn(
            job_id=payload.job_id,
            user_id=payload.user_id,
            adapter_name=payload.adapter_name,
            jsonl_filename=filename,
            epochs=payload.epochs,
            lora_rank=payload.lora_rank,
        )
        return {"accepted": True, "job_id": payload.job_id, "modal_call_id": call.object_id}

    @web_app.get("/jobs/{user_id}/{job_id}/status")
    async def get_status(user_id: str, job_id: str, request: Request):
        verify_secret(request)
        lora_adapters_vol.reload()
        status_file = f"{ADAPTERS_DIR}/{user_id}/{job_id}_status.json"
        if not os.path.exists(status_file):
            return {"job_id": job_id, "state": "queued", "progress_pct": 0}
        with open(status_file, "r") as f:
            return json.load(f)

    return web_app
```

---

## 5. Implementation & Deployment Sequence for Coding Agent

### Milestone 1: Modal Infrastructure & Inference Deployment
1. Create required Modal secrets:
   - `huggingface-secret` (`HF_TOKEN`)
   - `cloudflare-origin-secret` (`MODAL_ORIGIN_SECRET=<openssl rand -hex 32>`)
2. Deploy `modal/serve_glm_vllm.py` via `modal deploy modal/serve_glm_vllm.py` and capture the generated `.modal.run` base URL.
3. Save that URL as `VLLM_INTERNAL_URL` inside the `vllm-endpoint-secret` Modal secret.

### Milestone 2: Cloudflare Edge Proxy & Billing Setup
1. Configure a **Cloudflare AI Gateway** instance with a Custom Provider pointing to `VLLM_INTERNAL_URL`.
2. Provision Cloudflare **KV** (`API_KEYS_KV`) and **D1** (`BILLING_DB`), and execute `cloudflare/proxy-worker/schema.sql`.
3. Deploy `cloudflare/proxy-worker` with `AI_GATEWAY_BASE_URL`, `MODAL_ORIGIN_SECRET`, and cron schedule `5 0 * * *`.
4. Verify OpenAI compatibility (`/v1/chat/completions`, streaming SSE usage extraction, ZDR header forwarding, and `403` rejection on direct `.modal.run` requests).

### Milestone 3: No-Code Fine-Tuning Portal & Modal Dojo Integration
1. Deploy `modal/train_glm_dojo.py` via `modal deploy modal/train_glm_dojo.py` and capture the `control_plane` `.modal.run` URL.
2. Provision Cloudflare **R2** (`DATASETS_R2`) and deploy `cloudflare/portal-api` (Hono).
3. Wire the No-Code Web UI flow:
   - Upload `.jsonl` -> `POST /api/finetune/validate-and-quote` -> Display upfront price & example count.
   - Confirm payment -> Generate presigned R2 URL -> `POST {MODAL_TRIGGER_URL}/jobs/start`.
   - Poll `GET {MODAL_TRIGGER_URL}/jobs/{userId}/{jobId}/status` -> Render live progress bar & loss metric -> Enable playground for `ft-{userId}-{adapterName}` once `state === "ready"`.

---

## 6. Acceptance Criteria & Guardrails Checklist
- [ ] Direct requests to Modal `.modal.run` URLs without a valid `X-Origin-Verify` header return `HTTP 403`.
- [ ] Public requests to `/v1/load_lora_adapter` via the Cloudflare Worker return `HTTP 403`.
- [ ] Requests to `ft-{userId}-{adapter}` verify that `{userId}` matches the authenticated API key owner.
- [ ] Streaming SSE completions emit exact `prompt_tokens` and `completion_tokens` and record accurate `$0.15/$0.50` (base) or `$0.30/$1.00` (fine-tuned) revenue in D1.
- [ ] Malformed JSONL uploads fail fast in the Hono Worker with line-numbered errors before touching Modal GPUs.
- [ ] Completed Dojo SFT adapters hot-load into the running 4× B300 vLLM cluster with zero downtime.
