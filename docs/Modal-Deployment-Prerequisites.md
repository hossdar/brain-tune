# Modal setup on Windows

## Start here

Open PowerShell in the project folder and run:

~~~powershell
.\scripts\setup-modal-workspace.ps1
~~~

The script uses your active Modal CLI profile and prints the workspace and environment. It creates the project Volumes, Dicts, and missing Secrets. At the end it prints the path of `workspace-secrets.md`. Open that file to see the values setup saved in Modal and the starter SaaS API key from this Windows account.

When setup asks for a Hugging Face token, paste the token you already have. Press Enter to skip it. Setup keeps an existing `huggingface-secret` and skips the prompt in that case.

The report is refreshed at `%LOCALAPPDATA%\ModalSft\<environment-id>\workspace-secrets.md`. It contains real credentials. Keep it private. It records what setup last wrote, including values from earlier runs of this script. The proxy pair saved locally by Dojo appears separately under `local_dojo_proxy_token`. An older Secret that setup kept and has no local record for is listed by name. Setup uses Modal API requests for resource names and endpoint URLs. The report is built on Windows.

## Where the Secret values come from

| Secret | Source of its values |
| --- | --- |
| `sft-saas-keys` | Setup generates the starter SaaS API key on Windows and saves its SHA-256 hash in Modal as `SAAS_KEYS_JSON`. The report shows the original key under `local_starter_saas_api_key`. Setup keeps an existing caller Secret. |
| `sft-publisher` | Setup generates `MODAL_ORIGIN_SECRET` on Windows the first time. The SFT worker uses it to register trained adapters with inference. Setup keeps an existing publisher Secret. |
| `sft-relay` | Setup fills a missing `INFERENCE_PROXY_KEY` and `INFERENCE_PROXY_SECRET` pair from Dojo. `INFERENCE_ORIGINS_JSON` maps model slugs to their private Modal URLs. `PUBLIC_SAAS_ORIGIN` is the SFT API URL. Setup fills the URLs from deployed endpoints. |
| `sft-dojo-sdk` | Setup creates this after the Dojo Dashboard exists. It saves `SFT_DOJO_DASHBOARD_ORIGIN`, `MODAL_ENVIRONMENT`, `MODAL_KEY`, and `MODAL_SECRET` for live training progress. |
| `huggingface-secret` | Optional. Setup saves the token you paste as `HF_TOKEN`. The pinned Qwen and GLM weights are public. |

## If setup asks for a proxy token

In the target Modal workspace, open **Settings → Proxy Tokens**. Use a key and secret that can access your environment. Save the pair at the Dojo prompts, then rerun setup. [Modal proxy tokens](https://modal.com/docs/guide/webhook-proxy-auth)

~~~powershell
.\.venv\Scripts\modal-dojo.exe set-proxy-auth
.\scripts\setup-modal-workspace.ps1
~~~

## When ready to deploy

Use the same PowerShell window for all steps. This walkthrough deploys Qwen first.

1. **Select the Modal environment.** Use the environment printed by workspace setup. The example uses `main`.

   ~~~powershell
   $env:MODAL_PROFILE = & .\.venv\Scripts\modal.exe profile current
   $env:MODAL_ENVIRONMENT = 'main'
   $modalTarget = @{ Profile = $env:MODAL_PROFILE; Environment = $env:MODAL_ENVIRONMENT }
   ~~~

   In [Modal → Environments](https://modal.com/settings/workspace-management/environments/all), open that environment and set **Image Builder Version** to `2025.06`. This version works with Modal `1.6.1`, which Dojo `0.1.3` pins. The `2026.10` builder requires Modal `1.6.3` or newer. The environment setting applies to the next image build, including builds started by Dojo from the SFT worker. [Modal image builder versions](https://modal.com/docs/guide/migrate-image-builder)

2. **Deploy the Dojo Dashboard.** `-DashboardIdleSeconds 60` sets how long the web container can stay up after the last request finishes. The deployment sets the minimum container count to zero and disables both Dojo maintenance schedules. Use the same flag on later Dashboard deployments to keep your chosen window. The second command creates `sft-dojo-sdk` if needed and refreshes `workspace-secrets.md`.

   ~~~powershell
   .\scripts\deploy-modal.ps1 @modalTarget -Target Dashboard -Mode Deploy -DashboardIdleSeconds 60
   .\scripts\setup-modal-workspace.ps1
   ~~~

3. **Deploy Qwen inference and the SFT API.** The script deploys `modal-inference` first, then `modal-dojo-sft`. The deployment output shows the private `sft-qwen-origin` URL and the public `sft-api` URL.

   ~~~powershell
   .\scripts\deploy-modal.ps1 @modalTarget -Target Both -Mode Deploy
   ~~~

4. **Save the URLs and apply them to the API.** Setup writes both URLs to `sft-relay` and the report. Redeploy SFT to load those settings. The caller's inference base URL is the public `sft-api` URL followed by `/v1`.

   ~~~powershell
   .\scripts\setup-modal-workspace.ps1
   .\scripts\deploy-modal.ps1 @modalTarget -Target Sft -Mode Deploy
   ~~~

   Open the public `sft-api` URL in a browser. Its root returns `{"service":"brain-tune-sft","status":"ok"}` from the CPU API. The private `sft-qwen-origin` URL serves authenticated requests from the relay.

### Start a Qwen training job

**Step 4 enables Qwen3-0.6B training.** Leave `sft-relay` as configured by workspace setup. Use the public `sft-api` URL and your SaaS API key for both requests.

1. Upload your training JSONL to `POST /datasets`. Save the returned `dataset_id` and `dataset_sha256`.
2. Send `POST /jobs/start` with those two values, `base_model` set to `qwen3-0.6b`, an `adapter_name`, and a new `Idempotency-Key` header. Set `training_data` to map fields or use complete records as targets. Requests that omit `training_data` use the conversation mode. A `202 Accepted` response includes the job ID and status URL.

The worker downloads the pinned weights into `huggingface-cache` during validation if needed. Later jobs reuse that revision. [Upload and job request examples](Modal-Inference-and-Dojo-SFT.md#dataset-upload)

### Check idle containers

In the selected Modal environment, use **Containers** to check live compute. The **Apps** page continues to show deployed apps while they are idle. Expect zero live containers after requests and jobs finish and the idle windows elapse. The SFT app starts a CPU supervisor for each accepted job and releases it after the job reaches its final state.

### Add GLM when ready

After GLM is approved for release, include both model slugs so inference can serve both models and the SFT API can accept jobs for both. Workspace setup saves the new private origin between deployments. [Release acceptance](Modal-Inference-and-Dojo-SFT.md#release-acceptance)

~~~powershell
$models = @('qwen3-0.6b', 'glm-5.3-flash')
.\scripts\deploy-modal.ps1 @modalTarget -Target Inference -Mode Deploy -InferenceModels $models -LoraModels $models
.\scripts\setup-modal-workspace.ps1
.\scripts\deploy-modal.ps1 @modalTarget -Target Sft -Mode Deploy -LoraModels $models
~~~

## Storage

The three Volumes hold the Hugging Face model cache, uploaded training data, and published adapters.

### Dicts

A Modal Dict stores records by key. This project uses four Dicts for dataset records, job status, launch claims, and published model aliases. [Modal Dicts](https://modal.com/docs/guide/dicts)
