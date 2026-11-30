# Brain Tune SFT

Brain Tune SFT is a Modal-hosted service for fine-tuning language models on customer conversation data and serving the resulting adapters through an OpenAI-compatible API. Qwen3-0.6B is the first release target. GLM-5.3-Flash has a separate training and inference configuration and requires its own qualification before release.

## Features

- **Self-service datasets** — Upload ChatML JSONL over HTTP and receive a dataset reference and SHA-256 digest.
- **Model-selectable training** — Choose a supported base model, name the adapter, and configure one to three training epochs.
- **Job progress** — Submit asynchronous jobs, poll their stages and available training metrics, and safely retry submissions with an idempotency key.
- **Fine-tuned inference** — Use a ready model alias and the returned inference URL for JSON or streaming chat completions.
- **Tenant isolation** — Authenticate requests with tenant API keys and scope datasets, jobs, and adapters to their owners.
- **On-demand compute** — Use ephemeral Dojo GPU training and scale-to-zero inference. Reuse pinned model weights through a shared Hugging Face cache.

## Technology

The service uses [Modal](https://modal.com/) for serverless CPU and GPU functions, private endpoints, Volumes, Dicts, and Secrets. [Modal Dojo](https://dojo.modal.dev/) supplies the training lifecycle and Miles recipes. FastAPI provides the public HTTP service, and vLLM serves inference. The deployment tools use Python 3.12 and PowerShell on Windows.

The current dependency baseline includes `modal-dojo==0.1.3`, `modal==1.6.1`, and a pinned vLLM 0.34.0 image. The model recipes use Qwen3-0.6B with Miles Bridge LoRA and GLM-5.3-Flash with Dojo's native Miles LoRA preset.

## Documentation

- [Product requirements](docs/Modal-Inference-and-Dojo-SFT-PRD.md)
- [Windows setup and deployment](docs/Modal-Deployment-Prerequisites.md)
- [Implementation plan](docs/Modal-Inference-and-Dojo-SFT-Implementation-Plan.md)
- [Service and API specification](docs/Modal-Inference-and-Dojo-SFT.md)

The product requirements and release gates describe the intended behavior. Consult the deployment guide and release evidence for the status of a particular environment.

## License

[GNU Affero General Public License v3.0](LICENSE.md)
