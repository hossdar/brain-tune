"""Prepare the Modal workspace and record locally known Secret values."""

from getpass import getpass
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
from tempfile import NamedTemporaryFile

import modal
from modal_dojo.common.config import modal_proxy_auth_headers
from modal_dojo.common.dashboard import DASHBOARD_APP_NAME, DASHBOARD_WEB_FUNCTION

from modal_plane.config import (
    ADAPTERS_DICT, ADAPTER_VOLUME, CLAIMS_DICT, DATASETS_DICT, DATASET_VOLUME,
    HF_VOLUME, INFERENCE_APP, JOBS_DICT, SFT_APP, https_origin,
)


PROJECT_SECRETS = ("sft-saas-keys", "sft-publisher", "sft-relay", "sft-dojo-sdk", "huggingface-secret")


def protected_value(path, create=None):
    """Recover the local starter key or save it before registering its hash."""
    recovering = path.is_file()
    if recovering:
        command = (
            "$key = ConvertTo-SecureString -String ([Console]::In.ReadToEnd().Trim()); "
            "[Console]::Write([System.Net.NetworkCredential]::new('', $key).Password)"
        )
        value = path.read_text(encoding="ascii")
    elif create is not None:
        command = "ConvertTo-SecureString -AsPlainText -Force -String ([Console]::In.ReadToEnd()) | ConvertFrom-SecureString"
        value = create()
    else:
        return None

    # The inbox PowerShell uses its own module path when started from PowerShell 7.
    shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    shell_env = {key: item for key, item in os.environ.items() if key.upper() != "PSMODULEPATH"}
    result = subprocess.run(
        [str(shell), "-NoProfile", "-NonInteractive", "-Command", "$ErrorActionPreference='Stop'; " + command],
        input=value, text=True, capture_output=True, env=shell_env,
    )
    if result.returncode or not result.stdout.strip():
        raise OSError("Windows could not open the starter key file.")
    if recovering:
        return result.stdout.strip()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="ascii") as file:
        file.write(result.stdout.strip())
    return value


def web_origin(get_function):
    # This lookup reads Modal's deployment metadata. It does not call the endpoint.
    try:
        url = get_function().get_web_url()
    except modal.exception.NotFoundError:
        return None
    return https_origin(url) if url else None


def relay_has_proxy(scope):
    # Modal can check key names without exposing their values.
    keys = ["INFERENCE_PROXY_KEY", "INFERENCE_PROXY_SECRET"]
    try:
        modal.Secret.from_name("sft-relay", required_keys=keys, **scope).hydrate()
    except (modal.exception.NotFoundError, modal.exception.InvalidError):
        return False
    return True


def previous_values(path):
    if path.is_file():
        _, start, body = path.read_text(encoding="utf-8").partition("\n~~~json\n")
        if start:
            return json.loads(body.split("\n~~~", 1)[0]).get("secret_values_written_by_setup", {})
    return {}


def write_report(path, environment, values, existing, caller_key, headers, finished):
    report = {
        "environment": environment,
        "setup_completed": finished,
        "secret_values_written_by_setup": values,
        "existing_secrets_without_locally_recorded_values": sorted(existing - values.keys()),
        "local_starter_saas_api_key": caller_key,
        "local_dojo_proxy_token": headers or None,
    }
    text = (
        "# Modal setup Secret values\n\n"
        "This file contains active credentials. Keep it private.\n\n"
        "The values are from the last time setup wrote each field. Direct edits in Modal "
        "are outside this record. The local Dojo token is shown separately from "
        "values written to Modal. Existing values unavailable locally stay in Modal.\n\n"
        f"~~~json\n{json.dumps(report, indent=2)}\n~~~\n"
    )
    temp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with temp:
            temp.write(text)
        Path(temp.name).replace(path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def setup_workspace(environment, state_dir):
    scope = {"environment_name": environment}
    state_dir.mkdir(parents=True, exist_ok=True)
    path = state_dir / "workspace-secrets.md"
    values = previous_values(path)
    existing = set()
    caller_key = None
    headers = {}
    finished = False

    def save(name, fields):
        if name in existing:
            modal.Secret.from_name(name, **scope).update(fields)
        else:
            modal.Secret.objects.create(name, fields, **scope)
            existing.add(name)
        # Record a value only after Modal acknowledged the write.
        values.setdefault(name, {}).update(fields)

    try:
        existing = {item.name for item in modal.Secret.objects.list(**scope)} & set(PROJECT_SECRETS)
        values = {name: fields for name, fields in values.items() if name in existing}
        for name in (HF_VOLUME, DATASET_VOLUME, ADAPTER_VOLUME):
            modal.Volume.objects.create(name, allow_existing=True, **scope)
        for name in (DATASETS_DICT, JOBS_DICT, CLAIMS_DICT, ADAPTERS_DICT):
            modal.Dict.objects.create(name, allow_existing=True, **scope)

        # Preserve existing tenant credentials. The recovery file also keeps
        # a new key available if a run stops before its Secret is created.
        key_path = state_dir / "caller-key.dpapi"
        if "sft-saas-keys" not in existing:
            key = protected_value(key_path, lambda: "sft_" + secrets.token_hex(32))
            digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
            demo = {"tenant_id": "demo", "scopes": ["sft:write", "sft:read", "inference:invoke"]}
            save("sft-saas-keys", {"SAAS_KEYS_JSON": json.dumps({digest: demo})})
            caller_key = key
        else:
            caller_key = protected_value(key_path)
        if "sft-publisher" not in existing:
            save("sft-publisher", {"MODAL_ORIGIN_SECRET": secrets.token_hex(32)})
        if "huggingface-secret" not in existing and sys.stdin.isatty():
            token = getpass("Paste your Hugging Face token (Enter to skip): ").strip()
            if token:
                save("huggingface-secret", {"HF_TOKEN": token})

        headers = modal_proxy_auth_headers()
        relay = {}
        if headers and ("sft-relay" not in existing or not relay_has_proxy(scope)):
            relay.update(INFERENCE_PROXY_KEY=headers["Modal-Key"], INFERENCE_PROXY_SECRET=headers["Modal-Secret"])
        origins = {}
        for slug, class_name in (("qwen3-0.6b", "QwenServer"), ("glm-5.3-flash", "GLMServer")):
            origin = web_origin(lambda: modal.Cls.from_name(INFERENCE_APP, class_name, **scope)().serve)
            if origin:
                origins[slug] = origin
        if origins or "sft-relay" not in existing:
            relay["INFERENCE_ORIGINS_JSON"] = json.dumps(origins)
        public = web_origin(lambda: modal.Function.from_name(SFT_APP, "control_plane", **scope))
        if public:
            relay["PUBLIC_SAAS_ORIGIN"] = public
        if relay:
            save("sft-relay", relay)

        if "sft-dojo-sdk" not in existing and headers:
            dashboard_url = web_origin(
                lambda: modal.Function.from_name(DASHBOARD_APP_NAME, DASHBOARD_WEB_FUNCTION, **scope)
            )
            if dashboard_url:
                save("sft-dojo-sdk", {
                    "MODAL_ENVIRONMENT": environment,
                    "SFT_DOJO_DASHBOARD_ORIGIN": dashboard_url,
                    "MODAL_KEY": headers["Modal-Key"],
                    "MODAL_SECRET": headers["Modal-Secret"],
                })

        finished = True
        print("Workspace setup complete.")
        if not headers:
            print(r"To save your Modal proxy token, run .\.venv\Scripts\modal-dojo.exe set-proxy-auth.")
    finally:
        write_report(path, environment, values, existing, caller_key, headers, finished)
        print(f"Secret values report: {path}")


def main():
    try:
        workspace = modal.Workspace.from_context().hydrate()
        environment = modal.Environment.from_context().hydrate()
        print(f"Setting up {workspace.name} / {environment.name}", flush=True)
        state_dir = Path(os.environ["LOCALAPPDATA"]) / "ModalSft" / environment.object_id
        setup_workspace(environment.name, state_dir)
    except modal.exception.AuthError:
        print(r"Sign in with .\.venv\Scripts\modal.exe setup and rerun.", file=sys.stderr)
        return 1
    except (modal.exception.Error, OSError, ValueError) as error:
        # Raw SDK errors can contain credential values.
        print(f"Workspace setup stopped ({type(error).__name__}).", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
