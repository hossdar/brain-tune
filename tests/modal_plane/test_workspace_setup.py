"""Exercise the single Windows setup path without changing a Modal workspace."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import modal

from scripts import setup_modal_workspace as setup


class WorkspaceSetupTests(unittest.TestCase):
    def test_setup_uses_environment_id_when_workspace_has_only_a_name(self):
        # WorkspaceNameLookup populates the workspace name without an ID.
        workspace = Mock(hydrate=Mock(return_value=SimpleNamespace(name="example-workspace")))
        environment = Mock(hydrate=Mock(return_value=SimpleNamespace(name="main", object_id="en-test")))
        output = io.StringIO()
        with (
            TemporaryDirectory() as folder,
            patch.dict(os.environ, {"LOCALAPPDATA": folder}),
            patch.object(modal.Workspace, "from_context", return_value=workspace),
            patch.object(modal.Environment, "from_context", return_value=environment),
            patch.object(setup, "setup_workspace") as provision,
            redirect_stdout(output),
        ):
            self.assertEqual(setup.main(), 0)
            provision.assert_called_once_with("main", Path(folder) / "ModalSft" / "en-test")

        self.assertIn("Setting up example-workspace / main", output.getvalue())

    def test_workspace_setup_finishes_without_hugging_face_login_or_dashboard(self):
        out = io.StringIO()
        proxy = {"Modal-Key": "wk-fake", "Modal-Secret": "ws-fake"}
        with (
            TemporaryDirectory() as folder,
            redirect_stdout(out),
            patch.object(setup, "modal", Mock(exception=modal.exception)) as service,
            patch.object(setup, "protected_value", return_value="sft_fake"),
            patch.object(setup.sys.stdin, "isatty", return_value=True),
            patch.object(setup, "getpass", return_value=""),
            patch.object(setup, "modal_proxy_auth_headers", return_value=proxy),
        ):
            service.Secret.objects.list.return_value = []
            service.Function.from_name.return_value.get_web_url.side_effect = modal.exception.NotFoundError("app absent")
            service.Cls.from_name.side_effect = modal.exception.NotFoundError("app absent")
            setup.setup_workspace("test", Path(folder))

        self.assertEqual(service.Volume.objects.create.call_count, 3)
        self.assertEqual(service.Dict.objects.create.call_count, 4)
        created = {call.args[0]: call.args[1] for call in service.Secret.objects.create.call_args_list}
        self.assertEqual(set(created), {"sft-publisher", "sft-saas-keys", "sft-relay"})
        self.assertEqual(created["sft-relay"], {
            "INFERENCE_ORIGINS_JSON": "{}",
            "INFERENCE_PROXY_KEY": "wk-fake",
            "INFERENCE_PROXY_SECRET": "ws-fake",
        })
        self.assertIn("Workspace setup complete.", out.getvalue())
        self.assertNotIn("auth login", out.getvalue())
        self.assertNotIn("sft_fake", out.getvalue())
        self.assertNotIn("ws-fake", out.getvalue())

    def test_setup_links_both_models_and_saves_the_pasted_hugging_face_token(self):
        proxy = {"Modal-Key": "wk-fake", "Modal-Secret": "ws-fake"}
        with (
            TemporaryDirectory() as folder,
            redirect_stdout(io.StringIO()),
            patch.object(setup, "modal", Mock(exception=modal.exception)) as service,
            patch.object(setup, "modal_proxy_auth_headers", return_value=proxy),
            patch.object(setup.sys.stdin, "isatty", return_value=True),
            patch.object(setup, "getpass", return_value="hf_fake"),
        ):
            service.Secret.objects.list.return_value = [
                SimpleNamespace(name=name)
                for name in ("sft-saas-keys", "sft-publisher", "sft-relay")
            ]
            service.Function.from_name.side_effect = [
                Mock(get_web_url=Mock(return_value=url))
                for url in ("https://api.example.test/", "https://dojo.example.test")
            ]
            service.Cls.from_name.side_effect = [
                Mock(return_value=Mock(serve=Mock(get_web_url=Mock(return_value=url))))
                for url in ("https://qwen.example.test", "https://glm.example.test")
            ]

            setup.setup_workspace("test", Path(folder))

        created = {call.args[0]: call.args[1] for call in service.Secret.objects.create.call_args_list}
        self.assertEqual(created["huggingface-secret"], {"HF_TOKEN": "hf_fake"})
        self.assertEqual(created["sft-dojo-sdk"]["SFT_DOJO_DASHBOARD_ORIGIN"], "https://dojo.example.test")
        self.assertNotIn("MODAL_TOKEN_SECRET", created["sft-dojo-sdk"])
        service.Secret.from_name.assert_called_with("sft-relay", environment_name="test")
        relay = service.Secret.from_name.return_value.update.call_args.args[0]
        self.assertEqual(relay["PUBLIC_SAAS_ORIGIN"], "https://api.example.test")
        self.assertEqual(json.loads(relay["INFERENCE_ORIGINS_JSON"]), {
            "qwen3-0.6b": "https://qwen.example.test",
            "glm-5.3-flash": "https://glm.example.test",
        })
        self.assertNotIn("ENABLED_SFT_MODELS", relay)

    @unittest.skipUnless(os.name == "nt", "Windows account encryption")
    def test_generated_key_round_trips_through_windows_encryption(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "subfolder" / "caller-key.dpapi"
            self.assertEqual(setup.protected_value(path, lambda: "sft_fake"), "sft_fake")
            self.assertNotIn("sft_fake", path.read_text())
            generate = Mock()
            self.assertEqual(setup.protected_value(path, generate), "sft_fake")
            generate.assert_not_called()
