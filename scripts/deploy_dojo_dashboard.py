"""Deploy Dojo's native Dashboard with project autoscaling defaults."""

import argparse
import importlib
import os
from unittest.mock import patch


def deploy_dashboard(idle_seconds):
    import modal
    from modal_dojo.common.dashboard import DASHBOARD_APP_NAME

    dojo_setup = importlib.import_module("modal_dojo.cli.setup")
    native_load = dojo_setup._load_dashboard_for_deploy
    native_function = modal.App.function

    def load_dashboard(*args, **kwargs):
        configured_web = []
        unscheduled = {}

        def dashboard_function(app, **options):
            if app.name != DASHBOARD_APP_NAME:
                return native_function(app, **options)
            if options.get("schedule") is not None:
                # Keep the SDK maintenance functions available on demand.
                register = native_function(app, **{**options, "schedule": None})

                def register_maintenance(handler):
                    function = register(handler)
                    unscheduled[handler.__name__] = function
                    return function

                return register_maintenance
            # Dojo 0.1.3 specifies a warm minimum only on its web function.
            if "min_containers" not in options:
                return native_function(app, **options)
            register = native_function(app, **{**options, "min_containers": 0, "scaledown_window": idle_seconds})

            def register_web_function(handler):
                function = register(handler)
                configured_web.append(function)
                return function

            return register_web_function

        # Match the pinned SDK's registration before deploying the app.
        with patch.object(modal.App, "function", dashboard_function):
            dashboard = native_load(*args, **kwargs)
        if len(configured_web) != 1 or configured_web[0] is not dashboard.fastapi_app:
            raise RuntimeError("Could not set autoscaling on Dojo's Dashboard web function.")
        if unscheduled != {"compact_summaries": dashboard.compact_summaries, "reconcile": dashboard.reconcile}:
            raise RuntimeError("Could not disable the pinned Dojo Dashboard maintenance schedules.")
        return dashboard

    # Keep Dojo's native auth, Secrets, maintenance code and URL handling.
    with patch.object(dojo_setup, "_load_dashboard_for_deploy", load_dashboard):
        dojo_setup.setup(proxy_auth=dojo_setup.ProxyAuthMode.REQUIRE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--environment", required=True)
    parser.add_argument("--idle-seconds", required=True, type=int)
    args = parser.parse_args()
    if not 2 <= args.idle_seconds <= 1200:
        parser.error("--idle-seconds must be between 2 and 1200")

    # Modal resolves the active profile when its SDK is imported.
    os.environ["MODAL_PROFILE"] = args.profile
    os.environ["MODAL_ENVIRONMENT"] = args.environment
    deploy_dashboard(args.idle_seconds)


if __name__ == "__main__":
    main()
