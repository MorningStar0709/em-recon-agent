"""nnUNet v2 CLI entry point wrapper.

nnUNet v2 console_scripts may not be on PATH (user-level install).
This wrapper dispatches to the correct entry point by name.

Usage:
    python _nnunet_cli_wrapper.py <mode> [args...]

Modes:
    preprocess  → plan_and_preprocess_entrypoints:plan_and_preprocess_entry
    train       → nnunetv2.run.run_training:run_training_entry
    predict     → nnunetv2.inference.predict_from_raw_data:predict_entry_point
"""

from __future__ import annotations

import sys

_DISPATCH = {
    "preprocess": (
        "nnunetv2.experiment_planning.plan_and_preprocess_entrypoints",
        "plan_and_preprocess_entry",
    ),
    "train": (
        "nnunetv2.run.run_training",
        "run_training_entry",
    ),
    "predict": (
        "nnunetv2.inference.predict_from_raw_data",
        "predict_entry_point",
    ),
}


def main() -> None:
    """Dispatch to nnUNet CLI entry point."""
    if len(sys.argv) < 2 or sys.argv[1] not in _DISPATCH:
        print(
            f"Usage: {sys.argv[0]} <preprocess|train|predict> [args...]",
            file=sys.stderr,
        )
        sys.exit(1)

    mode = sys.argv[1]
    # Shift argv so entry point sees only its own args
    sys.argv = [sys.argv[0], *sys.argv[2:]]

    # Support custom trainer import (e.g., for E2E verification with fewer epochs)
    # Set env var NNUNET_CUSTOM_TRAINER_MODULE to a Python module path
    import os

    custom_trainer_module = os.environ.get("NNUNET_CUSTOM_TRAINER_MODULE")
    if custom_trainer_module:
        try:
            import importlib

            importlib.import_module(custom_trainer_module)
        except ImportError as e:
            print(
                f"ERROR: Failed to import custom trainer module '{custom_trainer_module}': {e}",
                file=sys.stderr,
            )
            print(
                "Hint: Check NNUNET_CUSTOM_TRAINER_MODULE env var and ensure "
                "the module is on PYTHONPATH.",
                file=sys.stderr,
            )
            sys.exit(1)

    module_path, func_name = _DISPATCH[mode]
    try:
        import importlib

        mod = importlib.import_module(module_path)
        entry_fn = getattr(mod, func_name)
    except ImportError as e:
        print(
            f"ERROR: Failed to import nnUNet module '{module_path}': {e}",
            file=sys.stderr,
        )
        print(
            "Hint: Ensure nnunetv2 is installed in the current environment:\n"
            "  conda run -n myenv pip install nnunetv2",
            file=sys.stderr,
        )
        sys.exit(1)
    except AttributeError:
        print(
            f"ERROR: Entry function '{func_name}' not found in '{module_path}'.",
            file=sys.stderr,
        )
        print("Hint: nnunetv2 version may be incompatible. Try: pip install -U nnunetv2",
              file=sys.stderr)
        sys.exit(1)

    entry_fn()


if __name__ == "__main__":
    main()
