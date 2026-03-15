from __future__ import annotations

import warnings


def warn_legacy_entrypoint(script_name: str, replacement: str | None = None) -> None:
    message = f"`{script_name}` is a legacy AMASS/BABEL utility kept for reference."
    if replacement:
        message += f" For HumanML3D272 workflows, use `{replacement}` instead."
    warnings.warn(message, stacklevel=2)
