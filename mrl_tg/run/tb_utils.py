"""Metric-writer initialization shared by experiment runners.

SwanLab is the default backend for new experiments.  The adapter keeps the
small ``SummaryWriter`` surface already used by the runners so metric tracking
does not change experiment logic.
"""

from __future__ import annotations

import logging
import inspect
import numbers
import shutil
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

try:
    from torch.utils.tensorboard import SummaryWriter  # type: ignore
except Exception:
    SummaryWriter = None  # type: ignore[assignment]


class _NoOpWriter:
    """Fallback writer when TensorBoard is not installed."""

    def add_scalar(self, *args: Any, **kwargs: Any) -> None:
        return

    def add_scalars(self, *args: Any, **kwargs: Any) -> None:
        return

    def close(self) -> None:
        return


class _SwanLabWriter:
    """Small SummaryWriter-compatible adapter with one batched log per step."""

    def __init__(self, run: Any, destination: Path) -> None:
        self.run = run
        self.destination = destination
        self._closed = False

    def add_scalar(self, name: str, value: Any, step: int) -> None:
        self.add_scalars({name: value}, step)

    def add_scalars(self, values: dict[str, Any], step: int) -> None:
        payload = {
            str(name): float(value)
            for name, value in values.items()
            if isinstance(value, numbers.Real)
        }
        if not payload:
            return
        try:
            self.run.log(payload, step=int(step))
        except Exception:
            logger.warning("SwanLab metric logging failed", exc_info=True)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.run.finish()
        except Exception:
            logger.warning("SwanLab finish failed", exc_info=True)


def sanitize_metric_config(config: Any) -> dict[str, Any]:
    """Return a JSON-compatible config with credential fields redacted."""

    if hasattr(config, "model_dump"):
        payload = config.model_dump(mode="json")
    elif isinstance(config, dict):
        payload = dict(config)
    else:
        payload = {"config": str(config)}

    def scrub(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                str(key): (
                    "***REDACTED***"
                    if any(
                        token in str(key).lower()
                        for token in (
                            "api_key",
                            "secret",
                            "password",
                            "access_token",
                            "refresh_token",
                            "auth_token",
                        )
                    )
                    else scrub(child)
                )
                for key, child in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [scrub(child) for child in value]
        return value

    return scrub(payload)


def init_tb_writer(
    default_dir: Path,
    tb_log_dir: Optional[str] = None,
    tb_overwrite: bool = True,
) -> Any:
    """Create a TensorBoard SummaryWriter with optional resume support.

    Args:
        default_dir: The timestamped directory to use when ``tb_log_dir``
            is not provided (new experiment).
        tb_log_dir: Path to an existing TensorBoard log directory to
            continue from.  When ``None``, *default_dir* is used.
        tb_overwrite: Only meaningful when *tb_log_dir* is given.

            * ``True``  — write directly into *tb_log_dir* (appends to
              existing events file → continuous line in TensorBoard).
            * ``False`` — create *default_dir*, copy the events files
              from *tb_log_dir* into it, then write new data there.
              The original directory is left untouched.

    Returns:
        A ``SummaryWriter`` instance (or ``_NoOpWriter`` if TensorBoard
        is not installed).  Also returns the resolved directory path as
        the second element of a tuple: ``(writer, resolved_dir)``.
    """
    if tb_log_dir is not None:
        if tb_overwrite:
            resolved = Path(tb_log_dir)
        else:
            resolved = default_dir
            resolved.mkdir(parents=True, exist_ok=True)
            src = Path(tb_log_dir)
            if src.is_dir():
                for f in src.glob("events.out.tfevents.*"):
                    shutil.copy2(f, resolved / f.name)
                logger.info(
                    f"[TensorBoard] Copied events from {src} to {resolved}"
                )
    else:
        resolved = default_dir

    if SummaryWriter is None:
        logger.warning(
            "TensorBoard is not available (missing dependency). "
            "Proceeding without TensorBoard logging."
        )
        return _NoOpWriter(), resolved

    writer = SummaryWriter(log_dir=str(resolved))
    logger.info(f"TensorBoard logs will be saved to: {resolved}")
    return writer, resolved


def init_metric_writer(
    default_dir: Path,
    *,
    backend: str,
    experiment_name: str,
    config: dict[str, Any],
    swanlab_project: str = "MRL-TextGrad",
    swanlab_workspace: Optional[str] = None,
    swanlab_mode: str = "online",
    swanlab_run_id: Optional[str] = None,
    swanlab_resume: str = "never",
    tb_log_dir: Optional[str] = None,
    tb_overwrite: bool = True,
) -> tuple[Any, Path, str]:
    """Initialize the requested metric backend without changing experiment logic."""

    normalized = str(backend or "tensorboard").strip().lower()
    if normalized in {"disabled", "none", "off"}:
        return _NoOpWriter(), default_dir, "disabled"
    if normalized != "swanlab":
        writer, destination = init_tb_writer(
            default_dir,
            tb_log_dir=tb_log_dir,
            tb_overwrite=tb_overwrite,
        )
        return writer, destination, "tensorboard"

    import swanlab

    destination = default_dir / "swanlab"
    destination.mkdir(parents=True, exist_ok=True)
    init_parameters = inspect.signature(swanlab.init).parameters
    experiment_name_key = (
        "experiment_name" if "experiment_name" in init_parameters else "name"
    )
    log_dir_key = "logdir" if "logdir" in init_parameters else "log_dir"
    init_kwargs: dict[str, Any] = {
        "project": swanlab_project,
        "config": config,
        "mode": swanlab_mode,
        experiment_name_key: experiment_name,
        log_dir_key: str(destination),
    }
    if swanlab_workspace:
        init_kwargs["workspace"] = swanlab_workspace
    if swanlab_run_id:
        init_kwargs["id"] = swanlab_run_id
        init_kwargs["resume"] = swanlab_resume
    run = swanlab.init(**init_kwargs)
    logger.info("SwanLab metrics will be saved to: %s", destination)
    return _SwanLabWriter(run, destination), destination, "swanlab"
