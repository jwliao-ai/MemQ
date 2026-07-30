"""Experiment metric logging backends.

The runners use the small ``add_scalar``/``close`` interface exposed here,
which keeps their metric names and steps identical across TensorBoard and
SwanLab.
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

_SENSITIVE_KEYS = {
    "api_key",
    "apikey",
    "password",
    "secret",
    "client_secret",
    "access_token",
    "refresh_token",
    "auth_token",
    "bearer_token",
    "token",
}


class _NoOpWriter:
    """Fallback writer when TensorBoard is not installed."""

    def add_scalar(self, *args: Any, **kwargs: Any) -> None:
        return

    def close(self) -> None:
        return


class _SwanLabWriter:
    """Expose the TensorBoard scalar-writer interface on top of SwanLab."""

    def __init__(self, swanlab_module: Any, run: Any):
        self._swanlab = swanlab_module
        self.run = run
        self._closed = False

    def add_scalar(
        self,
        tag: str,
        scalar_value: Any,
        global_step: Optional[int] = None,
        walltime: Optional[float] = None,
    ) -> None:
        del walltime  # SwanLab timestamps metrics when they are received.
        value = scalar_value.item() if hasattr(scalar_value, "item") else scalar_value
        kwargs: Dict[str, Any] = {}
        if global_step is not None:
            kwargs["step"] = int(global_step)
        self._swanlab.log({tag: value}, **kwargs)

    def close(self) -> None:
        if not self._closed:
            self._swanlab.finish()
            self._closed = True


def sanitize_experiment_config(value: Any, key: str = "") -> Any:
    """Convert config objects to SwanLab-safe data and redact credentials."""
    normalized_key = key.lower().replace("-", "_")
    if (
        normalized_key in _SENSITIVE_KEYS
        or normalized_key.endswith("_api_key")
        or normalized_key.endswith("_password")
        or normalized_key.endswith("_secret")
    ):
        return "<redacted>"
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return {
            str(item_key): sanitize_experiment_config(item_value, str(item_key))
            for item_key, item_value in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [sanitize_experiment_config(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _resolve_tensorboard_dir(
    default_dir: Path,
    tb_log_dir: Optional[str],
    tb_overwrite: bool,
) -> Path:
    if tb_log_dir is None:
        return default_dir
    if tb_overwrite:
        return Path(tb_log_dir)

    resolved = default_dir
    resolved.mkdir(parents=True, exist_ok=True)
    src = Path(tb_log_dir)
    if src.is_dir():
        for event_file in src.glob("events.out.tfevents.*"):
            shutil.copy2(event_file, resolved / event_file.name)
        logger.info("[TensorBoard] Copied events from %s to %s", src, resolved)
    return resolved


def _swanlab_experiment_url(run: Any) -> Optional[str]:
    public = getattr(run, "public", None)
    cloud = getattr(public, "cloud", None)
    return getattr(cloud, "experiment_url", None)


def init_experiment_writer(
    *,
    backend: str,
    default_dir: Path,
    experiment_name: str,
    experiment_config: Optional[Mapping[str, Any]] = None,
    tb_log_dir: Optional[str] = None,
    tb_overwrite: bool = True,
    swanlab_project: str = "MemQ",
    swanlab_workspace: Optional[str] = None,
) -> Tuple[Any, str]:
    """Initialize one configured metric backend.

    ``SWANLAB_API_KEY`` is intentionally read by the SwanLab SDK from the
    process environment. MemQ never persists the credential.
    """
    normalized_backend = backend.lower().strip()
    if normalized_backend == "tensorboard":
        resolved = _resolve_tensorboard_dir(
            default_dir=default_dir,
            tb_log_dir=tb_log_dir,
            tb_overwrite=tb_overwrite,
        )
        try:
            from torch.utils.tensorboard import SummaryWriter  # type: ignore
        except Exception:
            logger.warning(
                "TensorBoard is not available (missing dependency). "
                "Proceeding without metric logging."
            )
            return _NoOpWriter(), str(resolved)

        writer = SummaryWriter(log_dir=str(resolved))
        logger.info("TensorBoard logs will be saved to: %s", resolved)
        return writer, str(resolved)

    if normalized_backend == "swanlab":
        if tb_log_dir is not None:
            logger.warning("tb_log_dir is ignored when logger='swanlab'")
        try:
            import swanlab
        except ImportError as exc:
            raise RuntimeError(
                "logger='swanlab' requires the optional dependency. "
                "Install it with `pip install swanlab>=0.8.0`."
            ) from exc

        default_dir.mkdir(parents=True, exist_ok=True)
        run = swanlab.init(
            project=swanlab_project,
            workspace=swanlab_workspace,
            experiment_name=experiment_name,
            config=sanitize_experiment_config(experiment_config or {}),
            logdir=str(default_dir),
            mode="online",
        )
        destination = _swanlab_experiment_url(run) or str(default_dir)
        logger.info("SwanLab experiment initialized: %s", destination)
        return _SwanLabWriter(swanlab, run), destination

    raise ValueError(
        f"Unsupported experiment logger {backend!r}; "
        "expected one of: 'tensorboard', 'swanlab'"
    )
