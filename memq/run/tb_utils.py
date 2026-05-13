"""TensorBoard SummaryWriter initialization helpers.

Centralizes the logic for creating / resuming TensorBoard log directories
so that all runners share the same behavior.
"""

from __future__ import annotations

import logging
import shutil
import time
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

    def close(self) -> None:
        return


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
