"""Backward-compatible TensorBoard writer helper.

New runner code should use :func:`memq.run.experiment_logger.init_experiment_writer`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from .experiment_logger import init_experiment_writer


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
    writer, resolved = init_experiment_writer(
        backend="tensorboard",
        default_dir=default_dir,
        experiment_name=default_dir.name,
        tb_log_dir=tb_log_dir,
        tb_overwrite=tb_overwrite,
    )
    return writer, Path(resolved)
