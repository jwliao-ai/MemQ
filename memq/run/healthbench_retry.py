"""Task-level retry loop for complete HealthBench batches."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, List, Optional, Sequence

logger = logging.getLogger(__name__)


def run_until_complete(
    fn: Callable[[Any], Any],
    items: Sequence[Any],
    *,
    workers: int,
    is_complete: Callable[[Any], bool],
    item_id: Callable[[Any], str],
    label: str,
    error_handler: Optional[Callable[[Any, Exception], Any]] = None,
    retry_delay_seconds: float = 30.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> List[Any]:
    """Retry only incomplete items until every result satisfies the contract."""
    results: List[Any] = [None] * len(items)
    pending = list(range(len(items)))
    retry_round = 0
    while pending:
        retry_round += 1
        next_pending: List[int] = []
        errors = {}
        with ThreadPoolExecutor(max_workers=min(max(1, workers), len(pending))) as executor:
            futures = {executor.submit(fn, items[index]): index for index in pending}
            for future in as_completed(futures):
                index = futures[future]
                item = items[index]
                try:
                    result = future.result()
                except Exception as error:
                    errors[index] = str(error)
                    result = error_handler(item, error) if error_handler else None
                results[index] = result
                if result is None or not is_complete(result):
                    next_pending.append(index)
        pending = sorted(next_pending)
        if pending:
            logger.warning(
                "HealthBench %s retry round=%s pending=%s ids=%s errors=%s; "
                "retrying only incomplete tasks in %.1fs",
                label,
                retry_round,
                len(pending),
                [item_id(items[index]) for index in pending[:10]],
                {item_id(items[index]): errors.get(index, "incomplete result") for index in pending[:10]},
                retry_delay_seconds,
            )
            sleep_fn(retry_delay_seconds)
    return results
