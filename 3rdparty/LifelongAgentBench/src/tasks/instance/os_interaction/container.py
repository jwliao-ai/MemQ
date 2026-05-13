import fcntl
import json
import logging
import os
import random
import tempfile
import threading
import time

import docker
from docker.models import containers

from .utility import (
    CommandItem,
    CommandName,
    CommandExecutionResult,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Cross-process semaphore (same pattern as db_bench/container.py)
# ---------------------------------------------------------------------------

_MAX_CONTAINERS = int(os.environ.get("OS_INTERACTION_MAX_CONTAINERS", "48"))
_LOCK_DIR = os.path.join(tempfile.gettempdir(), "os_interaction_container_locks")
os.makedirs(_LOCK_DIR, exist_ok=True)


class _CrossProcessSemaphore:
    """Counting semaphore that works across threads AND processes.

    Combines threading.BoundedSemaphore (intra-process) with flock-based
    file locks (inter-process).
    """

    def __init__(self, max_slots: int, lock_dir: str) -> None:
        self._max_slots = max_slots
        self._lock_dir = lock_dir
        self._thread_sem = threading.BoundedSemaphore(max_slots)
        self._local = threading.local()

    def acquire(self) -> None:
        self._thread_sem.acquire()
        slots = list(range(self._max_slots))
        random.shuffle(slots)
        while True:
            for slot in slots:
                path = os.path.join(self._lock_dir, f"slot_{slot}.lock")
                fd = os.open(path, os.O_CREAT | os.O_RDWR)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self._local.fd = fd
                    self._local.slot = slot
                    return
                except (OSError, IOError):
                    os.close(fd)
            time.sleep(0.5 + random.random())

    def release(self) -> None:
        fd = getattr(self._local, "fd", None)
        if fd is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
            except Exception:
                pass
            self._local.fd = None
            self._local.slot = None
        self._thread_sem.release()


_container_semaphore = _CrossProcessSemaphore(_MAX_CONTAINERS, _LOCK_DIR)

# ---------------------------------------------------------------------------
# Container retry config
# ---------------------------------------------------------------------------

_CREATE_MAX_RETRIES = 3
_CREATE_RETRY_BASE = 5.0  # seconds


class OSInteractionContainer:
    def __init__(self, command_execution_timeout: int, image: str = "local-os/default"):
        self._terminated = False

        _container_semaphore.acquire()

        for attempt in range(1, _CREATE_MAX_RETRIES + 1):
            try:
                client = docker.from_env(timeout=300)
                self.container: containers.Container = client.containers.run(
                    image,
                    detach=True,
                    tty=True,
                    stdin_open=True,
                    remove=True,
                    labels={"created_by": "os-pipeline"},
                )
                break  # success
            except Exception as e:
                if attempt < _CREATE_MAX_RETRIES:
                    sleep_time = _CREATE_RETRY_BASE * attempt + random.uniform(0, 5)
                    logger.warning(
                        "[OSContainer] Create attempt %d/%d failed: %s — retrying in %.1fs",
                        attempt, _CREATE_MAX_RETRIES, e, sleep_time,
                    )
                    time.sleep(sleep_time)
                    continue
                # Exhausted retries — release semaphore and propagate.
                _container_semaphore.release()
                raise

        self.timeout_sec: float = command_execution_timeout

    def terminate(self) -> None:
        if not self._terminated:
            try:
                self.container.kill()
            except Exception:
                pass
            self._terminated = True
            _container_semaphore.release()

    def __del__(self) -> None:
        try:
            if not self._terminated:
                self.terminate()
        except Exception:
            pass

    def execute_independent(
        self, command_item: CommandItem, *parameters: str
    ) -> CommandExecutionResult:
        command_name = command_item.command_name
        script = command_item.script
        del command_item
        match command_name:
            case CommandName.BASH:
                cmd = ["bash", "-c", script]
                if parameters:
                    cmd.append("--")
                    cmd.extend(parameters)
            case CommandName.PYTHON:
                cmd = ["python3", "-c", script, *parameters]
            case CommandName.CPP:
                command_item = CommandItem(
                    command_name=CommandName.BASH,
                    script=f'echo "{json.dumps(script)}" > /tmp/main.cpp && '
                    f"g++ -o /tmp/a.out /tmp/main.cpp",
                )
                self.execute_independent(command_item)
                cmd = ["/tmp/a.out", *parameters]
            case CommandName.C:
                command_item = CommandItem(
                    command_name=CommandName.BASH,
                    script=f'echo "{json.dumps(script)}" > /tmp/main.cpp && '
                    f"gcc -o /tmp/a.out /tmp/main.cpp",
                )
                self.execute_independent(command_item)
                cmd = ["/tmp/a.out", *parameters]
            case _:
                raise NotImplementedError("Unsupported language")
        # Instead of directly calling `self.container.exec_run(cmd)`,
        # we wrap it with our thread-based timeout function.
        return self._execute_with_timeout(cmd)

    def _execute_with_timeout(
        self,
        cmd: list[str],
    ) -> CommandExecutionResult:
        """
        Runs `container.exec_run(cmd)` in a separate thread, enforcing a timeout.
        Raises TimeoutException if `timeout_sec` is exceeded.
        """
        result_holder: dict[str, CommandExecutionResult | Exception] = {}

        def run_exec() -> None:
            try:
                exec_result: docker.models.containers.ExecResult = (
                    self.container.exec_run(cmd)
                )
                result_holder["result"] = CommandExecutionResult(
                    exit_code=exec_result.exit_code,
                    output=exec_result.output.decode("utf-8"),
                    timeout_flag=False,
                )
            except Exception as e:
                result_holder["exception"] = e

        thread = threading.Thread(target=run_exec, daemon=True)
        thread.start()
        thread.join(self.timeout_sec)

        if thread.is_alive():
            # Thread didn't finish in time
            # It is not suitable to raise an exception here, since the timeout will not stop the interaction loop
            # between the agent and the task. This means that timeout is an excepted behavior and should not be handled
            # as an exception.
            return CommandExecutionResult(
                exit_code=None, output=None, timeout_flag=True
            )

        # If an exception was captured in the worker thread, re-raise it here
        if (exception := result_holder.get("exception")) is not None:
            assert isinstance(exception, Exception), "Check the code of run_exec()"
            raise exception
        # I do not think it is possible to throw KeyError here.
        # If it does happen, The caller should throw a TaskEnvironmentException.
        result = result_holder["result"]
        assert isinstance(result, CommandExecutionResult)
        return result
