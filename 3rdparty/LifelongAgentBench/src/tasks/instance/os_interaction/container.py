import json
import logging
import os
import random
import tempfile
import threading
import time
import uuid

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
_LOCK_DIR = os.environ.get(
    "OS_INTERACTION_LOCK_DIR",
    os.path.join(tempfile.gettempdir(), "os_interaction_container_locks"),
)
os.makedirs(_LOCK_DIR, exist_ok=True)


class _CrossProcessSemaphore:
    """Counting semaphore that works across threads AND processes.

    Combines threading.BoundedSemaphore (intra-process) with atomic slot
    creation (inter-process). ``flock`` does not reliably distinguish sibling
    threads in one process on every runtime, which allowed several benchmark
    processes to exceed the intended global Docker-container limit.
    """

    def __init__(self, max_slots: int, lock_dir: str) -> None:
        self._max_slots = max_slots
        self._lock_dir = lock_dir
        self._thread_sem = threading.BoundedSemaphore(max_slots)
        self._local = threading.local()

    def acquire(self) -> None:
        self._thread_sem.acquire()
        self._local.acquired = False
        slots = list(range(self._max_slots))
        random.shuffle(slots)
        while True:
            for slot in slots:
                path = os.path.join(self._lock_dir, f"slot_{slot}.lock")
                try:
                    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    os.write(fd, f"{os.getpid()}\n".encode("ascii"))
                    os.close(fd)
                    self._local.path = path
                    self._local.slot = slot
                    self._local.acquired = True
                    return
                except FileExistsError:
                    self._remove_stale_slot(path)
            time.sleep(0.5 + random.random())

    def release(self) -> None:
        if not getattr(self._local, "acquired", False):
            return
        path = getattr(self._local, "path", None)
        if path is not None:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
            self._local.path = None
            self._local.slot = None
        self._local.acquired = False
        self._thread_sem.release()

    @staticmethod
    def _remove_stale_slot(path: str) -> None:
        """Recover a slot whose owning process no longer exists."""
        try:
            with open(path, "r", encoding="ascii") as handle:
                owner_pid = int(handle.readline().strip())
        except (FileNotFoundError, OSError, ValueError):
            return
        try:
            os.kill(owner_pid, 0)
        except ProcessLookupError:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
        except PermissionError:
            # A live process owned by another user still owns the slot.
            pass


_container_semaphore = _CrossProcessSemaphore(_MAX_CONTAINERS, _LOCK_DIR)

_docker_client = None
_docker_client_lock = threading.Lock()


def _get_docker_client():
    """Reuse one pooled Docker client per experiment process."""
    global _docker_client
    if _docker_client is not None:
        return _docker_client
    with _docker_client_lock:
        if _docker_client is None:
            _docker_client = docker.from_env(
                timeout=300,
                max_pool_size=max(64, _MAX_CONTAINERS * 2),
            )
    return _docker_client


def _reset_docker_client() -> None:
    global _docker_client
    with _docker_client_lock:
        try:
            if _docker_client is not None:
                _docker_client.close()
        except Exception:
            pass
        _docker_client = None

# ---------------------------------------------------------------------------
# Container retry config
# ---------------------------------------------------------------------------

_CREATE_MAX_RETRIES = int(os.environ.get("OS_INTERACTION_CREATE_RETRIES", "8"))
_CREATE_RETRY_BASE = 5.0  # seconds
_DOCKER_LABEL_LIMIT = int(
    os.environ.get("OS_INTERACTION_DOCKER_LABEL_LIMIT", str(_MAX_CONTAINERS))
)
_DOCKER_LABEL_POLL_SEC = float(os.environ.get("OS_INTERACTION_DOCKER_LABEL_POLL_SEC", "0.5"))
_RUN_ID = os.environ.get("OS_INTERACTION_RUN_ID") or f"pid-{os.getpid()}-{uuid.uuid4().hex[:8]}"


def _wait_for_docker_capacity(client) -> None:
    """Throttle by actual live benchmark containers on the remote Docker daemon."""
    if _DOCKER_LABEL_LIMIT <= 0:
        return
    while True:
        try:
            live = client.api.containers(
                quiet=True,
                all=False,
                filters={"label": ["created_by=os-pipeline"]},
            )
            if len(live) < _DOCKER_LABEL_LIMIT:
                return
        except Exception:
            _reset_docker_client()
            raise
        time.sleep(_DOCKER_LABEL_POLL_SEC + random.uniform(0, _DOCKER_LABEL_POLL_SEC))


class OSInteractionContainer:
    def __init__(self, command_execution_timeout: int, image: str = "local-os/default"):
        self._terminated = False
        self._slot_acquired = False
        self.container = None

        _container_semaphore.acquire()
        self._slot_acquired = True

        for attempt in range(1, _CREATE_MAX_RETRIES + 1):
            try:
                client = _get_docker_client()
                _wait_for_docker_capacity(client)
                self.container: containers.Container = client.containers.run(
                    image,
                    detach=True,
                    tty=True,
                    stdin_open=True,
                    remove=True,
                    labels={
                        "created_by": "os-pipeline",
                        "os_pipeline_run_id": _RUN_ID,
                        "os_pipeline_owner_pid": str(os.getpid()),
                    },
                )
                break  # success
            except Exception as e:
                _reset_docker_client()
                if attempt < _CREATE_MAX_RETRIES:
                    sleep_time = _CREATE_RETRY_BASE * attempt + random.uniform(0, 5)
                    logger.warning(
                        "[OSContainer] Create attempt %d/%d failed: %s — retrying in %.1fs",
                        attempt, _CREATE_MAX_RETRIES, e, sleep_time,
                    )
                    time.sleep(sleep_time)
                    continue
                # Exhausted retries — release semaphore and propagate.
                self._terminated = True
                if self._slot_acquired:
                    _container_semaphore.release()
                    self._slot_acquired = False
                raise

        self.timeout_sec: float = command_execution_timeout

    def terminate(self) -> None:
        if not self._terminated:
            try:
                if self.container is not None:
                    self.container.kill()
            except Exception:
                pass
            self._terminated = True
            if self._slot_acquired:
                _container_semaphore.release()
                self._slot_acquired = False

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
