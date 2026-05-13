import docker
import fcntl
import logging
import mysql.connector
import os
import random
import tempfile
import threading
import time
from docker.models import containers
from typing import Optional

logger = logging.getLogger(__name__)

# Deterministic port base — each semaphore slot maps to _PORT_BASE + slot.
_PORT_BASE = 13000

# Limit concurrent MySQL containers across ALL processes on this host.
# 16 is safe for most hosts; adjust via DB_BENCH_MAX_CONTAINERS env var.
_MAX_CONTAINERS = int(os.environ.get("DB_BENCH_MAX_CONTAINERS", "16"))
_LOCK_DIR = os.path.join(tempfile.gettempdir(), "db_bench_container_locks")
os.makedirs(_LOCK_DIR, exist_ok=True)


class _CrossProcessSemaphore:
    """A counting semaphore that works across both threads AND processes.

    Linux flock(2) is per open-file-description, so within a single process
    multiple threads can all acquire "exclusive" locks on different FDs for
    the same file — flock alone does NOT limit intra-process concurrency.

    We therefore combine:
      - A threading.BoundedSemaphore for intra-process (thread) limiting
      - flock-based file locks for inter-process limiting

    acquire() first grabs the thread semaphore, then grabs a file lock slot.
    release() releases the file lock, then the thread semaphore.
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

    @property
    def slot(self) -> Optional[int]:
        """Return the slot number held by the current thread, or None."""
        return getattr(self._local, "slot", None)


_container_semaphore = _CrossProcessSemaphore(_MAX_CONTAINERS, _LOCK_DIR)


class DBBenchContainer:
    password = "password"

    def __init__(self, image: str = "mysql:8.0"):
        self.deleted = False
        self.conn = None
        self.container = None
        self.image = image
        self.client = docker.from_env(timeout=300)

        # Block until a container slot is available.
        _container_semaphore.acquire()

        # Derive port deterministically from the semaphore slot.
        # Since slots are unique across threads+processes, no port conflicts.
        self.port = _PORT_BASE + _container_semaphore.slot

        # Retry container creation for transient Docker errors.
        _CREATE_MAX_RETRIES = 4
        _CREATE_RETRY_DELAY = 2.0

        for _create_attempt in range(1, _CREATE_MAX_RETRIES + 1):
            try:
                # Proactively clean up any stale container from a previous crash.
                try:
                    stale = self.client.containers.get(f"mysql_{self.port}")
                    stale.remove(force=True)
                    time.sleep(1)
                except docker.errors.NotFound:
                    pass
                except Exception:
                    pass

                self.container: containers.Container = self.client.containers.run(
                    image,
                    name=f"mysql_{self.port}",
                    environment={
                        "MYSQL_ROOT_PASSWORD": self.password,
                        "MYSQL_INITDB_SKIP_TZINFO": "1",
                    },
                    ports={"3306": self.port},
                    tmpfs={"/var/lib/mysql": "rw,size=256m"},
                    detach=True,
                    tty=True,
                    stdin_open=True,
                    remove=True,
                )
                break  # success
            except Exception as _create_err:
                if _create_attempt < _CREATE_MAX_RETRIES:
                    logger.warning(
                        "Container create attempt %d/%d failed (port %d): %s — retrying",
                        _create_attempt,
                        _CREATE_MAX_RETRIES,
                        self.port,
                        _create_err,
                    )
                    time.sleep(_CREATE_RETRY_DELAY * _create_attempt)
                    continue
                # Exhausted retries — release slot and propagate.
                _container_semaphore.release()
                raise

        max_retries = 60
        retry_delay = 2
        initial_delay = 15
        time.sleep(initial_delay)

        for attempt in range(1, max_retries + 1):
            try:
                self.conn = mysql.connector.connect(
                    host="127.0.0.1",
                    user="root",
                    password=self.password,
                    port=self.port,
                    connection_timeout=10,
                )
                if attempt > 1:
                    logger.info(
                        "MySQL container on port %d connected on attempt %d/%d",
                        self.port,
                        attempt,
                        max_retries,
                    )
                return
            except Exception:
                if attempt >= max_retries:
                    logger.error(
                        "MySQL container on port %d failed to connect after %d attempts (%.0fs total)",
                        self.port,
                        max_retries,
                        initial_delay + max_retries * retry_delay,
                    )
                    # Clean up the failed container and release the slot.
                    self._force_cleanup()
                    raise
                time.sleep(retry_delay)

    def delete(self) -> None:
        if not self.deleted:
            try:
                if self.conn is not None:
                    self.conn.close()
            except Exception:  # noqa
                pass

            try:
                if self.container is not None:
                    self.container.stop()
            except Exception:  # noqa
                try:
                    if self.container is not None:
                        self.container.kill()
                except Exception:  # noqa
                    pass
            try:
                if self.container is not None:
                    self.container.remove(force=True)
            except Exception:  # noqa
                pass
            self.deleted = True
            _container_semaphore.release()

    def _force_cleanup(self) -> None:
        """Force-remove container and release semaphore slot."""
        try:
            if self.conn is not None:
                self.conn.close()
        except Exception:  # noqa
            pass
        try:
            if self.container is not None:
                self.container.kill()
        except Exception:  # noqa
            pass
        try:
            if self.container is not None:
                self.container.remove(force=True)
        except Exception:  # noqa
            pass
        self.deleted = True
        _container_semaphore.release()

    def __del__(self) -> None:
        try:
            if not self.deleted:
                self.delete()
        except Exception:  # noqa
            pass

    def execute(
        self,
        multiple_sql: str,
        database: Optional[str] = None,
    ) -> str:
        self.conn.reconnect()
        try:
            cursor = self.conn.cursor()
            if database:
                cursor.execute(f"use `{database}`;")
                cursor.fetchall()
            sql_list = multiple_sql.split(";")
            sql_list = [sql.strip() for sql in sql_list if sql.strip() != ""]
            result = ""
            for sql in sql_list:
                cursor.execute(sql)
                result = str(cursor.fetchall())
                self.conn.commit()
        except Exception as e:
            result = str(e)
        return result
