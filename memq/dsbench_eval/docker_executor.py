"""Resource-conscious Docker execution for model-generated DSBench code."""

from __future__ import annotations

import re
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExecutionResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    script_path: str

    @property
    def output(self) -> str:
        parts = []
        if self.stdout:
            parts.append(f"STDOUT:\n{self.stdout}")
        if self.stderr:
            parts.append(f"STDERR:\n{self.stderr}")
        if not parts:
            parts.append("(no output)")
        return "\n\n".join(parts)


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    half = max(1, limit // 2)
    return (
        text[:half]
        + f"\n... <truncated {len(text) - 2 * half} chars> ...\n"
        + text[-half:]
    )


class DockerExecutor:
    def __init__(
        self,
        *,
        image: str,
        timeout_seconds: int = 300,
        max_output_chars: int = 8000,
        docker_binary: str = "docker",
    ) -> None:
        if not image.strip():
            raise ValueError("Docker image cannot be empty")
        self.image = image
        self.timeout_seconds = max(1, int(timeout_seconds))
        self.max_output_chars = max(512, int(max_output_chars))
        self.docker_binary = docker_binary

    def execute(
        self,
        *,
        code: str,
        data_dir: str | Path,
        work_dir: str | Path,
        step: int,
        task_id: str,
    ) -> ExecutionResult:
        data_path = Path(data_dir).expanduser().resolve()
        output_path = Path(work_dir).expanduser().resolve()
        if not data_path.is_dir():
            raise FileNotFoundError(f"DSBench data directory not found: {data_path}")
        output_path.mkdir(parents=True, exist_ok=True)
        script_path = output_path / f"step_{step:02d}.py"
        script_path.write_text(code, encoding="utf-8")

        safe_task = re.sub(r"[^a-zA-Z0-9_.-]+", "-", task_id).strip("-")[:40]
        container_name = f"memq-dsb-{safe_task}-{uuid.uuid4().hex[:8]}"
        command = [
            self.docker_binary,
            "run",
            "-d",
            "--name",
            container_name,
            "--network",
            "none",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=512m",
            "-v",
            f"{data_path}:/workspace/data:ro",
            "-v",
            f"{output_path}:/workspace/output:rw",
            self.image,
            "python",
            f"/workspace/output/{script_path.name}",
        ]
        try:
            started = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if started.returncode != 0:
                return ExecutionResult(
                    exit_code=int(started.returncode),
                    stdout=_truncate(started.stdout or "", self.max_output_chars),
                    stderr=_truncate(started.stderr or "", self.max_output_chars),
                    timed_out=False,
                    script_path=str(script_path),
                )
            try:
                subprocess.run(
                    [self.docker_binary, "wait", container_name],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                subprocess.run(
                    [self.docker_binary, "rm", "-f", container_name],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                return ExecutionResult(
                    exit_code=124,
                    stdout="",
                    stderr=(
                        f"Execution timed out after {self.timeout_seconds} seconds"
                    ),
                    timed_out=True,
                    script_path=str(script_path),
                )

            inspected = subprocess.run(
                [
                    self.docker_binary,
                    "inspect",
                    "--format",
                    "{{.State.ExitCode}}",
                    container_name,
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            try:
                exit_code = int(inspected.stdout.strip())
            except ValueError:
                exit_code = 125
            logs = subprocess.run(
                [self.docker_binary, "logs", container_name],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            return ExecutionResult(
                exit_code=exit_code,
                stdout=_truncate(logs.stdout or "", self.max_output_chars),
                stderr=_truncate(logs.stderr or "", self.max_output_chars),
                timed_out=False,
                script_path=str(script_path),
            )
        except subprocess.TimeoutExpired as exc:
            return ExecutionResult(
                exit_code=124,
                stdout=_truncate(exc.stdout or "", self.max_output_chars),
                stderr=_truncate(exc.stderr or "", self.max_output_chars),
                timed_out=True,
                script_path=str(script_path),
            )
        finally:
            try:
                subprocess.run(
                    [self.docker_binary, "rm", "-f", container_name],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass
