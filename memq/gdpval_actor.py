"""Parallel, container-isolated artifact actor for GDPval tasks."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import queue
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterable, List, Sequence

logger = logging.getLogger(__name__)
TOOLBOX_PYTHON = "/opt/conda/bin/python"


_DOCKER_EXEC_HELPER = r'''
import json
import sys

import docker

container_id, encoded_command = sys.argv[1:3]
client = docker.from_env(timeout=60)
result = client.containers.get(container_id).exec_run(
    json.loads(encoded_command), workdir="/workspace"
)
print(json.dumps({
    "exit_code": int(result.exit_code),
    "output": result.output.decode(errors="replace"),
}))
'''


ACTOR_SYSTEM = """
You are a professional artifact-production agent in an isolated workspace.
Complete the user's task by inspecting files under /workspace/references and
creating final files under /workspace/deliverables. Retrieved memories, when
present, are fallible prior experience under /workspace/memories.

You cannot see evaluation rubrics, grader feedback, expert deliverables, reward,
or hidden answers. Never ask for them. Use one tool per turn and return JSON:
{"tool":"list_files|inspect_file|read_file|write_file|run_python|validate_artifacts|finish",
 "arguments":{...}, "reason":"brief"}

write_file arguments: {"path":"relative/path", "content":"text"}.
run_python arguments: {"script":"complete Python program"}.
finish arguments: {"deliverables":["relative paths under deliverables/"]}.
Use write_file only for short text. Generate notebooks, Office files, media,
archives, and long JSON/YAML through a compact run_python program so the tool
request itself is not truncated.
Use inspect_file for binary Office/PDF/image files; read_file accepts text only.
Python has openpyxl, python-docx, python-pptx, pypdf, Pillow, pandas,
matplotlib and reportlab. Do not use the network. Produce actual requested files,
not an explanation of what should be produced. Budget tool calls: inspect related
files together with one run_python program, create the deliverable early, then
perform one focused validation pass instead of repeatedly inspecting the same file.
""".strip()


_TEXT_TOOL_RE = re.compile(
    r"<function=(?P<name>[A-Za-z_][\w]*)>\s*(?P<body>.*?)</function>",
    flags=re.DOTALL,
)
_PARAM_RE = re.compile(
    r"<parameter=(?P<name>[A-Za-z_][\w]*)>\s*(?P<value>.*?)</parameter>",
    flags=re.DOTALL,
)


def parse_actor_action(text: str, tool_calls: Sequence[Any] | None = None) -> Dict[str, Any]:
    """Parse native OpenAI tool calls, JSON, or Qwen textual tool calls."""
    if tool_calls:
        call = tool_calls[0]
        function = getattr(call, "function", None) or call.get("function", {})
        name = getattr(function, "name", None) or function.get("name")
        arguments = getattr(function, "arguments", None) or function.get("arguments", "{}")
        return {"tool": str(name), "arguments": json.loads(arguments or "{}")}

    source = str(text).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", source)
    try:
        payload = json.loads(cleaned)
        if isinstance(payload, dict) and payload.get("tool"):
            payload.setdefault("arguments", {})
            return payload
    except json.JSONDecodeError:
        start = cleaned.find("{")
        if start >= 0:
            try:
                payload, _ = json.JSONDecoder().raw_decode(cleaned[start:])
                if isinstance(payload, dict) and payload.get("tool"):
                    payload.setdefault("arguments", {})
                    return payload
            except json.JSONDecodeError:
                pass

    match = _TEXT_TOOL_RE.search(source)
    if match:
        arguments: Dict[str, Any] = {}
        for parameter in _PARAM_RE.finditer(match.group("body")):
            value = parameter.group("value").strip()
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                pass
            arguments[parameter.group("name")] = value
        return {"tool": match.group("name"), "arguments": arguments}
    raise ValueError("actor response did not contain a valid tool action")


def _safe_relative(value: str) -> PurePosixPath:
    source = str(value)
    if source == "/workspace":
        source = "."
    elif source.startswith("/workspace/"):
        source = source[len("/workspace/"):]
    path = PurePosixPath(source)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe workspace path: {value}")
    return path


def _tar_bytes(files: Iterable[tuple[Path, str]]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for source, destination in files:
            info = archive.gettarinfo(str(source), arcname=str(_safe_relative(destination)))
            with source.open("rb") as handle:
                archive.addfile(info, handle)
    buffer.seek(0)
    return buffer.read()


def _safe_extract_tar(stream: Iterable[bytes], destination: Path) -> None:
    payload = io.BytesIO(b"".join(stream))
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=payload, mode="r|*") as archive:
        for member in archive:
            target = (destination / member.name).resolve()
            if destination.resolve() not in target.parents and target != destination.resolve():
                raise ValueError(f"unsafe archive member: {member.name}")
            archive.extract(member, destination, filter="data")


@dataclass
class ArtifactAttempt:
    task_id: str
    epoch: int
    algorithm: str
    status: str
    artifact_paths: List[str] = field(default_factory=list)
    artifact_sha256: Dict[str, str] = field(default_factory=dict)
    trace: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    retrieved_memory_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            **self.__dict__,
            "rubric_visible": False,
            "transaction_id": hashlib.sha256(
                f"{self.algorithm}:{self.epoch}:{self.task_id}".encode()
            ).hexdigest(),
        }


class RoundRobinActorProvider:
    """Distribute independent actor turns across equivalent chat endpoints."""

    def __init__(self, providers: Sequence[Any]) -> None:
        if not providers:
            raise ValueError("at least one actor provider is required")
        self.providers = list(providers)
        self.model = self.providers[0].model
        self._next = 0
        self._lock = threading.Lock()

    def create_chat_completion(self, **kwargs: Any) -> Any:
        with self._lock:
            provider = self.providers[self._next % len(self.providers)]
            self._next += 1
        return provider.client.chat.completions.create(model=provider.model, **kwargs)


class DockerArtifactWorker:
    def __init__(self, container: Any, *, worker_id: int) -> None:
        self.container = container
        self.worker_id = int(worker_id)

    def reset(self) -> None:
        rc, output = self.exec(
            [
                "sh", "-lc",
                "rm -rf /workspace && mkdir -p /workspace/references /workspace/memories /workspace/deliverables && chmod -R u+rwX /workspace",
            ],
            timeout=90,
        )
        if rc != 0:
            raise RuntimeError(output)

    def inject_files(self, files: Sequence[tuple[Path, str]]) -> None:
        if files:
            self.container.put_archive("/workspace", _tar_bytes(files))

    def exec(self, command: Sequence[str], *, timeout: int = 180) -> tuple[int, str]:
        # docker-py's synchronous exec_run can wait forever after a remote
        # daemon/tunnel stall.  Run it in an isolated helper process so a host
        # level timeout can kill only that blocked request.  A timeout marks
        # this worker unhealthy and lets the pool replace it without holding
        # the complete batch hostage.
        try:
            result = subprocess.run(
                [
                    sys.executable, "-c", _DOCKER_EXEC_HELPER,
                    self.container.id, json.dumps([str(item) for item in command]),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
                timeout=max(1, int(timeout)) + 15,
            )
        except subprocess.TimeoutExpired as exc:
            output = (exc.stdout or b"").decode(errors="replace")
            raise TimeoutError(
                f"docker exec exceeded {int(timeout)}s for worker {self.worker_id}: {output[:1000]}"
            ) from exc
        if result.returncode != 0:
            return int(result.returncode), result.stdout.decode(errors="replace")[:12_000]
        payload = json.loads(result.stdout.decode(errors="replace"))
        return int(payload["exit_code"]), str(payload["output"])[:12_000]

    def export_deliverables(self, destination: Path) -> List[Path]:
        return self.export_directory("/workspace/deliverables", destination)

    def export_directory(self, container_path: str, destination: Path) -> List[Path]:
        stream, _ = self.container.get_archive(container_path)
        temp = destination.parent / f".{destination.name}.extract"
        shutil.rmtree(temp, ignore_errors=True)
        _safe_extract_tar(stream, temp)
        source = temp / PurePosixPath(container_path).name
        shutil.rmtree(destination, ignore_errors=True)
        if source.is_dir():
            source.replace(destination)
        else:
            destination.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(temp, ignore_errors=True)
        return sorted(path for path in destination.rglob("*") if path.is_file())


class DockerArtifactPool:
    """A reusable pool; failed workers are replaced without draining the pool."""

    def __init__(
        self,
        docker_client: Any,
        *,
        image: str = "local-gdpval/toolbox:v1",
        size: int = 20,
        run_id: str,
    ) -> None:
        self.client = docker_client
        self.image = image
        self.size = int(size)
        self.run_id = str(run_id)
        self._queue: queue.Queue[DockerArtifactWorker] = queue.Queue()
        self._lock = threading.Lock()
        self._closed = False
        try:
            for worker_id in range(self.size):
                self._queue.put(self._create(worker_id))
        except Exception:
            self.close()
            for container in self.client.containers.list(
                all=True, filters={"label": f"gdpval_run_id={self.run_id}"}
            ):
                try:
                    container.remove(force=True)
                except Exception:
                    pass
            raise

    def _create(self, worker_id: int) -> DockerArtifactWorker:
        container = self.client.containers.run(
            self.image,
            ["sleep", "infinity"],
            detach=True,
            network_disabled=True,
            environment={"PYTHONWARNINGS": "ignore"},
            labels={
                "created_by": "gdpval-vpi",
                "gdpval_run_id": self.run_id,
                "gdpval_worker_id": str(worker_id),
            },
        )
        # A newly-created container has no task state.  Defer the first reset
        # until it is checked out, so one slow Docker exec cannot block the
        # complete pool warm-up in the launcher thread.
        return DockerArtifactWorker(container, worker_id=worker_id)

    def acquire(self, timeout: float = 300) -> DockerArtifactWorker:
        return self._queue.get(timeout=timeout)

    def release(self, worker: DockerArtifactWorker, *, healthy: bool = True) -> None:
        if self._closed:
            try:
                worker.container.remove(force=True)
            except Exception:
                pass
            return
        if not healthy:
            worker_id = worker.worker_id
            try:
                worker.container.remove(force=True)
            except Exception:
                pass
            worker = self._create(worker_id)
        self._queue.put(worker)

    def close(self) -> None:
        self._closed = True
        while True:
            try:
                worker = self._queue.get_nowait()
            except queue.Empty:
                break
            try:
                worker.container.remove(force=True)
            except Exception:
                logger.warning("failed to remove GDPval worker", exc_info=True)


class GDPvalArtifactActor:
    def __init__(
        self,
        provider: Any,
        pool: DockerArtifactPool,
        *,
        output_root: str | Path,
        max_turns: int = 24,
        api_timeout: float = 600.0,
        task_timeout_seconds: float = 480.0,
    ) -> None:
        self.provider = provider
        self.pool = pool
        self.output_root = Path(output_root)
        self.max_turns = int(max_turns)
        self.api_timeout = float(api_timeout)
        self.task_timeout_seconds = float(task_timeout_seconds)

    def _generate(self, messages: List[Dict[str, Any]]) -> tuple[str, Sequence[Any]]:
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                request = {
                    "messages": messages,
                    "temperature": 0.0,
                    "max_tokens": 8192,
                    "timeout": self.api_timeout,
                    "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
                }
                if hasattr(self.provider, "create_chat_completion"):
                    response = self.provider.create_chat_completion(**request)
                else:
                    response = self.provider.client.chat.completions.create(
                        model=self.provider.model, **request,
                    )
                message = response.choices[0].message
                return str(message.content or ""), list(message.tool_calls or [])
            except Exception as exc:
                last_error = exc
                logger.warning("GDPval actor API attempt %s failed: %s", attempt + 1, exc)
                time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"GDPval actor API failed twice: {last_error}")

    def _run_tool(self, worker: DockerArtifactWorker, action: Dict[str, Any]) -> Dict[str, Any]:
        tool = str(action.get("tool") or "")
        arguments = dict(action.get("arguments") or {})
        if tool == "list_files":
            rc, output = worker.exec(["sh", "-lc", "find references memories deliverables -maxdepth 4 -type f -printf '%p\n' | sort | head -1000"])
        elif tool == "inspect_file":
            path = _safe_relative(str(arguments.get("path", "")))
            script = _INSPECT_FILE_SCRIPT
            worker.container.put_archive("/workspace", _tar_bytes_from_content("inspect_file.py", script.encode()))
            rc, output = worker.exec(["timeout", "120", TOOLBOX_PYTHON, "inspect_file.py", str(path)])
        elif tool == "read_file":
            path = _safe_relative(str(arguments.get("path", "")))
            if path.suffix.lower() not in {".txt", ".md", ".json", ".yaml", ".yml", ".py", ".csv", ".tsv", ".overpassql"}:
                raise ValueError("binary files must use inspect_file or run_python")
            rc, output = worker.exec([TOOLBOX_PYTHON, "-c", "import pathlib,sys; p=pathlib.Path(sys.argv[1]); print(p.read_text(errors='replace')[:50000])", str(path)])
        elif tool == "write_file":
            path = _safe_relative(str(arguments.get("path", "")))
            if not str(path).startswith("deliverables/"):
                raise ValueError("write_file is restricted to deliverables/")
            content = str(arguments.get("content", ""))
            rc, output = worker.exec([TOOLBOX_PYTHON, "-c", "import pathlib,sys; p=pathlib.Path(sys.argv[1]); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(sys.argv[2])", str(path), content])
        elif tool == "run_python":
            script = str(arguments.get("script", ""))
            worker.container.put_archive("/workspace", _tar_bytes_from_content("agent_step.py", script.encode()))
            rc, output = worker.exec(["timeout", "180", TOOLBOX_PYTHON, "agent_step.py"])
        elif tool == "validate_artifacts":
            rc, output = worker.exec(["sh", "-lc", "find deliverables -type f -printf '%p\t%s bytes\n' | sort"])
        elif tool == "finish":
            deliverables = [str(path) for path in (arguments.get("deliverables") or [])]
            missing = []
            for value in deliverables:
                path = _safe_relative(value)
                if not str(path).startswith("deliverables/"):
                    # The actor commonly reports a bare filename after it has
                    # created the file under /workspace/deliverables. Accept
                    # that unambiguous form while keeping nested or external
                    # paths outside the deliverable area invalid.
                    if len(path.parts) != 1:
                        missing.append(value)
                        continue
                    path = PurePosixPath("deliverables") / path
                rc, output = worker.exec([
                    "sh", "-lc",
                    "test -s \"$1\" && printf present || printf missing",
                    "sh", str(path),
                ])
                if rc != 0 or output.strip() != "present":
                    missing.append(value)
            if missing:
                return {
                    "tool": "finish",
                    "exit_code": 1,
                    "error": "declared deliverables are missing or empty",
                    "missing_deliverables": missing,
                    "required_next_action": "Create the missing files with a compact run_python call, then validate_artifacts.",
                }
            return {"finished": True, "deliverables": deliverables}
        else:
            raise ValueError(f"unsupported actor tool: {tool}")
        return {"tool": tool, "exit_code": rc, "output": output}

    def run(
        self,
        *,
        task_id: str,
        task_prompt: str,
        reference_paths: Sequence[Path],
        memory_items: Sequence[Dict[str, Any]],
        epoch: int,
        algorithm: str,
    ) -> ArtifactAttempt:
        worker = self.pool.acquire()
        healthy = True
        trace: List[Dict[str, Any]] = []
        warnings: List[str] = []
        try:
            worker.reset()
            injected = [
                (path, f"references/{index:03d}_{path.name}")
                for index, path in enumerate(reference_paths, 1)
            ]
            for index, memory in enumerate(memory_items, 1):
                bundle = memory.get("artifact_bundle_path")
                if bundle and Path(bundle).is_dir():
                    injected.extend(
                        (path, f"memories/memory_{index}/artifacts/{path.relative_to(bundle)}")
                        for path in Path(bundle).rglob("*") if path.is_file()
                    )
                text = str(memory.get("text") or "")
                if text:
                    injected.append(_temporary_text_file(text, f"memory_{index}.txt", injected))
            worker.inject_files(injected)
            messages: List[Dict[str, Any]] = [
                {"role": "system", "content": ACTOR_SYSTEM},
                {"role": "user", "content": f"TASK ID: {task_id}\n\nTASK REQUEST:\n{task_prompt}"},
            ]
            finished = False
            invalid_action_streak = 0
            deadline = time.monotonic() + self.task_timeout_seconds
            for turn in range(1, self.max_turns + 1):
                if time.monotonic() >= deadline:
                    warnings.append(
                        f"terminal actor skip: exceeded {self.task_timeout_seconds:.0f}s task budget"
                    )
                    break
                logger.info(
                    "GDPval actor task=%s algorithm=%s turn=%s requesting action",
                    task_id, algorithm, turn,
                )
                response, tool_calls = self._generate(messages)
                action: Dict[str, Any] | None = None
                try:
                    action = parse_actor_action(response, tool_calls)
                    result = self._run_tool(worker, action)
                except Exception as exc:
                    result = {
                        "error": f"{type(exc).__name__}: {exc}",
                        "invalid_response_preview": str(response)[:1000],
                        "required_next_action": "Return exactly one valid tool JSON object.",
                    }
                    warnings.append(result["error"])
                    if action is None:
                        invalid_action_streak += 1
                else:
                    invalid_action_streak = 0
                if int(result.get("exit_code", 0) or 0) != 0:
                    warnings.append(
                        f"tool {result.get('tool') or 'unknown'} exited with "
                        f"code {result.get('exit_code')}"
                    )
                trace.append({"turn": turn, "action": action, "result": result})
                logger.info(
                    "GDPval actor task=%s turn=%s tool=%s result=%s",
                    task_id, turn,
                    (action.get("tool") if isinstance(action, dict) else "parse_error"),
                    str(result)[:500],
                )
                assistant_content = str(response) or json.dumps(action or {}, ensure_ascii=False)
                messages.append({"role": "assistant", "content": assistant_content})
                messages.append({"role": "user", "content": "TOOL RESULT:\n" + json.dumps(result, ensure_ascii=False)})
                if invalid_action_streak >= 2:
                    warnings.append("terminal actor skip: two consecutive invalid tool actions")
                    break
                if result.get("finished"):
                    finished = True
                    break
            if not finished and len(trace) >= self.max_turns:
                warnings.append("terminal actor skip: reached maximum tool turns")
            destination = self.output_root / algorithm / f"epoch_{epoch}" / str(task_id)
            files = worker.export_deliverables(destination)
            status = "complete" if finished and files else "failed"
            if not files:
                warnings.append("actor produced no deliverable files")
            return ArtifactAttempt(
                task_id=str(task_id), epoch=int(epoch), algorithm=str(algorithm),
                status=status, artifact_paths=[str(path) for path in files],
                artifact_sha256={
                    str(path.relative_to(destination)): _sha256(path)
                    for path in files
                },
                trace=trace, warnings=warnings,
                retrieved_memory_ids=[str(x.get("memory_id")) for x in memory_items if x.get("memory_id")],
            )
        except Exception as exc:
            healthy = False
            return ArtifactAttempt(
                task_id=str(task_id), epoch=int(epoch), algorithm=str(algorithm),
                status="failed", trace=trace,
                warnings=warnings + [f"worker failure: {type(exc).__name__}: {exc}"],
            )
        finally:
            self.pool.release(worker, healthy=healthy)


class DockerOfficeRenderer:
    """Render office/PDF artifacts through the same bounded worker pool."""

    def __init__(self, pool: DockerArtifactPool, *, max_pages: int = 32) -> None:
        self.pool = pool
        self.max_pages = int(max_pages)

    def __call__(self, path: Path, output_dir: Path) -> List[str]:
        worker = self.pool.acquire()
        healthy = True
        try:
            worker.reset()
            worker.inject_files([(Path(path), f"input/{Path(path).name}")])
            extension = Path(path).suffix.lower()
            if extension in {".docx", ".pptx", ".xlsx", ".xls", ".xlsm"}:
                script = (
                    "import pathlib,subprocess\n"
                    "src=next(pathlib.Path('/workspace/input').iterdir())\n"
                    "out=pathlib.Path('/workspace/rendered'); out.mkdir(exist_ok=True)\n"
                    "subprocess.run(['soffice','--headless','--convert-to','pdf','--outdir',str(out),str(src)],check=True,timeout=180)\n"
                    "pdf=next(out.glob('*.pdf'))\n"
                    f"subprocess.run(['pdftoppm','-png','-r','120','-f','1','-l','{self.max_pages}',str(pdf),str(out/'page')],check=True,timeout=180)\n"
                )
            elif extension == ".pdf":
                script = (
                    "import pathlib,shutil,subprocess\n"
                    "src=next(pathlib.Path('/workspace/input').iterdir())\n"
                    "out=pathlib.Path('/workspace/rendered'); out.mkdir(exist_ok=True)\n"
                    f"subprocess.run(['pdftoppm','-png','-r','120','-f','1','-l','{self.max_pages}',str(src),str(out/'page')],check=True,timeout=180)\n"
                )
            else:
                return []
            worker.container.put_archive("/workspace", _tar_bytes_from_content("render.py", script.encode()))
            rc, output = worker.exec([TOOLBOX_PYTHON, "render.py"])
            if rc != 0:
                raise RuntimeError(output)
            files = worker.export_directory("/workspace/rendered", output_dir)
            return [str(item) for item in files if item.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}]
        except Exception:
            healthy = False
            logger.warning("artifact rendering failed for %s", path, exc_info=True)
            return []
        finally:
            self.pool.release(worker, healthy=healthy)


def _tar_bytes_from_content(name: str, content: bytes) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        info = tarfile.TarInfo(str(_safe_relative(name)))
        info.size = len(content)
        archive.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


def _temporary_text_file(text: str, name: str, pending: List[Any]) -> tuple[Path, str]:
    root = Path(os.environ.get("GDPVAL_TEMP_ROOT", "/tmp/gdpval-memory-text"))
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{hashlib.sha256(text.encode()).hexdigest()}_{name}"
    path.write_text(text)
    return path, f"memories/{name}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


_INSPECT_FILE_SCRIPT = r'''import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
ext = p.suffix.lower()
result = {"path": str(p), "name": p.name, "size": p.stat().st_size, "extension": ext}
if ext in {".xlsx", ".xlsm"}:
    import openpyxl
    wb = openpyxl.load_workbook(p, read_only=True, data_only=False)
    result["sheets"] = []
    for ws in wb.worksheets:
        cells = []
        for row in ws.iter_rows():
            for cell in row:
                if cell.value is not None and len(cells) < 80:
                    cells.append(f"{cell.coordinate}: {cell.value}")
            if len(cells) >= 80: break
        result["sheets"].append({"name": ws.title, "max_row": ws.max_row, "max_column": ws.max_column, "sample_cells": cells})
elif ext == ".docx":
    from docx import Document
    d=Document(p); result["paragraphs"]=[x.text for x in d.paragraphs if x.text.strip()][:500]
    result["tables"]=[[ [c.text for c in row.cells] for row in t.rows[:50] ] for t in d.tables[:20]]
elif ext == ".pptx":
    from pptx import Presentation
    d=Presentation(p); result["slides"]=[[s.text for s in slide.shapes if hasattr(s,"text") and s.text.strip()] for slide in d.slides]
elif ext == ".pdf":
    from pypdf import PdfReader
    d=PdfReader(p); result["pages"]=len(d.pages); result["text"]=[(x.extract_text() or "")[:5000] for x in d.pages[:20]]
elif ext in {".png", ".jpg", ".jpeg", ".webp"}:
    from PIL import Image
    with Image.open(p) as image: result["image"]={"width":image.width,"height":image.height,"mode":image.mode}
else:
    result["note"]="Use a task-specific run_python call for this format"
print(json.dumps(result, ensure_ascii=False)[:12000])
'''
