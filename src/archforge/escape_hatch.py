"""Safe escape hatch for custom `build123d` geometry code (`custom_b123d` primitive).

Two-layer isolation:
1. AST static whitelist validator (only `math` import allowed, no dunder access, no dangerous builtins).
2. Subprocess execution with timeout & crash circuit breaker, returning lossless OpenCASCADE `.brep`.
"""

from __future__ import annotations

import ast
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

from build123d import Shape, import_brep


ALLOWED_IMPORTS = {"math"}

FORBIDDEN_NAMES = {
    "open",
    "eval",
    "exec",
    "compile",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "dir",
    "input",
    "breakpoint",
    "memoryview",
    "type",
    "object",
    "super",
    "__builtins__",
    "__loader__",
    "__spec__",
    "__package__",
    "__file__",
    "__name__",
}


class EscapeHatchError(Exception):
    """Structured error raised when custom_b123d validation or execution fails."""

    def __init__(self, error_type: str, message: str, line: int | None = None) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.line = line
        self.message = message

    def to_dict(self, element_id: str) -> dict[str, Any]:
        return {
            "id": element_id,
            "error_type": self.error_type,
            "line": self.line,
            "message": self.message,
        }


def resolve_custom_code(
    code: str | None,
    code_file: str | None,
    base_dir: Path | None = None,
) -> str:
    """Resolve inline code or read relative code_file."""
    if code is not None and code.strip():
        return code
    if code_file is not None and code_file.strip():
        p = Path(code_file)
        if not p.is_absolute():
            p = (base_dir or Path.cwd()) / p
        if not p.exists():
            raise EscapeHatchError(
                error_type="code_file_not_found",
                line=None,
                message=f"code_file not found: {p}",
            )
        return p.read_text(encoding="utf-8")
    raise EscapeHatchError(
        error_type="missing_code",
        line=None,
        message="custom_b123d requires either non-empty 'code' or 'code_file'",
    )


def validate_custom_code_ast(code: str) -> None:
    """Static AST whitelist security check for custom_b123d snippets."""
    try:
        tree = ast.parse(code, filename="<custom_b123d>", mode="exec")
    except SyntaxError as exc:
        raise EscapeHatchError(
            error_type="syntax_error",
            line=exc.lineno,
            message=f"SyntaxError: {exc.msg}",
        ) from exc

    has_build_fn = False
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "build":
            has_build_fn = True

    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", None)

        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in ALLOWED_IMPORTS:
                    raise EscapeHatchError(
                        error_type="security_violation",
                        line=lineno,
                        message=f"Forbidden import '{alias.name}': only 'math' is allowed",
                    )

        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root_mod = mod.split(".")[0]
            if node.level != 0 or root_mod not in ALLOWED_IMPORTS:
                raise EscapeHatchError(
                    error_type="security_violation",
                    line=lineno,
                    message=f"Forbidden import from '{mod}': only 'math' is allowed",
                )
            for alias in node.names:
                if alias.name == "*" or "__" in alias.name:
                    raise EscapeHatchError(
                        error_type="security_violation",
                        line=lineno,
                        message=f"Forbidden import target '{alias.name}'",
                    )

        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or "__" in node.attr:
                raise EscapeHatchError(
                    error_type="security_violation",
                    line=lineno,
                    message=f"Forbidden dunder attribute access '.{node.attr}'",
                )

        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or node.id.startswith("__"):
                raise EscapeHatchError(
                    error_type="security_violation",
                    line=lineno,
                    message=f"Forbidden builtin or identifier '{node.id}'",
                )

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and (
                node.func.id in FORBIDDEN_NAMES or node.func.id.startswith("__")
            ):
                raise EscapeHatchError(
                    error_type="security_violation",
                    line=lineno,
                    message=f"Forbidden function call '{node.func.id}()'",
                )

    if not has_build_fn:
        raise EscapeHatchError(
            error_type="invalid_entrypoint",
            line=None,
            message="custom_b123d code must define `def build(params, bd): ...`",
        )


class PersistentEscapeHatchSession:
    """Reusable isolated subprocess worker for multiple custom_b123d elements in one compile pass.

    Eliminates repeated ~3s `import build123d` overhead across N escape-hatch nodes while keeping
    per-element isolated execution namespaces, strict AST validation, and per-element timeout kills.
    """

    def __init__(self, startup_timeout_sec: float = 25.0) -> None:
        self._startup_timeout = startup_timeout_sec
        self._proc: subprocess.Popen[str] | None = None
        self._out_q: queue.Queue[str | None] | None = None
        self._reader_thread: threading.Thread | None = None

    def __enter__(self) -> "PersistentEscapeHatchSession":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @staticmethod
    def _worker_env() -> dict[str, str]:
        env = os.environ.copy()
        pkg_root = str(Path(__file__).resolve().parents[1])
        existing = env.get("PYTHONPATH", "")
        parts = [pkg_root]
        if existing:
            parts.extend(p for p in existing.split(os.pathsep) if p and p != pkg_root)
        env["PYTHONPATH"] = os.pathsep.join(parts)
        return env

    def _start_worker(self) -> None:
        self.close()
        proc = subprocess.Popen(
            [sys.executable, "-m", "archforge._b123d_worker", "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=self._worker_env(),
        )
        q: queue.Queue[str | None] = queue.Queue()
        stderr_chunks: list[str] = []

        def _reader() -> None:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    q.put(line)
            finally:
                q.put(None)

        def _stderr_reader() -> None:
            assert proc.stderr is not None
            try:
                for line in proc.stderr:
                    if len(stderr_chunks) < 40:
                        stderr_chunks.append(line)
            except Exception:
                pass

        t = threading.Thread(target=_reader, daemon=True)
        t_err = threading.Thread(target=_stderr_reader, daemon=True)
        t.start()
        t_err.start()
        self._proc = proc
        self._out_q = q
        self._reader_thread = t

        try:
            ready_line = q.get(timeout=self._startup_timeout)
        except queue.Empty as exc:
            self.close()
            t_err.join(timeout=0.2)
            err_tail = "".join(stderr_chunks).strip()[-300:]
            detail = f": {err_tail}" if err_tail else ""
            raise EscapeHatchError(
                error_type="worker_startup_timeout",
                line=None,
                message=f"custom_b123d persistent worker timed out during startup{detail}",
            ) from exc

        if ready_line is None:
            self.close()
            t_err.join(timeout=0.2)
            err_tail = "".join(stderr_chunks).strip()[-300:]
            detail = f": {err_tail}" if err_tail else ""
            raise EscapeHatchError(
                error_type="subprocess_crash",
                line=None,
                message=f"custom_b123d persistent worker exited before becoming ready{detail}",
            )

    def _ensure_worker(self) -> None:
        if self._proc is None or self._proc.poll() is not None:
            self._start_worker()

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        self._out_q = None
        self._reader_thread = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write('{"cmd":"shutdown"}\n')
                    proc.stdin.flush()
                    proc.stdin.close()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def execute(
        self,
        code: str,
        params: dict[str, Any] | None = None,
        timeout_sec: float = 5.0,
    ) -> Shape:
        validate_custom_code_ast(code)
        self._ensure_worker()
        assert self._proc is not None and self._proc.stdin is not None and self._out_q is not None

        with tempfile.TemporaryDirectory(prefix="archforge_b123d_") as tmpdir:
            brep_path = Path(tmpdir) / "result.brep"
            payload = json.dumps(
                {
                    "code": code,
                    "params": params or {},
                    "out_brep_path": str(brep_path),
                },
                ensure_ascii=False,
            )
            try:
                self._proc.stdin.write(payload + "\n")
                self._proc.stdin.flush()
            except Exception as exc:
                self.close()
                raise EscapeHatchError(
                    error_type="subprocess_crash",
                    line=None,
                    message=f"Failed to send request to custom_b123d worker: {exc}",
                ) from exc

            try:
                line = self._out_q.get(timeout=float(timeout_sec))
            except queue.Empty as exc:
                self.close()
                raise EscapeHatchError(
                    error_type="timeout",
                    line=None,
                    message=f"custom_b123d execution timed out after {timeout_sec:.1f}s",
                ) from exc

            if line is None:
                rc = self._proc.poll()
                self.close()
                raise EscapeHatchError(
                    error_type="subprocess_crash",
                    line=None,
                    message=f"custom_b123d subprocess exited unexpectedly (code={rc})",
                )

            try:
                res = json.loads(line.strip())
            except json.JSONDecodeError as exc:
                self.close()
                raise EscapeHatchError(
                    error_type="worker_protocol_error",
                    line=None,
                    message=f"Failed to parse worker output: {line[:200]}",
                ) from exc

            if res.get("status") != "ok":
                raise EscapeHatchError(
                    error_type=str(res.get("error_type", "runtime_error")),
                    line=res.get("line"),
                    message=str(res.get("message", "Unknown custom_b123d error")),
                )

            if not brep_path.exists() or brep_path.stat().st_size == 0:
                raise EscapeHatchError(
                    error_type="brep_transfer_error",
                    line=None,
                    message="Worker succeeded but .brep file was missing or empty",
                )

            return import_brep(str(brep_path))


def execute_custom_b123d(
    code: str,
    params: dict[str, Any] | None = None,
    timeout_sec: float = 5.0,
    session: PersistentEscapeHatchSession | None = None,
) -> Shape:
    """Validate and execute custom_b123d code in an isolated subprocess, returning a lossless Shape."""
    if session is not None:
        return session.execute(code=code, params=params, timeout_sec=timeout_sec)

    validate_custom_code_ast(code)

    with tempfile.TemporaryDirectory(prefix="archforge_b123d_") as tmpdir:
        brep_path = Path(tmpdir) / "result.brep"
        payload = json.dumps(
            {
                "code": code,
                "params": params or {},
                "out_brep_path": str(brep_path),
            },
            ensure_ascii=False,
        )

        try:
            proc = subprocess.run(
                [sys.executable, "-m", "archforge._b123d_worker"],
                input=payload,
                capture_output=True,
                text=True,
                timeout=float(timeout_sec),
                check=False,
                env=PersistentEscapeHatchSession._worker_env(),
            )
        except subprocess.TimeoutExpired as exc:
            raise EscapeHatchError(
                error_type="timeout",
                line=None,
                message=f"custom_b123d execution timed out after {timeout_sec:.1f}s",
            ) from exc

        if proc.returncode != 0:
            stderr_tail = (proc.stderr or "").strip().splitlines()[-1:] or ["unknown crash"]
            raise EscapeHatchError(
                error_type="subprocess_crash",
                line=None,
                message=f"custom_b123d subprocess exited with code {proc.returncode}: {stderr_tail[0]}",
            )

        stdout_lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        if not stdout_lines:
            raise EscapeHatchError(
                error_type="worker_empty_output",
                line=None,
                message="custom_b123d worker returned no output",
            )

        try:
            res = json.loads(stdout_lines[-1])
        except json.JSONDecodeError as exc:
            raise EscapeHatchError(
                error_type="worker_protocol_error",
                line=None,
                message=f"Failed to parse worker output: {stdout_lines[-1][:200]}",
            ) from exc

        if res.get("status") != "ok":
            raise EscapeHatchError(
                error_type=str(res.get("error_type", "runtime_error")),
                line=res.get("line"),
                message=str(res.get("message", "Unknown custom_b123d error")),
            )

        if not brep_path.exists() or brep_path.stat().st_size == 0:
            raise EscapeHatchError(
                error_type="brep_transfer_error",
                line=None,
                message="Worker succeeded but .brep file was missing or empty",
            )

        shape = import_brep(str(brep_path))
        return shape
