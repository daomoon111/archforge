"""Isolated subprocess worker for executing `custom_b123d` geometry code safely.

Receives JSON on stdin: {"code": str, "params": dict, "out_brep_path": str}
Writes lossless OpenCASCADE .brep to `out_brep_path` and prints a single JSON result to stdout.
"""

from __future__ import annotations

import json
import math
import sys
import traceback
import types
from pathlib import Path
from typing import Any


_BLOCKED_BD_NAMES = {
    "export_brep",
    "export_gltf",
    "export_step",
    "export_stl",
    "import_brep",
    "import_step",
    "import_stl",
    "import_svg",
    "Mesher",
    "SVG",
}


def _build_restricted_bd() -> types.SimpleNamespace:
    import build123d as _bd

    allowed: dict[str, Any] = {}
    for name in dir(_bd):
        if name.startswith("_") or name in _BLOCKED_BD_NAMES:
            continue
        if any(tok in name.lower() for tok in ("export", "import", "file", "path", "svg", "step", "stl", "gltf")):
            continue
        val = getattr(_bd, name)
        if isinstance(val, types.ModuleType):
            continue
        allowed[name] = val
    return types.SimpleNamespace(**allowed)


def _safe_import(name: str, globals_: Any = None, locals_: Any = None, fromlist: Any = (), level: int = 0) -> Any:
    if name == "math" and level == 0:
        return math
    raise ImportError(f"Import of '{name}' is forbidden in custom_b123d sandbox (only 'math' is allowed)")


def _restricted_builtins() -> dict[str, Any]:
    return {
        "__import__": _safe_import,
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "pow": pow,
        "range": range,
        "reversed": reversed,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "True": True,
        "False": False,
        "None": None,
        "Exception": Exception,
        "ValueError": ValueError,
        "TypeError": TypeError,
        "RuntimeError": RuntimeError,
        "ZeroDivisionError": ZeroDivisionError,
        "IndexError": IndexError,
        "KeyError": KeyError,
    }


def _extract_line_from_tb(tb: Any, filename: str = "<custom_b123d>") -> int | None:
    frames = traceback.extract_tb(tb)
    for fr in reversed(frames):
        if fr.filename == filename:
            return int(fr.lineno)
    return int(frames[-1].lineno) if frames else None


def _emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _handle_request(req: dict[str, Any], bd_ns: types.SimpleNamespace) -> dict[str, Any]:
    from build123d import BuildPart, Compound, Part, Shape, Solid, export_brep

    try:
        code: str = req["code"]
        params: dict[str, Any] = req.get("params") or {}
        out_brep_path = Path(req["out_brep_path"])
    except Exception as exc:
        return {"status": "error", "error_type": "worker_input_error", "line": None, "message": str(exc)}

    try:
        env: dict[str, Any] = {
            "__builtins__": _restricted_builtins(),
            "math": math,
            "bd": bd_ns,
        }
        compiled_code = compile(code, "<custom_b123d>", "exec")
        exec(compiled_code, env, env)

        build_fn = env.get("build")
        if not callable(build_fn):
            return {
                "status": "error",
                "error_type": "invalid_entrypoint",
                "line": None,
                "message": "custom_b123d code must define callable `def build(params, bd): ...`",
            }

        res = build_fn(dict(params), bd_ns)

        # Unwrap BuildPart context or list/tuple of shapes returned directly
        if isinstance(res, BuildPart):
            res = res.part
        elif isinstance(res, (list, tuple)):
            shapes = [s.part if isinstance(s, BuildPart) else s for s in res if s is not None]
            if not shapes or not all(isinstance(s, (Solid, Compound, Part, Shape)) for s in shapes):
                return {
                    "status": "error",
                    "error_type": "invalid_return",
                    "line": None,
                    "message": "build(params, bd) returned a list/tuple containing non-Shape items",
                }
            res = shapes[0] if len(shapes) == 1 else Compound(children=shapes)

        if res is None or not isinstance(res, (Solid, Compound, Part, Shape)):
            return {
                "status": "error",
                "error_type": "invalid_return",
                "line": None,
                "message": f"build(params, bd) must return Solid/Compound/Part, got {type(res).__name__}",
            }

        repaired = False
        has_solids = len(res.solids()) > 0
        if not bool(res.is_valid) or not has_solids:
            if hasattr(res, "fix"):
                try:
                    candidate = res.fix()
                    if candidate is not None and bool(candidate.is_valid) and len(candidate.solids()) > 0:
                        res = candidate
                        repaired = True
                except Exception:
                    pass
            if not bool(res.is_valid) or len(res.solids()) == 0:
                reason = (
                    "0 closed solids (open Shell only; end caps missing)"
                    if len(res.solids()) == 0
                    else "is_valid=False even after ShapeFix"
                )
                return {
                    "status": "error",
                    "error_type": "invalid_geometry",
                    "line": None,
                    "message": (
                        f"Returned B-Rep shape failed OpenCASCADE solid validity check ({reason}). "
                        "For lofts, ensure end sections are planar closed polygons/faces (or use Wire.make_polygon / Face) "
                        "so OpenCASCADE closes the solid volume."
                    ),
                }

        vol = float(res.volume)
        if not math.isfinite(vol) or vol <= 1e-9:
            return {
                "status": "error",
                "error_type": "invalid_geometry",
                "line": None,
                "message": f"Returned B-Rep shape has non-positive volume ({vol:.6g} m³)",
            }

        export_brep(res, str(out_brep_path))
        return {"status": "ok", "volume": vol, "repaired": repaired}
    except SyntaxError as exc:
        return {
            "status": "error",
            "error_type": "syntax_error",
            "line": exc.lineno,
            "message": f"SyntaxError: {exc.msg}",
        }
    except Exception as exc:
        line = _extract_line_from_tb(exc.__traceback__)
        return {
            "status": "error",
            "error_type": "runtime_error",
            "line": line,
            "message": f"{type(exc).__name__}: {exc}",
        }


def main() -> int:
    serve_mode = "--serve" in sys.argv[1:]
    bd_ns = _build_restricted_bd()

    if serve_mode:
        _emit({"status": "ready"})
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except Exception as exc:
                _emit({"status": "error", "error_type": "worker_input_error", "line": None, "message": str(exc)})
                continue
            if req.get("cmd") == "shutdown":
                _emit({"status": "bye"})
                break
            _emit(_handle_request(req, bd_ns))
        return 0

    try:
        raw = sys.stdin.read()
        req = json.loads(raw)
    except Exception as exc:
        _emit({"status": "error", "error_type": "worker_input_error", "line": None, "message": str(exc)})
        return 0

    _emit(_handle_request(req, bd_ns))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
