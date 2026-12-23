"""Local MCP tools for a single operator-selected motion folder, over stdio."""

import json
import math
import ntpath
import sys
from contextlib import redirect_stdout
from pathlib import Path, PureWindowsPath

import numpy as np

from . import __version__, demo, load
from .events import contacts

_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
_SOURCE = {"type": "string", "description": "A .bvh or .omni filename in the root, or 'demo'."}
_CONTACT = {
    "joints": {
        "type": "array",
        "items": {"type": "string"},
        "minItems": 1,
        "maxItems": 32,
        "uniqueItems": True,
        "description": "Exact joint names on A.",
    },
    "ground": {
        "type": "number",
        "description": "Ground coordinate in A's units along its up axis.",
    },
}
_OUT = {"type": "string", "description": "New filename in the root. No directories."}


def _tool(name, description, properties, required=(), *, write=False):
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": list(required),
            "additionalProperties": False,
        },
        "annotations": {
            "readOnlyHint": not write,
            "destructiveHint": False,
            "openWorldHint": False,
        },
    }


_READ = (
    _tool(
        "catalog",
        "List offline dataset IDs or describe one installed adapter.",
        {"id": {"type": "string"}},
    ),
    _tool(
        "inspect_motion",
        "Read timing, rig and coordinates. Omit source for a synthetic wave.",
        {"source": _SOURCE},
    ),
    _tool(
        "motion_contacts",
        "Stationary contact counts and [start, stop) runs. Null means "
        "unavailable. Omit source for the demo.",
        {"source": _SOURCE, **_CONTACT},
        ("joints", "ground"),
    ),
)
_WRITE = (
    _tool(
        "preview_motion",
        "Create offline .html or .svg. Omit source for the demo. Optional "
        "compare follows elapsed time. For contacts supply both joints and ground.",
        {
            "source": _SOURCE,
            "out": _OUT,
            "compare": _SOURCE,
            **_CONTACT,
            "frame": {"type": "integer", "minimum": 0, "description": "Initial frame on A."},
        },
        ("out",),
        write=True,
    ),
    _tool(
        "export_motion",
        "Write a new .omni or .bvh. Omit source to export the demo.",
        {"source": _SOURCE, "out": _OUT},
        ("out",),
        write=True,
    ),
)


class ToolError(Exception):
    """Safe to return to the client."""


def _validate(schema, args):
    fields = schema["properties"]
    if not isinstance(args, dict) or set(args) - fields.keys():
        raise ToolError("Use only the named arguments in the tool schema.")
    if set(schema["required"]) - args.keys():
        raise ToolError("Required arguments: " + ", ".join(schema["required"]))
    for key, value in args.items():
        kind = fields[key]["type"]
        if kind == "string" and (not isinstance(value, str) or not value.strip()):
            raise ToolError(f"Provide a nonempty string for {key}.")
        if kind == "number" and (type(value) not in (int, float) or not math.isfinite(value)):
            raise ToolError(f"Provide a finite number for {key}.")
        if kind == "integer" and (type(value) is not int or value < 0):
            raise ToolError("Use a nonnegative integer frame.")
        if kind == "array" and not (
            isinstance(value, list)
            and 1 <= len(value) <= 32
            and all(isinstance(j, str) and j for j in value)
            and len(set(value)) == len(value)
        ):
            raise ToolError("Supply 1 to 32 distinct joint names.")
    if ("joints" in args) != ("ground" in args):
        raise ToolError("Supply joints and ground together.")


def _file(root, name, extensions):
    # Only direct children. Reject Windows devices and streams on all platforms.
    reserved = (
        ntpath.isreserved(name)
        if hasattr(ntpath, "isreserved")
        else PureWindowsPath(name).is_reserved()
    )
    if (
        name.startswith(".")
        or any(c in name for c in "/\\:\0")
        or reserved
        or Path(name).suffix.lower() not in extensions
    ):
        raise ToolError(
            "Use a plain filename in the motion folder ending in " + " or ".join(extensions)
        )
    path = root / name
    if path.is_symlink() or path.is_junction() or path.resolve().parent != root:
        raise ToolError("Links outside the motion folder or to other files are disabled.")
    return path


def _motion(root, name):
    if name == "demo":
        return demo()
    path = _file(root, name, (".omni", ".bvh"))
    if not path.is_file():
        raise ToolError("Motion not found. Check the filename or use 'demo'.")
    return load(path)


def _summary(mask):
    if mask is None:
        return None
    runs = np.flatnonzero(np.diff(mask, prepend=False, append=False)).reshape(-1, 2)
    return {"frames": int(mask.sum()), "runs": runs[:100].tolist(), "truncated": len(runs) > 100}


def _run(root, name, args):
    if name == "catalog":
        from .catalog import CATALOG

        if "id" not in args:
            return {"datasets": sorted(CATALOG)}
        if args["id"] not in CATALOG:
            raise ToolError("Unknown ID. Call catalog without arguments to list IDs.")
        return {"dataset": CATALOG[args["id"]]}

    if name == "preview_motion":
        path = _file(root, args["out"], (".html", ".svg"))
    elif name == "export_motion":
        path = _file(root, args["out"], (".omni", ".bvh"))
    clip = _motion(root, args.get("source", "demo"))
    result = {"frames": len(clip), "fps": float(clip.fps)}
    if name == "inspect_motion":
        return {
            **result,
            "joints": [j.name for j in clip.skeleton.joint_list],
            "coordinates": {
                k: clip.metadata.tags.get(k, "unknown") for k in ("units", "up", "handedness")
            },
        }
    masks = {}
    if "joints" in args:
        masks = contacts(clip, args["joints"], ground=args["ground"])
        result["contacts"] = {k: _summary(v) for k, v in masks.items()}
    if name == "motion_contacts":
        return result
    if name == "preview_motion":
        frame = args.get("frame", 0)
        if frame >= len(clip):
            raise ToolError("Initial frame is outside this motion.")
        other = _motion(root, args["compare"]) if "compare" in args else None
        clip.preview(path, compare=other, contacts=masks, frame=frame)
    elif name == "export_motion":
        if path.suffix.lower() == ".omni":
            clip.metadata.source_path = None
            clip.save(path)
        else:
            clip.to_bvh(path)
    else:
        raise ToolError("Unknown tool.")
    return {**result, "path": path.name}


def _call(root, tool, args, version):
    try:
        _validate(tool["inputSchema"], args)
        with redirect_stdout(sys.stderr):
            data = _run(root, tool["name"], args)
        text = json.dumps(data, allow_nan=False)
        result = {"content": [{"type": "text", "text": text}]}
        if version >= "2025-06-18":
            result["structuredContent"] = data
        return result
    except ToolError as exc:
        message = str(exc)
    except FileExistsError:
        message = "Destination exists. Choose a fresh filename."
    except Exception:
        # Parsers can include absolute paths and raw source text in exceptions.
        message = "Motion operation failed. Check input format, coordinates and file access."
    return {"isError": True, "content": [{"type": "text", "text": message}]}


class Session:
    def __init__(self, root: Path, allow_write: bool):
        self.root = root
        self.tools = {t["name"]: t for t in _READ + (_WRITE if allow_write else ())}
        self.version = ""
        self.ready = False

    def dispatch(self, request):
        def error(code, message):
            return {**response, "error": {"code": code, "message": message}}

        response = {"jsonrpc": "2.0", "id": None}
        if (
            not isinstance(request, dict)
            or request.get("jsonrpc") != "2.0"
            or not isinstance(request.get("method"), str)
            or type(request.get("id", 0)) not in (int, str)
        ):
            return error(-32600, "Invalid request")
        method = request["method"]
        params = request.get("params", {})
        if "id" not in request:
            if method == "notifications/initialized" and self.version:
                self.ready = True
            return None
        response["id"] = request["id"]
        if not isinstance(params, dict):
            return error(-32602, "Expected object parameters")
        if method == "ping":
            result = {}
        elif method == "initialize":
            version = params.get("protocolVersion")
            if self.version or not isinstance(version, str):
                return error(-32602, "Initialize once with a protocolVersion")
            self.version = version if version in _VERSIONS else _VERSIONS[0]
            result = {
                "protocolVersion": self.version,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "omnimo", "version": __version__},
            }
        elif not self.ready:
            return error(-32002, "Complete initialization first")
        elif method == "tools/list":
            result = {"tools": list(self.tools.values())}
        elif method == "tools/call":
            name = params.get("name")
            if not isinstance(name, str) or name not in self.tools:
                return error(-32602, "Unknown or disabled tool")
            result = _call(self.root, self.tools[name], params.get("arguments", {}), self.version)
        else:
            return error(-32601, "Method not found")
        return {**response, "result": result}


def serve(root: Path, allow_write: bool = False) -> int:
    """Handle one client's newline-delimited JSON-RPC messages until EOF."""
    if not root.is_dir():
        raise ValueError("Choose an existing local motion folder for --root.")
    session = Session(root.resolve(strict=True), allow_write)
    for line in sys.stdin.buffer:
        try:
            request = json.loads(line.decode("utf-8"))
        except (ValueError, RecursionError):
            reply = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "Parse error"},
            }
        else:
            reply = session.dispatch(request)
        if reply is not None:
            print(json.dumps(reply, allow_nan=False), flush=True)
    return 0
