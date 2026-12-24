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
        "list_public_datasets",
        "List publisher links, IDs, adapter status and optional download support offline. "
        "Filter by kind. Use catalog with an ID for prerequisites and a transfer plan.",
        {"kind": {"type": "string", "enum": ["motion", "overlay"]}},
    ),
    _tool(
        "catalog",
        "List all IDs or get a dataset's source, files, prerequisites and offline download plan.",
        {"id": {"type": "string"}},
    ),
    _tool(
        "inspect_motion",
        "Read timing, rig and coordinates. Optionally compare joint names and hierarchies "
        "to draft a local adapter. Omit source for a synthetic wave.",
        {
            "source": _SOURCE,
            "mapping_reference": {
                "type": "string",
                "description": "Use 'sjs' or a parser ID such as '100style' or 'beat'. "
                "Returns candidate matches only. Verify anatomy and coordinates before use.",
            },
        },
    ),
    _tool(
        "motion_contacts",
        "Stationary contact counts and [start, stop) runs. Null means "
        "unavailable. Omit source for the demo.",
        {"source": _SOURCE, **_CONTACT},
        ("joints", "ground"),
    ),
)
_FETCH = _tool(
    "fetch_dataset",
    "Plan a pinned publisher archive under the motion folder. Only after explicit user approval "
    "set confirm=true to download. Optional extract copies BVH and frame cuts. "
    "Use resume only for this server's previous interrupted transfer.",
    {
        "id": {"type": "string", "enum": ["100style"]},
        "confirm": {"type": "boolean", "default": False},
        "extract": {"type": "boolean", "default": False},
        "resume": {"type": "boolean", "default": False},
    },
    ("id",),
    write=True,
)
_FETCH["annotations"]["openWorldHint"] = True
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
        if "enum" in fields[key] and value not in fields[key]["enum"]:
            raise ToolError(f"Choose {key} from the advertised options.")
        if kind == "boolean" and type(value) is not bool:
            raise ToolError(f"Provide true or false for {key}.")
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


def _mapping_report(skeleton, reference):
    """Report only direct matches. A matching label cannot establish anatomy."""
    from . import Skeleton
    from .parsers.datasets import PARSERS
    from .sjs import SJS_YAML

    target = Skeleton.from_yaml(SJS_YAML)
    names = [j.name for j in target.joint_list]
    if reference == "sjs":
        mapping = {name: name for name in names}
    else:
        mapping = getattr(PARSERS.get(reference), "SJS_MAPPING", None)
        if not isinstance(mapping, dict) or not mapping:
            raise ToolError("Choose 'sjs' or a parser ID with a fixed mapping, such as 'beat'.")
    source = {j.name for j in skeleton.joint_list}
    matches = {k: v for k, v in mapping.items() if k in source and v in names}
    return {
        "reference": reference,
        "source_parents": skeleton.parent_indices().tolist(),
        "sjs_joints": names,
        "sjs_parents": target.parent_indices().tolist(),
        "candidate_mapping": matches,
        "unmatched_source": sorted(source - matches.keys()),
        "unfilled_sjs": [name for name in names if name not in matches.values()],
        "review": "Name matches only. Check parent chains, axes, scale, rest pose and root origin.",
    }


def _run(root, name, args, allow_download=None):
    if name in ("catalog", "list_public_datasets", "fetch_dataset"):
        from .acquisition import AcquisitionError, fetch, plan
        from .catalog import CATALOG, public_datasets

        if name == "list_public_datasets":
            return {
                "datasets": public_datasets(args.get("kind")),
                "enabled_downloads": [allow_download] if allow_download else [],
            }

        if "id" not in args:
            return {"datasets": sorted(CATALOG)}
        if args["id"] not in CATALOG:
            raise ToolError("Unknown ID. Call catalog without arguments to list IDs.")
        key = args["id"]
        if name == "catalog":
            return {
                "dataset": CATALOG[key],
                "download_enabled": key == allow_download,
                "plan": plan(key, key) if CATALOG[key]["fetch"] else None,
            }
        if key != allow_download:
            raise ToolError("Download disabled for this dataset.")
        options = {k: args.get(k, False) for k in ("extract", "resume")}
        if not args.get("confirm", False):
            return {**plan(key, key, **options), "downloaded": False}
        try:
            result = fetch(key, root / key, **options)
        except AcquisitionError as exc:
            raise ToolError(str(exc)) from exc
        except FileExistsError as exc:
            raise ToolError("Output exists. Resume only an interrupted download.") from exc
        except OSError as exc:
            raise ToolError("Check publisher availability, disk space and folder access.") from exc
        if "raw_root" in result:
            result["raw_root"] = Path(result["raw_root"]).relative_to(root).as_posix()
        return {**result, "destination": key, "downloaded": True}

    if name == "preview_motion":
        path = _file(root, args["out"], (".html", ".svg"))
    elif name == "export_motion":
        path = _file(root, args["out"], (".omni", ".bvh"))
    clip = _motion(root, args.get("source", "demo"))
    result = {"frames": len(clip), "fps": float(clip.fps)}
    if name == "inspect_motion":
        if "mapping_reference" in args:
            result["mapping"] = _mapping_report(clip.skeleton, args["mapping_reference"])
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


def _call(root, tool, args, version, allow_download=None):
    try:
        _validate(tool["inputSchema"], args)
        with redirect_stdout(sys.stderr):
            data = _run(root, tool["name"], args, allow_download)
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
    def __init__(self, root: Path, allow_write: bool, allow_download: str | None = None):
        self.root = root
        self.tools = {t["name"]: t for t in _READ + (_WRITE if allow_write else ())}
        self.allow_download = allow_download
        if allow_download is not None:
            if allow_download != "100style":
                raise ValueError("No pinned download for that dataset.")
            self.tools["fetch_dataset"] = _FETCH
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
            result = _call(
                self.root,
                self.tools[name],
                params.get("arguments", {}),
                self.version,
                self.allow_download,
            )
        else:
            return error(-32601, "Method not found")
        return {**response, "result": result}


def serve(root: Path, allow_write: bool = False, allow_download: str | None = None) -> int:
    """Handle one client's newline-delimited JSON-RPC messages until EOF."""
    if not root.is_dir():
        raise ValueError("Choose an existing local motion folder for --root.")
    session = Session(root.resolve(strict=True), allow_write, allow_download)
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
