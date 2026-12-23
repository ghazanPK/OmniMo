# OmniMo

Open a motion file, inspect the original rig and turn a collection into training windows. On Python 3.12, install the local alpha wheel from its directory and run the offline demo.

```sh
python -m pip install ./omnimo-0.4.0a2-py3-none-any.whl
omnimo demo
```

Open the printed HTML path to play a five-second synthetic wave. Use
`omnimo demo --open` to launch a browser. The preview needs no server, GPU
or plotting library. Installation needs the core dependencies or a local wheel cache.

```python
import omnimo as om
clip = om.load("my walk.bvh")
clip.preview()
```

For a data-free first run, use `clip = om.demo()`. Drag to orbit, scrub,
adjust speed and select a joint. A preview embeds motion and labels.
Keep it as private as the original.

For local agents, run `omnimo mcp --root MOTION_FOLDER` through a stdio
client. It starts read-only. See [MCP setup and examples](docs/mcp.md)
for contact measurements and optional preview and export tools.

## Inspect, slice and export

```sh
omnimo inspect "my walk.bvh" --json
omnimo preview "my walk.bvh" --out "frame.svg"
omnimo export "my walk.bvh" --out "my walk.omni"
```

```python
section = clip[:90].copy()
section.save("section.omni")
section.to_bvh("section.bvh")
print(section.fps, section.skeleton, section.metadata.tags.get("units"))
```

Choose new filenames. BVH has no reliable scale or up-axis declaration.
Native loading keeps the original basis and channel orders. SJS retargeting
requires a matching parser and mapping. Check source and canonical motion
side by side before pooling clips.

## Explore the source distribution

Run these scripts from the unpacked source distribution after installing the wheel.
Generated files stay in the current directory.

| Goal | Command or guide |
|---|---|
| Check the offline round trip | `python tutorials/offline.py` |
| Fit a reversible 6D pipeline | `python tutorials/pipeline.py` or add `--sklearn` with the ml extra |
| Inspect contact masks and missing evidence | `python tutorials/events.py` |
| Process a generated subset and your own local inputs | [100STYLE and BEAT2](docs/workflows.md) |
| Compare training windows | `python tutorials/splits.py` or add `--torch` with the torch extra |
| Add a local adapter | `python tutorials/adapter.py` |
| Move existing code | [PyMO migration](docs/migration.md) |
| Find a parser and check folder depth | [Catalog](docs/catalog.md) and [support matrix](docs/support.md) |
| Handle input errors and optional dependencies | [Reference](docs/reference.md) |
| Guide a local assistant | [OmniMo skill](skills/omnimo/SKILL.md) |

This alpha includes no datasets, annotation records, avatars, pretrained
weights or body models. Acquire your own authorized inputs. The Apache 2.0
license covers the software. Conversion does not anonymize recordings or
grant redistribution rights. See [NOTICE](NOTICE), [citation](CITATION.cff),
[contributing](CONTRIBUTING.md), [security](SECURITY.md) and [changes](CHANGELOG.md).
