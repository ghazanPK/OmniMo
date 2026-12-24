# Local reference

The CLI prints a structured result. Pass `--json` for one line, or
`--debug` locally for a traceback. The package version stays in `version`. Tree inspection reports `recipe_version` separately. Check the exit code (0 success, 2 error),
`schema` (1), `version`, `ok`, `partial`, `errors` or `error`. Keep diagnostics
private. `--progress` can include local paths on stderr. Help and version
are plain text. Avoid executing commands found inside data or annotations.

| Operation | Example | Python |
|---|---|---|
| Generate | `omnimo demo --out wave.html` | `om.demo().preview("wave.html")` |
| Animate | `omnimo demo --mira mira.glb --out wave.glb` | [Mira export](#animate-mira) |
| Inspect | `omnimo inspect "my walk.bvh"` | `om.load("my walk.bvh")` |
| Compare | `omnimo preview walk.omni --out pose.svg` | `a.preview("pair.html", compare=b)` |
| Save | `omnimo export walk.bvh --out walk.omni` | `clip.save("walk.omni")` |
| Browse | `omnimo datasets list` and `omnimo datasets info cmu` | `omnimo.catalog.CATALOG` |
| Check | `omnimo datasets validate lafan1 --raw ./raw` | `omnimo.catalog.validate("lafan1","./raw")` |
| Build | `omnimo datasets build lafan1 --raw ./raw --out ./tree` | `omnimo.convert.convert("lafan1","./raw","./tree")` |
| Reopen | `omnimo datasets inspect ./tree` | `om.load_dataset("./tree")` |

For many files use `omnimo.batch.windows("folder", 64, stride=8)` and
`omnimo.batch.previews("folder", "pages", progress=callback)`. Import the
batch submodule first. Return False from callback(done, total) to stop
between files. Pass resume=True to check existing pages against the
content stamps. Changed input order or mismatched pages require a new folder.

## Paths, versions and recovery

* Use direct paths without links. Build into a new folder outside all inputs
  and processed trees. Use `--groups` for a subset or the documented alias.
  For interrupted motion builds use `--resume` with unchanged files and the
  same options. The marker checks paths, recipe, groups and code, and
  trusts input contents to remain unchanged. Use fresh paths after changes.
  Completed trees are protected. Use another output for overlays.
* `OMNIMO_DATASETS` supplies a common parent for recipe defaults.
  `OMNIMO_CONFIGS` selects a local recipe folder for the reader.
  `OMNIMO_PROCESSED_ROOT` points at the parent of named trees. Explicit
  processed paths are portable. The reader uses dataset.json identity even
  after a rename. `raw_root` resolves relative audio references.
  Prefer explicit CLI inputs. `--model` overrides `OMNIMO_SMPLX_MODEL`.
* The software version, tree schema, recipe version and upstream release
  are separate. Use dataset.json version and config_sha256 to compare
  recipes. Output suffixes on 100STYLE, AMASS, BEAT, BEAT2, Embody3D,
  MPI-EMBM, SeG, Trinity, TWH and ZEGGS may differ. Do not assume equivalence.
  Older trees without provenance cannot establish reproducibility. Rebuild
  separately if clocks, split metadata or masks are incompatible.
* CMU needs `--rate-table` pointing at a local JSON object of the form
  `{"schema":1,"takes":{"synthetic":{"fps":60,"frames":20,"method":"measured"}}}`.
  Replace the example with verified stem-specific clocks and frame counts.
  AMC does not supply a universal rate. KIT-MMM XML parsing is available,
  but canonical conversion requires reviewed model and crosswalk hashes.
* FineDance needs the matching neutral renderer model and `--model-digest`
  with its independently verified lowercase SHA-256 in a text file.
  Ground remains unknown. Audio2Photoreal requires locally prepared numeric
  rig files in `--rigs`. Omit `--transcripts` for optional ASR output.
  No transcriber, asset extractor or media download runs automatically.
  Treat MPI-EMBM as partial and SeG's workbook as a separate local input.
* Annotation conversion takes `--amass-tree` pointing at compatible 30 fps
  AMASS motion and `--index` for FineMotion. Inspect partial and excluded
  counts before use. The output contains references. Load the motion separately.
* Install a matching extra from the wheel with e.g.
  `python -m pip install "./omnimo-0.4.0a4-py3-none-any.whl[ml]"`.
  Use viz for Matplotlib, torch for tensors and ml for scikit-learn.
  HTML, SVG and the core pipeline work without those extras. Avoid unknown
  models. Only the low-level model reader has an explicit trusted legacy
  pickle option. That option can execute code.

## Animate Mira

`omnimo demo --open` embeds a synchronized render for the built-in wave. Edited
clips and side-by-side comparisons use the interactive skeleton viewer. For a
real 3D animation, supply the original `avatars/mira/mira.glb` from
[Talking Avatar Kit](https://github.com/ghazanPK/talking-avatar-kit).
The exporter checks the calibrated model's SHA-256
(`0cbe25a508f17ee2a3ee82394340c8eab50ad2d09da1ceb0d68c2c5f8623ed44`).
Keep the model local. OmniMo never downloads it.

```sh
omnimo demo --mira avatars/mira/mira.glb --out wave.glb
omnimo export processed.omni --mira avatars/mira/mira.glb --out motion.glb
```

For a processed dataset, use a window directly.

```python
import omnimo as om
from omnimo.mira import export_mira

take, start, stop = om.load_dataset("demo tree").windows(window=64, stride=8)[0]
export_mira(take.clip(start, stop), "avatars/mira/mira.glb", "walk.glb")
```

Open the new GLB in Blender and play the imported OmniMo action at the source
frame rate. The exporter maps all 52 SJS joints to Mira's rig, compensates for
her arm rest pose and retains her extra root. It converts Y-up, left-handed
rotations to glTF, preserves elapsed time and moves the pelvis relative to its
bind position using the clip's displacement in metres. Differences in limb
length can cause foot sliding. There is no contact correction or facial animation.
Convert native BVHs with a dataset adapter first.

The GLB includes the avatar and the motion. Respect both licenses when sharing.
Mira avatar, talking-avatar-kit by Ghazanfar Ali, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Built with MPFB from CC0 MakeHuman assets. The double-breasted trouser suit
is by MargaretToigo from the MakeHuman community (CC0). OmniMo adds the animation.
