<h1 align="center">
  <img src="docs/shared-skeleton.svg" alt="100STYLE (23 joints), BEAT (75), BEAT2 (55) and AMASS SMPL-X (55) converge on one 52-joint skeleton." width="100%">
</h1>

<p align="center">
  <a href="#from-recordings-to-training-windows">Quick start</a> ·
  <a href="#animate-mira">Mira demo</a> ·
  <a href="#supported-public-datasets">Public datasets</a> ·
  <a href="#train-a-small-model">Training examples</a> ·
  <a href="#bring-your-own-dataset">Your own dataset</a> ·
  <a href="docs/mcp.md">MCP for agents</a> ·
  <a href="docs/reference.md">Reference</a>
</p>

**OmniMo brings incompatible motion datasets into one 52-joint skeleton space.**
Use the [included adapters](docs/support.md) to process your recordings once, then
reuse the same joint indices, data loader and model across datasets.

BEAT has extra spine, neck and hand joints. 100STYLE stops at the wrists.
BEAT2 and the supported AMASS release share an SMPL-X hierarchy but use different up axes.
The figure shows their source hierarchies in a common pose, with the same upper arm marked in gold.
BVH counts exclude End Sites, which mark bone tips and have no rotation channels.

The adapters follow the source hierarchy to compute each joint's orientation, then express
it relative to its new parent. This preserves motion through extra bones that have no slot
in the shared rig. After conversion, **`take.rotations[:, 7]` always selects the left upper arm**.

| [Shared Joint Space (SJS)](omnimo/sjs/unity_humanoid.yaml) | What a processed take contains |
| --- | --- |
| One hierarchy and joint order | 22 body joints and 30 finger joints |
| `take.rotations` · `[T, 52, 6]` | Local joint rotations in the continuous 6D representation |
| `take.root` · `[T, 3]` | Root position in metres, with the source-specific origin recorded separately where available |
| `take.fps` and `take.entry` | Frame rate and take metadata for aligning audio, captions and other labels |

Dataset builders retarget motion to SJS. Opening a BVH directly with `om.load` preserves its native rig.
Check each [adapter's coverage](docs/support.md) before combining datasets. For example,
100STYLE supplies no finger motion, so the [VAE](tutorials/training/motion_vae.py) masks those slots.
For a new capture system, [use an MCP agent to help build a local adapter](#bring-your-own-dataset).

## Animate Mira

**Four recordings, one skeleton, one character.** Read each column from top
to bottom. The original rig keeps its joint hierarchy and bone lengths.
OmniMo maps the motion to the same 52 joints in the middle row, then uses
those rotations and the root trajectory to animate Mira.

<p align="center">
  <img src="docs/mira-datasets.webp" width="100%" alt="Four synchronized columns show a 100STYLE walk, a BEAT gesture, CMU jumping jacks and an MPI-EMBM seated gesture. Original rigs with 23, 75, 31 and 23 joints appear above their 52-joint versions and Mira. Insets show BEAT's left hand before and after mapping.">
</p>

**Look at BEAT's left hand.** The original 75-joint BEAT rig has 23 joints
in the fingers of each hand. The shared skeleton uses 15 per hand, three per
finger. The insets exclude the wrist. Dim fingers in the other columns mark
unmapped joints held at rest relative to the hand.

**Follow the gold arm.** 100STYLE and MPI-EMBM call it `LeftShoulder`, BEAT
calls it `LeftArm`, and CMU calls it `lhumerus`. All four become
`LeftUpperArm` at index 7.

All three rows play in sync for **3.2 seconds at the original speed**. The
camera follows the walker. Full-body counts include the root and exclude End Sites.

<sub>Motion by <a href="https://www.ianxmason.com/100style/">Ian Mason (100STYLE)</a>,
<a href="https://huggingface.co/datasets/haiyangliu0/BEAT">Haiyang Liu et al. (BEAT)</a>,
the <a href="https://mocap.cs.cmu.edu/">CMU Graphics Lab</a> and
<a href="https://doi.org/10.6084/m9.figshare.1220428.v1">Ekaterina Volkova (MPI-EMBM)</a>.
Mira from <a href="https://github.com/ghazanPK/talking-avatar-kit">Talking Avatar Kit</a>
by Ghazanfar Ali. Retargeted and rendered for OmniMo.
<a href="NOTICE">Credits and licenses</a>.</sub>

<details>
<summary><b>Preview both skeletons and animate Mira in one loop</b></summary>

Use local recordings and the [original Mira model](docs/reference.md#animate-mira).
Set the paths below to your own files. Keep the matching ASF skeleton beside the AMC.
The [120 fps clock](https://mocap.cs.cmu.edu/search.php?subjectnumber=13) applies
to CMU trial 13_29. Check the rate for any other trial.

```python
from omnimo.mira import export_mira
from omnimo.parsers.datasets import BEATParser, CMUParser, MPIEmbmParser, Style100Parser

recordings = [
    (Style100Parser(), "HighKnees_FW.bvh", 508, "walk.glb"),
    (BEATParser(), "beat.bvh", 4280, "standing.glb"),
    (CMUParser(fps=120), "13_29.amc", 57, "jump.glb"),
    (MPIEmbmParser(), "seated.bvh", 390, "gesture.glb"),
]
for adapter, source, start, output in recordings:
    motion, original = adapter.parse_with_source(source)
    stop = start + round(3.2 * motion.fps)
    if stop > len(motion):
        raise ValueError(f"Choose an earlier starting frame for {source}")
    original[start:stop].preview(output.replace(".glb", "-source.html"))
    motion[start:stop].preview(output.replace(".glb", "-sjs.html"))
    export_mira(motion[start:stop], "avatars/mira/mira.glb", output)
```

`beat.bvh` and `seated.bvh` stand for local BEAT English v0.2.1 and MPI-EMBM
recordings. The starting frames are zero-based and specific to these excerpts.
Choose a suitable range for your own takes.

For each recording, the loop writes two HTML viewers (original and shared)
and one animated GLB. Keep all three private when working with restricted
data. For the figure we sampled both skeletons and rendered Mira in Blender
at 30 fps, with a stool for the seated performance.

</details>

### Try the offline wave

The [five-second wave](docs/mira-wave.webp) uses generated motion and needs no dataset.

```sh
python -m pip install .
omnimo demo --open
```

Choose **RightHand**, turn on **Trail** and scrub the timeline. The skeleton can orbit.
Mira's fixed-camera render follows all 150 frames, even at 0.25×. The HTML works offline
without a GPU or a model download. Run `omnimo demo` to save it without opening a browser.

Have the original [Talking Avatar Kit](https://github.com/ghazanPK/talking-avatar-kit)
model locally? [Export your own motion](docs/reference.md#animate-mira) as an animated GLB for Blender or a web app.
All three [training examples](docs/training.md#animate-a-prediction) can export their predictions too.

## From recordings to training windows

From the repository root with Python 3.12, convert a generated 23-joint BVH through the
[100STYLE builder](docs/workflows.md#offline-100style-exercise). This runs offline after installation.

```sh
python -m pip install .
python tutorials/style_fixture.py
omnimo datasets build 100style --raw "synthetic raw" --styles Zombie --out "demo tree"
python tutorials/windows.py "demo tree"
```

The 72 usable frames give you two 64-frame windows at stride 8. Open the processed tree in Python.

```python
import omnimo as om

tree = om.load_dataset("demo tree")
take, start, stop = tree.windows(window=64, stride=8)[0]
print(take.group.joints[7])             # LeftUpperArm
print(take.rotations[start:stop].shape)  # (64, 52, 6)
print(take.root[start:stop].shape)       # (64, 3)
```

For your own data, run `omnimo datasets list` and check the [expected folder layout](docs/support.md) before starting a conversion.

| If you want to… | Start here |
| --- | --- |
| Check a BVH round trip | [Offline example](tutorials/offline.py) |
| Fit statistics on training takes only | [NumPy and optional PyTorch windows](tutorials/splits.py) |
| Prepare local 100STYLE or BEAT2 inputs | [Dataset workflows](docs/workflows.md) |
| Check a folder layout or add a parser | [Catalog](docs/catalog.md) · [Adapter example](tutorials/adapter.py) |
| Port an existing PyMO workflow | [Migration guide](docs/migration.md) |
| Troubleshoot paths, formats or optional dependencies | [CLI and Python reference](docs/reference.md) |

## Train a small model

Each example predicts **full-body motion**. A 24-frame window has shape `[24, 315]` with
52 × 6 rotation values and three root coordinates per frame. Replace `Model` in one file
and keep the [data loader and training loop](tutorials/training/common.py).

| Example | Use your local dataset | Model to replace |
| --- | --- | --- |
| [Motion-to-motion VAE](tutorials/training/motion_vae.py) | [100STYLE → training by style](docs/training.md#100style) | Two-layer encoder and decoder |
| [Text-to-motion](tutorials/training/text_to_motion.py) | [HumanML3D captions → AMASS windows](docs/training.md#humanml3d) | Bag of words and two layers |
| [Audio-to-motion](tutorials/training/audio_to_motion.py) | [BEAT English → synchronized WAV and motion](docs/training.md#beat) | Two layers shared across frames |

**Try all three without downloading recordings.** Generate six paired motions, captions
and WAV files once, then run any model on CPU.

```sh
python -m pip install ".[torch]"
python tutorials/training/prepare.py .local/arm-demo
python tutorials/training/motion_vae.py .local/arm-demo
python tutorials/training/text_to_motion.py .local/arm-demo
python tutorials/training/audio_to_motion.py .local/arm-demo
```

The [training guide](docs/training.md) includes raw-to-processed commands, split choices,
the loss mask and a drop-in GRU example.

## Supported public datasets

Choose a dataset below to visit its project page. Use the ID in backticks with
`omnimo datasets info ID` or ask an MCP agent for its requirements.
Some publishers require registration, separate body models or agreement to their terms.

| Motion | Datasets and OmniMo IDs |
| --- | --- |
| Locomotion and animation | [100STYLE](https://www.ianxmason.com/100style/) `100style` · [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) `lafan1` · [Bandai Namco](https://github.com/BandaiNamcoResearchInc/Bandai-Namco-Research-Motiondataset) `bandai` |
| Body motion | [AMASS](https://amass.is.tue.mpg.de/) `amass` · [CMU MoCap](https://mocap.cs.cmu.edu/info.php) `cmu` · [KIT Motion–Language](https://motion-annotation.humanoids.kit.edu/dataset/) `kit_mmm` |
| Speech and gesture | [BEAT](https://huggingface.co/datasets/haiyangliu0/BEAT) `beat` · [BEAT2](https://huggingface.co/datasets/haiyangliu0/BEAT2/tree/main) `beat2` · [Trinity Speech-Gesture](https://trinityspeechgesture.scss.tcd.ie/) `trinity` · [ZeroEGGS](https://github.com/ubisoft/ubisoft-laforge-ZeroEGGS) `zeggs` · [SeG](https://github.com/LuMen-ze/Semantic-Gesticulator-Official) `seg` |
| Social interaction | [Talking With Hands](https://github.com/facebookresearch/TalkingWithHands32M) `twh` · [Seamless Interaction](https://github.com/facebookresearch/seamless_interaction) `seamless` |
| Body and face | [Embody 3D](https://github.com/facebookresearch/embody-3d) `embody3d` · [Audio2Photoreal](https://github.com/facebookresearch/audio2photoreal) `audio2photoreal` |
| Dance and expression | [FineDance](https://github.com/li-ronghui/FineDance) `finedance` · [MPI-EMBM](https://doi.org/10.6084/m9.figshare.1220428.v1) `mpi_embm` |
| Annotations on processed AMASS | [BABEL](https://babel.is.tue.mpg.de/data.html) `babel` · [HumanML3D](https://github.com/EricGuo5513/HumanML3D) `humanml3d` · [FineMotion](https://github.com/BizhuWu/FineMotion) `finemotion` |

The [support matrix](docs/support.md) lists required files, extra inputs and verification for each adapter.
Most converters are experimental. MPI-EMBM coverage is partial, and KIT-MMM supports XML parsing while conversion is blocked.
The three annotation adapters need a compatible processed AMASS tree. BEAT-GENEA and PyMO are separate file-only parsers.

### Optional downloads

**100STYLE** is the first opt-in download. OmniMo checks the raw archive (about 1.5 GB) against
the checksum on [Zenodo record 8127870](https://zenodo.org/records/8127870).
Review the [download and extraction steps](docs/workflows.md#local-100style-files) before transferring files.
All other entries link to the publisher for manual access.

```sh
omnimo datasets fetch 100style --dest ./data/100STYLE --dry-run
```

This prints a plan offline. Installation, inspection and dataset builds never download recordings.

## Compare two clips

What disappears when you keep only one frame in six? Try it on the wave.

```python
import omnimo as om

wave = om.demo()
sparse = wave[::6].copy()
sparse.fps = wave.fps / 6  # Keep the same five-second duration.

print(wave.preview("compare.html", compare=sparse, frame=60))
```

Open `compare.html` and select **RightHand**. At two seconds, the left view shows frame 60 and the right shows frame 10.
Both follow the same clock. Scrub a few frames forward to see the 5 fps hand hold a pose while the 30 fps hand moves.

Try the same comparison before and after [a reversible 6D rotation pipeline](tutorials/pipeline.py).
You can also [overlay timed labels](tutorials/preview.py) or [estimate foot contacts](tutorials/events.py) when you know the ground height.

## Bring your own dataset

An in-house rig only needs to be mapped to SJS once. Start with a representative take,
the capture system's coordinate conventions and the [working adapter example](tutorials/adapter.py).
Run `python tutorials/adapter.py` to see a generated BVH converted, checked and compared with its source.

With [OmniMo MCP](docs/mcp.md#inspect-an-in-house-rig) connected to a coding agent, try this prompt.

> Inspect `studio.bvh` and compare its hierarchy with the shared skeleton. Draft a local adapter
> using the closest existing parser as a reference. Flag ambiguous joints, missing measurements
> and unknown axes or units. Show me the mapping before converting the collection.

MCP supplies the rig details. The coding agent can write the adapter and tests in your project.
Review the mapping and compare a converted clip with the source before processing more takes.
For other file formats, start by implementing a reader that exposes the source rig and motion.

### Inspect a single recording

Load a BVH file on its original rig and export the first 90 frames.

```python
import omnimo as om

walk = om.load("walk.bvh")
print(len(walk), walk.fps, walk.skeleton)

section = walk[:90].copy()
section.preview("excerpt.html")
section.save("excerpt.omni")
section.to_bvh("excerpt.bvh")
```

Native BVH loading keeps the original rig, axes and channel orders. BVH leaves scale and the up axis ambiguous, so verify both before measuring distances or comparing rigs.
Use `.omni` to reopen a clip with its metadata and `.bvh` for other animation tools.

Prefer the terminal? These commands inspect the rig, save a pose and export the full take.

```sh
omnimo inspect walk.bvh --json
omnimo preview walk.bvh --out pose.svg
omnimo export walk.bvh --out full.omni
```

Choose fresh filenames for outputs. Previews embed motion and any labels you include, so keep them as private as the source.

## Use OmniMo with an agent

Point a local MCP client at the installed `omnimo` executable and an existing folder of trusted clips.

```sh
omnimo mcp --root ./motions
```

The client starts the server over standard input and output. By default it can inspect motion, estimate contacts and query the catalog.
Ask it to **list public motion datasets and show which support downloads**.
The `list_public_datasets` tool returns sources and adapter status. Use `catalog` for one dataset's inputs and plan.

Downloads require [a separate opt-in](docs/mcp.md#optional-public-downloads) with `--allow-download 100style` and an explicit confirmed call.
Use `--allow-write` for previews and exports. With two clips in the folder, try a request like this.

> Compare `steps.omni` with `reference.omni` at the same playback time. Highlight foot contacts using a resting ankle height of 0.07 m and save a new HTML viewer.

Use the measured height for your own rig. See [MCP configuration and examples](docs/mcp.md) or the [OmniMo agent skill](skills/omnimo/SKILL.md).

## Project information

OmniMo is in **alpha**. The [Apache 2.0 license](LICENSE) covers the software.
Datasets, body models and pretrained weights are distributed separately by their owners.
Follow the original terms and protect identifying information when sharing converted clips.

[Changelog](CHANGELOG.md) · [Citation](CITATION.cff) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Notices](NOTICE)
