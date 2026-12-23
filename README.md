<h1 align="center">
  <img src="docs/omnimo.svg" alt="OmniMo — Motion capture for Python. A skeleton waves as a marker follows the speed of its right hand." width="100%">
</h1>

<p align="center">
  <a href="#try-the-wave">Quick start</a> ·
  <a href="#compare-two-clips">Compare clips</a> ·
  <a href="#supported-public-datasets">Public datasets</a> ·
  <a href="#train-a-small-model">Training examples</a> ·
  <a href="docs/mcp.md">MCP for agents</a> ·
  <a href="docs/reference.md">Reference</a>
</p>

**OmniMo** is a Python toolkit for inspecting, processing and comparing human motion.
Trace a wrist through a wave, check when a foot leaves the ground, or turn a collection of recordings into training windows.

## Try the wave

Clone this repository, then run these commands from its root with **Python 3.12**.

```sh
python -m pip install .
omnimo demo --open
```

Pick **RightHand** and leave **Trail** on. Scrub through the five-second wave, then play it at 0.25×.
Watch the speed curve dip each time the hand changes direction. The animation above uses the same motion.

The demo generates all 150 frames locally. The viewer is a standalone HTML file that works offline without a GPU or plotting library.
On a headless machine, run `omnimo demo` and open the printed path in a browser later.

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

## Bring your own motion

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

## From recordings to training windows

Try the [100STYLE walkthrough](docs/workflows.md#offline-100style-exercise) without downloading a dataset.
Run these commands once from the repository root to generate a synthetic take, build a motion tree and read the first window.

```sh
python tutorials/style_fixture.py
omnimo datasets build 100style --raw "synthetic raw" --styles Zombie --out "demo tree"
python tutorials/windows.py "demo tree"
```

The 72 usable frames give you two 64-frame windows at stride 8.
Each window has rotations shaped `(64, 52, 6)` and root translations shaped `(64, 3)`.
Some joint slots hold rest defaults, so keep the availability masks with your arrays.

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

Start with six generated arm motions, each paired with a caption and a WAV file.
Build the dataset once, then run any example on CPU. No recordings or pretrained weights are needed.

```sh
python -m pip install ".[torch]"
python tutorials/training/prepare.py .local/arm-demo
python tutorials/training/motion_vae.py .local/arm-demo
python tutorials/training/text_to_motion.py .local/arm-demo
python tutorials/training/audio_to_motion.py .local/arm-demo
```

| Example | Input | Model to replace |
| --- | --- | --- |
| [Motion-to-motion VAE](tutorials/training/motion_vae.py) | 24 frames of arm rotations | Linear encoder, eight latent values and a linear decoder |
| [Text-to-motion](tutorials/training/text_to_motion.py) | “Raise the left arm” | Bag of words and a two-layer network |
| [Audio-to-motion](tutorials/training/audio_to_motion.py) | Two frequency bands per frame | Two layers shared across time |

All three predict the same 24-frame motion window. Replace `Model` in one file and keep the
[data loader and training loop](tutorials/training/common.py). The [training guide](docs/training.md)
explains tensor shapes, validation and how to use your own processed tree.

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
