# Train on one full-body skeleton

Run these commands from the repository or unpacked source distribution with Python 3.12.
The models run on CPU. PyTorch is optional for OmniMo and required for the three training scripts.
Use [100STYLE](#100style), [HumanML3D with AMASS](#humanml3d) or [BEAT](#beat)
if you already have the data. The same scripts also run on a small generated tree.

## Try synthetic data

```sh
python -m pip install ".[torch]"
python tutorials/training/prepare.py .local/arm-demo
python tutorials/training/motion_vae.py .local/arm-demo
python tutorials/training/text_to_motion.py .local/arm-demo
python tutorials/training/audio_to_motion.py .local/arm-demo
```

Prepare a fresh directory once. Run the models in any order. For a quick check,
append `--epochs 1 --max-batches 2` to any training command. This limits both passes.
Omit the batch limit to evaluate the full validation split. Each script prints the window counts,
input and target shapes, and average training and validation losses. It leaves no checkpoint.

## Follow one example through the loader

[prepare.py](../tutorials/training/prepare.py) generates six 96-frame clips at 30 fps.
Each bends the knees, lowers the hips, flexes the fingers and raises one arm
every 24 frames. A low tone cues the left arm and a high tone
cues the right. The volume follows the lift. Four takes use 60° or 90° lifts for
training. Two use 75° lifts for validation. This checks that data flows through
the model. It cannot measure performance on human recordings.

The script reopens each clip with `om.load`, packs 6D local rotations and root
positions with `GroupBuffer`, and stores the caption and relative WAV path on
each take. The processed tree contains `dataset.json`, `arms/meta.json` and
`arms/motion.npz`. Generated source clips and WAVs stay under `raw/`.

```python
import omnimo as om
from torch.utils.data import DataLoader

train = om.load_dataset(".local/arm-demo", split="train")
windows = train.to_torch(window=24, stride=24)
batch = next(iter(DataLoader(windows, batch_size=8)))
print(batch["rotations"].shape)  # [8, 24, 52, 6]
print(batch["root"].shape)       # [8, 24, 3]
take, start, stop = windows.index[0]
print(take.id, start, stop, take.entry["caption"])
```

[Pairs](../tutorials/training/common.py) checks the [SJS joint order and hierarchy](../omnimo/sjs/unity_humanoid.yaml)
and packs the same **315 features** for every dataset.

| Python slice | Per-frame target |
| --- | --- |
| `y[..., :132]` | 22 body joints × 6 local rotation values |
| `y[..., 132:312]` | 30 finger joints × 6 local rotation values |
| `y[..., 312:]` | Root XYZ in metres relative to the first frame of this window |

The stored root remains unchanged. Save the first position if you need to restore the trajectory.
OmniMo excludes `need_cut` intervals and keeps windows inside each take.
The default 24-frame stride yields 16 training and eight validation windows on the demo.
Use `--frames` to change both length and stride.

## Use local recordings

Install with `python -m pip install ".[torch]"` once. Supply local copies you have permission
to use and substitute your paths below. The examples never download data. Choose fresh output
directories separate from the raw inputs. If you have compatible processed trees already,
skip the build commands. Check exclusions and coverage with `omnimo datasets inspect TREE`.

### 100STYLE

Point `--raw` at the folder containing `Frame_Cuts.csv` and style directories.
The [100STYLE workflow](workflows.md#local-100style-files) covers archive access and cuts.

```sh
omnimo datasets build 100style --raw data/100STYLE --styles Akimbo Zombie --out .local/styles
python tutorials/training/motion_vae.py .local/styles --train-groups Akimbo --val-groups Zombie
```

These two styles are an example holdout. Choose disjoint groups present in your build.
Each flag accepts several names. The VAE sees the same 315 columns, with the 180 missing
finger values zeroed and excluded from reconstruction loss. It scores 132 body values
and three root coordinates per frame. A style holdout does not establish subject independence.

### HumanML3D

Use [HumanML3D](https://github.com/EricGuo5513/HumanML3D) annotations with matching
[AMASS](https://amass.is.tue.mpg.de/) SMPL-X stage II files and the separate
[neutral SMPL-X model](https://smpl-x.is.tue.mpg.de/). These examples expect
`data/AMASS/<collection>/.../*_stageii.npz`, `data/labels/index.csv` and
`data/labels/HumanML3D/` containing `texts/`, `train.txt`, `val.txt` and `test.txt`.
The model loader expects numeric arrays. See the [model setup notes](workflows.md#beat2-english-setup).

```sh
omnimo datasets build amass --raw data/AMASS --model data/models/SMPLX_NEUTRAL_2020.npz --out .local/amass
omnimo datasets build humanml3d --raw data/labels --amass-tree .local/amass --out .local/captions
python tutorials/training/text_to_motion.py .local/amass --humanml3d .local/captions
```

The overlay contains references to motion. The loader verifies the AMASS metadata fingerprint
and 30 fps clock, matches collection and sequence ID, and uses the builder's take-local
caption intervals. Each caption gets complete windows starting at its own span, with cuts
removed. The loader keeps the published train and validation labels, reserves test frames,
and drops training captions that overlap held-out frames. Only training captions define the
vocabulary. Inspect skipped mirrors, unmatched takes and short spans before drawing conclusions.
Precomputed HumanML3D feature vectors cannot substitute for the AMASS tree here.
The AMASS parser maps the lower trunk onto `Chest` and `UpperChest`. The separate
`Spine` slot has no direct mapping, so the example scores 309 of 315 features.

### BEAT

Use [BEAT English v0.2.1](https://huggingface.co/datasets/haiyangliu0/BEAT).
Under each speaker directory supply matching BVH, WAV, JSON, TextGrid, CSV and TXT files.

```sh
omnimo datasets build beat --raw data/beat_english_v0.2.1 --speakers 1 2 --out .local/beat
python tutorials/training/audio_to_motion.py .local/beat --raw-root data --train-groups 1 --val-groups 2
```

The example trains on one speaker and validates on another. Choose IDs from your own release.
Pass the **parent** of the English directory as `--raw-root` because BEAT stores relative
paths such as `beat_english_v0.2.1/1/<stem>.wav`. Keep the raw audio available.
The example expects aligned mono PCM16 WAV files. It rounds each frame boundary using the
actual sample rate and motion fps, and skips uncovered tails. Check clock offsets and drift
independently. Replace the two frequency bands with your own speech features as needed.

## Replace the model

Each script defines `Model(inputs, outputs, frames)`. The shared loop passes
the input width, motion width and window length. Here `B` is the batch size.

| Script | Input batch | Output and objective |
| --- | --- | --- |
| [motion_vae.py](../tutorials/training/motion_vae.py) | Motion `[B, 24, 315]` | Reconstruction `[B, 24, 315]`, latent mean and log variance. Masked MSE plus 0.01 times mean KL divergence to a unit Gaussian. Validation decodes the mean. |
| [text_to_motion.py](../tutorials/training/text_to_motion.py) | Word frequencies `[B, vocabulary size + 1]` including one unknown slot | Motion `[B, 24, 315]` with MSE. |
| [audio_to_motion.py](../tutorials/training/audio_to_motion.py) | Band magnitudes `[B, 24, 2]` | Motion `[B, 24, 315]` with MSE. Each frame uses the same network. |

For example, give the audio model temporal context by replacing only its
`Model` class with a one-layer GRU. Leave the existing imports and `run` call in place.

```python
class Model(nn.Module):
    def __init__(self, inputs, outputs, frames):
        super().__init__()
        self.gru = nn.GRU(inputs, 32, batch_first=True)
        self.head = nn.Linear(32, outputs)

    def forward(self, x):
        sequence, _ = self.gru(x)
        return self.head(sequence)
```

For a different loss, pass `objective=your_loss` to `run`. It receives
`(model, x, target, valid)` and returns a scalar tensor. The VAE shows this pattern.
Predictions are unconstrained 6D features. Convert them to valid rotations
before using them for forward kinematics or playback.

Check repeated captures, coordinate conventions and observation coverage before combining sources.
Fit any [normalization](../tutorials/splits.py) on the training split only. The examples use
the builder mappings for BEAT and AMASS. Adapt the feature mask if a particular release
contains fitted or missing joints that you want to exclude.

## Animate a prediction

With the [original Mira model](reference.md#animate-mira) on disk, add both flags to
any of the three training commands, including the dataset-specific examples.

```sh
python tutorials/training/motion_vae.py .local/arm-demo --mira avatars/mira/mira.glb --out .local/vae.glb
python tutorials/training/text_to_motion.py .local/arm-demo --mira avatars/mira/mira.glb --out .local/text.glb
python tutorials/training/audio_to_motion.py .local/arm-demo --mira avatars/mira/mira.glb --out .local/audio.glb
```

The examples initialize their output layer from the first training window's mean pose.
After training, `predict_clip` runs the first validation input through the model in
evaluation mode. It uses the VAE's latent mean, converts predicted 6D features to
rotations, leaves unmapped joints at rest and anchors the predicted trajectory at
the first frame. The GLB contains that prediction and Mira's mesh. A 24-frame
prediction at 30 fps lasts 0.8 seconds. Expect rough motion from these small models.
Use a fresh destination for each run and respect the motion's sharing terms.
