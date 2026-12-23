# Train on motion windows

Run these commands from the repository or unpacked source distribution with Python 3.12.
The models run on CPU. PyTorch is optional for OmniMo and required for the three training scripts.

```sh
python -m pip install ".[torch]"
python tutorials/training/prepare.py .local/arm-demo
python tutorials/training/motion_vae.py .local/arm-demo
python tutorials/training/text_to_motion.py .local/arm-demo
python tutorials/training/audio_to_motion.py .local/arm-demo
```

Prepare a fresh directory once. Run the models in any order. For a quick check,
append `--epochs 1` to any training command. Each script prints the window counts,
input and target shapes, and average training and validation losses. It leaves no checkpoint.

## Follow one example through the loader

[prepare.py](../tutorials/training/prepare.py) generates six 96-frame clips at 30 fps.
Each raises one arm every 24 frames. A low tone cues the left arm and a high tone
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

[Pairs](../tutorials/training/common.py) selects the left and right upper arms by
name and flattens their rotations to 12 values per frame. Root translation stays
out of the loss. OmniMo keeps windows inside each take and excludes `need_cut`
intervals. The default stride yields 16 training and eight validation windows.

## Replace the model

Each script defines `Model(inputs, outputs, frames)`. The shared loop passes
the input width, motion width and window length. Here `B` is the batch size.

| Script | Input batch | Output and objective |
| --- | --- | --- |
| [motion_vae.py](../tutorials/training/motion_vae.py) | Motion `[B, 24, 12]` | Reconstruction `[B, 24, 12]`, latent mean and log variance. MSE plus 0.01 times mean KL divergence to a unit Gaussian. Validation decodes the mean. |
| [text_to_motion.py](../tutorials/training/text_to_motion.py) | Word frequencies `[B, 6]` including one unknown slot | Motion `[B, 24, 12]` with MSE. Only training captions define the vocabulary. |
| [audio_to_motion.py](../tutorials/training/audio_to_motion.py) | Band magnitudes `[B, 24, 2]` | Motion `[B, 24, 12]` with MSE. Each frame uses the same network. |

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
`(model, x, target)` and returns a scalar tensor. The VAE shows this pattern.
Predictions are unconstrained 6D features. Convert them to valid rotations
before using them for forward kinematics or playback.

## Switch to your own recordings

1. [Build a processed tree](workflows.md) and pass its directory instead of
   `.local/arm-demo`. Skip the synthetic generator. The examples expect
   declared `train` and `val` splits and one motion rate. Adjust the split
   names in `common.py` if needed. Split by recording or subject before
   windowing, keep repeated captures together and reserve test data for final evaluation.
2. Change `JOINTS` in `common.py` to your verified observed joints. Check
   consistent coordinate conventions and availability across takes. Mask
   unavailable targets if coverage varies. Rest defaults can look like valid
   rotations. Fit any [normalization](../tutorials/splits.py) on training takes only.
3. **Motion** needs only the processed tree. **Text** expects one
   `take.entry["caption"]` string that describes every window in the take.
   For timed labels, replace `Caption.__call__` and the vocabulary reader
   with a join using group, take and the take-local interval `[start, stop)`.
   HumanML3D overlays require a separate compatible AMASS join.
4. **Audio** reads `take.audio` from `modalities.audio.path`. Pass
   `--raw-root PATH` to resolve those relative paths against your trusted audio folder.
   Use one aligned mono PCM16 WAV per take with sample zero at motion frame zero.
   The example rounds both window boundaries using the actual WAV rate and motion
   fps, so 16 kHz audio stays aligned at 30 fps. Correct offsets and drift before
   using other corpora. Replace the two bands with your own audio encoder for speech.
