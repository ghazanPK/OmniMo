# From a generated clip to windows

Use Python 3.12 with the local wheel. Run the examples from the unpacked source
distribution in a writable folder. Use fresh output paths each time.

## Offline 100STYLE exercise

```sh
python tutorials/style_fixture.py
omnimo datasets info 100style
omnimo datasets validate 100style --raw "synthetic raw"
omnimo datasets build 100style --raw "synthetic raw" --styles Zombie --workers 1 --out "demo tree"
omnimo datasets inspect "demo tree"
python tutorials/windows.py "demo tree"
```

The fixture generates a 23-joint rig and 150 frames at 60 fps. Trimming
and resampling leave 72 frames at 30 fps. Expect one partial style,
one take and two 64-frame windows with stride eight. The style folder
contains meta.json and motion.npz. The parent contains dataset.json.

```python
from omnimo import load_dataset
ds = load_dataset("demo tree")
print(ds.summary["partial"], ds.summary["totals"])
windows = ds.windows(window=64, stride=8)
if not len(windows):
    raise ValueError("Check frame cuts or choose shorter windows.")
take, start, stop = windows[0]
print(take.rotations[start:stop].shape, take.root[start:stop].shape)
```

Expect (64, 52, 6) rotations and (64, 3) root translations. The 52 SJS
slots include rest defaults for unmapped joints. Keep availability and
cut metadata with the arrays. Do not assume observed fingers or invent a split.
For generated train and test takes run `python tutorials/splits.py`. It skips
a masked interval, fits statistics on train only and checks NumPy against
the optional Torch adapter with `--torch`.

## Local 100STYLE files

Consult [Ian Mason's project](https://www.ianxmason.com/100style/) and
[Zenodo record 8127870](https://zenodo.org/records/8127870). Follow the
publisher's usage and citation instructions. The intended raw archive is
100STYLE.zip, about 1.5 GB. Skip the larger labeled download. Even a single
style may require the whole raw archive and additional space for extraction.
The offline plan lists the fixed Zenodo URL, estimated size, checksum and
destination. The second command makes a real request. Run it only if you
want the data and have reviewed the terms. Use a new destination outside
your source checkout.

```sh
omnimo datasets fetch 100style --dest ./data/100STYLE --dry-run --extract
```

Optional transfer and extraction

```sh
omnimo datasets fetch 100style --dest ./data/100STYLE --extract
```

Omit `--extract` to keep only the archive. The downloader uses HTTPS and
checks the publisher's MD5 for accidental corruption before extraction.
It refuses redirects and caps the archive at 1.7 GB and extracted files at
12 GB. It retains both when extracting. Only BVH files and Frame_Cuts.csv
are copied. The live transfer and full archive layout remain untested.
If interrupted, reuse the same destination with `--resume` to continue the
hidden partial file. If a range is refused or the checksum fails, check the
publisher record before trying a fresh destination. Never reuse unrelated partial files.

Use the returned `raw_root` in place of `RAW` after checking `cuts_present`.
For manual downloads use your own extracted folder.

```sh
omnimo datasets validate 100style --raw RAW
omnimo datasets build 100style --raw RAW --styles Zombie --workers 1 --out ./demo/100style
omnimo datasets inspect ./demo/100style
```

Point `--raw` at the inner directory
containing Frame_Cuts.csv and style folders. On Windows use
`--raw ".\data\100STYLE\100STYLE"`. Obtain missing cuts from the author's
page for the same revision. A cut must have a valid start and exclusive stop.
Check spelling and suffixes if a selection is empty. The complete inventory
target is 100 styles and 810 takes. Only the synthetic path was exercised.

## BEAT2 English setup

Obtain the [BEAT2 English release](https://huggingface.co/datasets/haiyangliu0/BEAT2/tree/main),
[BEAT v1 English](https://huggingface.co/datasets/haiyangliu0/BEAT/tree/main/beat_english_v0.2.1)
and [neutral SMPL-X model](https://smpl-x.is.tue.mpg.de/) separately.
Read the applicable terms yourself. Keep the model out of the package.

```text
data/
  Beat2/beat_english_v2.0.0/
    smplxflame_30/<stem>.npz
    wave16k/<stem>.wav
    textgrid/<stem>.TextGrid
    sem/<stem>.txt
    train_test_split.csv
  beat_english_v0.2.1/<speaker_id>/<stem>.csv
  smplx/SMPLX_NEUTRAL_2020.npz
```

```sh
omnimo datasets validate beat2 --raw ./data/Beat2/beat_english_v2.0.0 --beat-v1 ./data/beat_english_v0.2.1 --model ./data/smplx/SMPLX_NEUTRAL_2020.npz
omnimo datasets build beat2 --raw ./data/Beat2/beat_english_v2.0.0 --beat-v1 ./data/beat_english_v0.2.1 --model ./data/smplx/SMPLX_NEUTRAL_2020.npz --speakers 1 --out ./demo/beat2
```

Missing labels require a matching v1 CSV per stem. Check the numeric speaker
folder. The underlying parser can work with fewer modalities. The CLI checks
the complete research layout, including audio, TextGrid, semantics and
one split per take. Verify 16 kHz WAV headers, duration and padding, semantic
bounds, word and phone tiers and alignment separately. A matching filename
does not establish model identity. Numeric arrays are required by default.

```python
from omnimo import load_dataset
ds = load_dataset("./demo/beat2", raw_root="./data/Beat2")
print(ds.check_audio())
for take in ds:
    print(len(take.words), len(take.entry.get("phones") or []), take.split)
```

Audio paths are relative to the parent of the builder input. Check found and
missing counts. Expect 25 speakers and 1,620 takes before filtering for a
complete release. One speaker is a subset. The 2.2.0-english recipe and
2.2.1-english output suffix are distinct. Equivalence remains unverified.
Screening checks speaker names against local records. No external speaker
map or per-record exception list ships. Check exclusions before comparing
results. Only generated inputs were used in validation.

## Add a parser

Run `python tutorials/adapter.py` to generate a right-handed Y-up rig in
centimetres at 60 fps. The example rejects a missing wrist, reports
unmapped joints, converts to a floor-referenced world root in metres,
saves and restores a clip and writes a comparison. Inspect the mapping
before changing conventions. Rest defaults are unavailable measurements.
Registration lasts for the current Python process. For a permanent adapter,
add a parser and local catalog entry, record its source format and version,
and test clocks, root policy, availability, bad files and round trips.
Review any download capability separately.
