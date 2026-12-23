# Check local dataset layouts

Use the exact input directory from the publisher's extracted files. Run this offline
before converting. Inspect `required` for case-sensitive paths relative to that
directory. A slash marks each folder level, `*` matches within one level and
`**` spans zero or more directories. File entries take one BVH path instead.

```python
from omnimo.catalog import CATALOG, public_datasets, validate

for row in public_datasets():  # Or filter by "motion" or "overlay".
    print(row["name"], row["id"], row["source"], row["fetch"])

for key, entry in CATALOG.items():
    print(key, entry["type"], entry["required"], entry["auxiliary"], entry["limitations"])

report = validate("100style", "./data/100STYLE/100STYLE", styles=["Zombie"])
print(report["ok"], report["counts"], report["errors"])
```

The catalog lists 17 motion layouts, three annotation overlays and two file-only
checks. See the [installed drivers and input patterns](support.md).
`public_datasets()` excludes the two file parsers. A true `fetch` means
OmniMo supports an [optional download](workflows.md#local-100style-files).
Listing and validation are offline. [MCP](mcp.md#optional-public-downloads)
requires separate permission to transfer an archive.
Consult each entry's source for access and usage terms. All inputs stay local.
Use a trusted, stationary directory without links or junctions.

**What success means.** Every listed pattern has at least one nonempty regular
file or matching directory. BVH checks inspect the first 256 KiB for a hierarchy,
a frame count and a positive frame interval. BEAT, Bandai and ZEGGS check paired
stems. Other probes may only establish presence. No probe certifies a release,
full coverage, archive integrity, model contents, numeric arrays, annotations,
alignment or rights. Null versions indicate unverified revisions. No units,
handedness, ground or train/test assignments are inferred.

## 100STYLE

Use the raw [archive](https://zenodo.org/records/8127870) and
[author's page](https://www.ianxmason.com/100style/) for the cuts.
Select the inner folder containing both `Frame_Cuts.csv` and
`<style>/<style>_<suffix>.bvh`. AppleDouble files and `__MACOSX` are ignored.
The expected inventory is 100 styles and 810 takes. A smaller layout can pass.
The styles option checks availability while the counts cover the whole root.
Check cut ranges separately.

## BEAT2 English

Obtain [BEAT2](https://huggingface.co/datasets/haiyangliu0/BEAT2/tree/main),
[BEAT v1 labels](https://huggingface.co/datasets/haiyangliu0/BEAT/tree/main/beat_english_v0.2.1)
and the [neutral model](https://smpl-x.is.tue.mpg.de/) separately under their terms.

```python
report = validate(
    "beat2", "./data/Beat2/beat_english_v2.0.0",
    beat_v1="./data/beat_english_v0.2.1",
    model="./data/smplx/SMPLX_NEUTRAL_2020.npz",
)
print(report)
```

Under the v2 root supply `smplxflame_30/<stem>.npz`, `wave16k/<stem>.wav`,
`textgrid/<stem>.TextGrid`, `sem/<stem>.txt` and `train_test_split.csv`.
This research layout requires all four modalities. Each motion stem needs one
split assignment and a v1 emotion file at `<speaker_id>/<stem>.csv` under
the separate v1 root. The speaker ID precedes the first underscore.
The model argument overrides `OMNIMO_SMPLX_MODEL`. Only the filename and
nonempty file are checked. WAV headers must report 16 kHz PCM and positive
length. Verify duration, tiers, timing and model identity separately.
The inventory target is 25 speakers and 1,620 raw takes.

## Other dependencies

CMU requires a local per-take timing table. No universal rate is assumed.
Overlays require an explicit `amass_tree` containing `dataset.json`.
Check motion version, clocks, exclusions and join coverage before using labels.
FineMotion also takes an explicit `index` path to the sibling `index.csv`.
The validator never searches parent directories for missing inputs.

