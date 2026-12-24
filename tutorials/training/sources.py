"""Read processed trees. Training never downloads or rebuilds a corpus."""
import json
import wave
from collections import defaultdict

import omnimo as om
from omnimo.datasets.builders._overlay import validate_amass_tree


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def caption_splits(root, overlay, frames):
    """Present each timed caption as a view of its original AMASS frames."""
    summary = read_json(overlay / "dataset.json")
    if summary.get("dataset") != "humanml3d" or summary.get("motion") != validate_amass_tree(root):
        raise ValueError("Rebuild the HumanML3D overlay against this exact AMASS tree.")
    names = list(summary["groups"])
    splits = {s: om.load_dataset(root, groups=names) for s in ("train", "val")}
    dropped = 0
    for name in names:
        meta = read_json(overlay / name / "meta.json")
        if (meta["dataset"] != "humanml3d" or meta["group"] != name
                or meta["motion"]["group"] != name or meta["motion"]["fps"] != 30):
            raise ValueError("HumanML3D group or clock mismatch.")
        records = meta["records"]
        # Reserve test frames first, then validation. Two crops can share a source take.
        reserved = defaultdict(list)
        for record in records:
            if record["split"] in ("test", "val"):
                reserved[record["sequence_id"]].append(
                    (record["split"], record["frame_start"], record["frame_end"])
                )
        for split, dataset in splits.items():
            group = dataset.group(name)
            source = {take.id: take for take in group.takes}
            views = []
            for record in records:
                if record["split"] != split:
                    continue
                take = source[record["sequence_id"]]
                for i, caption in enumerate(record["captions"]):
                    a, b = caption["frame_start"], caption["frame_end"]
                    if not 0 <= record["frame_start"] <= a < b <= record["frame_end"] <= take.num_frames:
                        raise ValueError(f"Invalid caption interval for {take.id}.")
                    if any(other != split and a < end and start < b
                           for other, start, end in reserved[take.id]):
                        dropped += 1
                        continue
                    # Caption times are already take-local at 30 fps. Add the group
                    # offset only when constructing the view. Keep cuts out of it.
                    for lo, hi in take.segments():
                        start, stop = max(a, lo), min(b, hi)
                        if stop - start < frames:
                            continue
                        entry = {
                            "sequence_id": f"{record['hml3d_id']}:{i}:{start}",
                            "source_take": take.id, "caption": caption["text"], "split": split,
                            "frame_start": take.frame_start + start,
                            "frame_end": take.frame_start + stop,
                        }
                        views.append(om.Take(group, len(views), entry))
            group.takes = views  # This split's in-memory index only. Arrays stay mapped.
    print(f"Skipped {dropped} captions crossing held-out frames.")
    return splits["train"], splits["val"]


def restrict_to_wav(dataset):
    """Exclude uncovered BEAT tails before indexing, preserving existing cuts."""
    for take in dataset.takes:
        path = take.audio
        if path is None or not path.is_file():
            raise ValueError(f"Missing WAV for {take.id}. Pass the BEAT folder's parent as --raw-root.")
        with wave.open(str(path), "rb") as wav:
            rate, n = wav.getframerate(), wav.getnframes()
        stop = min(take.num_frames, int(n * take.fps / rate))
        if stop < take.num_frames and round((stop + 1) * rate / take.fps) <= n:
            stop += 1
        if stop < take.num_frames:
            take.entry["mask"] = {"need_cut": [*take.need_cut, (stop, take.num_frames)]}


def load_splits(args, corpus):
    name = read_json(args.root / "dataset.json")["dataset"]
    if name not in (corpus, "arm_demo"):
        raise ValueError(f"Expected {corpus} or the generated demo, got {name}.")
    if name == "amass":
        if not args.humanml3d:
            raise ValueError("Pass --humanml3d with the processed caption overlay.")
        return caption_splits(args.root, args.humanml3d, args.frames)
    if getattr(args, "humanml3d", None):
        raise ValueError("Pass the matching processed AMASS tree as the first argument.")
    raw = getattr(args, "raw_root", None)
    if name == "arm_demo":
        if getattr(args, "train_groups", None) or getattr(args, "val_groups", None):
            raise ValueError("The demo already has train and val splits.")
        return tuple(om.load_dataset(args.root, split=s, raw_root=raw or args.root / "raw")
                     for s in ("train", "val"))

    train, val = args.train_groups, args.val_groups
    if not train or not val or set(train) & set(val):
        raise ValueError("Choose separate --train-groups and --val-groups (styles or speakers).")
    datasets = [om.load_dataset(args.root, groups=groups, raw_root=raw) for groups in (train, val)]
    if name == "beat":
        if raw is None:
            raise ValueError("Pass the BEAT English folder's parent as --raw-root.")
        for ds in datasets:
            restrict_to_wav(ds)
    return datasets
