"""Generate paired clips, captions and WAVs, then build a small OmniMo tree."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.spatial.transform import Rotation

import omnimo as om
from omnimo.core._kinematics import forward_kinematics
from omnimo.datasets.build import GroupBuffer
from omnimo.provenance import build_stamp

FPS, RATE, FRAMES = 30, 16000, 96


def generate(raw):
    """A shared pulse drives an arm and a tone. Low pitch cues left, high cues right."""
    for peak in (60, 90, 75):
        split = "val" if peak == 75 else "train"
        for side, pitch in (("Left", 220), ("Right", 880)):
            name = f"{side}-{peak}"
            clip = om.demo()[:FRAMES].copy()
            rig = clip.skeleton
            pulse = np.sin(np.pi * np.arange(FRAMES) / 24) ** 2
            clip.poses[:] = np.eye(3)

            def turn(joint, axis, angle, clip=clip, rig=rig):
                rotation = Rotation.from_euler(axis, angle[:, None], degrees=True)
                clip.poses[:, rig.joint(joint).index] = rotation.as_matrix()

            # Bend both knees as the arm rises. Counter-rotate the ankles and spine.
            bend = 16 * pulse
            turn("Spine", "x", -0.35 * bend)
            turn("Head", "x", 0.35 * bend)
            for arm, sign in (("Left", 1), ("Right", -1)):
                angle = sign * (75 - (arm == side) * peak * pulse)
                turn(arm + "UpperArm", "z", angle)
                turn(arm + "UpperLeg", "x", -bend)
                turn(arm + "LowerLeg", "x", 2 * bend)
                turn(arm + "Foot", "x", -bend)
                for finger in ("Index", "Middle", "Ring", "Little"):
                    turn(arm + finger + "Proximal", "z", sign * 1.5 * bend)
            offsets = np.tile(rig.offsets(), (FRAMES, 1, 1))
            leg = sum(-rig.joint("Left" + joint).offset[1] for joint in ("LowerLeg", "Foot"))
            offsets[:, 0, 1] = 0.96 - leg * (1 - np.cos(np.deg2rad(bend)))
            clip.positions, _ = forward_kinematics(clip.poses, offsets, rig.parent_indices())
            clip.save(raw / f"{name}.omni")

            t = np.arange(round(FRAMES * RATE / FPS)) / RATE
            envelope = (peak / 90) * np.sin(np.pi * t * FPS / 24) ** 2
            tone = 12000 * envelope * np.sin(2 * np.pi * pitch * t)
            wavfile.write(raw / f"{name}.wav", RATE, tone.astype(np.int16))
            yield name, split, f"bend knees and raise the {side.lower()} arm"


def prepare(root):
    root.mkdir(parents=True, exist_ok=False)
    raw = root / "raw"
    raw.mkdir()
    rows = list(generate(raw))

    # Each take has its own clock. Only the packed motion array uses group offsets.
    buffer = GroupBuffer(total_frames=len(rows) * FRAMES, fps=FPS)
    takes = []
    for name, split, caption in rows:
        clip = om.load(raw / f"{name}.omni")
        start, stop = buffer.append(clip)
        takes.append({
            "sequence_id": name, "split": split, "caption": caption,
            "frame_start": start, "frame_end": stop,
            "modalities": {"audio": {"path": f"{name}.wav"}},
        })

    stamp = build_stamp()
    config = {"name": "arm_demo", "version": "1", "__stamp__": stamp}
    buffer.write(root / "arms", meta={"takes": takes}, config=config)
    summary = {
        "dataset": config["name"], "version": config["version"], "built_by": stamp,
        "totals": {"takes": len(takes), "frames": buffer.cursor, "groups": 1},
    }
    (root / "dataset.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Prepared {len(takes)} takes in {root} at {FPS} fps.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="New output folder")
    prepare(parser.parse_args().root)
