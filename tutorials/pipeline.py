"""Run with core OmniMo. Add --sklearn for the optional scikit-learn example.

Expect two arrays with six channels per joint and near-zero rotation error.
Keep the Batch in its original order for recovery. If you lose its metadata,
transform the source clips again. Position-only features cannot recover twist.
"""

import argparse

import numpy as np
from scipy.spatial.transform import Rotation

from omnimo import MotionClip, MotionMetadata, Skeleton
from omnimo.pipeline.preprocessing import Pipeline, RootMotion, StandardScaler, ToArray


def example():
    skeleton = Skeleton.from_hierarchy([("Base", None, np.zeros(3))])
    poses = Rotation.from_euler("Y", [[45], [60], [75], [90]], degrees=True).as_matrix()
    xyz = np.array([[1, 1, 0], [2, 1, 1], [3, 1, 1], [4, 1, 1]], dtype=np.float32)
    return MotionClip(skeleton, poses[:, None].astype(np.float32), xyz[:, None],
                      30, MotionMetadata("synthetic"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sklearn", action="store_true")
    args = parser.parse_args()
    clip = example()
    train = [clip, clip[:2]]
    # Fit only on training takes. Apply the same fitted steps to held-out clips.
    if args.sklearn:
        from sklearn.base import clone
        from sklearn.pipeline import Pipeline as SkPipeline

        model = clone(SkPipeline([("sixd", ToArray()), ("scale", StandardScaler())]))
        model.fit(train, [0, 1])
        batch = model.transform(train)
    else:
        model = Pipeline([ToArray("sixd"), StandardScaler()])
        batch = model.fit_transform(train)

    print([a.shape for a in batch])
    recovered = model.inverse_transform(batch)[0]
    print("Maximum rotation error", np.max(np.abs(clip.poses - recovered.poses)))
    np.testing.assert_allclose(recovered.poses, clip.poses, atol=1e-6)
    # Body translation uses the previous Y-up heading, in native units per frame.
    # Choose "world" for fixed axes. Heading increments are radians.
    root = RootMotion("body")
    centered = root.fit_transform([clip])
    print(centered.tracks[0].delta)
    np.testing.assert_allclose(root.inverse_transform(centered)[0].positions,
                               clip.positions, atol=1e-6)


if __name__ == "__main__":
    main()

