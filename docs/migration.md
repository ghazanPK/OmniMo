# PyMO workflow guide

Use the local wheel and generated files from [the walkthrough](workflows.md).
These examples check behavior on synthetic inputs. Expect different object
types, feature conventions and contact definitions.

| Workflow | OmniMo example | Regression evidence and expected result | Limit |
|---|---|---|---|
| Read, slice, edit, write | `c = om.load("walk.bvh")`, `c[:20].copy().to_bvh("first.bvh")` | test_native_bvh.py checks channel order, timing, edits and end sites | Single root, unique names and line-oriented declarations. Sparse channels reject impossible edits |
| Inspect hierarchy | `[(j.name,j.parent.name if j.parent else None) for j in c.skeleton.joint_list]` | test_skeleton.py checks parents and ordering | No automatic scale or handedness inference |
| Parameterize and compute positions | `c.to_rotations("axis_angle")`, `c.positions`, `c.to_dataframe()` | test_clip_and_pipeline.py checks representation decoding and FK | Positions lose twist. Quaternions use x,y,z,w. 6D uses the first two columns |
| Root-centric positions, heading and translation deltas | `python tutorials/pipeline.py` | test_native_bvh.py and test_release.py check recovered coordinates and trajectories | Keep initial origin, facing, timing and batch state. Body deltas assume Y up |
| Select joints, remove constants, flatten and normalize lists | `Pipeline([ToArray(), SelectFeatures([0,1]), Flatten(), RemoveConstants(), StandardScaler()])` | test_release.py checks ragged inverse and fit equivalence | Import from omnimo.pipeline.preprocessing. Changing a fitted constant raises |
| NumPy and scikit-learn | `python tutorials/pipeline.py --sklearn` | Fitted 6D arrays return the original poses within 1e-6 | Keep the Batch and fitted transform. Fit on training clips only |
| Downsample | `FpsResampler(target_fps=30).transform([c])` from omnimo.pipeline.transforms | test_pipeline.py checks clocks and frame counts | Discarded samples cannot be restored |
| Draw 2D and 3D frames | `c.preview("pose.svg", plane="xy")` or use plane="3d" | test_viewer.py checks labels, escaping and poses | SVG is static |
| Notebook playback, trails and overlays | `omnimo.viewer.notebook(c)` after importing the module, or `python tutorials/preview.py` | test_viewer.py checks interactive markup and paired playback | Needs scripts enabled for the interactive view. Clips align by elapsed time |
| Foot contacts, dense signals and plots | `python tutorials/events.py` | test_events.py checks a plant at frames 0–2, step, slide and unavailable evidence | Set measured ground and thresholds in the same units as positions. Speed is per second. Use min_frames to reject short runs |
| Folders to windows | `python tutorials/splits.py` | test_windows.py checks boundaries and cut exclusions | Use declared splits only |

For native rigs, inspect channels first. For a known dataset use
`canonical, source = parser.parse_with_source(path)` and inspect
`canonical.metadata.tags["unmapped_joints"]`. Position and rotation arrays
are distinct. Keep them consistent when editing motion. Exporting SJS as
BVH reflects X by default. Native clips retain their source basis.
