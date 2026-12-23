# Local adapter catalog

Each pattern starts at the supplied raw folder. File parsers take a path.
Only 100STYLE offers an optional archive download.
A layout check cannot establish usage rights,
release identity, complete content or scientific comparability.

| Input | Parser or layer | Recipe | Required below raw | Additional inputs | Evidence | Limits |
|---|---|---|---|---|---|---|
| [100style](https://www.ianxmason.com/100style/) | Style100Parser | 1.1.0 | `Frame_Cuts.csv`<br>`*/*.bvh` | — | synthetic | synthetic subset. Style prefix required. Cuts and inventory need separate checks. |
| [amass](https://amass.is.tue.mpg.de/) | AmassParser | 1.2.0 | `*/**/*_stageii.npz` | `--model` SMPLX_NEUTRAL_2020.npz | unverified | experimental, unverified. Collection coverage and MOYO splits unchecked. |
| [audio2photoreal](https://github.com/facebookresearch/audio2photoreal) | Audio2PhotorealParser | 1.2.0 | `*/*_body_pose.npy`<br>`*/*.wav` | `--rigs` rigs/ | unverified | experimental, unverified. Expressions, rig cache and Torch unchecked. |
| [babel](https://babel.is.tue.mpg.de/data.html) | overlay | 1.0.0 | `babel_v1.0_release/train.json`<br>`babel_v1.0_release/val.json`<br>`babel_v1.0_release/test.json`<br>`babel_v1.0_release/extra_train.json`<br>`babel_v1.0_release/extra_val.json` | `--amass-tree` dataset.json | synthetic checks | local annotation driver, check join coverage. Withheld labels and joins unchecked. |
| [bandai](https://github.com/BandaiNamcoResearchInc/Bandai-Namco-Research-Motiondataset) | BandaiParser | 1.2.0 | `*/data/*.bvh`<br>`*/data/*.json` | — | synthetic checks | experimental, unverified. Two releases required. Vocabulary unchecked. |
| [beat](https://huggingface.co/datasets/haiyangliu0/BEAT) | BEATParser | 0.4.0-english | `*/*.bvh`<br>`*/*.wav`<br>`*/*.json`<br>`*/*.TextGrid`<br>`*/*.csv`<br>`*/*.txt` | — | unverified | experimental, unverified. Only the listed layout is checked. |
| [beat2](https://huggingface.co/datasets/haiyangliu0/BEAT2/tree/main) | BEAT2Parser | 2.2.0-english | `smplxflame_30/*.npz`<br>`wave16k/*.wav`<br>`textgrid/*.TextGrid`<br>`sem/*.txt`<br>`train_test_split.csv` | `--model` SMPLX_NEUTRAL_2020.npz<br>`--beat-v1` <speaker_id>/<stem>.csv | synthetic | experimental, unverified. Model name only. Timing and alignment unchecked. |
| beat_genea | BEATGeneaParser | — | `*.bvh` | — | unverified | file only. Single BVH header only. |
| [cmu](https://mocap.cs.cmu.edu/info.php) | CMUParser | 1.5.0 | `*/*.asf`<br>`*/*.amc` | `--rate-table` per-take rates | unverified | experimental, unverified. No default FPS. Verify clock provenance. |
| [embody3d](https://github.com/facebookresearch/embody-3d) | Embody3DParser | 1.2.0 | `*/*/*/smplx_mesh_*/*.npy` | `--model` SMPLX_NEUTRAL_2020.npz | unverified | experimental, unverified. Missing flags, media and annotations unchecked. |
| [finedance](https://github.com/li-ronghui/FineDance) | FineDanceParser | 1.1.0 | `motion/*.npy`<br>`label_json/*.json`<br>`music_wav/*.wav`<br>`music_npy/*.npy` | `--model` neutral body model<br>`--model-digest` trusted renderer SHA-256 file | unverified | experimental, unverified. Label aliases, music alignment and ground unchecked. |
| [finemotion](https://github.com/BizhuWu/FineMotion) | overlay | 1.0.0 | `BPMSD_auto.json`<br>`BPMP_auto.json`<br>`BPMSD_human/BPMSD_human.json`<br>`BPMP_human/BPMP_human.json` | `--amass-tree` dataset.json<br>`--index` index.csv | synthetic checks | local annotation driver, check join coverage. Supply matching index explicitly. Check unresolved records. |
| [humanml3d](https://github.com/EricGuo5513/HumanML3D) | overlay | 1.0.0 | `HumanML3D/texts/*.txt`<br>`HumanML3D/train.txt`<br>`HumanML3D/val.txt`<br>`HumanML3D/test.txt`<br>`index.csv` | `--amass-tree` dataset.json | synthetic checks | local annotation driver, check join coverage. Mirrors, crop bounds and joins unchecked. |
| [kit_mmm](https://motion-annotation.humanoids.kit.edu/dataset/) | KitMmmParser | 0.2.0 | `[0-9][0-9][0-9][0-9][0-9]_mmm.xml`<br>`*.json`<br>`*.c3d` | `--model` MMM XML<br>`--amass` collections/<br>`--crosswalk` mapping<br>`--capture-aliases` CMU aliases | unverified | blocked pending reviewed local model and crosswalk hashes. Model and join provenance unchecked. |
| [lafan1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) | Lafan1Parser | 1.2.0 | `*.bvh` | — | synthetic checks | experimental, unverified. Extract lafan1.zip first. LFS pointers are rejected. |
| [mpi_embm](https://doi.org/10.6084/m9.figshare.1220428.v1) | MPIEmbmParser | 0.2.0-partial | `*.bvh` | — | unverified | experimental, unverified. Source lead only. Partial coverage. |
| pymo | PyMOParser | — | `*.bvh` | — | unverified | file only. Single BVH header only. |
| [seamless](https://github.com/facebookresearch/seamless_interaction) | SeamlessParser | 0.1.0-devtest | `filelist.csv`<br>`interactions.csv`<br>`relationships.csv`<br>`participants.csv`<br>`_ingest/manifest.tsv`<br>`*/*/` | `--model` SMPL-H | unverified | experimental, unverified. Media, VAD and arrays unchecked. |
| [seg](https://github.com/LuMen-ze/Semantic-Gesticulator-Official) | SeGParser | 1.1.0 | `bvh/*.bvh`<br>`expanded/SeG_examples_expanded.xlsx` | — | synthetic checks | experimental, unverified. Verify workbook provenance. |
| [trinity](https://trinityspeechgesture.scss.tcd.ie/) | TrinityParser | 1.2.0 | `Trinity Speech-Gesture I/Motion/BVH_from_clap/*.bvh`<br>`Trinity Speech-Gesture II/Motion/BVH/*.bvh` | — | unverified | experimental, unverified. Check audio, clapper offsets and AlignmentTimes.csv separately. |
| [twh](https://github.com/facebookresearch/TalkingWithHands32M) | TWHParser | 1.2.0 | `mocap_data/*/take*.zip`<br>`audio_data/`<br>`configs/conversations.json` | — | unverified | experimental, unverified. Keep ZIP files intact. CRC checked on extraction. |
| [zeggs](https://github.com/ubisoft/ubisoft-laforge-ZeroEGGS) | ZeggsParser | 1.1.0 | `clean/*.bvh`<br>`clean/*.wav` | — | synthetic checks | experimental, unverified. Only the listed layout is checked. |
