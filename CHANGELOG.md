# OmniMo 0.4.0a3

Explore public dataset sources in the README and offline through MCP.
100STYLE adds optional, checksum-checked archive retrieval, resume and
selective extraction. MCP downloads require a separate startup flag and
explicit confirmation. Transfer tests use synthetic data.

## 0.4.0a2

Local agents can use `omnimo mcp --root MOTION_FOLDER` to inspect clips,
measure contacts and explore the installed catalog over stdio. The optional
`--allow-write` flag enables fresh previews, comparisons and exports.
The server uses the core installation and requires no extra dependencies.

## 0.4.0a1

Local alpha for evaluation. The original MotionClip, shared skeleton,
kinematics and processed windows underpin the new command-line and offline
preview workflows. Dataset support varies by adapter. No recordings or
licensed body models are included. Validate local input layouts before use.

## Release notes

* Load native BVH with mixed rotation orders, retain a copy in .omni,
  and preview motion, contacts and timed labels offline.
* Use fitted, reversible feature pipelines and train-only window statistics.
* Inspect installed recipes, build separate local motion trees, or join
  annotations to a verified processed AMASS input. Use fresh destinations.
* Supply an external clock for CMU and verified numeric body models when
  required. Legacy pickled models are disabled by default.
* KIT-MMM canonical joins remain blocked.
  Parser, layout and synthetic checks cannot establish full release coverage.
  Consult docs/support.md, docs/migration.md and docs/workflows.md.
* This is an evaluation build. Check provenance before comparing prior trees.
  File exports now protect existing paths. Use an explicit output on builds.
