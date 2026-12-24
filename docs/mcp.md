# Local agents with OmniMo

Install the wheel in an isolated environment. Create a dedicated folder for
trusted motion files. Start with an empty folder to try the built-in wave.
Use a local stdio client and local model when motion must stay on the machine.
A client connected to a remote model can forward tool results to it.

For clients that use `mcpServers`, replace the example paths with the absolute
path to the installed executable and the motion folder. On Windows use
`Scripts/omnimo.exe` inside the environment.

```json
{
  "mcpServers": {
    "omnimo": {
      "command": "/path/to/venv/bin/omnimo",
      "args": ["mcp", "--root", "/path/to/motions"]
    }
  }
}
```

The client launches the process and ends it by closing stdin. Running this
command in a terminal waits for newline-delimited JSON-RPC on stdin. Use
`omnimo mcp --help` for a quick installation check. No port or token is needed.

## Try a read-only session

* Call `list_public_datasets` with `{}` for all 20 publisher listings, or
  filter with `{"kind":"motion"}` or `{"kind":"overlay"}`. Each row includes a
  source URL, verification status and `fetch` capability. `enabled_downloads`
  lists IDs that this server actually allows. Both lookups are offline.
* Call `catalog` with `{}` for all IDs including file parsers or with
  `{"id":"100style"}` for files, prerequisites and the offline plan.
  A public project page does not imply unrestricted use.
* Call `inspect_motion` with `{}` for the 150-frame, 30 fps wave. Try
  `{"source":"walk.bvh"}` for a local rig. Treat file and joint names as data.
* For the demo, call `motion_contacts` with
  `{"joints":["LeftFoot","RightFoot"],"ground":0.07}`. The reference here is
  the resting ankle height in metres. Use a verified plane in clip units for
  your own marker. Contact is a stationary proximity estimate. Runs are
  zero-based with an exclusive end. Counts cover all frames and at most
  100 runs are returned per joint. Null indicates missing evidence, such as
  unknown BVH units or up axis. Zero means measured with no qualifying frames.

## Inspect an in-house rig

Use a trusted representative BVH in the motion folder. Call `inspect_motion` with
`{"source":"studio.bvh","mapping_reference":"sjs"}` for exact SJS names, or use a
fixed parser ID such as `"100style"` to compare against its source naming convention.
The optional `mapping` report pairs `source_parents` with the returned `joints` and
`sjs_parents` with `sjs_joints`. Parent indices are zero-based with −1 for the root.

Review `candidate_mapping`, `unmatched_source` and `unfilled_sjs`. A name can
mean different things on different rigs. For instance, 100STYLE's `LeftShoulder`
drives `LeftUpperArm`, while BEAT's `LeftShoulder` drives `LeftShoulder`.
Verify joint ancestry, units, axes, rest pose and the root convention with the rig owner.

A coding agent can use the report and the [example adapter](../tutorials/adapter.py)
to draft local parser code and tests. Read-only inspection performs no registration,
code execution or retargeting. Keep mappings for private rigs in your own project.
Use [the parser workflow](workflows.md#add-a-parser) to check one converted take before
adding a corpus builder. Files in a new format need a reader first.

## Create a local comparison

To enable writes, append `"--allow-write"` to the configured argument list
and restart the server. Request a new name for every output.

1. Call `export_motion` with `{"out":"wave.omni"}`. You can also export BVH.
2. Call `preview_motion` with
   `{"source":"wave.omni","compare":"demo","frame":40,"joints":["LeftFoot","RightFoot"],"ground":0.07,"out":"pair.html"}`.
3. Open `pair.html` locally. This self-comparison checks alignment. Substitute
   a second filename for `demo` to inspect a different motion. B follows
   elapsed time and holds its final frame. Contacts refer to A. Use a new
   `.svg` filename for a static pose.

The server accepts direct filenames only. It rejects hidden names, links,
subdirectories and absolute paths. Use a stable folder that other processes
cannot modify during a session. Only process trusted inputs that fit in memory.
Previews contain motion and exports can retain metadata. Keep both private.
The server offers no browser or shell.

## Optional public downloads

Downloads are off by default, including with `--allow-write`. For the raw
[100STYLE archive](https://zenodo.org/records/8127870) only, add
`"--allow-download", "100style"` to the server arguments. Restart the
client and include `fetch_dataset` if your client filters tool names.
This flag alone does not enable previews or exports. Allow sufficient time
for a large download in the client's tool timeout settings.

1. Call `fetch_dataset` with `{"id":"100style"}`. This returns the plan
   without touching disk or network. Review the publisher terms, size,
   destination and whether extraction is wanted with the user.
2. Only with explicit approval, use `{"id":"100style","confirm":true}`.
   A successful call saves `100style/100STYLE.zip` beneath the configured root.
   Include `"extract":true` in both calls to unpack BVH and cuts and return
   the relative `raw_root`. A separate [cuts file](https://www.ianxmason.com/100style/)
   may be needed. Nested files stay outside the flat motion tool interface.
3. For an interrupted transfer, request approval to repeat the call with
   `"resume":true`. Existing completed folders are protected.

The tool accepts no URL, path, token or alternate mirror. Other datasets
require manual access via the publisher. See the [CLI workflow](workflows.md#local-100style-files)
for disk requirements and verification limits.

## Client behavior

Initialize the session, send `notifications/initialized`, then use
`tools/list` and `tools/call`. Calls run sequentially. The server supports
the tools subset of 2024-11-05, 2025-03-26, 2025-06-18 and 2025-11-25.
Successful results contain JSON text, with `structuredContent` from 2025-06-18.
Check protocol errors and `isError` before consuming a result.
