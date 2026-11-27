# blender-runner

Montage's Blender runner: the only Montage code that imports `bpy`. Python, **GPL-3.0-or-later** (see `LICENSE`), because it runs inside Blender. The daemon (`packages/engine-blender`, MIT-side) shares no code with it: it starts Blender and speaks the socket protocol below.

```
Blender -b --factory-startup --python-exit-code 1 -P runner.py -- --socket <path> --token <t>
```

- `runner.py` connects back to the daemon's Unix socket and serves requests on Blender's main thread until `quit` or the socket closes. A watchdog thread exits when the daemon dies.
- Wire format: a 4-byte big-endian length, then UTF-8 JSON. Requests carry `v`, `id`, `op` and `deadlineMs`; a request past its deadline gets a `faulthandler` dump on stderr, which the daemon keeps as the log tail before it kills the process group.
- Requests: `hello` (proves the token), `load` (factory reset, forget the project's modules, run the entry script from the tree's read-only view), `describe`, `inspect`, `still`, `range`, `exec` (the scene no longer matches its tree until the next `load`), `quit`.
- `montage_runner/errors.py` turns exceptions into data: type, message, the project's own traceback frames, file, line, source line and a hint (closest names for a `KeyError` or `AttributeError`, `temp_override` or the data API for an operator's context failure).
- `montage_runner/render.py` holds the presets (`fast`, `layout`, `draft` in EEVEE or Workbench; `cycles`, a fast Cycles draft on the GPU; `final`, the script's own engine), applied around a render and restored in `finally`. The one exception: `cycles` leaves persistent data on for the next Cycles still, and every other preset puts the script's own value back first (`final` honours the script's own `scene.render.use_persistent_data`).
- `montage_runner/loop.py` holds the opt-in range path: by default a range renders one `render(write_still=True)` per frame; when a film sets `scene["montage_one_call"] = True`, an EEVEE or Workbench range renders in one `render(animation=True)` call unless a refusal holds (a film handler on a render-active list by object identity, `frame_step != 1`, or `scene.render.use_multiview` enabled). `test/loop_test.py` runs its planted and clean cases without Blender.
- `MONTAGE_BLENDER_DEVICE` requires a device or refuses the render. Active OSL is refused on incompatible required GPUs in both `cycles` and `final`, but stays supported on required OptiX; `CPU` keeps the denoiser and device report on the CPU in both presets too.
- `montage_runner/validate.py` checks a scene for an agent's common mistakes (no camera, nothing in view, unlit or blown out, absurd scale, clipping, text off frame or mirrored, a world volume in EEVEE, OSL in a draft, a black or white frame): once per load, for the frame describe looks at, and for each still after its reply. Deferred checks stay on Blender's main thread, before the next request; `describe` at that frame returns their findings. A still says `blender_checks_pending`, and its caller retains the image until a following `hello` answers, so cleanup cannot race the image check. Workbench uses its own studio lighting and needs no scene lights. `load` runs the script one top-level statement at a time, so each finding names the line that made its object.
- `montage_runner/errors.py` also knows the Blender 4 and 5 API changes agents keep hitting (`BLENDER_EEVEE_NEXT`, `action.fcurves`, `scene.node_tree`, renamed Principled inputs, old colour space names, the old PLY importer...) and says what changed instead of guessing a close name.
- `montage_runner/split.py` says, in `describe`'s scene (`split: {safe, reasons}`), whether the scene's frames render the same apart, in chunks, as in one run: an unbaked simulation (cloth, soft body, rigid body, fluid, dynamic paint, emitted particles, a geometry-nodes simulation zone) or a frame-change handler that keeps state between frames (assigns a global or a nonlocal, changes a list, dict, set or object it reaches, adds to an attribute, reads an attribute or item and writes it back (`x.y = x.y + …`), reads and writes one custom property, or is a method or callable object) makes it unsafe. `test/split_test.py` runs its planted and clean cases without Blender.
- `montage/` is what agent scripts import. `montage.scene` is the scene library (`from montage.scene import *`: shot, camera, frame, orbit, move, shake, lens, light, studio, sky, fog, look, nodes, osl, mesh, lathe, backdrop, terrain, room, text, array, scatter, key, spin, on_frame, film), documented by `montage help blender` (the reference is `packages/engine-blender/src/reference.ts`; a test holds the two to the same signatures). The older helpers stay: `from montage import material, primitive, text_object, camera, look_at, world, three_point_light, keyframes`.

DESIGN.md §5.2 describes the whole engine.

## Offline device tests

`PYTHONDONTWRITEBYTECODE=1 python3 packages/blender-runner/test/render_test.py -v` runs the actual preset code with injected Blender properties and device preferences, without starting Blender or using the network.
Real sandboxed render coverage is in `packages/engine-blender/test/reviewDevice.engine.test.ts`.

## As a toolchain item

`node pack.mjs [out-dir]` packs this folder as `montage-blender-runner-<VERSION>.zip`. The same sources always give the same bytes (sorted names, stored entries, fixed times), and `toolchain.lock.json` pins the zip's SHA-256 and size; a test fails when the sources and the pin differ. Montage's npm package does not contain this folder. An installed Montage downloads the zip on its first Blender use, verifies it against the pin, and runs it from its tools folder; `MONTAGE_BLENDER_RUNNER_ARCHIVE` names a local copy instead, verified the same way. A repository checkout runs this folder directly.
