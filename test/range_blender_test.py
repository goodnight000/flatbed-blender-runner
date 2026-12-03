"""The runner's range in real Blender (montage_runner/handlers.py range_, render.py render_range,
hand_over, loop.py): a film that asks for nothing renders a call per frame with nothing scanned; a film
that sets scene["montage_one_call"] = True renders an EEVEE or Workbench range in one animation call
unless a refusal holds; each frame gets its seconds and then its film name, by a rename, on both ways
(kept frames); what one call leaves behind on success and on error; a frame with no image, one that
cannot be named, or a cancelled call; Cycles' final range keeping the film's own persistent data; a
range that continues a shot drawing its first frame as the whole range did only when asked; and
head-to-head parity with main's runner including handler clean-up. Run inside Blender:
    blender -b --factory-startup --python-exit-code 1 -P packages/blender-runner/test/range_blender_test.py [-- TestClass ...]
MONTAGE_RUNNER_DIR names another runner folder to test (main's, for DefaultPathTests and
CyclesFinalTests). MONTAGE_MAIN_RUNNER_DIR names main's runner folder for MainParityTests.
rangeLoop.engine.test.ts runs DefaultPathTests, CyclesFinalTests and RangeTests, and
rangeChunks.engine.test.ts FreshProcessTests, each with the managed Blender. Outside Blender
every test skips, so the engine files require no skips."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

THIS_RUNNER = str(Path(__file__).resolve().parents[1])
REPO_ROOT = Path(__file__).resolve().parents[3]
RUNNER = os.environ.get("MONTAGE_RUNNER_DIR") or THIS_RUNNER
sys.path.insert(0, RUNNER)
try:
    import bpy  # noqa: F401
except ImportError:
    bpy = None

HEAD = """import bpy, math
sc = bpy.context.scene
sc.render.engine = "%s"
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 64, 36, 100
sc.frame_start, sc.frame_end = 0, 47
sc.eevee.taa_render_samples = 4
sc.cycles.samples = 4
sc.cycles.device = "CPU"
sc.cycles.use_denoising = False
sc.render.threads_mode, sc.render.threads = "FIXED", 2
cubes = []
for i in range(4):
    me = bpy.data.meshes.new("c%%d" %% i)
    me.from_pydata([(x, y, z) for x in (-.3, .3) for y in (-.3, .3) for z in (-.3, .3)], [], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
    ob = bpy.data.objects.new("Cube%%d" %% i, me)
    ob.location = (i - 1.5, 0, 0)
    sc.collection.objects.link(ob)
    cubes.append(ob)
sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
sun.rotation_euler = (0.6, 0.3, 0)
sc.collection.objects.link(sun)
cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
cam.location, cam.rotation_euler = (0, -7, 1), (1.45, 0, 0)
sc.collection.objects.link(cam)
sc.camera = cam
for i, c in enumerate(cubes):
    for f in (0, 23, 47):
        c.location.z = math.sin(i * 0.5 + f * 0.25)
        c.keyframe_insert("location", frame=f)
"""
ASK = 'sc["montage_one_call"] = True\n'
# Subdivided spheres, whose meshes Blender evaluates on the CPU until its GPU module is set up and on
# the GPU after (render.py gpu_ready).
SPHERES = """for i in range(6):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=0.35, location=(i * 0.6 - 1.5, 1, 0.5))
    bpy.context.object.modifiers.new("s", "SUBSURF").render_levels = 1
"""
# A mesh that deforms every frame (Cycles must sync it again when the film sets persistent data on).
DEFORM = """bpy.ops.mesh.primitive_grid_add(x_subdivisions=24, y_subdivisions=24, size=6, location=(0, 1, -0.8))
w = bpy.context.object.modifiers.new("w", "WAVE")
w.height, w.speed = 0.4, 0.2
"""
# A persistent handler whose code claims to be one of Blender's own files: only its identity tells it apart.
DISGUISED = """import os
@bpy.app.handlers.persistent
def looks_blenders(*_a):
    pass
looks_blenders.__code__ = looks_blenders.__code__.replace(co_filename=os.path.join(bpy.utils.resource_path("LOCAL"), "scripts", "startup", "bl_ui", "__init__.py"))
bpy.app.handlers.frame_change_post.append(looks_blenders)
"""
# A persistent wrapper around a Blender Python function on frame_change_post: main's clear_film_state
# keeps it (its __wrapped__ resolves into Blender's scripts), while montage_one_call still refuses it
# by object identity.
WRAPPED_BLENDER = """import functools
@bpy.app.handlers.persistent
@functools.wraps(bpy.utils.register_classes_factory)
def wrapped_blender(*_a):
    pass
bpy.app.handlers.frame_change_post.append(wrapped_blender)
"""
# A frame big enough that GPU subdivision draws differently from the CPU's (measured: 3 levels on 6 spheres at 320 x 180).
BIGGER = "sc.render.resolution_x, sc.render.resolution_y = 320, 180\n"
STEREO = """sc.render.use_multiview = True
sc.render.views_format = "STEREO_3D"
sc.render.image_settings.views_format = "STEREO_3D"
"""
STEREO_INDIVIDUAL = """sc.render.use_multiview = True
sc.render.views_format = "STEREO_3D"
sc.render.image_settings.views_format = "INDIVIDUAL"
"""


def pixels(path):
    """A PNG's pixels as 8-bit levels (its text chunks hold the render's date and time)."""
    import numpy as np

    im = bpy.data.images.load(path)
    try:
        return np.round(np.array(im.pixels[:], dtype=np.float32) * 255).astype(np.int32), tuple(im.size)
    finally:
        bpy.data.images.remove(im)


def diff(p, q):
    """The largest difference in levels between two PNGs, or None when their sizes differ."""
    (a, sa), (b, sb) = pixels(p), pixels(q)
    return None if sa != sb else int(abs(a - b).max())


def pngs(d):
    """The PNG files in a folder, by name (a range's out folder also holds each frame's seconds, f<frame>.json)."""
    return sorted(n for n in os.listdir(d) if n.endswith(".png"))


def seconds_of(d, f):
    """What the runner wrote beside frame f: its seconds and device."""
    return json.loads(Path(d, "f%06d.json" % f).read_text())


def film(engine, extra=""):
    d = tempfile.mkdtemp(prefix="range-")
    Path(d, "scene.py").write_text(HEAD % engine + extra)
    return d


def repo_films():
    """The repository's Blender films (none opt into montage_one_call), for default-path parity."""
    starter = tempfile.mkdtemp(prefix="starter-")
    tpl = REPO_ROOT / "packages" / "engine-blender" / "template" / "blender-shot"
    shutil.copy2(tpl / "props.py", Path(starter, "props.py"))
    Path(starter, "scene.py").write_text((tpl / "scene.py").read_text().replace("{{TITLE}}", "Parity"))
    return [
        ("numbered", str(REPO_ROOT / "fixtures" / "blender" / "numbered"), "scene.py", 0, 3, "draft"),
        ("matte", str(REPO_ROOT / "fixtures" / "assembled" / "film" / "shots" / "matte"), "scene.py", 0, 3, "draft"),
        ("blender-shot", starter, "scene.py", 0, 3, "fast"),
        ("moonlit", str(REPO_ROOT / "fixtures" / "blender" / "moonlit"), "scene.py", 0, 3, "draft"),
        ("wave", str(REPO_ROOT / "fixtures" / "blender" / "looks"), "wave.py", 0, 3, "final"),
        ("barrel", str(REPO_ROOT / "fixtures" / "blender" / "looks"), "barrel.py", 0, 1, "final"),
    ]


class Calls:
    """Each render call (render_init) and frame (render_pre) with what it read, from handlers added
    after the load: only for ranges with nothing asked, whose way no handler can change."""

    def __enter__(self):
        self.events = []

        def init(*_a):
            self.events.append(["init", bpy.context.scene.frame_current])

        def pre(*_a):
            r = bpy.context.scene.render
            self.events.append(["pre", bpy.context.scene.frame_current, os.path.basename(r.filepath), bool(r.use_persistent_data), bool(getattr(r, "save_output", True))])

        self.hooks = [(bpy.app.handlers.render_init, init), (bpy.app.handlers.render_pre, pre)]
        for lst, fn in self.hooks:
            lst.append(fn)
        return self

    def __exit__(self, *_a):
        for lst, fn in self.hooks:
            lst.remove(fn)

    def calls(self):
        return sum(1 for e in self.events if e[0] == "init")

    def frames(self):
        return [tuple(e[1:]) for e in self.events if e[0] == "pre"]


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from montage_runner import handlers as H

        cls.H = H
        cls.state = H.State("t", 1)

    def load(self, engine="BLENDER_WORKBENCH", extra="", files=None):
        d = film(engine, extra)
        for name, text in (files or {}).items():
            Path(d, name).write_text(text)
        self.H.load(self.state, {"root": d, "entry": "scene.py"})
        return d

    def range(self, a, b, preset="final"):
        out = self.out = tempfile.mkdtemp(prefix="range-out-")
        return self.H.range_(self.state, {"from": a, "to": b, "preset": preset, "outDir": out})


@unittest.skipIf(bpy is None, "needs Blender")
class DefaultPathTests(Base):
    """A film that asks for nothing: a render call per frame, as main's runner renders, each frame
    handed over once whole (render.hand_over). Against main's runner (MONTAGE_RUNNER_DIR at
    origin/main before kept frames) the first fails: it rendered each frame at the film's name, so a
    file there could be half written, and wrote no seconds beside it."""

    def test_clean_a_call_per_frame_with_its_own_name_and_the_reply_main_gives(self):
        for engine in ("BLENDER_WORKBENCH", "BLENDER_EEVEE", "CYCLES"):
            with self.subTest(engine=engine):
                self.load(engine)
                with Calls() as c:
                    r = self.range(2, 6)
                self.assertEqual(c.calls(), 4)
                # Blender writes each frame under the runner's own name; the film's name comes only once the file is whole.
                self.assertEqual([f[:2] for f in c.frames()], [(f, "w%06d.png" % f) for f in range(2, 6)])
                self.assertEqual(sorted(r), ["frames", "height", "preset", "stages", "width"])
                self.assertEqual(pngs(self.out), ["f%06d.png" % f for f in range(2, 6)])
                self.assertEqual(sorted(n for n in os.listdir(self.out) if n.endswith(".json")), ["f%06d.json" % f for f in range(2, 6)])
                self.assertTrue(all(seconds_of(self.out, f)["seconds"] > 0 for f in range(2, 6)))
                self.assertEqual(seconds_of(self.out, 2)["device"], r["preset"]["device"])
                self.assertEqual(bpy.context.scene.frame_current, 5)

    def test_clean_repository_films_render_the_default_path_identically_to_a_plain_frame_loop(self):
        from montage_runner import render as R

        for name, root, entry, a, b, preset in repo_films():
            with self.subTest(film=name):
                self.H.load(self.state, {"root": root, "entry": entry})
                with Calls() as got_calls:
                    r = self.range(a, b, preset=preset)
                got_out = self.out
                self.assertEqual(sorted(r), ["frames", "height", "preset", "stages", "width"])
                self.assertEqual(pngs(got_out), ["f%06d.png" % f for f in range(a, b)])
                # Reload the same film and run main's exact per-frame loop directly as the reference.
                self.H.load(self.state, {"root": root, "entry": entry})
                sc = bpy.context.scene
                ref_out = tempfile.mkdtemp(prefix="ref-out-")
                saver = R.Saver()
                with Calls() as ref_calls:
                    try:
                        first = sc.frame_start + a
                        R.seek(sc, first)
                        ref_report = R.apply(sc, preset, saver, still=False, full_size=False)
                        for k in range(b - a):
                            # Under the runner's own name, as the range writes it, then the film's.
                            p = os.path.join(ref_out, "w%06d.png" % (a + k))
                            R.render_frame(sc, first + k, p, saver)
                            os.replace(p, os.path.join(ref_out, "f%06d.png" % (a + k)))
                    finally:
                        saver.restore()
                self.assertEqual(got_calls.events, ref_calls.events)
                self.assertEqual(r["preset"]["settings"], ref_report["settings"])
                self.assertEqual(pngs(got_out), pngs(ref_out))
                tol = 2 if sc.render.engine == "CYCLES" or preset == "cycles" else 1
                for f in range(a, b):
                    self.assertLessEqual(diff(os.path.join(got_out, "f%06d.png" % f), os.path.join(ref_out, "f%06d.png" % f)), tol)


@unittest.skipIf(bpy is None, "needs Blender")
class CyclesFinalTests(Base):
    """A final range renders with the film's own use_persistent_data, fresh and even after a cycles
    still turned it on; the cycles preset keeps it on. Runs unchanged against main's runner too."""

    def test_clean_a_final_range_keeps_the_films_own_value(self):
        for own in (True, False):
            with self.subTest(own=own):
                self.load("CYCLES", "sc.render.use_persistent_data = %s\n" % own)
                with Calls() as fresh:
                    self.range(1, 3, preset="final")
                self.assertEqual([f[2] for f in fresh.frames()], [own] * 2)
                self.assertEqual(bpy.context.scene.render.use_persistent_data, own)
                out = tempfile.mkdtemp(prefix="still-")
                self.H.still(self.state, {"frame": 3, "preset": "cycles", "out": os.path.join(out, "s")})
                self.H.after_reply(self.state)
                with Calls() as after_still:
                    self.range(3, 6, preset="final")
                self.assertEqual([f[2] for f in after_still.frames()], [own] * 3)
                self.assertEqual(bpy.context.scene.render.use_persistent_data, own)
                with Calls() as cycles_range:
                    self.range(3, 6, preset="cycles")
                self.assertEqual([f[2] for f in cycles_range.frames()], [True] * 3)

    def test_planted_and_clean_final_denoising_use_gpu_and_saver_unset_in_blender(self):
        """Real Blender 5.3.0: is_property_set distinguishes default from explicit False (including across .blend save/open),
        and Saver.restore unsets unset properties so a draft still or final does not lock later finals onto the CPU."""
        from unittest.mock import patch
        from montage_runner import render as R

        self.load("CYCLES", "sc.cycles.use_denoising = True\n")
        sc = bpy.context.scene
        self.assertTrue(sc.cycles.use_denoising)
        self.assertEqual(sc.cycles.denoiser, "OPENIMAGEDENOISE")
        self.assertFalse(sc.cycles.denoising_use_gpu)
        self.assertFalse(sc.cycles.is_property_set("denoising_use_gpu"))

        with patch.dict(os.environ, {"MONTAGE_BLENDER_DEVICE": "OPTIX"}), patch.object(R, "_gpu_devices", return_value=("OPTIX", ["Test GPU"])):
            # A cycles draft toggles denoising_use_gpu on, then Saver.restore must leave it unset (not authored False).
            saver = R.Saver()
            try:
                R.apply(sc, "cycles", saver, still=True)
                self.assertTrue(sc.cycles.denoising_use_gpu)
            finally:
                saver.restore()
            self.assertFalse(sc.cycles.denoising_use_gpu)
            self.assertFalse(sc.cycles.is_property_set("denoising_use_gpu"))

            # A final on a required-OptiX worker enables GPU denoising when unset, and restores unset afterward.
            saver = R.Saver()
            try:
                rep = R.apply(sc, "final", saver, still=False)
                self.assertTrue(sc.cycles.denoising_use_gpu)
                self.assertIn("OpenImageDenoise requested on the GPU", rep["settings"])
            finally:
                saver.restore()
            self.assertFalse(sc.cycles.denoising_use_gpu)
            self.assertFalse(sc.cycles.is_property_set("denoising_use_gpu"))

            # Clean control: an explicit False is preserved across a cycles draft, final apply, and .blend save/open.
            sc.cycles.denoising_use_gpu = False
            self.assertTrue(sc.cycles.is_property_set("denoising_use_gpu"))
            saver = R.Saver()
            try:
                R.apply(sc, "cycles", saver, still=True)
            finally:
                saver.restore()
            self.assertFalse(sc.cycles.denoising_use_gpu)
            self.assertTrue(sc.cycles.is_property_set("denoising_use_gpu"))

            saver = R.Saver()
            try:
                rep = R.apply(sc, "final", saver, still=False)
                self.assertFalse(sc.cycles.denoising_use_gpu)
                self.assertIn("OpenImageDenoise requested on the CPU", rep["settings"])
            finally:
                saver.restore()
            self.assertFalse(sc.cycles.denoising_use_gpu)
            self.assertTrue(sc.cycles.is_property_set("denoising_use_gpu"))

        blend_dir = tempfile.mkdtemp(prefix="denoise-blend-")
        try:
            blend = os.path.join(blend_dir, "explicit-false.blend")
            bpy.ops.wm.save_as_mainfile(filepath=blend)
            bpy.ops.wm.open_mainfile(filepath=blend)
            reopened = bpy.context.scene.cycles
            self.assertFalse(reopened.denoising_use_gpu)
            self.assertTrue(reopened.is_property_set("denoising_use_gpu"))
        finally:
            shutil.rmtree(blend_dir, ignore_errors=True)


@unittest.skipIf(bpy is None, "needs Blender")
class RangeTests(Base):
    """A film that asks for one call, and its refusals and error paths, in this Blender process."""

    def way(self, r):
        return r["loop"]["way"], r["loop"]["reasons"]

    def test_clean_each_frame_gets_its_seconds_then_its_film_name_from_the_runners_own_name(self):
        # A name means a whole file with its seconds beside it: on both ways, each f<frame>.json is in place before its
        # f<frame>.png, and each PNG comes by a rename from a name of Blender's or the runner's own, never written in place.
        from montage_runner import render as R

        real = R.os.replace
        for extra, way in (("", None), (ASK, "one call")):
            with self.subTest(way=way or "frames"):
                moves = []

                def watch(src, dst):
                    moves.append((os.path.basename(src), os.path.basename(dst)))
                    real(src, dst)

                self.load("BLENDER_EEVEE", extra)
                R.os.replace = watch
                try:
                    r = self.range(4, 8)
                finally:
                    R.os.replace = real
                self.assertEqual((r.get("loop") or {}).get("way"), way)
                named = [m for m in moves if not m[1].endswith(".tmp")]
                for f in range(4, 8):
                    side = [i for i, m in enumerate(named) if m[1] == "f%06d.json" % f]
                    image = [i for i, m in enumerate(named) if m[1] == "f%06d.png" % f]
                    self.assertEqual((len(side), len(image)), (1, 1), named)
                    self.assertLess(side[0], image[0])
                    self.assertRegex(named[image[0]][0], r"^[wr]\d{6}\.png$")
                    self.assertGreater(seconds_of(self.out, f)["seconds"], 0)
                self.assertEqual(pngs(self.out), ["f%06d.png" % f for f in range(4, 8)])
    def test_planted_a_scan_or_gpu_question_before_the_first_frame_would_fail_the_range(self):
        from montage_runner import loop as L
        from montage_runner import render as R

        def boom(*_a, **_k):
            raise AssertionError("scanned a film that asked for nothing")

        real = (L.refusals, R.gpu_ready, R.render_range)
        L.refusals = R.gpu_ready = R.render_range = boom
        try:
            self.load("BLENDER_EEVEE")
            self.assertEqual(len(self.range(2, 6)["frames"]), 4)
            self.load("BLENDER_EEVEE", ASK)
            with self.assertRaises(AssertionError):
                self.range(2, 6)
        finally:
            L.refusals, R.gpu_ready, R.render_range = real

    def test_clean_a_film_that_asks_renders_in_one_call_and_leaves_its_settings(self):
        for engine in ("BLENDER_WORKBENCH", "BLENDER_EEVEE"):
            self.load(engine, ASK)
            sc = bpy.context.scene
            before = (sc.frame_start, sc.frame_end, sc.render.filepath, sc.render.use_overwrite, sc.render.use_placeholder, sc.render.save_output)
            for a, b in ((0, 4), (24, 28)):
                with self.subTest(engine=engine, a=a):
                    one = self.range(a, b)
                    self.assertEqual(self.way(one), ("one call", []))
                    self.assertNotIn("findings", one)
                    self.assertEqual([Path(p).name for p in one["frames"]], ["f%06d.png" % f for f in range(a, b)])
                    self.assertEqual(pngs(self.out), ["f%06d.png" % f for f in range(a, b)])
                    self.assertTrue(all(seconds_of(self.out, f)["seconds"] > 0 for f in range(a, b)))
                    self.assertEqual((sc.frame_start, sc.frame_end, sc.render.filepath, sc.render.use_overwrite, sc.render.use_placeholder, sc.render.save_output), before)
                    self.assertEqual(sc.frame_current, b - 1)
                    self.assertTrue(any("in one render call" in s for s in one["preset"]["settings"]))

    def test_planted_save_output_off_still_writes_every_frame_and_comes_back(self):
        self.load(extra=ASK + "sc.render.save_output = False\n")
        r = self.range(2, 6)
        self.assertEqual(self.way(r), ("one call", []))
        self.assertTrue(all(os.path.getsize(p) > 0 for p in r["frames"]))
        self.assertFalse(bpy.context.scene.render.save_output)

    def test_planted_each_refusal_renders_a_call_per_frame_and_says_why(self):
        planted = {
            "on_frame": ("from montage.scene import on_frame\non_frame(lambda scene, f: None)\n", "blender_one_call_handler", False),
            "render_init": ("bpy.app.handlers.render_init.append(lambda *a: None)\n", "blender_one_call_handler", False),
            "looks like Blender's own": (DISGUISED, "blender_one_call_handler", True),
            "wrapped Blender function": (WRAPPED_BLENDER, "blender_one_call_handler", True),
            "frame step": ("sc.frame_step = 2\n", "blender_one_call_frame_step", False),
            "stereo 3d two views": (STEREO, "blender_one_call_stereo", False),
            "stereo 3d one view disabled": (STEREO + 'sc.render.views["right"].use = False\n', "blender_one_call_stereo", False),
        }
        for name, (extra, code, keep_baseline) in planted.items():
            with self.subTest(planted=name):
                before = list(bpy.app.handlers.frame_change_post)
                try:
                    self.load(extra=ASK + extra)
                    r = self.range(2, 5)
                    self.assertEqual(self.way(r), ("frames", [code]))
                    self.assertEqual([f["code"] for f in r["findings"]], [code])
                    self.assertEqual(r["findings"][0]["level"], "look")
                    self.assertEqual(len(r["frames"]), 3)
                finally:
                    if keep_baseline:
                        # clear_film_state keeps handlers whose code resolves into Blender's dirs,
                        # matching main; restore frame_change_post so later tests start clean.
                        bpy.app.handlers.frame_change_post[:] = before
        # INDIVIDUAL multiview writes suffixed files (f000002_L.png) even for 1 enabled view; refused
        # before render_range so it stays on main's per-frame path, and the error carries the refusal's reason.
        for name, extra in (
            ("multiview individual two views", STEREO_INDIVIDUAL),
            ("multiview individual one view", STEREO_INDIVIDUAL + 'sc.render.views["right"].use = False\n'),
        ):
            with self.subTest(planted=name):
                self.load(extra=ASK + extra)
                loop, found, _says = self.H._one_call_way(bpy.context.scene, 3)
                self.assertEqual((loop["way"], loop["reasons"]), ("frames", ["blender_one_call_stereo"]))
                self.assertEqual([(f["level"], f["code"]) for f in found], [("look", "blender_one_call_stereo")])
                with self.assertRaises(self.H.RunnerError) as e:
                    self.range(2, 5)
                info = e.exception.info
                self.assertEqual((info["code"], info["frame"]), ("blender_render_failed", 2))
                self.assertIn("use_multiview", info["message"])
                self.assertIn('scene["montage_one_call"]', info["message"])
                self.assertIn("use_multiview", info["hint"])
                # Blender wrote its suffixed file under the runner's own name; nothing got the film's name.
                self.assertIn("w000002_L.png", os.listdir(self.out))
                self.assertEqual([n for n in pngs(self.out) if n.startswith("f")], [])
        # A refused fallback that fails with a Python exception also carries the refusal's reason.
        self.load(extra=ASK + 'sc.frame_step = 2\n')
        from montage_runner import render as R

        real_rf = R.render_frame

        def fail_rf(*_a, **_k):
            raise RuntimeError("fallback exploded")

        R.render_frame = fail_rf
        try:
            with self.assertRaises(self.H.RunnerError) as e:
                self.range(2, 5)
        finally:
            R.render_frame = real_rf
        self.assertIn("fallback exploded", e.exception.info["message"])
        self.assertIn("frame_step is 2", e.exception.info["message"])
        # Loading a clean opted-in film next after normal film handlers still uses one call.
        self.load(extra=ASK)
        self.assertEqual(self.way(self.range(2, 5)), ("one call", []))

    def test_clean_twins_of_the_refusals_render_in_one_call(self):
        clean = {
            "a film handler on a list no render runs": "bpy.app.handlers.load_post.append(lambda *a: None)\n",
            "multiview off with individual views_format": 'sc.render.use_multiview = False\nsc.render.image_settings.views_format = "INDIVIDUAL"\n',
            "a simple driver": "d = cubes[2].driver_add('location', 2).driver\nd.type = 'SCRIPTED'\nd.expression = 'sin(frame * 0.1)'\n",
        }
        for name, extra in clean.items():
            with self.subTest(clean=name):
                self.load(extra=ASK + extra)
                self.assertEqual(self.way(self.range(2, 5)), ("one call", []))

    def test_clean_a_single_frame_and_cycles_keep_a_call_per_frame(self):
        self.load(extra=ASK)
        self.assertEqual(self.way(self.range(5, 6)), ("frames", []))
        self.load("CYCLES", ASK)
        r = self.range(3, 5)
        self.assertEqual(self.way(r), ("frames", ["blender_one_call_engine"]))
        self.assertNotIn("findings", r)

    def test_planted_a_frame_with_no_image_is_named_and_settings_come_back(self):
        self.load(extra=ASK)
        from montage_runner import render as R

        sc = bpy.context.scene
        before = (sc.render.filepath, sc.render.image_settings.file_format)
        real = os.replace
        blender_left = []
        real_ops = R.bpy.ops

        class SpyRender:
            def __getattr__(self, n):
                return getattr(real_ops.render, n)

            def render(self, *a, **k):
                res = real_ops.render.render(*a, **k)
                if k.get("animation"):
                    blender_left.append(sc.frame_current)
                return res

        class SpyOps:
            render = SpyRender()

            def __getattr__(self, n):
                return getattr(real_ops, n)

        def lose(src, dst):
            if dst.endswith("f000012.png"):
                os.remove(src)
                return
            real(src, dst)

        R.os.replace = lose
        R.bpy.ops = SpyOps()
        try:
            with self.assertRaises(self.H.RunnerError) as e:
                self.range(10, 14)
        finally:
            R.os.replace = real
            R.bpy.ops = real_ops
        self.assertEqual((e.exception.info["code"], e.exception.info["frame"]), ("blender_render_failed", 12))
        self.assertEqual((sc.render.filepath, sc.render.image_settings.file_format), before)
        self.assertEqual(len(blender_left), 1)
        self.assertEqual(sc.frame_current, blender_left[0])
        self.assertEqual(self.way(self.range(10, 13)), ("one call", []))

    def test_planted_a_frame_that_cannot_be_named_stops_the_call_there_and_keeps_first_error_if_placeholders_fail(self):
        self.load(extra=ASK)
        from montage_runner import render as R

        sc = bpy.context.scene
        real_replace, real_range = os.replace, R.render_range
        writes = []

        def fail_at_12(src, dst):
            if dst.endswith("f000012.png"):
                raise OSError(28, "No space left on device")
            real_replace(src, dst)

        def counted(*a, **k):
            # Counted after the way was chosen, so the counter is not a film handler it sees.
            fn = lambda *_a: writes.append(1)  # noqa: E731
            bpy.app.handlers.render_write.append(fn)
            try:
                return real_range(*a, **k)
            finally:
                bpy.app.handlers.render_write.remove(fn)

        R.os.replace, R.render_range = fail_at_12, counted
        try:
            with self.assertRaises(self.H.RunnerError) as e:
                self.range(10, 16)
        finally:
            R.os.replace, R.render_range = real_replace, real_range
        info = e.exception.info
        self.assertEqual((info["code"], info["frame"]), ("blender_render_failed", 12))
        self.assertIn("No space left on device", info["message"])
        self.assertIn("film frames 10 to 11 were written before the failure", info["message"])
        self.assertNotIn("kept", info["message"])
        self.assertNotIn("delivered", info["message"])
        self.assertNotIn("not rendered", info["message"])
        # Frames 11 (or 10, when Blender's GPU module was set up) and 12 were written; 13 to 15 were skipped.
        self.assertLessEqual(len(writes), 3)
        # No placeholder is left for the frames skipped, and frame 12 has no film name (its seconds were written first).
        self.assertEqual(pngs(self.out), ["f000010.png", "f000011.png", "r000012.png"])

        # Planted fault: writing a later stop placeholder AND cleaning up an earlier one BOTH fail
        # (e.g. disk full / read-only dir). The runner must keep the first rename error and its frame,
        # not leak an uncaught handler traceback, report only delivered frames, and not claim later
        # frames were not rendered.
        import builtins
        import contextlib
        import io

        real_open = builtins.open
        real_remove = os.remove

        def fail_second_placeholder(path, mode="r", *a, **k):
            if mode == "wb" and os.path.basename(str(path)) == "r000014.png":
                raise OSError(30, "Read-only file system")
            return real_open(path, mode, *a, **k)

        def fail_cleanup(path, *a, **k):
            if os.path.basename(str(path)) == "r000013.png":
                raise OSError(13, "Permission denied removing placeholder")
            return real_remove(path, *a, **k)

        R.os.replace = fail_at_12
        R.os.remove = fail_cleanup
        builtins.open = fail_second_placeholder
        err_buf = io.StringIO()
        try:
            with contextlib.redirect_stderr(err_buf), self.assertRaises(self.H.RunnerError) as e2:
                self.range(10, 16)
        finally:
            R.os.replace = real_replace
            R.os.remove = real_remove
            builtins.open = real_open
        info2 = e2.exception.info
        self.assertEqual((info2["code"], info2["frame"]), ("blender_render_failed", 12))
        self.assertIn("No space left on device", info2["message"])
        self.assertNotIn("Read-only file system", info2["message"])
        self.assertNotIn("Permission denied", info2["message"])
        self.assertNotIn("Read-only file system", err_buf.getvalue())
        self.assertIn("film frames 10 to 11 were written before the failure", info2["message"])
        self.assertNotIn("not rendered", info2["message"])
        # Delivered frames are only 10 and 11 even if Blender kept writing r000014..r000015.png.
        self.assertEqual([n for n in pngs(self.out) if n.startswith("f")], ["f000010.png", "f000011.png"])
        self.assertEqual(self.way(self.range(10, 13)), ("one call", []))
        self.assertEqual(sc.frame_current, 12)

    def test_planted_blender_raising_after_a_failed_rename_reports_the_rename_and_clean_raising_alone_names_no_frame(self):
        self.load(extra=ASK)
        from montage_runner import render as R

        real_bpy, real_replace = R.bpy, os.replace

        class _Forward:
            def __init__(self, real):
                self._real = real

            def __getattr__(self, name):
                return getattr(self._real, name)

        class _RenderOps(_Forward):
            # Blender's own operator, then, for a range's one call only (a frame rendered alone is left
            # as it is), the error Blender raises when a write of its own fails.
            def render(self, *a, **k):
                result = self._real.render(*a, **k)
                if k.get("animation"):
                    raise RuntimeError("Error: Blender could not write a frame of its own")
                return result

        class _Ops(_Forward):
            @property
            def render(self):
                return _RenderOps(self._real.render)

        class _Bpy(_Forward):
            @property
            def ops(self):
                return _Ops(self._real.ops)

        def fail_at_12(src, dst):
            if dst.endswith("f000012.png"):
                raise OSError(28, "No space left on device")
            real_replace(src, dst)

        # Planted fault: frame 12 cannot be given its name, and then the render call itself raises.
        # The rename came first and is the error; without render_range's except, Blender's would replace it.
        R.os.replace, R.bpy = fail_at_12, _Bpy(real_bpy)
        try:
            with self.assertRaises(self.H.RunnerError) as e:
                self.range(10, 16)
        finally:
            R.os.replace, R.bpy = real_replace, real_bpy
        info = e.exception.info
        self.assertEqual((info["code"], info["frame"]), ("blender_render_failed", 12))
        self.assertIn("No space left on device", info["message"])
        self.assertNotIn("could not write a frame of its own", info["message"])
        self.assertIn("film frames 10 to 11 were written before the failure", info["message"])

        # Clean twin: no rename fails, every frame is written, and then the call raises. The error is
        # Blender's, and it names no frame, since none is known to have failed.
        R.bpy = _Bpy(real_bpy)
        try:
            with self.assertRaises(self.H.RunnerError) as e2:
                self.range(10, 14)
        finally:
            R.bpy = real_bpy
        info2 = e2.exception.info
        self.assertIn("could not write a frame of its own", info2["message"])
        self.assertNotIn("frame", info2)
        self.assertEqual([n for n in pngs(self.out) if n.startswith("f")], ["f000010.png", "f000011.png", "f000012.png", "f000013.png"])
        self.assertEqual(self.way(self.range(10, 13)), ("one call", []))

    def test_planted_cancelled_call_reports_cancellation_and_errors_leave_frame_where_blender_put_it(self):
        self.load(extra=ASK)
        # Warm GPU state so one call covers the whole range (no firstAlone).
        self.assertEqual(self.way(self.range(0, 3)), ("one call", []))
        from montage_runner import render as R

        sc = bpy.context.scene
        before = (sc.render.filepath, sc.render.use_overwrite, sc.render.save_output)
        real_ops = R.bpy.ops

        def wrap_render(fn):
            class FakeRender:
                def __getattr__(self, n):
                    return getattr(real_ops.render, n)

                def render(self, *a, **k):
                    return fn(*a, **k)

            class FakeOps:
                render = FakeRender()

                def __getattr__(self, n):
                    return getattr(real_ops, n)

            return FakeOps()

        # 1. Cancelled after every expected file was written and renamed: report cancellation, not a missing last frame.
        def cancel_after_all(*a, **k):
            res = real_ops.render.render(*a, **k)
            self.assertEqual(res, {"FINISHED"})
            sc.frame_set(11)
            return {"CANCELLED"}

        R.bpy.ops = wrap_render(cancel_after_all)
        try:
            with self.assertRaises(self.H.RunnerError) as e:
                self.range(10, 14)
        finally:
            R.bpy.ops = real_ops
        info = e.exception.info
        self.assertEqual(info["code"], "blender_render_failed")
        self.assertNotIn("frame", info)
        self.assertIn("cancelled", info["message"].lower())
        self.assertIn("CANCELLED", info["message"])
        self.assertNotIn("wrote no image", info["message"])
        self.assertEqual(pngs(self.out), ["f000010.png", "f000011.png", "f000012.png", "f000013.png"])
        self.assertEqual((sc.render.filepath, sc.render.use_overwrite, sc.render.save_output), before)
        self.assertEqual(sc.frame_current, 11)

        # 2. Cancelled before files were written: report cancellation naming the first missing frame, leave frame where Blender put it.
        def cancel_early(*_a, **_k):
            sc.frame_set(12)
            return {"CANCELLED"}

        R.bpy.ops = wrap_render(cancel_early)
        try:
            with self.assertRaises(self.H.RunnerError) as e:
                self.range(10, 14)
        finally:
            R.bpy.ops = real_ops
        self.assertEqual((e.exception.info["code"], e.exception.info["frame"]), ("blender_render_failed", 10))
        self.assertIn("cancelled", e.exception.info["message"].lower())
        self.assertEqual(sc.frame_current, 12)

        # 3. Exception raised by Blender's render operator: restore settings and leave frame where Blender put it.
        def raise_mid(*_a, **_k):
            sc.frame_set(11)
            raise RuntimeError("render call threw")

        R.bpy.ops = wrap_render(raise_mid)
        try:
            with self.assertRaises(self.H.RunnerError) as e:
                self.range(10, 14)
        finally:
            R.bpy.ops = real_ops
        self.assertIn("render call threw", e.exception.info["message"])
        self.assertEqual(e.exception.info["frame"], 10)
        self.assertEqual((sc.render.filepath, sc.render.use_overwrite, sc.render.save_output), before)
        self.assertEqual(sc.frame_current, 11)

        # Clean twin: a succeeding one-call range leaves the scene at the last frame.
        r = self.range(10, 14)
        self.assertEqual(self.way(r), ("one call", []))
        self.assertEqual(sc.frame_current, 13)


CHILD = "child"


def child(spec):
    """Load spec's film in this fresh Blender and render its range; "old" takes back its ask first."""
    from montage_runner import handlers as H

    st = H.State("t", 1)
    if spec.get("loadTwice"):
        baseline = [getattr(fn, "__qualname__", repr(fn)) for fn in bpy.app.handlers.frame_change_post]
        loads = []
        for _ in range(2):
            res = H.load(st, {"root": spec["root"], "entry": spec.get("entry", "scene.py")})
            loads.append(
                {
                    "cleared": res["cleared"],
                    "frameChangePost": [getattr(fn, "__qualname__", repr(fn)) for fn in bpy.app.handlers.frame_change_post],
                }
            )
        Path(spec["out"], "loads.json").write_text(json.dumps({"baseline": baseline, "loads": loads}))
        return
    H.load(st, {"root": spec["root"], "entry": spec.get("entry", "scene.py")})
    if spec.get("way") == "old" and "montage_one_call" in bpy.context.scene:
        del bpy.context.scene["montage_one_call"]
    if spec.get("recordCalls"):
        with Calls() as c:
            r = H.range_(st, {"from": spec["from"], "to": spec["to"], "preset": spec.get("preset", "final"), "outDir": spec["out"]})
        # The runner's own temporary name for a frame (w<frame>.png) is not part of what main's and this runner compare.
        c.events = [[x.replace("w", "f", 1) if isinstance(x, str) and x.startswith("w") else x for x in e] for e in c.events]
        meta = {
            "replyKeys": sorted(r),
            "settings": r["preset"]["settings"],
            "events": c.events,
            "files": sorted(f for f in os.listdir(spec["out"]) if f.endswith(".png")),
            "frameCurrent": bpy.context.scene.frame_current,
        }
        Path(spec["out"], "meta.json").write_text(json.dumps(meta))
    else:
        r = H.range_(st, {"from": spec["from"], "to": spec["to"], "preset": spec.get("preset", "final"), "outDir": spec["out"], **({"continues": True} if spec.get("continues") else {})})
    Path(spec["out"], "loop.json").write_text(json.dumps(r.get("loop")))


def spawn_children(specs):
    """Run each child spec in its own fresh Blender process in parallel; returns each out folder."""
    procs = []
    for spec in specs:
        out = spec["out"]
        env = os.environ.copy()
        if spec.get("runner"):
            env["MONTAGE_RUNNER_DIR"] = spec["runner"]
        else:
            env.pop("MONTAGE_RUNNER_DIR", None)
        p = subprocess.Popen(
            [bpy.app.binary_path, "-b", "--factory-startup", "--python-exit-code", "1", "-P", __file__, "--", CHILD, json.dumps(spec)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
        )
        procs.append((p, out))
    outs = []
    for p, out in procs:
        log = p.communicate(timeout=170)[0].decode(errors="replace")
        if p.returncode != 0:
            raise AssertionError("child exited %d:\n%s" % (p.returncode, log[-3000:]))
        outs.append(out)
    return outs


@unittest.skipIf(bpy is None, "needs Blender")
class FreshProcessTests(unittest.TestCase):
    """Ranges of a film that opts in, rendered in fresh Blender processes, as a runner renders a
    film's first range or a chunk on another machine, compared frame by frame."""

    def renders(self, jobs):
        specs = [{"root": root, "from": a, "to": b, "way": way, "out": tempfile.mkdtemp(prefix="fresh-")} for root, a, b, way in jobs]
        return spawn_children(specs)

    def frame(self, out, f):
        return os.path.join(out, "f%06d.png" % f)

    def test_clean_one_call_from_a_fresh_process_draws_the_loops_pixels_with_gpu_subdivision(self):
        # Workbench draws these exactly the same run to run; EEVEE through llvmpipe varies by a level
        # between two runs of the loop itself. Without the first frame alone, frames after the first
        # differ by up to 17 levels (GPU subdivision; docs/research/blender-loop.md).
        roots = {e: film(e, ASK + SPHERES) for e in ("BLENDER_WORKBENCH", "BLENDER_EEVEE")}
        jobs = [(roots[e], 0, 4, w) for e in roots for w in ("new", "old")]
        outs = self.renders(jobs)
        for i, e in enumerate(roots):
            new, old = outs[2 * i], outs[2 * i + 1]
            for f in range(4):
                with self.subTest(engine=e, frame=f):
                    self.assertLessEqual(diff(self.frame(new, f), self.frame(old, f)), 0 if e == "BLENDER_WORKBENCH" else 2)
            loop = json.loads(Path(new, "loop.json").read_text())
            self.assertEqual((loop["way"], loop.get("firstAlone")), ("one call", True))
            self.assertIsNone(json.loads(Path(old, "loop.json").read_text()))

    def test_planted_a_range_that_continues_a_shot_in_a_fresh_process_draws_its_first_frame_as_a_later_frame_only_when_asked(self):
        # The second go of a shot, frames 3 to 5 in a fresh process, against the same frames of 0 to 5 in one go, for EEVEE
        # with subdivided meshes on both of the runner's ways (a first go's 0 to 2 start cold as the whole does, so they
        # match it by construction; keptResume*.engine.test.ts compares all of a shot's frames). Asked to continue, the
        # second go sets Blender's GPU module up before its first frame, as the first go's first render did, and every frame
        # matches. Not asked (planted), its first frame is drawn as a first frame, with subdivision on the CPU, and differs
        # (3 levels at 320 x 180 when measured).
        for name, extra in (("frames", SPHERES + BIGGER), ("one call", ASK + SPHERES + BIGGER)):
            root = film("BLENDER_EEVEE", extra)
            jobs = [{"root": root, "from": 0, "to": 6}, {"root": root, "from": 3, "to": 6, "continues": True}, {"root": root, "from": 3, "to": 6}]
            whole, cont, cold = spawn_children([dict(j, way="new", out=tempfile.mkdtemp(prefix="cont-")) for j in jobs])
            with self.subTest(way=name):
                for f in range(3, 6):
                    self.assertEqual(diff(self.frame(whole, f), self.frame(cont, f)), 0, "frame %d" % f)
                self.assertGreater(diff(self.frame(whole, 3), self.frame(cold, 3)), 0)
    def test_clean_a_chunk_rendered_alone_draws_what_the_whole_range_draws(self):
        # Frames 0 to 8 at once, and in chunks 0-3, 4-7 and a one-frame chunk 8, each in its own process:
        # opted-in Workbench and EEVEE, and Cycles with the film's own use_persistent_data = True and a deforming mesh.
        cases = {
            "BLENDER_WORKBENCH": ASK,
            "BLENDER_EEVEE": ASK,
            "CYCLES": "sc.render.use_persistent_data = True\n" + DEFORM,
        }
        roots = {e: film(e, extra) for e, extra in cases.items()}
        jobs = [(roots[e], a, b, "new") for e in roots for a, b in ((0, 9), (0, 4), (4, 8), (8, 9))]
        outs = self.renders(jobs)
        for i, e in enumerate(roots):
            whole, chunks = outs[4 * i], outs[4 * i + 1 : 4 * i + 4]
            loops = [json.loads(Path(o, "loop.json").read_text()) for o in [whole] + chunks]
            if e == "CYCLES":
                self.assertEqual(loops, [None, None, None, None])
            else:
                self.assertEqual([x["way"] for x in loops], ["one call", "one call", "one call", "frames"])
            for f in range(9):
                part = chunks[0] if f < 4 else chunks[1] if f < 8 else chunks[2]
                with self.subTest(engine=e, frame=f):
                    # CPU Cycles varies by a level run to run with persistent data on or off.
                    self.assertLessEqual(diff(self.frame(whole, f), self.frame(part, f)), 2 if e == "CYCLES" else 0)


@unittest.skipIf(bpy is None or not os.environ.get("MONTAGE_MAIN_RUNNER_DIR"), "needs Blender and MONTAGE_MAIN_RUNNER_DIR")
class MainParityTests(unittest.TestCase):
    """Direct head-to-head parity between origin/main's runner (MONTAGE_MAIN_RUNNER_DIR) and this
    checkout's runner on every repository Blender film (no opt-in), in fresh Blender processes."""

    def test_clean_default_path_matches_mains_runner_on_repository_films(self):
        main_runner = os.environ["MONTAGE_MAIN_RUNNER_DIR"]
        for name, root, entry, a, b, preset in repo_films():
            specs = [
                {"root": root, "entry": entry, "from": a, "to": b, "preset": preset, "out": tempfile.mkdtemp(prefix="parity-"), "runner": rdir, "recordCalls": True}
                for rdir in (main_runner, THIS_RUNNER)
            ]
            # One film pair at a time (2 Blenders, not 12) so CPU contention does not inflate light-scene read times.
            main_out, our_out = spawn_children(specs)
            with self.subTest(film=name):
                m = json.loads(Path(main_out, "meta.json").read_text())
                o = json.loads(Path(our_out, "meta.json").read_text())
                self.assertEqual(o["events"], m["events"])
                self.assertEqual(o["files"], m["files"])
                self.assertEqual(o["replyKeys"], m["replyKeys"])
                self.assertEqual(o["settings"], m["settings"])
                self.assertEqual(o["frameCurrent"], m["frameCurrent"])
                self.assertIsNone(json.loads(Path(our_out, "loop.json").read_text()))
                tol = 2 if name in ("moonlit", "barrel") or preset == "cycles" else 1
                for f in range(a, b):
                    d = diff(os.path.join(main_out, "f%06d.png" % f), os.path.join(our_out, "f%06d.png" % f))
                    self.assertIsNotNone(d)
                    self.assertLessEqual(d, tol, "%s frame %d diff=%s" % (name, f, d))

    def test_planted_persistent_wrapper_around_blender_function_matches_mains_clear_film_state(self):
        main_runner = os.environ["MONTAGE_MAIN_RUNNER_DIR"]
        root = film("BLENDER_WORKBENCH", WRAPPED_BLENDER)
        specs = [
            {"root": root, "loadTwice": True, "out": tempfile.mkdtemp(prefix="parity-wrap-"), "runner": rdir}
            for rdir in (main_runner, THIS_RUNNER)
        ]
        main_out, our_out = spawn_children(specs)
        m = json.loads(Path(main_out, "loads.json").read_text())
        o = json.loads(Path(our_out, "loads.json").read_text())
        self.assertEqual(o["loads"], m["loads"])
        # Confirm main actually kept the persistent wrapper across the second load rather than clearing it.
        self.assertEqual(m["loads"][1]["cleared"]["handlers"], 0)
        self.assertGreater(len(m["loads"][1]["frameChangePost"]), len(m["baseline"]))
        self.assertEqual(len(o["loads"][1]["frameChangePost"]), len(m["loads"][1]["frameChangePost"]))


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if argv[:1] == [CHILD]:
        child(json.loads(argv[1]))
        sys.exit(0)
    result = unittest.main(argv=[sys.argv[0]] + argv, exit=False, verbosity=2).result
    sys.exit(0 if result.wasSuccessful() and not result.skipped else 1)
