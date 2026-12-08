"""Held frames in real Blender (montage_runner/hold.py through handlers.range_): a Cycles film that holds
still for a stretch copies the frames of that stretch, and every copy has the same RGBA levels as the
frame rendered with holding off and as a final still of that frame, with fewer frames rendered; each
planted source of change (a frame_change handler, an animated camera, material or driver, an animated
seed, EEVEE) renders every frame. Run inside Blender:
    blender -b --factory-startup --python-exit-code 1 -P packages/blender-runner/test/hold_blender_test.py [-- HoldTests]
holdRange.engine.test.ts runs it with the managed Blender. Outside Blender every test skips."""
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import bpy  # noqa: F401
except ImportError:
    bpy = None

# A cube that moves over frames 0 to 3 and holds still from 3 to 15; Cycles on the CPU with its seed fixed.
FILM = """import bpy
sc = bpy.context.scene
sc.render.engine = "%s"
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 48, 27, 100
sc.frame_start, sc.frame_end = 0, 15
sc.cycles.samples = 2
sc.cycles.device = "CPU"
sc.cycles.use_denoising = False
sc.cycles.use_animated_seed = False
sc.eevee.taa_render_samples = 2
sc.render.threads_mode, sc.render.threads = "FIXED", 2
me = bpy.data.meshes.new("c")
me.from_pydata([(x, y, z) for x in (-.4, .4) for y in (-.4, .4) for z in (-.4, .4)], [], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
cube = bpy.data.objects.new("Cube", me)
sc.collection.objects.link(cube)
mat = bpy.data.materials.new("Glow")
mat.use_nodes = True
me.materials.append(mat)
sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
sun.rotation_euler = (0.6, 0.3, 0)
sc.collection.objects.link(sun)
cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
cam.location, cam.rotation_euler = (0, -6, 1), (1.45, 0, 0)
sc.collection.objects.link(cam)
sc.camera = cam
bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
for f, x in ((0, -1.2), (3, 0.6), (15, 0.6)):
    cube.location.x = x
    cube.keyframe_insert("location", frame=f)
"""
HANDLER = """
def on_frame(scene, *_a):
    pass
bpy.app.handlers.frame_change_pre.append(on_frame)
"""
CAMERA = """
for f, z in ((0, 1.0), (15, 2.0)):
    cam.location.z = z
    cam.keyframe_insert("location", frame=f)
"""
MATERIAL = """
bsdf = mat.node_tree.nodes["Principled BSDF"]
for f, v in ((0, 0.1), (15, 0.9)):
    bsdf.inputs["Roughness"].default_value = v
    bsdf.inputs["Roughness"].keyframe_insert("default_value", frame=f)
"""
DRIVER = """
d = cube.driver_add("scale", 2).driver
d.expression = "1.0"
"""
SEED = 'sc.cycles.use_animated_seed = True\n'
ANIMATED_SEED = """
sc.cycles.use_animated_seed = False
sc.cycles.keyframe_insert("use_animated_seed", frame=1)
sc.cycles.use_animated_seed = True
sc.cycles.keyframe_insert("use_animated_seed", frame=4)
sc.frame_set(2)
"""


def pixels(path):
    """A PNG's RGBA as 8-bit levels (its text chunks hold the render's date and time)."""
    import numpy as np

    im = bpy.data.images.load(path)
    try:
        return np.round(np.array(im.pixels[:], dtype=np.float32) * 255).astype(np.int32)
    finally:
        bpy.data.images.remove(im)


def diffs(p, q):
    """How many RGBA levels differ between two PNGs."""
    a, b = pixels(p), pixels(q)
    return int((a != b).sum()) if a.shape == b.shape else -1


@unittest.skipIf(bpy is None, "needs Blender")
class HoldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from montage_runner import handlers as H

        cls.H = H
        cls.state = H.State("t", 1)

    def tmp(self, prefix):
        d = tempfile.mkdtemp(prefix=prefix)
        self.addCleanup(shutil.rmtree, d, True)
        return d

    def load(self, engine="CYCLES", extra=""):
        d = self.tmp("hold-")
        Path(d, "scene.py").write_text(FILM % engine + extra)
        self.H.load(self.state, {"root": d, "entry": "scene.py"})

    def range(self, a=0, b=16, hold=True):
        out = self.tmp("hold-out-")
        with patch.dict(os.environ, {"MONTAGE_BLENDER_HOLD": "" if hold else "0"}):
            r = self.H.range_(self.state, {"from": a, "to": b, "preset": "final", "outDir": out})
        return r, out

    def frame(self, out, f):
        return os.path.join(out, "f%06d.png" % f)

    def test_clean_held_frames_are_copies_with_the_levels_a_render_and_a_still_give(self):
        self.load()
        # The first range of a process pays for Cycles' first sync; the timed pair comes after it.
        _first, ref = self.range(hold=False)
        held, out = self.range()
        full, _again = self.range(hold=False)
        # Frames 4 to 15 hold still (frame 3's position); the range's first frame is never a copy's source in a fresh process.
        self.assertEqual(held.get("held"), 12)
        self.assertNotIn("held", full)
        self.assertEqual(sorted(held), ["frames", "height", "held", "preset", "stages", "width"])
        self.assertEqual(len(held["frames"]), 16)
        for f in range(16):
            self.assertEqual(diffs(self.frame(out, f), self.frame(ref, f)), 0, "frame %d" % f)
        for f in (4, 9, 15):
            still = self.tmp("hold-still-")
            r = self.H.still(self.state, {"frame": f, "preset": "final", "out": os.path.join(still, "s")})
            self.H.after_reply(self.state)
            self.assertEqual(diffs(self.frame(out, f), r["path"]), 0, "still %d" % f)
        # Fewer frames rendered: the held range spent less time drawing than the full one.
        self.assertLess(held["stages"]["capture"], 0.6 * full["stages"]["capture"])
        self.assertEqual(bpy.context.scene.frame_current, 15)

    def test_planted_each_source_of_change_renders_every_frame(self):
        for name, engine, extra in (("handler", "CYCLES", HANDLER), ("camera", "CYCLES", CAMERA), ("material", "CYCLES", MATERIAL), ("driver", "CYCLES", DRIVER), ("seed", "CYCLES", SEED), ("animated_seed", "CYCLES", ANIMATED_SEED), ("eevee", "BLENDER_EEVEE", "")):
            with self.subTest(planted=name):
                self.load(engine, extra)
                r, out = self.range(2, 10)
                self.assertNotIn("held", r)
                self.assertEqual(len(r["frames"]), 8)
                if name == "animated_seed":
                    _full, ref = self.range(2, 10, hold=False)
                    for f in range(2, 10):
                        self.assertEqual(diffs(self.frame(out, f), self.frame(ref, f)), 0, "animated_seed frame %d" % f)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    result = unittest.main(argv=[sys.argv[0]] + argv, exit=False, verbosity=2).result
    sys.exit(0 if result.wasSuccessful() and not result.skipped else 1)
