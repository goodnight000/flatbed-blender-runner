"""Offline tests of held frames (montage_runner/hold.py): each source of change between two frames is
planted on its own and must keep the range rendering every frame, and its clean twin, a scene that
holds still for a stretch, copies exactly the frames of that stretch. Nothing here runs Blender
(hold_blender_test.py renders the same cases and compares pixels)."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from montage_runner import hold as HOLD  # noqa: E402


def RUNNERS_OWN(*_a):  # noqa: N802 - stands in for the runner's render_pre timer
    pass


def film_handler(*_a):
    pass


class Curve:
    """An F-curve with keys at frames: linear between them, held past the ends (as Blender evaluates one)."""

    def __init__(self, keys, path="location", modifiers=()):
        self.keys = sorted(keys.items())
        self.data_path = path
        self.keyframe_points = list(self.keys)
        self.modifiers = list(modifiers)

    def evaluate(self, frame):
        (f0, v0) = self.keys[0]
        if frame <= f0:
            return float(v0)
        for (fa, va), (fb, vb) in zip(self.keys, self.keys[1:]):
            if fa <= frame <= fb:
                return va + (vb - va) * (frame - fa) / (fb - fa)
        return float(self.keys[-1][1])


def anim(*curves, drivers=(), nla=()):
    return NS(drivers=list(drivers), nla_tracks=list(nla), use_tweak_mode=False, action=NS(fcurves=list(curves)))


def obj(name, kind="MESH", animation=None, modifiers=(), constraints=(), **kw):
    return NS(name=name, type=kind, animation_data=animation, modifiers=list(modifiers), constraints=list(constraints), particle_systems=[], rigid_body=None, rigid_body_constraint=None, pose=None, parent=None, data=None, **kw)


class Data:
    """bpy.data: collections of data-blocks by name, and a method (which the scan skips)."""

    def __init__(self, **collections):
        base = {"objects": [], "materials": [], "images": [], "node_groups": [], "textures": [], "cache_files": [], "volumes": [], "shape_keys": [], "scenes": []}
        base.update(collections)
        for k, v in base.items():
            setattr(self, k, v)

    def batch_remove(self, *_a):
        pass


def scene(**render):
    r = dict(engine="CYCLES", use_motion_blur=False, use_stamp=False, use_freestyle=False, use_multiview=False, frame_map_old=100, frame_map_new=100, use_compositing=True, use_sequencer=True)
    r.update(render)
    return NS(render=NS(**r), cycles=NS(use_animated_seed=False), compositing_node_group=None, sequence_editor=None, timeline_markers=[], rigidbody_world=None)


def handlers(**lists):
    base = {"frame_change_pre": [], "frame_change_post": [], "render_pre": [RUNNERS_OWN], "load_post": [film_handler], "persistent": RUNNERS_OWN}
    base.update(lists)
    return NS(**base)


OWN = {"render_pre": [RUNNERS_OWN]}
QUIET = ("load_post",)
# A cube that moves over frames 1 to 8 and holds still from 8 to 24 (the bench's held scene).
HELD = Curve({1: -1.5, 8: 1.0, 9: 1.0, 24: 1.0})


def holds(sc=None, data=None, hs=None, namespace=None, timers=()):
    data = data if data is not None else Data(objects=[obj("Cube", animation=anim(HELD)), obj("Cam", "CAMERA")])
    return HOLD.Holds.of(sc or scene(), data, hs or handlers(), OWN, quiet=QUIET, namespace=namespace, timers=timers)


def copied(h, first=1, last=24):
    return [f for f in range(first + 1, last + 1) if h.same(f - 1, f)]


class CleanTests(unittest.TestCase):
    def test_clean_a_scene_that_holds_still_copies_exactly_its_held_frames(self):
        h = holds()
        self.assertIsNone(h.reason)
        self.assertEqual(copied(h), list(range(9, 25)))

    def test_clean_an_unanimated_scene_copies_every_frame_after_the_first(self):
        h = holds(data=Data(objects=[obj("Cube"), obj("Cam", "CAMERA")]))
        self.assertEqual(copied(h, 1, 5), [2, 3, 4, 5])

    def test_clean_a_frame_one_ulp_apart_renders(self):
        tiny = Curve({1: 1.0, 2: 1.0 + 2**-52})
        h = holds(data=Data(objects=[obj("Cube", animation=anim(tiny))]))
        self.assertFalse(h.same(1, 2))

    def test_clean_the_opt_out_renders_every_frame(self):
        with patch.dict(os.environ, {"MONTAGE_BLENDER_HOLD": "0"}):
            h = holds()
        self.assertEqual((h.reason, copied(h)), ("off", []))


class PlantedTests(unittest.TestCase):
    """Each fault alone, on the clean held scene: no frame is copied."""

    def assertRefused(self, h, reason):  # noqa: N802
        self.assertEqual(h.reason, reason)
        self.assertEqual(copied(h), [])

    def test_planted_a_film_handler_on_a_list_a_render_runs(self):
        for name in ("frame_change_pre", "frame_change_post", "render_pre", "depsgraph_update_post"):
            with self.subTest(list=name):
                self.assertRefused(holds(hs=handlers(**{name: [film_handler]})), "handler")

    def test_planted_a_handler_only_on_a_quiet_list_is_not_a_reason(self):
        self.assertIsNone(holds(hs=handlers(load_post=[film_handler])).reason)

    def test_planted_an_animated_camera_in_the_held_stretch(self):
        cam = obj("Cam", "CAMERA", animation=anim(Curve({1: 0.0, 24: 5.0})))
        h = holds(data=Data(objects=[obj("Cube", animation=anim(HELD)), cam]))
        self.assertIsNone(h.reason)
        self.assertEqual(copied(h), [])

    def test_planted_an_animated_material(self):
        mat = NS(name="Glow", animation_data=None, node_tree=NS(nodes=[], animation_data=anim(Curve({1: 1.0, 24: 9.0}, 'nodes["Emission"].inputs[1].default_value'))))
        h = holds(data=Data(objects=[obj("Cube", animation=anim(HELD))], materials=[mat]))
        self.assertEqual(copied(h), [])

    def test_planted_a_driver(self):
        cube = obj("Cube", animation=anim(HELD, drivers=[Curve({1: 0.0})]))
        self.assertRefused(holds(data=Data(objects=[cube])), "driver")

    def test_planted_an_animated_seed(self):
        sc = scene()
        sc.cycles.use_animated_seed = True
        self.assertRefused(holds(sc), "animated_seed")

    def test_planted_animated_render_settings_and_curve_path(self):
        for dp in ("cycles.use_animated_seed", "render.use_motion_blur", "render.frame_map_old", "rigidbody_world.enabled"):
            with self.subTest(data_path=dp):
                sc = scene()
                sc.animation_data = anim(Curve({1: 0.0, 4: 1.0}, dp))
                self.assertRefused(holds(sc), "animated_render_setting")
                self.assertRefused(holds(sc, data=Data(objects=[obj("Cube"), obj("Cam", "CAMERA")], scenes=[sc])), "animated_render_setting")
        crv = NS(name="Track", animation_data=anim(Curve({1: 0.0, 4: 1.0}, "use_path")))
        self.assertRefused(holds(data=Data(objects=[obj("Cube"), obj("Cam", "CAMERA")], curves=[crv])), "path")

    def test_planted_eevee_and_workbench(self):
        for engine in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "BLENDER_WORKBENCH"):
            with self.subTest(engine=engine):
                self.assertRefused(holds(scene(engine=engine)), "engine")

    def test_planted_render_settings_that_change_between_frames(self):
        for key, value, reason in (("use_motion_blur", True, "motion_blur"), ("use_stamp", True, "stamp"), ("use_freestyle", True, "freestyle"), ("use_multiview", True, "multiview"), ("frame_map_new", 50, "time_remap")):
            with self.subTest(setting=key):
                self.assertRefused(holds(scene(**{key: value})), reason)

    def test_planted_a_compositor_and_its_clean_twin_with_compositing_off(self):
        sc = scene()
        sc.compositing_node_group = NS(nodes=[NS(bl_idname="CompositorNodeGlare")])
        self.assertRefused(holds(sc), "compositor")
        self.assertIsNone(holds(scene(use_compositing=False)).reason)

    def test_planted_sequencer_strips(self):
        sc = scene()
        sc.sequence_editor = NS(strips_all=[NS(name="clip")])
        self.assertRefused(holds(sc), "sequencer")

    def test_planted_a_camera_switch_marker(self):
        sc = scene()
        sc.timeline_markers = [NS(camera=NS(name="Cam2"))]
        self.assertRefused(holds(sc), "camera_markers")

    def test_planted_time_dependent_scene_content(self):
        cases = (
            ("modifier", Data(objects=[obj("Sea", modifiers=[NS(type="WAVE")])])),
            ("modifier", Data(objects=[obj("Mesh", modifiers=[NS(type="MESH_SEQUENCE_CACHE")])])),
            ("modifier", Data(objects=[obj("Cloth", modifiers=[NS(type="CLOTH")])])),
            ("constraint", Data(objects=[obj("Rider", constraints=[NS(type="FOLLOW_PATH")])])),
            ("object_type", Data(objects=[obj("Ink", "GREASEPENCIL")])),
            ("image_sequence", Data(images=[NS(name="clip.mp4", source="MOVIE", animation_data=None)])),
            ("noise_texture", Data(textures=[NS(name="n", type="NOISE", animation_data=None)])),
            ("cache_file", Data(cache_files=[NS(name="abc", animation_data=None)])),
            ("shape_key_absolute", Data(shape_keys=[NS(name="Key", use_relative=False, animation_data=None)])),
            ("node", Data(node_groups=[NS(name="GN", animation_data=None, nodes=[NS(bl_idname="GeometryNodeInputSceneTime")])])),
            ("node", Data(materials=[NS(name="osl", animation_data=None, node_tree=NS(animation_data=None, nodes=[NS(bl_idname="ShaderNodeScript")]))])),
            ("nla", Data(objects=[obj("Cube", animation=anim(HELD, nla=[NS(name="track")]))])),
            ("generator", Data(objects=[obj("Cube", animation=anim(NS(keyframe_points=[], modifiers=[NS(type="GENERATOR")], evaluate=lambda f: 0.0)))])),
        )
        for reason, data in cases:
            with self.subTest(reason=reason):
                self.assertRefused(holds(data=data), reason)

    def test_planted_driver_functions_and_timers(self):
        self.assertRefused(holds(namespace={"wobble": film_handler}), "driver_namespace")
        self.assertRefused(holds(timers=[film_handler]), "timer")

    def test_planted_a_curve_that_cannot_be_evaluated_renders_the_frame(self):
        def boom(_f):
            raise RuntimeError("no")

        bad = NS(keyframe_points=[1], modifiers=[], evaluate=boom)
        h = holds(data=Data(objects=[obj("Cube", animation=anim(bad))]))
        self.assertIsNone(h.reason)
        self.assertFalse(h.same(1, 2))

    def test_planted_an_unreadable_collection_renders_every_frame(self):
        class Broken(Data):
            @property
            def meshes(self):
                raise RuntimeError("cannot read")

        self.assertTrue(holds(data=Broken()).reason.startswith("unread: RuntimeError"))


if __name__ == "__main__":
    unittest.main()
