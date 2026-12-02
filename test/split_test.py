"""Offline tests of the split guard (montage_runner/split.py): which scenes render the same in chunks."""
import functools
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

path = Path(__file__).resolve().parents[1] / "montage_runner" / "split.py"
spec = importlib.util.spec_from_file_location("split_under_test", path)
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

# What the handlers below read; they are analysed, never run.
TABLE = [0.0, 0.5, 1.0]
TRAIL = []
SEEN = {}
cube = NS(location=NS(x=0.0), rotation_euler=NS(z=0.0))
count = 0


class Box:
    pass


state = Box()


# Planted: each keeps something between frames.
def counts(scene, *_a):
    global count
    count += 1


def trails(scene, *_a):
    TRAIL.append(scene.frame_current)


def remembers(scene, *_a):
    SEEN[scene.frame_current] = cube.location.x


def sets_state(scene, *_a):
    state.last = scene.frame_current


def drifts(scene, *_a):
    cube.location.x += 0.1


def tallies(scene, *_a):
    scene["n"] = scene.get("n", 0) + 1


def defaults(scene, *_a, seen=[]):  # noqa: B006
    seen.append(1)


def counter():
    n = 0

    def tick(scene, *_a):
        nonlocal n
        n += 1

    return tick


def helper_drifts(scene, *_a):
    drifts(scene)


class Spinner:
    def __init__(self):
        self.angle = 0.0

    def step(self, scene, *_a):
        self.angle += 0.1

    __call__ = step


def accumulates(scene, *_a):
    cube.location.x = cube.location.x + 0.1


def accumulates_by_index(scene, *_a):
    ob = scene.objects["Cube"]
    ob.location[0] = ob.location[0] * 1.01


def accumulates_through_a_name(scene, *_a):
    loc = cube.location
    loc.x = loc.x + 0.1


def accumulates_in_steps(scene, *_a):
    x = cube.location.x
    x = x + 0.1
    cube.location.x = x


def on_frame(fn):
    """montage.scene's on_frame: the handler it registers calls fn(scene, frame)."""

    def handler(scene, *_a):
        fn(scene, scene.frame_current - scene.frame_start)

    return handler


# Clean: each frame from its scene and its number alone.
def spin(scene, f):
    cube.rotation_euler.z = f * 0.1


def from_table(scene, *_a):
    cube.location.x = TABLE[scene.frame_current % 3]


def by_index(scene, *_a):
    ob = scene.objects["Cube"]
    ob.location[0] = scene.frame_current * 0.1
    ob["glow"] = scene.frame_current / 10


def calls_pure(scene, *_a):
    spin(scene, scene.frame_current)


def sets_then_reads(scene, *_a):
    cube.location.x = scene.frame_current * 0.1
    cube.rotation_euler.z = cube.location.x * 2


class HandlerTests(unittest.TestCase):
    def test_planted_each_kind_of_kept_state_is_named(self):
        cases = {
            counts: "assigns the global count",
            trails: "changes TRAIL (TRAIL.append)",
            remembers: "writes into SEEN",
            sets_state: "sets state.last",
            drifts: "adds to a value it keeps",
            tallies: "custom property 'n'",
            defaults: "default argument",
            counter(): "assigns n of the function around it",
            helper_drifts: "adds to a value it keeps",
            on_frame(drifts): "adds to a value it keeps",
            Spinner().step: "method of Spinner",
            Spinner(): "callable Spinner object",
            functools.partial(trails): "changes TRAIL",
            functools.partial(spin, seen=[]): "partial holding",
            accumulates: "reads cube.location.x and writes it back",
            accumulates_by_index: "reads ob.location[0] and writes it back",
            accumulates_through_a_name: "reads loc.x and writes it back",
            accumulates_in_steps: "reads cube.location.x and writes it back",
            on_frame(accumulates): "reads cube.location.x and writes it back",
        }
        for fn, words in cases.items():
            with self.subTest(fn=getattr(fn, "__qualname__", repr(fn))):
                why = S.handler_state(fn)
                self.assertIsNotNone(why)
                self.assertIn(words, why)

    def test_clean_handlers_of_the_frame_alone_pass(self):
        for fn in (spin, from_table, by_index, calls_pure, sets_then_reads, on_frame(spin), on_frame(from_table), functools.partial(spin)):
            with self.subTest(fn=getattr(fn, "__qualname__", repr(fn))):
                self.assertIsNone(S.handler_state(fn))


def cache(baked):
    return NS(is_baked=baked)


def scene(objects=(), rigid=None):
    return NS(objects=list(objects), rigidbody_world=rigid)


def ob(name, *mods):
    return NS(name=name, modifiers=list(mods))


def particles(kind, baked, dynamics=False):
    return NS(type="PARTICLE_SYSTEM", show_render=True, particle_system=NS(name="Sparks", settings=NS(type=kind), use_hair_dynamics=dynamics, point_cache=cache(baked)))


SIM_ZONE = NS(nodes=[NS(bl_idname="GeometryNodeGroup", type="GROUP", node_tree=NS(nodes=[NS(bl_idname="GeometryNodeSimulationOutput", type="SIMULATION_OUTPUT")]))])
PLAIN_NODES = NS(nodes=[NS(bl_idname="GeometryNodeSetPosition", type="SET_POSITION")])


class SimulationTests(unittest.TestCase):
    def test_planted_unbaked_simulations_are_each_named(self):
        sc = scene(
            [
                ob("Flag", NS(type="CLOTH", show_render=True, point_cache=cache(False))),
                ob("Jelly", NS(type="SOFT_BODY", show_render=True, point_cache=cache(False))),
                ob("Emitter", particles("EMITTER", False)),
                ob("Fur", particles("HAIR", False, dynamics=True)),
                ob("Smoke", NS(type="FLUID", show_render=True, fluid_type="DOMAIN", domain_settings=NS(has_cache_baked_data=False, has_cache_baked_any=False))),
                ob("Canvas", NS(type="DYNAMIC_PAINT", show_render=True, canvas_settings=NS(canvas_surfaces=[NS(point_cache=cache(False))]))),
                ob("Pile", NS(type="NODES", show_render=True, node_group=SIM_ZONE)),
            ],
            rigid=NS(enabled=True, collection=NS(objects=[1]), point_cache=cache(False)),
        )
        got = S.unbaked(sc)
        self.assertEqual([o for o, _ in got], [None, "Flag", "Jelly", "Emitter", "Fur", "Smoke", "Canvas", "Pile"])
        self.assertIn("geometry nodes simulation", got[-1][1])

    def test_clean_baked_or_static_or_off_in_render_pass(self):
        sc = scene(
            [
                ob("Flag", NS(type="CLOTH", show_render=True, point_cache=cache(True))),
                ob("Fur", particles("HAIR", False)),
                ob("Off", NS(type="SOFT_BODY", show_render=False, point_cache=cache(False))),
                ob("Smoke", NS(type="FLUID", show_render=True, fluid_type="DOMAIN", domain_settings=NS(has_cache_baked_data=True))),
                ob("Collider", NS(type="FLUID", show_render=True, fluid_type="EFFECTOR")),
                ob("Wavy", NS(type="NODES", show_render=True, node_group=PLAIN_NODES)),
                ob("Sub", NS(type="SUBSURF", show_render=True)),
            ],
            rigid=NS(enabled=True, collection=NS(objects=[1]), point_cache=cache(True)),
        )
        self.assertEqual(S.unbaked(sc), [])
        self.assertEqual(S.unbaked(scene([], rigid=NS(enabled=True, collection=None, point_cache=cache(False)))), [])


class SplitSafetyTests(unittest.TestCase):
    blenders = staticmethod(lambda fn: fn is BLENDERS_OWN)

    def test_planted_a_stateful_scene_is_not_safe_and_says_why(self):
        handlers = NS(frame_change_pre=[on_frame(spin), counts], frame_change_post=[BLENDERS_OWN])
        sc = scene([ob("Flag", NS(type="CLOTH", show_render=True, point_cache=cache(False)))])
        r = S.split_safety(sc, handlers, self.blenders)
        self.assertFalse(r["safe"])
        self.assertEqual([x["code"] for x in r["reasons"]], ["blender_unbaked_simulation", "blender_stateful_handler"])
        self.assertEqual(r["reasons"][0]["object"], "Flag")
        self.assertIn("frame_change_pre handler (counts)", r["reasons"][1]["message"])

    def test_clean_a_scene_of_pure_handlers_and_no_simulation_is_safe(self):
        handlers = NS(frame_change_pre=[on_frame(spin)], frame_change_post=[by_index, BLENDERS_OWN])
        r = S.split_safety(scene([ob("Cube", NS(type="SUBSURF", show_render=True))]), handlers, self.blenders)
        self.assertEqual(r, {"safe": True, "reasons": []})

    def test_planted_a_stateful_handler_on_a_render_or_depsgraph_list_and_a_stateful_driver_function_are_each_named(self):
        # Review of #688, finding 2: a render_pre handler that moved the camera each render scored safe, and its resumed
        # picture differed by 162 levels. Every list a render runs counts, and so does a function a driver can call.
        handlers = NS(frame_change_pre=[], render_pre=[drifts, BLENDERS_OWN], depsgraph_update_post=[counts], render_post=[trails], load_post=[])
        r = S.split_safety(scene([]), handlers, self.blenders, quiet=("load_post",), namespace={"tick": counter(), "pure": spin})
        self.assertFalse(r["safe"])
        self.assertEqual([x["code"] for x in r["reasons"]], ["blender_stateful_handler"] * 3 + ["blender_stateful_driver"])
        self.assertIn("depsgraph_update_post handler (counts)", r["reasons"][0]["message"])
        self.assertIn("render_post handler (trails)", r["reasons"][1]["message"])
        self.assertIn("render_pre handler (drifts)", r["reasons"][2]["message"])
        self.assertIn("driver function 'tick'", r["reasons"][3]["message"])

    def test_clean_pure_render_handlers_and_driver_functions_pass_and_a_list_a_render_never_runs_is_not_read(self):
        handlers = NS(render_pre=[spin, BLENDERS_OWN], depsgraph_update_pre=[by_index], load_post=[counts], save_pre=[trails])
        r = S.split_safety(scene([]), handlers, self.blenders, quiet=("load_post", "save_pre"), namespace={"spin": spin, "table": TABLE, "Box": Box})
        self.assertEqual(r, {"safe": True, "reasons": []})


def BLENDERS_OWN(scene, *_a):  # noqa: N802 - stands in for a handler Blender registered (never read)
    global count
    count = 0


if __name__ == "__main__":
    unittest.main()
