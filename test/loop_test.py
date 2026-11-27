"""Offline tests of what a film can ask of a range (montage_runner/loop.py): whether a film asked
for one render call and the three refusals that keep a call per frame anyway. Each guard has a
planted case it must report and a clean twin it must pass; nothing here runs Blender
(range_blender_test.py does)."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from montage_runner import loop as L  # noqa: E402


def BLENDERS_OWN(*_a):  # noqa: N802 - stands in for a handler Blender registered
    pass


def RUNNERS_OWN(*_a):  # noqa: N802 - stands in for the runner's render_pre timer
    pass


def film_handler(*_a):
    pass


class LooksOwn:
    """A callable whose code and module claim to be Blender's: only its identity tells it apart."""

    __module__ = "bpy_types"
    __qualname__ = "BLENDERS_OWN"

    def __call__(self, *_a):
        pass


def handlers(**lists):
    base = {"frame_change_pre": [], "frame_change_post": [BLENDERS_OWN], "render_pre": [RUNNERS_OWN], "render_write": [], "load_post": [film_handler], "persistent": BLENDERS_OWN}
    base.update(lists)
    return NS(**base)


OWN = {"frame_change_post": [BLENDERS_OWN], "render_pre": [RUNNERS_OWN]}


class Props(dict):
    """A scene's custom properties (scene.get)."""


def scene(step=1, multiview=False, views=("left", "right"), used=(True, True), views_format="STEREO_3D", props=None):
    s = NS(
        frame_step=step,
        render=NS(
            use_multiview=multiview,
            views=[NS(name=n, use=u) for n, u in zip(views, used)],
            image_settings=NS(views_format=views_format),
        ),
    )
    p = Props(props or {})
    s.get = p.get
    return s


def codes(s, h=None):
    return [x["code"] for x in L.refusals(s, h or handlers(), OWN)]


class AskTests(unittest.TestCase):
    def test_planted_true_or_one_asks_and_clean_absent_false_or_other_values_do_not(self):
        for v in (True, 1):
            self.assertTrue(L.asks_one_call(scene(props={L.ONE_CALL_KEY: v})), v)
        for v in (None, False, 0, 2, 1.5, "1", "True"):
            self.assertFalse(L.asks_one_call(scene(props={} if v is None else {L.ONE_CALL_KEY: v})), v)


class RefusalTests(unittest.TestCase):
    def test_clean_blender_and_runner_handlers_and_quiet_lists_refuse_nothing(self):
        self.assertEqual(codes(scene()), [])

    def test_planted_film_handler_on_a_list_a_render_runs(self):
        for name in ("frame_change_pre", "frame_change_post", "render_pre", "render_write", "composite_pre", "depsgraph_update_post", "a_list_blender_adds_later"):
            with self.subTest(list=name):
                h = handlers(**{name: list(getattr(handlers(), name, [])) + [film_handler]})
                self.assertEqual(codes(scene(), h), ["blender_one_call_handler"])

    def test_planted_callable_that_looks_like_blenders_own_is_the_films(self):
        h = handlers(frame_change_post=[BLENDERS_OWN, LooksOwn()])
        self.assertEqual(codes(scene(), h), ["blender_one_call_handler"])

    def test_planted_frame_step_and_clean_step_one(self):
        self.assertEqual(codes(scene(step=2)), ["blender_one_call_frame_step"])
        self.assertEqual(codes(scene(step=1)), [])

    def test_planted_multiview_on_always_refuses_and_clean_multiview_off(self):
        for kw in (
            {"multiview": True, "views_format": "STEREO_3D"},
            {"multiview": True, "views_format": "INDIVIDUAL"},
            {"multiview": True, "used": (True, False), "views_format": "STEREO_3D"},
            {"multiview": True, "used": (False, False), "views_format": "STEREO_3D"},
            {"multiview": True, "used": (True, False), "views_format": "INDIVIDUAL"},
        ):
            with self.subTest(planted=kw):
                self.assertEqual(codes(scene(**kw)), ["blender_one_call_stereo"])
        self.assertEqual(codes(scene(multiview=False, views_format="STEREO_3D")), [])
        self.assertEqual(codes(scene(multiview=False, views_format="INDIVIDUAL")), [])


if __name__ == "__main__":
    unittest.main()
