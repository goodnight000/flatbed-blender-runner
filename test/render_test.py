"""Offline tests of the runner's actual preset code, with Blender properties injected."""
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch


class Preferences:
    def __init__(self, devices):
        self.available = devices
        self.devices = []
        self.compute_device_type = "NONE"
        self.metalrt = "AUTO"
        self.probes = []

    def get_devices(self):
        kind = self.compute_device_type
        self.probes.append(kind)
        self.devices = [NS(type=k, name=name, use=False) for k, name in self.available]


class FakeCycles:
    """Blender's scene.cycles PropertyGroup: tracks which properties were explicitly assigned."""

    def __init__(self, defaults, assigned=()):
        object.__setattr__(self, "_defaults", dict(defaults))
        object.__setattr__(self, "_set", {k: defaults[k] for k in assigned})

    def __getattr__(self, name):
        s = object.__getattribute__(self, "_set")
        if name in s:
            return s[name]
        d = object.__getattribute__(self, "_defaults")
        if name in d:
            return d[name]
        raise AttributeError(name)

    def __setattr__(self, name, value):
        object.__getattribute__(self, "_set")[name] = value

    def is_property_set(self, name):
        return name in object.__getattribute__(self, "_set")

    def property_unset(self, name):
        object.__getattribute__(self, "_set").pop(name, None)


def scene(osl=False):
    cycles = FakeCycles(
        dict(
            device="CPU", shading_system=osl, samples=1, max_bounces=1,
            diffuse_bounces=1, glossy_bounces=1, transmission_bounces=1,
            transparent_max_bounces=1, volume_bounces=0, use_adaptive_sampling=False,
            adaptive_threshold=0.01, adaptive_min_samples=0, use_denoising=False,
            denoiser="OPENIMAGEDENOISE", denoising_use_gpu=False,
            denoising_quality="HIGH", denoising_prefilter="ACCURATE",
            denoising_input_passes="RGB_ALBEDO_NORMAL",
            caustics_reflective=False, caustics_refractive=False, sample_clamp_indirect=0,
        ),
        assigned=("shading_system",) if osl else (),
    )
    return NS(
        render=NS(
            engine="CYCLES", resolution_x=64, resolution_y=36,
            resolution_percentage=100, use_persistent_data=False,
            use_motion_blur=False, film_transparent=False,
            image_settings=NS(file_format="PNG", color_mode="RGB", color_depth="8", quality=90),
        ),
        cycles=cycles, camera=None, world=None, objects=[],
    )


class RenderDeviceTests(unittest.TestCase):
    def setUp(self):
        self.prefs = Preferences([("METAL", "Test GPU")])
        bpy = NS(
            context=NS(preferences=NS(addons={"cycles": NS(preferences=self.prefs)})),
            data=NS(materials=[]),
            app=NS(handlers=NS(persistent=lambda f: f)),
        )
        path = Path(__file__).resolve().parents[1] / "montage_runner" / "render.py"
        spec = importlib.util.spec_from_file_location("render_under_test", path)
        self.R = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"bpy": bpy}):
            spec.loader.exec_module(self.R)
        self.saver = self.R.Saver()

    def tearDown(self):
        self.saver.restore()

    def apply(self, sc, preset="cycles", device=""):
        with patch.dict(os.environ, {"MONTAGE_BLENDER_DEVICE": device}):
            return self.R.apply(sc, preset, self.saver)

    def test_required_gpu_refuses_osl_in_both_presets(self):
        for preset in ("cycles", "final"):
            with self.subTest(preset=preset):
                with self.assertRaisesRegex(self.R.DeviceUnavailable, "OSL") as failure:
                    self.apply(scene(osl=True), preset, "METAL")
                self.assertIn("MONTAGE_BLENDER_DEVICE", failure.exception.hint)
                self.assertNotIn("cloud set --where local", failure.exception.hint)

    def test_required_gpu_accepts_non_osl_in_both_presets(self):
        for preset in ("cycles", "final"):
            with self.subTest(preset=preset):
                sc = scene()
                report = self.apply(sc, preset, "METAL")
                self.assertEqual(sc.cycles.device, "GPU")
                self.assertEqual(report["device"], "Cycles METAL (Test GPU)")

    def test_osl_without_required_gpu_uses_cpu(self):
        sc = scene(osl=True)
        report = self.apply(sc)
        self.assertEqual(sc.cycles.device, "CPU")
        self.assertFalse(sc.cycles.denoising_use_gpu)
        self.assertEqual(report["device"], "Cycles CPU")

    def test_required_optix_accepts_osl_in_both_presets(self):
        self.prefs.available = [("OPTIX", "Test NVIDIA GPU")]
        for preset in ("cycles", "final"):
            with self.subTest(preset=preset):
                sc = scene(osl=True)
                report = self.apply(sc, preset, "OPTIX")
                self.assertEqual(sc.cycles.device, "GPU")
                self.assertEqual(report["device"], "Cycles OPTIX (Test NVIDIA GPU)")
                if preset == "cycles":
                    self.assertIn("OptiX", report["settings"][0])

    def test_final_with_osl_disabled_keeps_the_script_device_choice(self):
        sc = scene()
        self.R.bpy.data.materials = [NS(users=1, node_tree=NS(nodes=[NS(type="SCRIPT")]))]
        report = self.apply(sc, "final", "METAL")
        self.assertEqual(sc.cycles.device, "GPU")
        self.assertFalse(sc.cycles.shading_system)
        self.assertEqual(report["device"], "Cycles METAL (Test GPU)")

    def test_required_cpu_keeps_denoising_and_settings_on_cpu(self):
        sc = scene()
        report = self.apply(sc, device="CPU")
        self.assertEqual(sc.cycles.device, "CPU")
        self.assertFalse(sc.cycles.denoising_use_gpu)
        self.assertEqual(report["device"], "Cycles CPU")
        self.assertTrue(report["settings"][0].startswith("Cycles on the CPU"))
        self.assertIn("OpenImageDenoise on the CPU", report["settings"][1])
        self.assertEqual(self.prefs.probes, [])

    def test_auto_gpu_keeps_gpu_denoising(self):
        sc = scene()
        report = self.apply(sc)
        self.assertEqual(sc.cycles.device, "GPU")
        self.assertTrue(sc.cycles.denoising_use_gpu)
        self.assertEqual(report["device"], "Cycles METAL")

    def test_required_cpu_disables_final_gpu_denoising_and_restores_the_scene(self):
        sc = scene()
        sc.cycles.device = "GPU"
        sc.cycles.denoising_use_gpu = True
        report = self.apply(sc, preset="final", device="CPU")
        self.assertEqual(sc.cycles.device, "CPU")
        self.assertFalse(sc.cycles.denoising_use_gpu)
        self.assertEqual(report["device"], "Cycles CPU")
        self.saver.restore()
        self.assertEqual(sc.cycles.device, "GPU")
        self.assertTrue(sc.cycles.denoising_use_gpu)

    def test_missing_required_gpu_is_refused(self):
        self.prefs.available = []
        with self.assertRaisesRegex(self.R.DeviceUnavailable, "no METAL device"):
            self.apply(scene(), device="METAL")


class SlowEvaluationTests(unittest.TestCase):
    """blender-5: the slow-evaluation finding names what the render evaluated, as rendered."""

    setUp = RenderDeviceTests.setUp

    def gravel(self, points=2_000_000, faces=1280):
        pebble = NS(type="MESH", data=NS(polygons=[0] * faces))
        info = NS(type="OBJECT_INFO", inputs={"Object": NS(default_value=pebble)})
        mod = NS(type="NODES", show_render=True, node_group=NS(nodes=[NS(type="GROUP_INPUT"), info]))
        return NS(type="MESH", name="Gravel", hide_render=False, data=NS(vertices=[0] * points), modifiers=[mod])

    def test_planted_a_draft_with_capped_subdivision_and_a_big_scatter_names_the_scatter(self):
        sc = scene()
        sc.objects = [self.gravel()]
        copies = self.R.instance_costs(sc)
        self.assertEqual(copies, [{"object": "Gravel", "points": 2_000_000, "sourceFaces": 1280}])
        # The draft capped Hero to 0, so heaviest (read before restore) lists nothing.
        f = self.R.slow_evaluation(66.0, "draft", [], copies, 0)
        self.assertIn("Gravel (2,000,000 copies of 1,280 faces each)", f["message"])
        self.assertNotIn("Subsurf", f["message"])
        self.assertIn("lower scatter's count", f["hint"])
        self.assertNotIn("Drafts cap subdivision for you", f["hint"])

    def test_clean_a_final_with_heavy_subdivision_names_it_and_no_scatter(self):
        heavy = [{"object": "Hero", "modifier": "Sub", "type": "SUBSURF", "renderLevels": 6, "baseFaces": 4032, "estimatedSeconds": 0.8}]
        sc = scene()
        sc.objects = [self.gravel(points=500)]
        f = self.R.slow_evaluation(3.2, "final", heavy, self.R.instance_costs(sc), 0)
        self.assertIn("Hero (Subsurf level 6 in this render)", f["message"])
        self.assertNotIn("Gravel", f["message"])
        self.assertIn("Lower render levels", f["hint"])

    def test_clean_nothing_to_name_blames_nothing(self):
        f = self.R.slow_evaluation(1.1, "draft", [], [], 0)
        self.assertIn("Montage found no subdivision or large scatter to name", f["message"])
        self.assertNotIn("capped", f["hint"])


class FakePlatform:
    def __init__(self, gpu, vendor, renderer):
        self.gpu, self.vendor, self.renderer = gpu, vendor, renderer

    def _ready(self):
        if not self.gpu.ready:
            raise SystemError("GPU functions for drawing requires the gpu module to be initialized. See gpu.init.")

    def vendor_get(self):
        self._ready()
        return self.vendor

    def renderer_get(self):
        self._ready()
        return self.renderer


class FakeGpu:
    """Blender's gpu module as background Blender has it: its platform answers only after init()."""

    def __init__(self, vendor="NVIDIA Corporation", renderer="NVIDIA L40S", ready=False, init_fails=False):
        self.ready, self.init_fails, self.inits = ready, init_fails, 0
        self.platform = FakePlatform(self, vendor, renderer)

    def init(self):
        self.inits += 1
        if self.init_fails:
            raise RuntimeError("no GPU context")
        self.ready = True


class RendererTests(unittest.TestCase):
    """EEVEE on a required GPU: the renderer is asked for after gpu.init(), as background Blender needs."""

    setUp = RenderDeviceTests.setUp
    tearDown = RenderDeviceTests.tearDown

    def eevee(self, fake, device="OPTIX"):
        sc = scene()
        sc.render.engine = "BLENDER_EEVEE"
        report = {"settings": [], "changed": []}
        with patch.dict(sys.modules, {"gpu": fake}), patch.dict(os.environ, {"MONTAGE_BLENDER_DEVICE": device}):
            self.R.ensure_device(sc, self.saver, report)
        return report

    def test_clean_a_gpu_set_up_only_by_init_is_found(self):
        fake = FakeGpu()
        report = self.eevee(fake)
        self.assertEqual(fake.inits, 1)
        self.assertEqual(report["device"], "EEVEE on NVIDIA Corporation NVIDIA L40S")

    def test_clean_a_gpu_already_set_up_is_not_set_up_again(self):
        fake = FakeGpu(ready=True)
        self.eevee(fake)
        self.assertEqual(fake.inits, 0)

    def test_planted_a_gpu_that_cannot_be_set_up_is_refused(self):
        with self.assertRaisesRegex(self.R.DeviceUnavailable, "unavailable"):
            self.eevee(FakeGpu(init_fails=True))

    def test_clean_with_no_gpu_required_the_gpu_module_is_left_as_it_is(self):
        for device in ("", "CPU"):
            with self.subTest(device=device or "none"):
                fake = FakeGpu()
                report = self.eevee(fake, device)
                self.assertEqual(fake.inits, 0)
                self.assertEqual(report["device"], "EEVEE on an unknown renderer")

    def test_planted_a_software_renderer_after_init_is_refused(self):
        with self.assertRaisesRegex(self.R.DeviceUnavailable, "llvmpipe"):
            self.eevee(FakeGpu(vendor="Mesa", renderer="llvmpipe (LLVM 15.0.7, 256 bits)"))


class FinalDenoiseTests(unittest.TestCase):
    """On a required-GPU worker, a Cycles final denoises with OpenImageDenoise on the GPU unless the script chose otherwise."""

    def setUp(self):
        RenderDeviceTests.setUp(self)
        self.prefs.available = [("OPTIX", "NVIDIA L4")]

    tearDown = RenderDeviceTests.tearDown

    def apply(self, sc, preset="final", device="OPTIX", still=True):
        with patch.dict(os.environ, {"MONTAGE_BLENDER_DEVICE": device}):
            return self.R.apply(sc, preset, self.saver, still=still)

    def cycles_scene(self):
        sc = scene()
        sc.cycles.use_denoising = True
        sc.cycles.samples = 64
        sc.cycles.max_bounces = 12
        sc.cycles.diffuse_bounces = 4
        sc.cycles.glossy_bounces = 4
        sc.cycles.transmission_bounces = 12
        sc.cycles.transparent_max_bounces = 8
        sc.cycles.volume_bounces = 2
        sc.cycles.denoising_quality = "HIGH"
        sc.cycles.denoising_prefilter = "ACCURATE"
        sc.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        sc.render.use_persistent_data = True
        return sc

    def test_planted_required_optix_final_with_unset_oidn_enables_gpu_and_restores_unset(self):
        for still in (True, False):
            with self.subTest(still=still):
                sc = self.cycles_scene()
                self.assertFalse(sc.cycles.is_property_set("denoising_use_gpu"))
                report = self.apply(sc, still=still)
                self.assertEqual(sc.cycles.device, "GPU")
                self.assertTrue(sc.cycles.denoising_use_gpu)
                self.assertIn("OpenImageDenoise requested on the GPU", report["settings"])
                # Nothing else of the film's choice moves.
                self.assertEqual(sc.cycles.denoiser, "OPENIMAGEDENOISE")
                self.assertEqual(sc.cycles.denoising_quality, "HIGH")
                self.assertEqual(sc.cycles.denoising_prefilter, "ACCURATE")
                self.assertEqual(sc.cycles.denoising_input_passes, "RGB_ALBEDO_NORMAL")
                self.assertEqual(sc.cycles.samples, 64)
                self.assertEqual(
                    (sc.cycles.max_bounces, sc.cycles.diffuse_bounces, sc.cycles.glossy_bounces,
                     sc.cycles.transmission_bounces, sc.cycles.transparent_max_bounces, sc.cycles.volume_bounces),
                    (12, 4, 4, 12, 8, 2),
                )
                self.assertTrue(sc.render.use_persistent_data)
                self.saver.restore()
                self.assertFalse(sc.cycles.denoising_use_gpu)
                self.assertFalse(sc.cycles.is_property_set("denoising_use_gpu"))
                # A second final in the same Blender process still denoises on the GPU.
                report2 = self.apply(sc, still=still)
                self.assertTrue(sc.cycles.denoising_use_gpu)
                self.assertIn("OpenImageDenoise requested on the GPU", report2["settings"])
                self.saver.restore()
                self.assertFalse(sc.cycles.is_property_set("denoising_use_gpu"))

    def test_planted_cycles_draft_before_final_leaves_unset_denoising_use_gpu_unset(self):
        sc = self.cycles_scene()
        self.apply(sc, preset="cycles")
        self.assertTrue(sc.cycles.denoising_use_gpu)
        self.saver.restore()
        self.assertFalse(sc.cycles.denoising_use_gpu)
        self.assertFalse(sc.cycles.is_property_set("denoising_use_gpu"))
        report = self.apply(sc, preset="final")
        self.assertTrue(sc.cycles.denoising_use_gpu)
        self.assertIn("OpenImageDenoise requested on the GPU", report["settings"])

    def test_clean_explicit_false_stays_cpu_even_after_cycles_draft(self):
        sc = self.cycles_scene()
        sc.cycles.denoising_use_gpu = False
        self.assertTrue(sc.cycles.is_property_set("denoising_use_gpu"))
        self.apply(sc, preset="cycles")
        self.saver.restore()
        self.assertFalse(sc.cycles.denoising_use_gpu)
        self.assertTrue(sc.cycles.is_property_set("denoising_use_gpu"))
        report = self.apply(sc, preset="final")
        self.assertFalse(sc.cycles.denoising_use_gpu)
        self.assertIn("OpenImageDenoise requested on the CPU", report["settings"])
        self.assertNotIn("OpenImageDenoise requested on the GPU", report["settings"])
        self.saver.restore()
        self.assertFalse(sc.cycles.denoising_use_gpu)
        self.assertTrue(sc.cycles.is_property_set("denoising_use_gpu"))

    def test_clean_explicit_true_stays_gpu_and_authored(self):
        sc = self.cycles_scene()
        sc.cycles.denoising_use_gpu = True
        report = self.apply(sc, preset="final")
        self.assertTrue(sc.cycles.denoising_use_gpu)
        self.assertIn("OpenImageDenoise requested on the GPU", report["settings"])
        self.saver.restore()
        self.assertTrue(sc.cycles.denoising_use_gpu)
        self.assertTrue(sc.cycles.is_property_set("denoising_use_gpu"))

    def test_clean_denoising_off_is_untouched(self):
        sc = scene()
        report = self.apply(sc, preset="final")
        self.assertFalse(sc.cycles.use_denoising)
        self.assertFalse(sc.cycles.denoising_use_gpu)
        self.assertFalse(sc.cycles.is_property_set("denoising_use_gpu"))
        self.assertFalse(any("OpenImageDenoise" in s for s in report["settings"]))

    def test_clean_optix_denoiser_is_left_alone(self):
        sc = self.cycles_scene()
        sc.cycles.denoiser = "OPTIX"
        report = self.apply(sc, preset="final")
        self.assertEqual(sc.cycles.denoiser, "OPTIX")
        self.assertFalse(sc.cycles.denoising_use_gpu)
        self.assertFalse(sc.cycles.is_property_set("denoising_use_gpu"))
        self.assertFalse(any("OpenImageDenoise" in s for s in report["settings"]))

    def test_clean_eevee_and_workbench_are_untouched(self):
        for engine in ("BLENDER_EEVEE", "BLENDER_WORKBENCH"):
            with self.subTest(engine=engine):
                sc = self.cycles_scene()
                sc.render.engine = engine
                with patch.dict(sys.modules, {"gpu": FakeGpu(ready=True)}):
                    report = self.apply(sc, preset="final")
                self.assertFalse(sc.cycles.denoising_use_gpu)
                self.assertFalse(sc.cycles.is_property_set("denoising_use_gpu"))
                self.assertFalse(any("OpenImageDenoise" in s for s in report["settings"]))

    def test_clean_required_cpu_keeps_oidn_on_cpu_and_restores(self):
        for explicit in (None, True):
            with self.subTest(explicit=explicit):
                sc = self.cycles_scene()
                if explicit is not None:
                    sc.cycles.denoising_use_gpu = explicit
                report = self.apply(sc, preset="final", device="CPU")
                self.assertEqual(sc.cycles.device, "CPU")
                self.assertFalse(sc.cycles.denoising_use_gpu)
                self.assertIn("OpenImageDenoise requested on the CPU", report["settings"])
                self.saver.restore()
                if explicit is None:
                    self.assertFalse(sc.cycles.denoising_use_gpu)
                    self.assertFalse(sc.cycles.is_property_set("denoising_use_gpu"))
                else:
                    self.assertTrue(sc.cycles.denoising_use_gpu)
                    self.assertTrue(sc.cycles.is_property_set("denoising_use_gpu"))

    def test_clean_no_required_device_leaves_denoising_use_gpu_unchanged(self):
        for explicit, expected in ((None, "CPU"), (True, "GPU")):
            with self.subTest(explicit=explicit):
                sc = self.cycles_scene()
                sc.cycles.device = "GPU"
                if explicit is not None:
                    sc.cycles.denoising_use_gpu = explicit
                report = self.apply(sc, preset="final", device="")
                self.assertEqual(sc.cycles.denoising_use_gpu, bool(explicit))
                self.assertEqual(sc.cycles.is_property_set("denoising_use_gpu"), explicit is not None)
                self.assertIn("OpenImageDenoise requested on the %s" % expected, report["settings"])
                self.saver.restore()

    def test_planted_object_without_is_property_set_is_never_overridden(self):
        sc = scene()
        sc.cycles = NS(
            device="CPU", shading_system=False, use_denoising=True,
            denoiser="OPENIMAGEDENOISE", denoising_use_gpu=False,
        )
        report = self.apply(sc, preset="final")
        self.assertFalse(sc.cycles.denoising_use_gpu)
        self.assertIn("OpenImageDenoise requested on the CPU", report["settings"])

    def test_clean_final_animation_enables_persistent_data_when_unset_and_restores(self):
        sc = self.cycles_scene()
        sc.render = FakeCycles(dict(engine="CYCLES", resolution_x=64, resolution_y=36, resolution_percentage=100, use_persistent_data=False, use_motion_blur=False, film_transparent=False, image_settings=sc.render.image_settings))
        self.assertFalse(sc.render.is_property_set("use_persistent_data"))
        report = self.apply(sc, preset="final", still=False)
        self.assertTrue(sc.render.use_persistent_data)
        self.assertIn("persistent scene data across animation frames", report["settings"])
        self.saver.restore()
        self.assertFalse(sc.render.use_persistent_data)
        self.assertFalse(sc.render.is_property_set("use_persistent_data"))

    def test_clean_final_still_and_explicit_false_keep_persistent_data_off(self):
        sc_still = self.cycles_scene()
        sc_still.render = FakeCycles(dict(engine="CYCLES", resolution_x=64, resolution_y=36, resolution_percentage=100, use_persistent_data=False, use_motion_blur=False, film_transparent=False, image_settings=sc_still.render.image_settings))
        self.apply(sc_still, preset="final", still=True)
        self.assertFalse(sc_still.render.use_persistent_data)

        sc_explicit = self.cycles_scene()
        sc_explicit.render = FakeCycles(dict(engine="CYCLES", resolution_x=64, resolution_y=36, resolution_percentage=100, use_persistent_data=False, use_motion_blur=False, film_transparent=False, image_settings=sc_explicit.render.image_settings), assigned=("use_persistent_data",))
        self.apply(sc_explicit, preset="final", still=False)
        self.assertFalse(sc_explicit.render.use_persistent_data)

    def test_clean_scene_shot_cycles_defaults_and_raw_override(self):
        sc = self.cycles_scene()
        sc.cycles = FakeCycles(dict(samples=1, use_adaptive_sampling=False, adaptive_threshold=0.01, max_bounces=12, diffuse_bounces=4, glossy_bounces=4, transmission_bounces=12, transparent_max_bounces=8, volume_bounces=2, caustics_reflective=True, caustics_refractive=True, use_denoising=False))
        sc.render = NS(resolution_x=64, resolution_y=36, resolution_percentage=100, fps=24, fps_base=1.0, engine="BLENDER_EEVEE", film_transparent=False, use_persistent_data=False)
        sc.frame_start, sc.frame_end = 0, 95
        sc.view_settings = NS(view_transform="Standard")
        bpy = NS(context=NS(scene=sc))
        mathutils = NS(Euler=object, Matrix=object, Vector=object, noise=NS())
        path = Path(__file__).resolve().parents[1] / "montage" / "scene.py"
        spec = importlib.util.spec_from_file_location("montage.scene", path)
        mod = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"bpy": bpy, "bmesh": NS(), "mathutils": mathutils, "montage": NS(rgba=lambda x: x)}):
            spec.loader.exec_module(mod)
        mod.shot(engine="cycles", samples=48, adaptive_threshold=0.015)
        self.assertEqual(sc.render.engine, "CYCLES")
        self.assertEqual(sc.cycles.samples, 48)
        self.assertTrue(sc.cycles.use_adaptive_sampling)
        self.assertEqual(sc.cycles.adaptive_threshold, 0.015)
        self.assertEqual((sc.cycles.max_bounces, sc.cycles.diffuse_bounces, sc.cycles.glossy_bounces, sc.cycles.transmission_bounces, sc.cycles.transparent_max_bounces, sc.cycles.volume_bounces), (4, 2, 2, 4, 4, 0))
        self.assertFalse(sc.cycles.caustics_reflective)
        self.assertFalse(sc.cycles.caustics_refractive)
        self.assertTrue(sc.cycles.use_denoising)
        self.assertTrue(sc.render.use_persistent_data)


class SaverTests(unittest.TestCase):
    """A range sets its output path once per frame: one record, and restore still puts the film's own value back."""

    setUp = RenderDeviceTests.setUp

    def test_clean_a_path_set_once_per_frame_keeps_one_record_and_restores_the_original(self):
        sc = scene()
        sc.render.filepath = "//film/"
        saver = self.R.Saver()
        for f in range(240):
            saver.set(sc.render, "filepath", "/out/w%06d.png" % f)
        self.assertEqual(len(saver.items), 1)
        self.assertEqual(sc.render.filepath, "/out/w000239.png")
        saver.restore()
        self.assertEqual(sc.render.filepath, "//film/")
        self.assertEqual(saver.items, [])

    def test_clean_a_hashable_property_group_keeps_one_record_and_its_unset_state(self):
        sc = scene()
        saver = self.R.Saver()
        for v in (4, 8, 16):
            self.assertTrue(saver.set(sc.cycles, "samples", v))
        self.assertFalse(saver.set(sc.cycles, "samples", 16))
        self.assertEqual(len(saver.items), 1)
        saver.restore()
        self.assertEqual(sc.cycles.samples, 1)
        self.assertFalse(sc.cycles.is_property_set("samples"))

    def test_clean_after_restore_a_new_set_is_recorded_again(self):
        sc = scene()
        saver = self.R.Saver()
        saver.set(sc.render, "resolution_percentage", 50)
        saver.restore()
        saver.set(sc.render, "resolution_percentage", 25)
        self.assertEqual(len(saver.items), 1)
        saver.restore()
        self.assertEqual(sc.render.resolution_percentage, 100)


class DeviceCacheTests(unittest.TestCase):
    """Devices are probed once per runner process; each later call selects the found kind again (a load's factory reset clears it)."""

    setUp = RenderDeviceTests.setUp
    tearDown = RenderDeviceTests.tearDown

    def test_clean_a_second_render_does_not_probe_every_kind_again(self):
        self.prefs.available = [("CUDA", "Test NVIDIA GPU")]
        self.assertEqual(self.R._gpu_devices(), ("CUDA", ["Test NVIDIA GPU"]))
        probes = len(self.prefs.probes)
        self.assertEqual(self.prefs.probes, ["METAL", "OPTIX", "CUDA"])
        # A factory reset: the preferences forget the kind and the device list.
        self.prefs.compute_device_type, self.prefs.devices = "NONE", []
        self.assertEqual(self.R._gpu_devices(), ("CUDA", ["Test NVIDIA GPU"]))
        self.assertEqual(self.prefs.compute_device_type, "CUDA")
        self.assertEqual([(d.name, d.use) for d in self.prefs.devices], [("Test NVIDIA GPU", True)])
        self.assertEqual(len(self.prefs.probes), probes + 1)
        # Devices still listed: nothing is listed again.
        self.R._gpu_devices()
        self.assertEqual(len(self.prefs.probes), probes + 1)

    def test_planted_no_gpu_is_remembered_and_a_required_gpu_is_still_refused(self):
        self.prefs.available = []
        self.assertEqual(self.R._gpu_devices(), (None, []))
        self.assertEqual(self.R._gpu_devices(), (None, []))
        self.assertEqual(len(self.prefs.probes), len(self.R.GPU_KINDS))
        for _ in range(2):
            with self.assertRaisesRegex(self.R.DeviceUnavailable, "no OPTIX device"):
                self.apply(scene(), device="OPTIX")

    apply = RenderDeviceTests.apply


if __name__ == "__main__":
    unittest.main()
