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


def scene(osl=False):
    cycles = NS(
        device="CPU", shading_system=osl, samples=1, max_bounces=1,
        diffuse_bounces=1, glossy_bounces=1, transmission_bounces=1,
        transparent_max_bounces=1, volume_bounces=0, use_adaptive_sampling=False,
        adaptive_threshold=0.01, adaptive_min_samples=0, use_denoising=False,
        denoiser="OPENIMAGEDENOISE", denoising_use_gpu=False,
        denoising_quality="HIGH", denoising_prefilter="ACCURATE",
        caustics_reflective=False, caustics_refractive=False, sample_clamp_indirect=0,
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


if __name__ == "__main__":
    unittest.main()
