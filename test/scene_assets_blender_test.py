"""montage.scene's asset functions (§19) in a real Blender: model, hdri, surface, place_on_anchor, auto_frame, apply_grade.

Run inside Blender 5.2+:  blender -b --factory-startup --python packages/blender-runner/test/scene_assets_blender_test.py
Fixtures are made here (tiny meshes, 8-pixel maps, a two-material library); tests that read the asset
vault (MONTAGE_TEST_VAULT, or ~/Movies/reels/human-assets/vault) skip when it is not on the machine. Every guard has a planted fault and a clean case.
"""
import json
import math
import os
import sys
import tempfile
import time
import unittest

try:
    import bpy
except ImportError:
    raise unittest.SkipTest("needs Blender: blender -b --factory-startup --python " + __file__)
from bpy_extras.object_utils import world_to_camera_view
import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from montage import scene as S  # noqa: E402
from montage_runner import describe as D  # noqa: E402

VAULT = os.environ.get("MONTAGE_TEST_VAULT") or os.path.expanduser("~/Movies/reels/human-assets/vault")
TMP = tempfile.mkdtemp(prefix="montage-assets-")


def path(*p):
    return os.path.join(TMP, *p)


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    S._reset()


def box(root):
    lo, hi = S._bounds(root)
    return lo, hi


def near(a, b, tol=1e-4):
    return abs(a - b) <= tol


# ------------------------------------------------------------------------------------ fixtures


def build_product():
    """A bottle: body and label on one material, a cap on another, under one Empty. 2.3 m tall, off the origin."""
    root = S._link(bpy.data.objects.new("Product", None))
    root.location = (0.5, 0.3, 0.0)
    body_mat = S.look("plastic", color="#cc2222", name="Body mat")
    body = S.mesh("cylinder", size=(0.5, 0.5, 2.0), at=(0.5, 0.3, 1.0), look=body_mat, name="Body")
    cap = S.mesh("cylinder", size=(0.3, 0.3, 0.3), at=(0.5, 0.3, 2.15), look=S.look("metal", name="Cap mat"), name="Cap")
    label = S.mesh("cube", size=(0.55, 0.55, 0.4), at=(0.5, 0.3, 1.0), look=body_mat, name="Label")
    for o in (body, cap, label):
        o.parent = root
        o.matrix_parent_inverse = root.matrix_world.inverted()
    return root


def make_blocks():
    """product.glb, product.blend (collection PRODUCT), plank.glb/.blend (2 x 1 x 0.5), tall.blend (long in Y)."""
    reset()
    root = build_product()
    coll = bpy.data.collections.new("PRODUCT")
    bpy.context.scene.collection.children.link(coll)
    for o in [root] + list(root.children):
        for c in list(o.users_collection):
            c.objects.unlink(o)
        coll.objects.link(o)
    os.makedirs(path("assets"), exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=path("product.glb"), export_format="GLB")
    bpy.data.libraries.write(path("assets", "product.blend"), {coll})
    for name, size, at in (("plank", (2.0, 1.0, 0.5), (0, 0, 0.25)), ("tall", (1.0, 3.0, 1.0), (0, 0, 0.5))):
        reset()
        ob = S.mesh("cube", size=size, at=at, look=S.look("matte", name=name + " mat"), name=name)
        c = bpy.data.collections.new(name.upper())
        bpy.context.scene.collection.children.link(c)
        bpy.context.scene.collection.objects.unlink(ob)
        c.objects.link(ob)
        bpy.data.libraries.write(path(name + ".blend"), {c})
        if name == "plank":
            bpy.ops.export_scene.gltf(filepath=path("plank.glb"), export_format="GLB")
    # a pack with asset.json and a kit
    os.makedirs(path("pack", "kit"), exist_ok=True)
    os.makedirs(path("pack", "assets"), exist_ok=True)
    import shutil

    shutil.copy(path("assets", "product.blend"), path("pack", "assets", "product.blend"))
    with open(path("pack", "kit", "k.py"), "w") as f:
        f.write('def bind(root):\n    root["bound"] = root.get("bound", 0) + 1\n\ndef set_mood(root, mood):\n    root["mood"] = mood\n    return root\n')
    with open(path("pack", "asset.json"), "w") as f:
        json.dump({"id": "own/bottle", "kind": "model", "collection": "PRODUCT", "files": [{"path": "assets/product.blend", "role": "blend"}, {"path": "kit/k.py", "role": "kit"}]}, f)
    make_sky()


def make_sky():
    reset()
    img = bpy.data.images.new("t", 8, 4, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    px = []
    for _y in range(4):
        for x in range(8):
            px += [0.8, 0.1, 0.1, 1.0] if x < 4 else [0.1, 0.1, 0.8, 1.0]
    img.pixels = px
    img.filepath_raw, img.file_format = path("split.hdr"), "HDR"
    img.save()
    os.makedirs(path("sky"), exist_ok=True)
    os.replace(path("split.hdr"), path("sky", "split.hdr"))
    with open(path("sky", "asset.json"), "w") as f:
        json.dump({"id": "polyhaven/split", "kind": "hdri", "files": [{"path": "split.hdr", "role": "hdri"}]}, f)


def write_png(file, rgba_bytes, size=8):
    img = bpy.data.images.new("w", size, size, alpha=True, float_buffer=False)
    img.colorspace_settings.name = "Non-Color"
    img.pixels = [c / 255.0 for _ in range(size * size) for c in rgba_bytes]
    img.filepath_raw, img.file_format = file, "PNG"
    img.save()
    bpy.data.images.remove(img)


def uv_plane(size=2.0, at=(0, 0, 0)):
    me = bpy.data.meshes.new("UVPlane")
    h = size / 2
    me.from_pydata([(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0)], [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new(name="UVMap")
    for loop, c in zip(me.loops, [(0, 0), (1, 0), (1, 1), (0, 1)]):
        uv.data[loop.index].uv = c
    ob = S._link(bpy.data.objects.new("UVPlane", me))
    ob.location = at
    return ob


def render(w=16, h=16, samples=16, name="r.png"):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.device = samples, False, "CPU"
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = w, h, 100
    sc.view_settings.view_transform, sc.view_settings.look = "Standard", "None"
    sc.render.image_settings.file_format, sc.render.image_settings.color_mode = "PNG", "RGBA"
    sc.render.filepath = path(name)
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(path(name))
    img.colorspace_settings.name = "Non-Color"
    px = np.array(img.pixels[:], dtype=np.float64).reshape(h, w, 4)
    bpy.data.images.remove(img)
    return px


def oetf(c):
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def instances_of(ob, types=("MESH",)):
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    return [(i.object.original.name, i) for i in dg.object_instances if i.is_instance and i.parent and i.parent.original.name == ob.name and i.object.type in types]


def instance_names(ob, types=("MESH",)):
    """The source objects an object's instances are of (read at once: a depsgraph's instances go stale)."""
    return [n for n, _i in instances_of(ob, types)]


def in_view(root, cam=None):
    sc = bpy.context.scene
    cam = cam or sc.camera
    pts = S._corners([root])
    ndc = [world_to_camera_view(sc, cam, p) for p in pts]
    return ndc


class Base(unittest.TestCase):
    made = False

    @classmethod
    def setUpClass(cls):
        if not Base.made:
            make_blocks()
            Base.made = True

    def setUp(self):
        reset()


# --------------------------------------------------------------------------------------- model


class ModelTest(Base):
    def test_glb_fit_at_parts_and_provenance(self):
        root = S.model(path("product.glb"), at=(1, 2, 0), fit=(None, None, 0.24), name="Bottle")
        lo, hi = box(root)
        self.assertTrue(near(hi.z - lo.z, 0.24), (lo, hi))
        self.assertTrue(near((lo.x + hi.x) / 2, 1) and near((lo.y + hi.y) / 2, 2) and near(lo.z, 0), (lo, hi))
        self.assertEqual(root.name, "Bottle")
        self.assertTrue(near(root["montage_scale"], 0.24 / 2.3, 1e-3), root["montage_scale"])
        self.assertEqual(len(json.loads(root["montage_parts"])), 3)
        self.assertEqual(root["montage_asset"], "product")
        self.assertEqual({p.name for p in S._parts(root)}, set(json.loads(root["montage_parts"])))
        self.assertEqual(S.CREATED[root.name][0], os.path.realpath(__file__))
        self.assertEqual(len(bpy.data.libraries), 0)

    def test_blend_collection_and_asset_folder_with_kit(self):
        root = S.model(path("pack"), at=(0, 0, 0), mood="moody")
        self.assertEqual(root["montage_asset"], "own/bottle")
        self.assertEqual(root["bound"], 1)
        self.assertEqual(root["mood"], "moody")
        self.assertEqual(len(S._KITS[root.name]), 1)
        self.assertEqual(len(bpy.data.libraries), 0)
        S._reset()
        self.assertEqual(S._KITS, {})

    def test_unknown_setting_and_collection_are_refused(self):
        with self.assertRaisesRegex(TypeError, "unknown setting 'explodee'"):
            S.model(path("product.glb"), explodee=1)
        with self.assertRaisesRegex(KeyError, "no collection"):
            S.model(path("assets", "product.blend"), collection="NOPE")
        with self.assertRaises(FileNotFoundError):
            S.model(path("missing.glb"))

    def test_placement_rotate_up_fit_scale(self):
        a = S.model(path("plank.glb"), at=(2, 3, 0))
        lo, hi = box(a)
        self.assertTrue(near(hi.x - lo.x, 2) and near(hi.y - lo.y, 1) and near(hi.z - lo.z, 0.5), (lo, hi))
        self.assertTrue(near((lo.x + hi.x) / 2, 2) and near((lo.y + hi.y) / 2, 3) and near(lo.z, 0))
        b = S.model(path("plank.glb"), at=(-4, 1, 0.5), rotate=(0, 0, 90))
        lo, hi = box(b)
        self.assertTrue(near(hi.x - lo.x, 1) and near(hi.y - lo.y, 2), (lo, hi))
        self.assertTrue(near((lo.x + hi.x) / 2, -4) and near((lo.y + hi.y) / 2, 1) and near(lo.z, 0.5), (lo, hi))
        c = S.model(path("tall.blend"), up="y")
        lo, hi = box(c)
        self.assertTrue(near(hi.z - lo.z, 3) and near(lo.z, 0) and near(hi.y - lo.y, 1), (lo, hi))
        d = S.model(path("plank.glb"), fit=1.0)
        lo, hi = box(d)
        self.assertTrue(near(max(hi - lo), 1.0), (lo, hi))
        e = S.model(path("plank.glb"), fit=(0.5, 0.5, None), scale=2.0)
        lo, hi = box(e)
        self.assertTrue(near(hi.x - lo.x, 1.0), (lo, hi))
        with self.assertRaisesRegex(ValueError, "up="):
            S.model(path("plank.glb"), up="x")

    def test_two_loads_never_share_materials(self):
        a = S.model(path("product.glb"), name="A")
        b = S.model(path("product.glb"), at=(3, 0, 0), name="B")

        def mats(r):
            return {s.material.name: s.material for p in S._parts(r) for s in p.material_slots}

        ma, mb = mats(a), mats(b)
        self.assertEqual(len(ma), 2, "body and label share one copy, the cap has its own")
        self.assertFalse(set(ma) & set(mb))
        first = next(iter(ma.values()))
        first.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0, 1, 0, 1)
        for m in mb.values():
            self.assertNotEqual(tuple(m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value), (0, 1, 0, 1))

    def test_root_stands_for_its_parts_in_look_frame_auto_frame(self):
        root = S.model(path("product.glb"), at=(0, 0, 0))
        m = S.look("gold", on=root)
        self.assertTrue(all(p.material_slots[0].material == m and len(p.material_slots) == 1 for p in S._parts(root)))
        with self.assertRaisesRegex(TypeError, "cannot take a material"):
            S.look("gold", on=S._link(bpy.data.objects.new("Lonely", None)))
        S.camera(at=(0, -9, 1.5), aim=root, lens=50)
        S.frame(root, margin=0.1)
        ndc = in_view(root)
        xs, ys = [p.x for p in ndc], [p.y for p in ndc]
        self.assertTrue(min(xs) >= 0.1 - 1e-3 and max(xs) <= 0.9 + 1e-3 and min(ys) >= 0.1 - 1e-3 and max(ys) <= 0.9 + 1e-3, (min(xs), max(xs), min(ys), max(ys)))
        self.assertTrue(near(max(max(xs) - min(xs), max(ys) - min(ys)), 0.8, 0.01), (xs, ys))

    def test_auto_frame_fills_and_centres_either_argument_order(self):
        root = S.model(path("product.glb"), at=(0, 0, 0))
        cam = S.camera(at=(0, -9, 1.5), aim=root, lens=50)
        r = S.auto_frame(root, fill=0.6)
        self.assertEqual(sorted(r), sorted(["min_x", "max_x", "min_y", "max_y", "width_frac", "height_frac", "clipped"]))
        self.assertFalse(r["clipped"])
        self.assertEqual(len(cam.constraints), 0, "tracking is removed")
        self.assertTrue(near(max(r["width_frac"], r["height_frac"]), 0.6, 2e-3), r)
        self.assertTrue(near(r["min_x"], 1 - r["max_x"], 2e-3) and near(r["min_y"], 1 - r["max_y"], 2e-3), r)
        before = cam.matrix_world.translation.copy()
        r2 = S.auto_frame(cam, root, fill=0.6)
        self.assertTrue((cam.matrix_world.translation - before).length < 1e-4, "the swapped order gives the same shot")
        self.assertTrue(near(r2["width_frac"], r["width_frac"], 1e-3))
        r3 = S.auto_frame([root], fill=1.0, margin=0.1)
        self.assertTrue(near(max(r3["width_frac"], r3["height_frac"]), 0.8, 2e-3), r3)

    def test_auto_frame_refuses_no_camera_and_orthographic(self):
        root = S.model(path("product.glb"))
        with self.assertRaisesRegex(ValueError, "needs a camera"):
            S.auto_frame(root)
        S.camera(aim=root)
        S.lens(kind="ortho", fov=4)
        with self.assertRaisesRegex(ValueError, "perspective"):
            S.auto_frame(root)

    def test_array_and_scatter_instance_every_part(self):
        root = S.model(path("product.glb"), at=(1, 2, 0), fit=(None, None, 0.24))
        arr = S.array(root, 3, step=(1, 0, 0))
        self.assertEqual(len(instance_names(arr)), 9, "3 copies of 3 parts")
        lo, hi = box(arr)
        w = 0.5 * 0.24 / 2.3 * 1.1
        self.assertTrue(near(hi.x - lo.x, 2 + w, 0.01), (lo, hi))
        self.assertTrue(near(hi.z - lo.z, 0.24, 1e-3) and near(lo.z, 0, 1e-3), (lo, hi))
        self.assertTrue(near((lo.x + hi.x) / 2, 1, 0.01), "centred on the model")
        self.assertTrue(all(c.hide_render for c in root.children), "the sources are hidden")
        plank = S.model(path("plank.glb"), at=(10, 0, 0))
        sc = S.scatter([root, plank], count=6, area=(4, 4), seed=3, name="Both")
        n = len(instance_names(sc))
        self.assertGreater(n, 6, "parts of both models, not one object each")
        parents = set(instance_names(sc))
        self.assertTrue(any(p in parents for p in json.loads(root["montage_parts"])))
        self.assertTrue(any(p in parents for p in json.loads(plank["montage_parts"])), parents)
        one = S.scatter(root, count=5, area=(4, 4), name="One")
        self.assertEqual(len(instance_names(one)), 15)

    def test_single_object_array_is_unchanged(self):
        cube = S.mesh("cube", at=(1, 1, 1))
        arr = S.array(cube, 4, step=(2, 0, 0))
        self.assertEqual(len(instance_names(arr)), 4)
        lo, hi = box(arr)
        self.assertTrue(near(hi.x - lo.x, 7.0, 1e-3), (lo, hi))

    @unittest.skipUnless(os.path.isdir(VAULT + "/rtx-5090"), "needs the vault")
    def test_vault_gpu_binds_and_explodes_and_two_loads_differ(self):
        t0 = time.time()
        a = S.model(VAULT + "/rtx-5090", name="GPU A", explode=0.0)
        loaded = time.time() - t0
        lo0, hi0 = box(a)
        b = S.model(VAULT + "/rtx-5090", at=(1, 0, 0), name="GPU B", explode=1.0)
        lo1, hi1 = box(b)
        self.assertEqual(a.get("role"), "root", "the Empty the pack already has is the root")
        self.assertEqual(b["explode"], 1.0)
        self.assertEqual(a["explode"], 0.0)
        self.assertGreater(max(hi1 - lo1), max(hi0 - lo0) * 1.05, ((lo0, hi0), (lo1, hi1)))
        self.assertTrue(near((box(b)[0].z), 0.0, 1e-4))
        names_a = {s.material.name for p in a.children_recursive for s in p.material_slots if s.material}
        names_b = {s.material.name for p in b.children_recursive for s in p.material_slots if s.material}
        self.assertFalse(names_a & names_b)
        self.assertIn("GPU A", S._KITS)
        S.camera(at=(0, -1.2, 0.3), aim=a, lens=50)
        S.auto_frame(a, fill=0.7)
        ndc = in_view(a)
        self.assertTrue(all(-1e-3 <= p.x <= 1 + 1e-3 and -1e-3 <= p.y <= 1 + 1e-3 for p in ndc))
        print("vault GPU: %d parts, load %.2f s" % (len(S._parts(a)), loaded))
        parts = len(S._parts(a))
        arr = S.array(a, 2, step=(0.5, 0, 0))
        self.assertGreaterEqual(len(instance_names(arr)), 2 * parts)


# ---------------------------------------------------------------------------------------- hdri


class HdriTest(Base):
    def test_nodes_tags_and_rotation(self):
        w = S.hdri(path("sky"), strength=2.0, rotate=30, name="Sky A")
        self.assertEqual(w.name, "Sky A")
        nt = w.node_tree
        env = next(n for n in nt.nodes if n.type == "TEX_ENVIRONMENT")
        mp = next(n for n in nt.nodes if n.type == "MAPPING")
        bg = next(n for n in nt.nodes if n.type == "BACKGROUND")
        out = next(n for n in nt.nodes if n.type == "OUTPUT_WORLD")
        self.assertTrue(env.image.filepath.endswith("split.hdr"))
        self.assertTrue(near(mp.inputs["Rotation"].default_value[2], math.radians(30), 1e-6))
        self.assertEqual(bg.inputs["Strength"].default_value, 2.0)
        self.assertEqual(out.inputs["Surface"].links[0].from_node, bg)
        self.assertFalse(any(n.type == "MIX_SHADER" for n in nt.nodes))
        self.assertEqual(w["montage_asset"], "polyhaven/split")
        self.assertEqual(json.loads(w["montage_hdri"]), {"asset": "polyhaven/split", "file": path("sky", "split.hdr"), "strength": 2.0, "rotate": 30.0, "visible": True})
        self.assertIs(bpy.context.scene.world, w)

    def test_camera_sees_the_flat_colour_when_not_visible_and_rotation_turns_it(self):
        S.camera(at=(0, 0, 0), aim=(0, -1, 0), lens=20)
        S.hdri(path("sky"), strength=1.0, rotate=0, visible=True)
        seen = []
        for rot in (0, 180):
            S.hdri(path("sky"), rotate=rot)
            seen.append(render(8, 8, 1, "h%d.png" % rot)[4, 4, :3])
        self.assertGreater(abs(seen[0][0] - seen[1][0]), 0.5, "turning it 180 degrees swaps red for blue: %s" % (seen,))
        w = S.hdri(path("sky"), strength=1.0, visible=False, bg_color="#336699")
        self.assertTrue(any(n.type == "LIGHT_PATH" for n in w.node_tree.nodes) and any(n.type == "MIX_SHADER" for n in w.node_tree.nodes))
        px = render(8, 8, 1, "hf.png")[4, 4, :3]
        want = [oetf(c) for c in S.rgba("#336699")[:3]]
        self.assertTrue(np.allclose(px, want, atol=2 / 255), (px, want))
        self.assertFalse(json.loads(w["montage_hdri"])["visible"])
        # and it still lights: a white diffuse plane under the sky is not black
        S.mesh("plane", size=4, look="matte")
        S.camera(at=(0, 0, 3), aim=(0, 0, 0), lens=50, name="Top")
        self.assertGreater(render(8, 8, 8, "hl.png")[4, 4, :3].mean(), 0.05)
        self.assertEqual(json.loads(S.hdri(path("sky"), rotate=10)["montage_hdri"])["visible"], True, "a call replaces the last")

    def test_missing_file_and_bad_setting(self):
        with self.assertRaises(FileNotFoundError):
            S.hdri(path("nope.hdr"))
        with self.assertRaisesRegex(TypeError, "unknown setting"):
            S.hdri(path("sky"), strengthh=2)


# ------------------------------------------------------------------------------------- surface


def make_set(folder, **maps):
    os.makedirs(path(folder), exist_ok=True)
    for name, rgba_bytes in maps.items():
        write_png(path(folder, name), rgba_bytes)
    return path(folder)


class SurfaceTest(Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        reset()
        base = {"rock_diff_1k.png": (200, 60, 40, 255), "rock_rough_1k.png": (77, 77, 77, 255)}
        # The same tilted normal in both conventions: green is 77 in DirectX, 255 - 77 in OpenGL.
        make_set("dx", **base, **{"rock_nor_dx_1k.png": (190, 77, 230, 255)})
        make_set("gl", **base, **{"rock_nor_gl_1k.png": (190, 178, 230, 255)})
        make_set("full", **base, **{"rock_nor_gl_1k.png": (190, 178, 230, 255), "rock_disp_1k.png": (120, 120, 120, 255), "rock_metal_1k.png": (0, 0, 0, 255), "rock_ao_1k.png": (255, 255, 255, 255), "rock_alpha_1k.png": (255, 255, 255, 255)})
        make_set("arm", **{"wood_diff.png": (120, 80, 40, 255), "wood_arm.png": (255, 128, 64, 255)})
        make_set("nocolour", **{"rock_rough_1k.png": (77, 77, 77, 255), "rock_nor_gl_1k.png": (190, 178, 230, 255)})
        make_set("mislabelled", **base, **{"rock_nor_dx_1k.png": (190, 77, 230, 255)})
        with open(path("mislabelled", "asset.json"), "w") as f:
            json.dump({"id": "own/mislabelled", "files": [{"path": "rock_nor_dx_1k.png", "role": "normal_gl"}]}, f)
        # a two-material library in the shape of Pack 11 (named tint, roughness and emission nodes)
        reset()
        mats = []
        for nm in ("alpha-metal", "beta-glass"):
            m = bpy.data.materials.new(nm)
            m.use_nodes = True
            nt = m.node_tree
            p = nt.nodes["Principled BSDF"]
            for node_name, kind, sock, val in (("VAULT_TINT", "ShaderNodeRGB", "Base Color", (0.5, 0.5, 0.5, 1)), ("VAULT_ROUGHNESS", "ShaderNodeValue", "Roughness", 0.5), ("VAULT_EMISSION", "ShaderNodeValue", "Emission Strength", 0.0)):
                n = nt.nodes.new(kind)
                n.name = node_name
                n.outputs[0].default_value = val
                nt.links.new(n.outputs[0], p.inputs[sock])
            mats.append(m)
        bpy.data.libraries.write(path("lib.blend"), set(mats))

    def mats_nodes(self, m):
        return m.node_tree.nodes

    def test_maps_by_name_colour_spaces_and_directx_flip_nodes(self):
        m = S.surface(path("dx"), name="Rock")
        nodes = self.mats_nodes(m)
        p = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
        by_file = {os.path.basename(n.image.filepath): n for n in nodes if n.type == "TEX_IMAGE"}
        self.assertEqual(by_file["rock_diff_1k.png"].image.colorspace_settings.name, "sRGB")
        self.assertEqual(by_file["rock_rough_1k.png"].image.colorspace_settings.name, "Non-Color")
        self.assertEqual(by_file["rock_nor_dx_1k.png"].image.colorspace_settings.name, "Non-Color")
        self.assertEqual(p.inputs["Base Color"].links[0].from_node, by_file["rock_diff_1k.png"])
        self.assertEqual(p.inputs["Roughness"].links[0].from_node, by_file["rock_rough_1k.png"])
        nm = p.inputs["Normal"].links[0].from_node
        self.assertEqual(nm.type, "NORMAL_MAP")
        self.assertTrue(any(n.type == "MATH" and n.operation == "SUBTRACT" for n in nodes))
        self.assertTrue(any(n.type == "COMBINE_COLOR" for n in nodes))
        self.assertEqual(m["montage_asset"], "dx")
        self.assertEqual(json.loads(m["montage_maps"]), ["base_color", "normal_dx", "roughness"])
        g = S.surface(path("gl"))
        self.assertFalse(any(n.type == "MATH" for n in g.node_tree.nodes), "an OpenGL map is not flipped")

    def test_directx_flip_renders_like_its_opengl_twin_and_a_mislabelled_map_does_not(self):
        S.light("point", at=(1.4, 0.0, 0.5), aim=None, power=60, size=0.1)
        S.camera(at=(0, 0, 3), aim=(0, 0, 0), lens=35)
        plane = uv_plane(2.0)
        S.surface(path("dx"), on=plane)
        dx = render(24, 24, 16, "dx.png")
        S.surface(path("gl"), on=plane)
        gl = render(24, 24, 16, "gl.png")
        wrong = None
        S.surface(path("mislabelled"), on=plane)
        wrong = render(24, 24, 16, "wrong.png")
        self.assertLessEqual(np.abs(dx[..., :3] - gl[..., :3]).max() * 255, 2.0, "DirectX flipped matches OpenGL within 2 grey levels")
        self.assertGreater(np.abs(wrong[..., :3] - gl[..., :3]).max() * 255, 8.0, "a DirectX map read as OpenGL renders differently")

    def test_arm_height_displacement_opacity_and_ao(self):
        m = S.surface(path("full"), displace=0.05, name="Full")
        nodes = self.mats_nodes(m)
        p = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
        out = next(n for n in nodes if n.type == "OUTPUT_MATERIAL")
        self.assertEqual(out.inputs["Displacement"].links[0].from_node.type, "DISPLACEMENT")
        self.assertEqual(p.inputs["Normal"].links[0].from_node.type, "BUMP")
        self.assertEqual(p.inputs["Normal"].links[0].from_node.inputs["Normal"].links[0].from_node.type, "NORMAL_MAP", "bump chains after the normal map")
        self.assertTrue(p.inputs["Alpha"].is_linked and p.inputs["Metallic"].is_linked)
        self.assertNotIn("rock_ao_1k.png", [os.path.basename(n.image.filepath) for n in nodes if n.type == "TEX_IMAGE" and any(o.is_linked for o in n.outputs)], "ao is kept, not wired")
        self.assertIn("ao", json.loads(m["montage_maps"]))
        flat = S.surface(path("full"), name="Flat")
        self.assertFalse(next(n for n in flat.node_tree.nodes if n.type == "OUTPUT_MATERIAL").inputs["Displacement"].is_linked)
        a = S.surface(path("arm"))
        sep = next(n for n in a.node_tree.nodes if n.type == "SEPARATE_COLOR")
        p = next(n for n in a.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        self.assertEqual((p.inputs["Roughness"].links[0].from_socket.name, p.inputs["Roughness"].links[0].from_node), ("Green", sep))
        self.assertEqual((p.inputs["Metallic"].links[0].from_socket.name, p.inputs["Metallic"].links[0].from_node), ("Blue", sep))

    def test_planted_fault_a_set_without_base_colour_is_incomplete(self):
        with self.assertRaisesRegex(ValueError, r"surface_incomplete: missing base_color.*found normal_gl, roughness"):
            S.surface(path("nocolour"))
        with self.assertRaises(FileNotFoundError):
            S.surface(path("nowhere"))

    def test_uvs_or_box_projection_and_tiling_and_reuse(self):
        withuv, without = uv_plane(), S.mesh("plane", at=(5, 0, 0))
        a = S.surface(path("dx"), on=withuv, scale=3.0)
        tc = next(n for n in a.node_tree.nodes if n.type == "TEX_COORD")
        self.assertEqual(tc.outputs["UV"].links[0].to_node.type, "MAPPING")
        self.assertEqual(tuple(next(n for n in a.node_tree.nodes if n.type == "MAPPING").inputs["Scale"].default_value), (3.0, 3.0, 3.0))
        self.assertTrue(all(n.projection == "FLAT" for n in a.node_tree.nodes if n.type == "TEX_IMAGE"))
        b = S.surface(path("dx"), on=without, scale=3.0)
        self.assertIsNot(a, b)
        self.assertTrue(all(n.projection == "BOX" for n in b.node_tree.nodes if n.type == "TEX_IMAGE"))
        self.assertTrue(next(n for n in b.node_tree.nodes if n.type == "TEX_COORD").outputs["Generated"].links)
        self.assertIs(S.surface(path("dx"), scale=3.0, on=withuv), a, "the same call shares one material")
        self.assertEqual(withuv.material_slots[0].material, a)
        c = S.surface(path("dx"), scale=3.0, roughness=0.9, on=withuv)
        self.assertAlmostEqual(c.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value, 0.9, places=6)

    def test_surface_on_a_model_root_reaches_every_part(self):
        root = S.model(path("product.glb"))
        m = S.surface(path("dx"), on=root)
        self.assertTrue(all(p.material_slots[0].material == m for p in S._parts(root)))
        with self.assertRaisesRegex(TypeError, "cannot take a material"):
            S.surface(path("dx"), on=S._link(bpy.data.objects.new("Lonely", None)))

    def test_library_material_is_an_independent_copy_with_vault_overrides(self):
        cube = S.mesh("cube")
        a = S.surface(path("lib.blend") + "#alpha-metal", color="#336699", roughness=0.4, emission=2.0, on=cube)
        b = S.surface(path("lib.blend"), material="alpha-metal", color=(1, 0, 0))
        n = a.node_tree.nodes
        self.assertTrue(np.allclose(tuple(n["VAULT_TINT"].outputs[0].default_value), S.rgba("#336699"), atol=1e-6))
        self.assertTrue(near(n["VAULT_ROUGHNESS"].outputs[0].default_value, 0.4, 1e-6) and near(n["VAULT_EMISSION"].outputs[0].default_value, 2.0, 1e-6))
        self.assertEqual(tuple(b.node_tree.nodes["VAULT_TINT"].outputs[0].default_value), (1.0, 0.0, 0.0, 1.0))
        self.assertIsNot(a, b)
        self.assertEqual(cube.material_slots[0].material, a)
        self.assertEqual(a["montage_asset"].split("#")[-1], "alpha-metal")
        self.assertEqual(len(bpy.data.libraries), 0)
        self.assertEqual([m.name for m in bpy.data.materials if m.name.startswith("beta")], [], "only the one asked for is appended")
        p = S.surface(path("lib.blend"), material="beta-glass", transmission=1.0)
        self.assertEqual(p.node_tree.nodes["Principled BSDF"].inputs["Transmission Weight"].default_value, 1.0)
        with self.assertRaisesRegex(KeyError, r'has no material "gamma"; it has'):
            S.surface(path("lib.blend"), material="gamma")
        with self.assertRaisesRegex(ValueError, "say which material"):
            S.surface(path("lib.blend"))

    @unittest.skipUnless(os.path.isdir(VAULT + "/materials/assets"), "needs the vault")
    def test_vault_pack_11_library(self):
        cube = S.mesh("cube")
        m = S.surface(VAULT + "/materials", material="space-black-aluminum", color=(0.2, 0.3, 0.4), roughness=0.2, on=cube)
        self.assertTrue(np.allclose(tuple(m.node_tree.nodes["VAULT_TINT"].outputs[0].default_value)[:3], (0.2, 0.3, 0.4)))
        self.assertTrue(near(m.node_tree.nodes["VAULT_ROUGHNESS"].outputs[0].default_value, 0.2, 1e-6))
        m2 = S.surface(VAULT + "/materials/assets/master_materials.blend#mat:holographic-wire-grid")
        self.assertIsNot(m, m2)
        self.assertEqual(len(bpy.data.libraries), 0)
        self.assertFalse(m.asset_data)


# ---------------------------------------------------------------------------- place_on_anchor


class AnchorTest(Base):
    def make_set(self):
        sroot = S._link(bpy.data.objects.new("SetRoot", None))
        sroot.location, sroot.rotation_euler = (5, 1, 0), (0, 0, math.radians(30))
        table = S.mesh("cube", size=(3, 2, 0.8), at=(0, 0, 0.4), name="Table")
        table.parent = sroot
        anchor = S._link(bpy.data.objects.new("Anchor", None))
        anchor.parent = sroot
        anchor.location = (0.4, -0.3, 0.8)
        anchor["anchor_id"] = "anchor_hero"
        bpy.context.view_layer.update()
        return sroot, anchor

    def test_product_rests_centred_on_a_rotated_translated_set_anchor(self):
        sroot, anchor = self.make_set()
        product = S.model(path("product.glb"), at=(0, 0, 0), fit=(None, None, 0.24), name="Bottle")
        out = S.place_on_anchor(product, sroot)
        self.assertIs(out, product)
        want = anchor.matrix_world.translation
        lo, hi = box(product)
        self.assertTrue(near((lo.x + hi.x) / 2, want.x) and near((lo.y + hi.y) / 2, want.y) and near(lo.z, want.z), (lo, hi, want))
        self.assertTrue(near(hi.z - lo.z, 0.24), "the size is kept")
        S.place_on_anchor("Bottle", "SetRoot", z_align=False)
        self.assertTrue((product.matrix_world.translation - want).length < 1e-5, "z_align=False moves only the origin")

    def test_planted_fault_a_missing_anchor_names_the_ones_there_are(self):
        sroot, _a = self.make_set()
        product = S.model(path("product.glb"))
        with self.assertRaisesRegex(KeyError, r"no anchor \"anchor_nope\" in SetRoot; anchors: anchor_hero"):
            S.place_on_anchor(product, sroot, "anchor_nope")

    @unittest.skipUnless(os.path.isfile(VAULT + "/sets/assets/creator_studio_desk.blend"), "needs the vault")
    def test_vault_set_with_kit_mood_and_its_anchor(self):
        s = S.model(VAULT + "/sets/assets/creator_studio_desk.blend", mood="moody")
        self.assertEqual(s["mood"], "moody")
        self.assertEqual(s["set_id"], "creator_studio_desk")
        product = S.model(path("product.glb"), fit=(None, None, 0.24))
        S.place_on_anchor(product, s)
        want = next(o for o in s.children_recursive if o.get("anchor_id") == "anchor_hero").matrix_world.translation
        lo, hi = box(product)
        self.assertTrue(near(lo.z, want.z, 1e-4) and near((lo.x + hi.x) / 2, want.x, 1e-4), (lo, hi, want))


# ------------------------------------------------------------------------------ apply_grade


class GradeTest(Base):
    def group_nodes(self, sc):
        return [n for n in sc.compositing_node_group.nodes if n.type == "GROUP"]

    def test_five_presets_install_before_the_output_and_swap_in_place(self):
        sc = bpy.context.scene
        trees = []
        for i, name in enumerate(S._GRADE_PRESETS):
            node = S.apply_grade(name)
            self.assertEqual(node.node_tree["montage_grade"], name)
            gs = self.group_nodes(sc)
            self.assertEqual(len(gs), 1, "reapplying swaps, it does not stack")
            out = next(n for n in sc.compositing_node_group.nodes if n.type == "GROUP_OUTPUT")
            self.assertEqual(out.inputs["Image"].links[0].from_node, gs[0])
            self.assertEqual(gs[0].inputs["Image"].links[0].from_node.type, "R_LAYERS")
            trees.append(node.node_tree)
        self.assertEqual(len({t.name for t in trees}), 5)
        self.assertIs(S.apply_grade(sc, "warm_editorial").node_tree, trees[4], "(scene, preset) works and reuses the group")
        with self.assertRaisesRegex(ValueError, "apply_grade 'sepia': use apple_clean_studio"):
            S.apply_grade("sepia")

    def test_it_sits_after_fog_and_film_and_survives_their_rebuilds(self):
        sc = bpy.context.scene
        S.fog(0.3)
        S.apply_grade("dark_keynote_glare")
        gs = self.group_nodes(sc)
        self.assertEqual(len(gs), 1)
        up = gs[0].inputs["Image"].links[0].from_node
        self.assertEqual(up.type, "MIX", "the fog's mix feeds the grade")
        self.assertTrue(any(n.type == "R_LAYERS" for n in sc.compositing_node_group.nodes))
        S.film(bloom=0.4, vignette=0.2)
        gs = self.group_nodes(sc)
        self.assertEqual(len(gs), 1, "film() rebuilt the group and the grade came back")
        self.assertEqual(gs[0].node_tree["montage_grade"], "dark_keynote_glare")
        S.apply_grade("documentary_film")
        S.fog(0.5)
        self.assertEqual([g.node_tree["montage_grade"] for g in self.group_nodes(sc)], ["documentary_film"])
        S.film()
        self.assertEqual([g.node_tree["montage_grade"] for g in self.group_nodes(sc)], ["documentary_film"], "even when the film itself has nothing to build")

    def test_it_changes_the_picture(self):
        S.camera(at=(0, -4, 1), aim=(0, 0, 0.5), lens=50)
        S.sky("overcast")
        S.mesh("sphere", at=(0, 0, 0.5), look="plastic")
        plain = render(16, 16, 4, "plain.png")
        S.apply_grade("technical_blueprint")
        graded = render(16, 16, 4, "graded.png")
        self.assertGreater(np.abs(plain[..., :3] - graded[..., :3]).max(), 0.004)


# -------------------------------------------------------------------------------------- describe


class DescribeTest(Base):
    def test_a_root_is_its_parts_and_the_world_names_its_hdri(self):
        root = S.model(path("product.glb"), at=(0, 0, 0), name="Bottle")
        S.camera(at=(0, -9, 1.5), aim=root)
        S.auto_frame(root)
        S.hdri(path("sky"), strength=1.5)
        sc = bpy.context.scene
        d = D.describe(sc, [])
        o = next(x for x in d["objects"] if x["name"] == "Bottle")
        self.assertEqual(o["asset"], "product")
        self.assertEqual(o["parts"], 3)
        self.assertEqual(o["frame"], "in")
        self.assertTrue(near(o["box"]["max"][2] - o["box"]["min"][2], 2.3, 2e-2), o["box"])
        self.assertIn("frameBox", o)
        self.assertEqual(d["world"]["hdri"]["asset"], "polyhaven/split")
        self.assertEqual(d["world"]["hdri"]["strength"], 1.5)
        part = next(x for x in d["objects"] if x["name"] == "Body")
        self.assertNotIn("asset", part)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite)
    sys.stdout.flush()
    sys.exit(0 if result.wasSuccessful() else 1)
