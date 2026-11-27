# SPDX-License-Identifier: GPL-3.0-or-later
"""What a film can ask of a range (montage_one_call) and the refusals that keep a call per frame.

A range renders as one bpy.ops.render.render(write_still=True) per frame. EEVEE and Workbench read
the whole scene again on every call, and so does Cycles unless scene.render.use_persistent_data is on
(150 subdivided spheres on a CPU: EEVEE ~10 s of an 11.6 s frame before drawing;
docs/research/blender-loop.md). The runner cannot tell from the scene whether one animation call
draws what the loop draws, so it never decides that itself: a film asks, with
scene["montage_one_call"] = True, and so says its frames depend on the frame number alone.
The runner then checks only what it can know for certain and cheaply (refusals below), and keeps a
call per frame when one of them holds.
"""

# The scene custom property a film sets to ask for one render call per range (EEVEE and Workbench).
ONE_CALL_KEY = "montage_one_call"
ONE_CALL_ENGINES = ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "BLENDER_WORKBENCH")
# Handler lists a render never runs (Blender 5.3's bpy.app.handlers); every other list, a new one
# included, counts as run by a render.
QUIET_LISTS = frozenset(
    (
        "animation_playback_post",
        "animation_playback_pre",
        "annotation_post",
        "annotation_pre",
        "blend_import_post",
        "blend_import_pre",
        "exit_pre",
        "load_factory_preferences_post",
        "load_factory_startup_post",
        "load_post",
        "load_post_fail",
        "load_pre",
        "object_bake_cancel",
        "object_bake_complete",
        "object_bake_pre",
        "redo_post",
        "redo_pre",
        "save_post",
        "save_post_fail",
        "save_pre",
        "translation_update_post",
        "undo_post",
        "undo_pre",
        "version_update",
        "xr_session_start_pre",
    )
)


def asks_one_call(scene):
    """Whether the film set scene["montage_one_call"] = True (or 1)."""
    try:
        v = scene.get(ONE_CALL_KEY)
    except Exception:  # noqa: BLE001 - a scene without custom properties asks for nothing
        return False
    return v is True or (type(v) is int and v == 1)


def refusals(scene, handlers, runners):
    """Why a range whose film asked for one call keeps a call per frame anyway: a list of
    {"code", "message", "hint"}, empty when it may render in one call. `runners` maps a handler
    list's name to the handler objects that are Blender's or the runner's; any other object on a
    list a render runs is the film's, whatever its code or module say."""
    out = []
    lists = []
    for name in sorted(dir(handlers)):
        if name.startswith("_") or name in QUIET_LISTS:
            continue
        lst = getattr(handlers, name, None)
        if not isinstance(lst, list):
            continue
        own = runners.get(name, ())
        if any(not any(fn is x for x in own) for fn in lst):
            lists.append(name)
    if lists:
        out.append(
            {
                "code": "blender_one_call_handler",
                "message": "the film has a handler on %s, which one call runs fewer times than a call per frame" % ", ".join(lists),
                "hint": 'Animate with keyframes, drivers, constraints or modifiers instead of on_frame or other handlers, or remove scene["%s"].' % ONE_CALL_KEY,
            }
        )
    if getattr(scene, "frame_step", 1) != 1:
        out.append({"code": "blender_one_call_frame_step", "message": "the scene's frame_step is %d" % scene.frame_step, "hint": "Set frame_step to 1; a range already names each frame it renders."})
    if getattr(scene.render, "use_multiview", False):
        out.append(
            {
                "code": "blender_one_call_stereo",
                "message": "scene.render.use_multiview is enabled (stereo or multiview output)",
                "hint": 'Turn off scene.render.use_multiview, or remove scene["%s"].' % ONE_CALL_KEY,
            }
        )
    return out
