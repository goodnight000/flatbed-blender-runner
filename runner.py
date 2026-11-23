# Montage's Blender runner: the only Montage code that imports bpy.
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Started by the daemon as:
#   Blender -b --factory-startup --python-exit-code 1 -P runner.py -- --socket <path> --token <t>
# It connects back to the daemon's Unix socket and serves requests on Blender's main thread
# until told to quit or the socket closes. See montage_runner/main.py for the protocol.
import os
import sys

# Blender's Python ignores PYTHONDONTWRITEBYTECODE; never write caches beside the runner or into a tree's view.
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.realpath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from montage_runner.main import main  # noqa: E402

main(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
