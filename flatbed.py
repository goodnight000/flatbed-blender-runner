# SPDX-License-Identifier: GPL-3.0-or-later
"""The scene library's name before the product was renamed Montage (scripts/rename-montage.ts).

Films written then say `from flatbed import ...` and `from flatbed.scene import *`; both still work,
for one release, because this module puts the `montage` package and its scene library in their
place. New scripts import `montage`.
"""
import sys

import montage
import montage.scene

sys.modules["flatbed"] = montage
sys.modules["flatbed.scene"] = montage.scene
