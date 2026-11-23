# SPDX-License-Identifier: GPL-3.0-or-later
"""The request loop.

Wire format: each message is a 4-byte big-endian length, then that many bytes of UTF-8 JSON.
Requests: {"v": 1, "id": n, "op": name, "deadlineMs": ms, ...}. Replies: {"id": n, "ok": true, ...}
or {"id": n, "ok": false, "error": {...}}. Nothing is written to stdout for the daemon: Blender and
add-ons print there, and the daemon keeps stdout and stderr only as a log tail for errors.
"""
import faulthandler
import json
import math
import os
import socket
import struct
import sys
import threading
import time

PROTOCOL = 1
MAX_FRAME = 64 << 20


def _args(argv):
    out = {}
    i = 0
    while i < len(argv):
        if argv[i].startswith("--") and i + 1 < len(argv):
            out[argv[i][2:]] = argv[i + 1]
            i += 2
        else:
            i += 1
    return out


class Conn:
    def __init__(self, path):
        self.s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.s.connect(path)

    def _exact(self, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = self.s.recv(n - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf)

    def recv(self):
        head = self._exact(4)
        if head is None:
            return None
        (n,) = struct.unpack(">I", head)
        if n > MAX_FRAME:
            raise ValueError("frame too large")
        body = self._exact(n)
        return None if body is None else json.loads(body.decode("utf-8"))

    def send(self, obj):
        data = json.dumps(_finite(obj), allow_nan=False, default=str).encode("utf-8")
        self.s.sendall(struct.pack(">I", len(data)) + data)


def _finite(o):
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    return o


def _watch_parent(ppid):
    # The daemon may die without saying so (kill -9): leave with it, so no Blender is left behind.
    while True:
        time.sleep(0.5)
        if os.getppid() != ppid:
            os._exit(3)


def main(argv):
    args = _args(argv)
    from . import handlers

    threading.Thread(target=_watch_parent, args=(os.getppid(),), daemon=True).start()
    conn = Conn(args["socket"])
    state = handlers.State(token=args.get("token", ""), protocol=PROTOCOL)
    while True:
        req = conn.recv()
        if req is None:
            break
        rid = req.get("id")
        op = req.get("op")
        deadline = req.get("deadlineMs")
        if deadline:
            # A hung script is dumped to stderr (the daemon's log tail) before the daemon kills us.
            faulthandler.dump_traceback_later(max(0.05, deadline / 1000.0), exit=False, file=sys.__stderr__)
        try:
            fn = handlers.HANDLERS.get(op)
            if fn is None:
                res = {"id": rid, "ok": False, "error": {"code": "runner_unknown_request", "type": "ValueError", "message": "unknown request %r" % op, "stage": op}}
            else:
                res = {"id": rid, "ok": True}
                res.update(fn(state, req))
        except handlers.RunnerError as e:
            res = {"id": rid, "ok": False, "error": e.info}
        except Exception as e:  # noqa: BLE001 - every failure goes back as data
            from . import errors

            res = {"id": rid, "ok": False, "error": errors.describe(e, state.roots_for_errors(), stage=op or "?")}
        finally:
            if deadline:
                faulthandler.cancel_dump_traceback_later()
        sys.stdout.flush()
        conn.send(res)
        handlers.after_reply(state)
        if op == "quit":
            break
