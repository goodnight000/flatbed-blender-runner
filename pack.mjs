// SPDX-License-Identifier: GPL-3.0-or-later
// Packs Montage's Blender runner as its own artifact: montage-blender-runner-<VERSION>.zip, the
// toolchain item an installed Montage downloads on first Blender use (toolchain.lock.json pins its
// SHA-256). Deterministic: the same sources give the same bytes (sorted names, stored entries,
// fixed times and modes), so the pin can be checked against this folder.
//   node packages/blender-runner/pack.mjs [out-dir]
import { readdirSync, readFileSync, mkdirSync, writeFileSync } from "node:fs";
import { join, relative, sep } from "node:path";
import { crc32 } from "node:zlib";

export const HERE = import.meta.dirname;
/** Everything the runner needs at run time, and its licence; "flatbed.py" is the scene library's name from before the rename (it aliases the package). */
const INCLUDE = ["runner.py", "flatbed.py", "LICENSE", "README.md", "VERSION", "montage_runner", "montage"];

export function runnerVersion() {
  return readFileSync(join(HERE, "VERSION"), "utf8").trim();
}

export function runnerFiles() {
  const out = [];
  const walk = (p) => {
    const st = readdirSync(p, { withFileTypes: true });
    for (const e of st) {
      if (e.name === "__pycache__" || e.name.startsWith(".")) continue;
      const q = join(p, e.name);
      if (e.isDirectory()) walk(q);
      else if (e.isFile() && !e.name.endsWith(".pyc")) out.push(q);
    }
  };
  for (const name of INCLUDE) {
    const p = join(HERE, name);
    try {
      readdirSync(p);
      walk(p);
    } catch (e) {
      if (e.code !== "ENOTDIR") throw e;
      out.push(p);
    }
  }
  return out.map((p) => relative(HERE, p).split(sep).join("/")).sort();
}

/** The artifact's bytes: a zip of blender-runner/<file> entries, stored, 1980-01-01, mode 0644. */
export function packRunner() {
  const locals = [];
  const centrals = [];
  let offset = 0;
  const files = runnerFiles();
  for (const rel of files) {
    const data = readFileSync(join(HERE, ...rel.split("/")));
    const name = Buffer.from(`blender-runner/${rel}`);
    const crc = crc32(data) >>> 0;
    const lh = Buffer.alloc(30);
    lh.writeUInt32LE(0x04034b50, 0);
    lh.writeUInt16LE(20, 4);
    lh.writeUInt16LE(0x0800, 6); // UTF-8 names
    lh.writeUInt16LE(0, 8); // stored
    lh.writeUInt16LE(0, 10); // 00:00:00
    lh.writeUInt16LE(0x21, 12); // 1980-01-01
    lh.writeUInt32LE(crc, 14);
    lh.writeUInt32LE(data.length, 18);
    lh.writeUInt32LE(data.length, 22);
    lh.writeUInt16LE(name.length, 26);
    locals.push(lh, name, data);
    const ch = Buffer.alloc(46);
    ch.writeUInt32LE(0x02014b50, 0);
    ch.writeUInt16LE(0x0314, 4); // made by Unix, 2.0
    ch.writeUInt16LE(20, 6);
    ch.writeUInt16LE(0x0800, 8);
    ch.writeUInt16LE(0x21, 14);
    ch.writeUInt32LE(crc, 16);
    ch.writeUInt32LE(data.length, 20);
    ch.writeUInt32LE(data.length, 24);
    ch.writeUInt16LE(name.length, 28);
    ch.writeUInt32LE(((0o100644 << 16) >>> 0), 38);
    ch.writeUInt32LE(offset, 42);
    centrals.push(ch, name);
    offset += 30 + name.length + data.length;
  }
  const cd = Buffer.concat(centrals);
  const end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0);
  end.writeUInt16LE(files.length, 8);
  end.writeUInt16LE(files.length, 10);
  end.writeUInt32LE(cd.length, 12);
  end.writeUInt32LE(offset, 16);
  return Buffer.concat([...locals, cd, end]);
}

export function artifactName(version = runnerVersion()) {
  return `montage-blender-runner-${version}.zip`;
}

if (process.argv[1] && import.meta.filename === process.argv[1]) {
  const out = process.argv[2] ?? join(HERE, "dist");
  mkdirSync(out, { recursive: true });
  const bytes = packRunner();
  const file = join(out, artifactName());
  writeFileSync(file, bytes);
  const { createHash } = await import("node:crypto");
  console.log(JSON.stringify({ file, size: bytes.length, sha256: createHash("sha256").update(bytes).digest("hex") }));
}
