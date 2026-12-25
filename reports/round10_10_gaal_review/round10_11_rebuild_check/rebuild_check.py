"""Is the accelerator wheel committed in the repository what the committed source builds?

Compares the wheel committed under `crates/vesuvius_fast/wheels/` with a wheel rebuilt from the committed
source, in three ways:

1. the two files: wheel members, sections, imported functions;
2. the machine code, function by function: two functions count as the same code when their bytes are equal,
   or when they differ only in 4-byte address fields that point at the same named place, or at the same
   constant bytes, in both builds;
3. two replays of the 90 ribbed rows of Part R of Note 011, one under each binary (written by
   `rebuilt_rows.py`): every leaf of the record and every matrix handed to the committed envelope.

It reads files and asks the installed tools for their versions.  It writes one file, the record, next to
itself.  The rebuilt wheel is not kept in the repository: its digests are in the record.

It also counts the paths of the build machine that each binary holds (counts only: no name is written), and,
when a third wheel built with `--remap-path-prefix` is given, checks that it holds none and that a replay
under it equals the replay under the committed wheel.  If `weaver_checks_under_rebuild.py` was run, its output
is read too: Weaver's own parity script and test files under the rebuilt binary.

    python -B rebuild_check.py --rebuilt-wheel <path> [--second-rebuild <path>] [--remapped-wheel <path>]
                               [--channel-manifest <toml>] [--installer <exe>]
                               [--build-command "<text>"] [--remap-command "<text>"]
"""
from __future__ import annotations

import argparse
import bisect
import collections
import hashlib
import json
import re
import struct
import subprocess
import sys
import tomllib
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
WHEEL_NAME = "vesuvius_fast-0.1.0-cp312-abi3-win_amd64.whl"
SHIPPED = REPO / "crates" / "vesuvius_fast" / "wheels" / WHEEL_NAME
RECORDING = HERE.parent / "round10_11_note011" / "n11_posthoc_backend_difference_calls.json"
MATH_DLL = "api-ms-win-crt-math-l1-1-0.dll"
HOST = "x86_64-pc-windows-gnullvm"


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def utc(ts: float | None = None) -> str:
    d = datetime.now(timezone.utc) if ts is None else datetime.fromtimestamp(ts, timezone.utc)
    return d.strftime("%Y-%m-%dT%H:%M:%SZ")


# ----------------------------------------------------------------------------------------------------------------
# the binary
# ----------------------------------------------------------------------------------------------------------------


class Image:
    """The extension module of a wheel: sections, COFF symbols and imports."""

    def __init__(self, b: bytes):
        self.b = b
        pe = struct.unpack_from("<I", b, 0x3C)[0]
        assert b[pe:pe + 4] == b"PE\0\0"
        self.pe = pe
        nsec, self.timestamp, symptr, nsyms = struct.unpack_from("<HIII", b, pe + 6)
        opt_size = struct.unpack_from("<H", b, pe + 20)[0]
        opt = pe + 24
        assert struct.unpack_from("<H", b, opt)[0] == 0x20B, "a 64-bit image is expected"
        self.linker_version = "%d.%d" % struct.unpack_from("<BB", b, opt + 2)
        so = opt + opt_size
        self.secs = []
        for i in range(nsec):
            name = b[so + 40 * i: so + 40 * i + 8].rstrip(b"\0").decode(errors="replace")
            vsize, vaddr, rsize, raddr = struct.unpack_from("<IIII", b, so + 40 * i + 8)
            self.secs.append((name, vaddr, vsize, raddr, rsize))
        strtab = symptr + 18 * nsyms
        syms = []
        i = 0
        while i < nsyms:
            e = b[symptr + 18 * i: symptr + 18 * i + 18]
            if e[:4] == b"\0\0\0\0":
                off = struct.unpack_from("<I", e, 4)[0]
                name = b[strtab + off: b.index(b"\0", strtab + off)].decode(errors="replace")
            else:
                name = e[:8].rstrip(b"\0").decode(errors="replace")
            value, secnum, _typ, _sclass, naux = struct.unpack_from("<IhHBB", e, 8)
            if 0 < secnum <= len(self.secs):
                sec = self.secs[secnum - 1]
                syms.append((sec[1] + value, sec[0], name))
            i += 1 + naux
        syms.sort()
        self.syms = syms
        self.addrs = [s[0] for s in syms]
        self.n_symbols = nsyms
        imp_rva = struct.unpack_from("<I", b, opt + 112 + 8)[0]
        self.imports: dict[str, list[str]] = {}
        p = self._off(imp_rva)
        while True:
            ilt, _, _, name_rva, iat = struct.unpack_from("<IIIII", b, p)
            if not (ilt or name_rva or iat):
                break
            funcs = []
            t = self._off(ilt or iat)
            while True:
                v = struct.unpack_from("<Q", b, t)[0]
                if v == 0:
                    break
                funcs.append(f"#{v & 0xFFFF}" if v >> 63 else self._cstr(self._off(v & 0x7FFFFFFF) + 2))
                t += 8
            self.imports[self._cstr(self._off(name_rva)).lower()] = sorted(funcs)
            p += 20

    def _cstr(self, o: int) -> str:
        return self.b[o: self.b.index(b"\0", o)].decode(errors="replace")

    def sec_of(self, rva: int):
        for s in self.secs:
            if s[1] <= rva < s[1] + max(s[2], s[4]):
                return s
        return None

    def _off(self, rva: int) -> int:
        s = self.sec_of(rva)
        assert s is not None, hex(rva)
        return s[3] + (rva - s[1])

    def bytes_at(self, rva: int, n: int) -> bytes | None:
        s = self.sec_of(rva)
        if s is None or rva - s[1] + n > s[4]:
            return None
        o = s[3] + (rva - s[1])
        return self.b[o: o + n]

    def section_bytes(self, name: str) -> bytes:
        s = [x for x in self.secs if x[0] == name][0]
        return self.b[s[3]: s[3] + min(s[2], s[4])]

    def place(self, rva: int):
        """(section, name of the nearest symbol at or before, offset from it), or None outside the image."""
        s = self.sec_of(rva)
        if s is None:
            return None
        k = bisect.bisect_right(self.addrs, rva) - 1
        if k < 0 or self.syms[k][1] != s[0]:
            return (s[0], "", rva - s[1])
        return (s[0], without_llvm_suffix(self.syms[k][2]), rva - self.syms[k][0])

    def functions(self) -> list[dict[str, Any]]:
        text = [s for s in self.secs if s[0] == ".text"][0]
        groups: dict[int, list[str]] = collections.OrderedDict()
        for a, sec, n in self.syms:
            if sec == ".text":
                groups.setdefault(a, []).append(n)
        starts = list(groups)
        end = text[1] + text[2]
        return [{"rva": a, "size": (starts[k + 1] if k + 1 < len(starts) else end) - a, "names": sorted(groups[a])} for k, a in enumerate(starts)]

    def timestamp_zeroed_sha256(self) -> str:
        b = bytearray(self.b)
        b[self.pe + 8: self.pe + 12] = b"\0\0\0\0"
        return sha(bytes(b))


def is_rust(name: str) -> bool:
    return name.startswith("_R")


def without_llvm_suffix(name: str) -> str:
    """LLVM gives a local symbol it promotes during thin LTO a suffix made from a hash of its module.  The hash moves when
    a source path moves, so two builds of the same source under different paths agree only without it."""
    return re.sub(r"\.llvm\.\d+\Z", "", name)


def crate_of(name: str) -> str:
    """The first crate a v0-mangled Rust symbol names."""
    m = re.search(r"Cs[0-9A-Za-z]+_(\d+)", name)
    if not m:
        return "(no crate)"
    n = int(m.group(1))
    start = m.end() + (1 if name[m.end(): m.end() + 1] == "_" else 0)  # a name that begins with "_" or a digit is written after a "_" separator
    return name[start: start + n]


def crate_hashes(names: set[str]) -> set[str]:
    return {m for n in names for m in re.findall(r"Cs([0-9A-Za-z]+)_\d", n)}


def build_machine_paths(pyd: bytes) -> dict[str, Any]:
    """Paths under a Windows user folder that the build left in the binary.  Counts only: no name is written."""
    found = re.findall(rb"[A-Za-z]:[\\/]Users[\\/]([^\\/\x00-\x1f\"<>|:*?]{1,64})[\\/]([^\\/\x00-\x1f]{0,24})", pyd)
    names = {f[0].lower() for f in found}
    me = Path.home().name.lower().encode()
    return {
        "paths_under_a_user_folder": len(found), "of_which_under_the_cargo_folder": sum(f[1].lower() == b".cargo" for f in found), "distinct_user_folder_names": len(names),
        "the_name_is_that_of_the_user_running_this_check": (names == {me}) if names else None,
        "other_occurrences_of_the_name_of_the_user_running_this_check": pyd.lower().count(me) - sum(f[0].lower() == me for f in found),
    }


def same_code(A: Image, fa: dict[str, Any], B: Image, fb: dict[str, Any]) -> tuple[str, Any]:
    """('identical' | 'address fields only' | 'different', detail)."""
    if fa["size"] != fb["size"]:
        return "different", f"size {fa['size']} against {fb['size']}"
    x, y = A.bytes_at(fa["rva"], fa["size"]), B.bytes_at(fb["rva"], fb["size"])
    if x is None or y is None:
        return "different", "not in the file"
    if x == y:
        return "identical", None
    n, i, lo = len(x), 0, 0
    by_symbol = by_constant = 0
    while i < n:
        if x[i] == y[i]:
            i += 1
            continue
        for w in range(max(lo, i - 3), min(i, n - 4) + 1):  # a 4-byte field that contains byte i and starts after the last field
            ta = fa["rva"] + w + 4 + struct.unpack_from("<i", x, w)[0]
            tb = fb["rva"] + w + 4 + struct.unpack_from("<i", y, w)[0]
            pa, pb = A.place(ta), B.place(tb)
            if pa is None or pb is None:
                continue
            if pa == pb and pa[1] != "":
                by_symbol += 1
            elif pa[0] == pb[0] and pa[0] != ".text" and any(A.bytes_at(ta + k, 16) is not None and A.bytes_at(ta + k, 16) == B.bytes_at(tb + k, 16) for k in (0, 1, 2, 4)):
                by_constant += 1  # the same constant bytes; k allows for an immediate operand after the field
            else:
                continue
            i = lo = w + 4
            break
        else:
            return "different", f"at offset {i} of {n}"
    return "address fields only", {"fields_pointing_at_the_same_symbol": by_symbol, "fields_pointing_at_the_same_constant_bytes": by_constant}


def compare_functions(A: Image, B: Image, first: str = "shipped", second: str = "rebuilt") -> dict[str, Any]:
    by_a, by_b = collections.defaultdict(list), collections.defaultdict(list)
    for f in A.functions():
        by_a[without_llvm_suffix(f["names"][0])].append(f)
    for f in B.functions():
        by_b[without_llvm_suffix(f["names"][0])].append(f)
    groups: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    fields = collections.Counter()
    not_same = []
    rust_of_another_size = 0
    for name in sorted(set(by_a) | set(by_b)):
        la, lb = by_a.get(name, []), by_b.get(name, [])
        g = ("rust: " + crate_of(name)) if is_rust(name) else "not rust (C runtime and unwinder)"
        if len(la) != len(lb):
            v = f"only in the {first} binary" if not lb else (f"only in the {second} binary" if not la else f"{len(la)} against {len(lb)} of that name")
            groups[g]["in one build only"] += max(len(la), len(lb))
            not_same.append({"name": name, "verdict": v, "bytes_" + first: sum(f["size"] for f in la), "bytes_" + second: sum(f["size"] for f in lb)})
            continue
        for fa, fb in zip(la, lb):
            v, detail = same_code(A, fa, B, fb)
            groups[g][v] += 1
            groups[g][v + ", bytes"] += fa["size"]
            if v == "address fields only":
                fields.update(detail)
            if v == "different":
                rust_of_another_size += is_rust(name) and fa["size"] != fb["size"]
                not_same.append({"name": name, "verdict": "different: " + str(detail), "bytes_" + first: fa["size"], "bytes_" + second: fb["size"]})

    def total(pred) -> dict[str, int]:
        c = collections.Counter()
        for g, v in groups.items():
            if pred(g):
                c.update(v)
        return {k: c[k] for k in ("identical", "address fields only", "different", "in one build only", "identical, bytes", "address fields only, bytes", "different, bytes")}

    return {
        f"functions_in_the_{first}_binary": len(A.functions()), f"functions_in_the_{second}_binary": len(B.functions()),
        "rust": total(lambda g: g.startswith("rust")), "not_rust": total(lambda g: not g.startswith("rust")),
        "rust_functions_of_another_size": int(rust_of_another_size),
        "by_group": {g: dict(sorted(v.items())) for g, v in sorted(groups.items(), key=lambda kv: -(kv[1]["identical, bytes"] + kv[1]["address fields only, bytes"]))},
        "address_fields_accepted": dict(fields),
        "not_the_same_code_or_in_one_build_only": not_same,
    }


# ----------------------------------------------------------------------------------------------------------------
# the wheels
# ----------------------------------------------------------------------------------------------------------------


def wheel(path: Path) -> tuple[dict[str, Any], Image, zipfile.ZipFile]:
    raw = path.read_bytes()
    z = zipfile.ZipFile(path)
    pyd = z.read([n for n in z.namelist() if n.endswith(".pyd")][0])
    im = Image(pyd)
    gen = [ln for ln in z.read([n for n in z.namelist() if n.endswith("/WHEEL")][0]).decode().splitlines() if ln.startswith("Generator")]
    commits = sorted({m.decode() for m in re.findall(rb"/rustc/([0-9a-f]{40})", pyd)})
    info = {
        "wheel_sha256": sha(raw), "wheel_bytes": len(raw), "generator": gen[0].split(":", 1)[1].strip() if gen else None,
        "binary_sha256": sha(pyd), "binary_bytes": len(pyd), "binary_sha256_with_the_timestamp_zeroed": im.timestamp_zeroed_sha256(),
        "linked_at_utc": utc(im.timestamp), "linker_version_field": im.linker_version, "compiler_commits_named_in_the_binary": commits,
        "sections": [{"name": s[0], "bytes": s[2]} for s in im.secs], "coff_symbols": im.n_symbols,
        "paths_of_the_build_machine_in_the_binary": build_machine_paths(pyd),
        "paths_of_the_build_machine_in_the_other_members_of_the_wheel": build_machine_paths(b"\0".join(z.read(n) for n in sorted(z.namelist()) if not n.endswith(".pyd"))),
        "folder_the_crate_was_built_in_by_the_bundled_dependency_list": crate_folder(z),
    }
    return info, im, z


def crate_folder(z: zipfile.ZipFile) -> str | None:
    """The folder of the crate as the dependency list bundled in the wheel names it.  A folder under a user folder is not written out."""
    boms = [n for n in z.namelist() if n.endswith("cyclonedx.json")]
    if not boms:
        return None
    ref = json.loads(z.read(boms[0])).get("metadata", {}).get("component", {}).get("bom-ref", "")
    m = re.match(r"path\+file:///(.+?)#", ref)
    if not m:
        return None
    return "<a folder under a user folder>" if re.match(r"[A-Za-z]:/Users/", m.group(1)) else m.group(1)


# ----------------------------------------------------------------------------------------------------------------
# the two replays
# ----------------------------------------------------------------------------------------------------------------


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return (a != a and b != b) or (a == b and bool(np.signbit(a)) == bool(np.signbit(b)))
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(p, q) for p, q in zip(a, b))
    return type(a) is type(b) and a == b


def compare_rows(pa: Path, pb: Path, recording: Path, la: str = "shipped", lb: str = "rebuilt") -> dict[str, Any]:
    da, db = json.loads(pa.read_text(encoding="utf-8")), json.loads(pb.read_text(encoding="utf-8"))
    A = {(u["world"], r["row"]): r for u in da["units"] for r in u["rows"]}
    B = {(u["world"], r["row"]): r for u in db["units"] for r in u["rows"]}
    assert set(A) == set(B)
    c = collections.Counter()
    rows_with_a_difference = set()
    for k in sorted(A):
        x, y = A[k], B[k]
        c["scene_or_volume_digests_that_differ"] += (x["scene_sha256_16"], x["volume_sha256_16"]) != (y["scene_sha256_16"], y["volume_sha256_16"])
        c["telemetry_records_that_differ"] += x["telemetry"] != y["telemetry"]
        for leaf in set(x["leaves"]) | set(y["leaves"]):
            va, vb = x["leaves"].get(leaf, "<absent>"), y["leaves"].get(leaf, "<absent>")
            c["leaves"] += 1
            c["leaves_that_are_floats"] += isinstance(va, float)
            if not _same(va, vb):
                c["leaves_that_differ"] += 1
                rows_with_a_difference.add(k)
        c["call_counts_that_differ"] += len(x["calls"]) != len(y["calls"])
        for ca, cb in zip(x["calls"], y["calls"]):
            c["envelope_calls"] += 1
            c["matrices"] += 2
            c["matrices_that_differ"] += (ca["A"] != cb["A"]) + (ca["B"] != cb["B"])
            c["raise_outcomes_that_differ"] += ca["raised"] != cb["raised"]
            c["calls_that_raise_" + la] += ca["raised"]
            c["calls_that_raise_" + lb] += cb["raised"]
    rec = json.loads(recording.read_text(encoding="utf-8"))["rows"]["accelerated"]
    r = collections.Counter()
    for row in rec:
        mine = A[(row["world"], row["row"])]
        r["call_counts_that_differ"] += len(row["calls"]) != len(mine["calls"])
        for call, m in zip(row["calls"], mine["calls"]):
            r["envelope_calls"] += 1
            r["matrices"] += 2
            r["matrices_that_differ"] += (sha(np.asarray(call["A"], dtype=np.float64).tobytes()) != m["A"]) + (sha(np.asarray(call["B"], dtype=np.float64).tobytes()) != m["B"])
            r["raise_outcomes_that_differ"] += call["raised"] != m["raised"]
    keys = ("scene_or_volume_digests_that_differ", "telemetry_records_that_differ", "leaves", "leaves_that_are_floats", "leaves_that_differ", "call_counts_that_differ", "envelope_calls",
            "matrices", "matrices_that_differ", "raise_outcomes_that_differ", "calls_that_raise_" + la, "calls_that_raise_" + lb)
    return {
        "rows": len(A), "rows_with_a_leaf_that_differs": len(rows_with_a_difference), **{k: c[k] for k in keys},
        "rows_on_which_the_committed_assertion_fires": {la: sum(any(x["raised"] for x in v["calls"]) for v in A.values()), lb: sum(any(x["raised"] for x in v["calls"]) for v in B.values())},
        "binary_used": {la: sorted({(u["binary_sha256"], u["binary_in_site_packages"]) for u in da["units"]}), lb: sorted({(u["binary_sha256"], u["binary_in_site_packages"]) for u in db["units"]})},
        "rayon_threads": {la: sorted({u["rayon_threads"] for u in da["units"]}), lb: sorted({u["rayon_threads"] for u in db["units"]})},
        "the_shipped_replay_against_the_recording_committed_in_note_011": {k: r[k] for k in ("envelope_calls", "matrices", "matrices_that_differ", "raise_outcomes_that_differ", "call_counts_that_differ")},
    }


# ----------------------------------------------------------------------------------------------------------------
# the tools and the record
# ----------------------------------------------------------------------------------------------------------------


def tool(*cmd: str) -> list[str] | None:
    try:
        out = subprocess.run(list(cmd), capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return [ln.rstrip() for ln in out.stdout.splitlines() if ln.strip()] if out.returncode == 0 else None


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout.strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuilt-wheel", required=True, type=Path)
    ap.add_argument("--shipped-wheel", type=Path, default=SHIPPED)
    ap.add_argument("--rows-shipped", type=Path, default=HERE / "rows_shipped.json")
    ap.add_argument("--rows-rebuilt", type=Path, default=HERE / "rows_rebuilt.json")
    ap.add_argument("--recording", type=Path, default=RECORDING)
    ap.add_argument("--channel-manifest", type=Path, default=None, help="the release manifest of the Rust version, to record the digests of its components")
    ap.add_argument("--installer", type=Path, default=None, help="the rustup installer that was run, to record its digest")
    ap.add_argument("--build-command", default=None)
    ap.add_argument("--second-rebuild", type=Path, default=None, help="a wheel from a second build of the same source, to see whether the build repeats itself")
    ap.add_argument("--remapped-wheel", type=Path, default=None, help="a wheel built from the same source with --remap-path-prefix, to see whether the paths of the build machine are gone")
    ap.add_argument("--rows-remapped", type=Path, default=HERE / "rows_remapped.json")
    ap.add_argument("--remap-command", default=None)
    ap.add_argument("--weaver-checks", type=Path, default=HERE / "weaver_checks_under_rebuild.json", help="the output of weaver_checks_under_rebuild.py, if it was run")
    ap.add_argument("--out", type=Path, default=HERE / "rebuild_check.json")
    a = ap.parse_args()

    sa, A, za = wheel(a.shipped_wheel)
    sb, B, zb = wheel(a.rebuilt_wheel)
    members = []
    for n in sorted(set(za.namelist()) | set(zb.namelist())):
        ina, inb = n in za.namelist(), n in zb.namelist()
        members.append({"member": n, "bytes_shipped": za.getinfo(n).file_size if ina else None, "bytes_rebuilt": zb.getinfo(n).file_size if inb else None, "same_bytes": bool(ina and inb and za.read(n) == zb.read(n))})
    sections = [{"name": x[0], "bytes_shipped": x[2], "bytes_rebuilt": y[2], "same_bytes": A.section_bytes(x[0]) == B.section_bytes(y[0])} for x, y in zip(A.secs, B.secs)]
    assert [x[0] for x in A.secs] == [y[0] for y in B.secs]
    dlls = sorted(set(A.imports) | set(B.imports))
    imports = {d: {"only_shipped": sorted(set(A.imports.get(d, [])) - set(B.imports.get(d, []))), "only_rebuilt": sorted(set(B.imports.get(d, [])) - set(A.imports.get(d, []))),
                   "in_both": len(set(A.imports.get(d, [])) & set(B.imports.get(d, [])))} for d in dlls}
    ra, rb = {n for _, _, n in A.syms if is_rust(n)}, {n for _, _, n in B.syms if is_rust(n)}
    na, nb = collections.Counter(n for _, _, n in A.syms if not is_rust(n)), collections.Counter(n for _, _, n in B.syms if not is_rust(n))
    funcs = compare_functions(A, B)
    rows = compare_rows(a.rows_shipped, a.rows_rebuilt, a.recording)

    rustc = tool("rustc", "-vV") or []
    tools = {
        "rustc": {ln.split(":", 1)[0].strip(): ln.split(":", 1)[1].strip() for ln in rustc if ":" in ln} | ({"version_line": rustc[0]} if rustc else {}),
        "cargo": (tool("cargo", "-V") or [None])[0], "rustup": (tool("rustup", "--version") or [None])[0], "maturin": (tool("maturin", "--version") or [None])[0],
        "installed_toolchains": [ln.split(" (")[0] for ln in (tool("rustup", "toolchain", "list") or [])], "installed_components": tool("rustup", "component", "list", "--installed"),
    }
    if a.channel_manifest:
        m = tomllib.loads(a.channel_manifest.read_text(encoding="utf-8"))
        tools["release_manifest"] = {"file_sha256": sha(a.channel_manifest.read_bytes()), "date": m["date"], "rust": m["pkg"]["rust"]["version"],
                                     "components": {p: {"archive": m["pkg"][p]["target"][HOST]["xz_url"].rsplit("/", 1)[1], "sha256": m["pkg"][p]["target"][HOST]["xz_hash"]} for p in ("rustc", "cargo", "rust-std", "rust-mingw")}}
    if a.installer:
        tools["rustup_installer"] = {"file": a.installer.name, "bytes": a.installer.stat().st_size, "sha256": sha(a.installer.read_bytes())}

    head = git("rev-parse", "HEAD")
    wheel_commit = git("log", "-1", "--format=%H", "--", f"crates/vesuvius_fast/wheels/{WHEEL_NAME}")
    lock = (REPO / "crates/vesuvius_fast/Cargo.lock").read_text(encoding="utf-8")
    sbom = json.loads(za.read([n for n in za.namelist() if n.endswith("cyclonedx.json")][0]))
    lock_set = set(re.findall(r'\[\[package\]\]\s+name = "([^"]+)"\s+version = "([^"]+)"', lock))
    sbom_set = {(c["name"], c["version"]) for c in sbom.get("components", [])} | {("vesuvius_fast", "0.1.0")}

    claims = {
        "the two wheels are not byte-identical": sa["wheel_sha256"] != sb["wheel_sha256"] and sa["binary_sha256_with_the_timestamp_zeroed"] != sb["binary_sha256_with_the_timestamp_zeroed"],
        "the compiler commit named in the shipped binary is the installed compiler": sa["compiler_commits_named_in_the_binary"] == [tools["rustc"].get("commit-hash")] == sb["compiler_commits_named_in_the_binary"],
        "the dependency list bundled in the shipped wheel equals the committed lock file": sbom_set == lock_set,
        "every Rust symbol name is in both binaries, crate hashes included": ra == rb and crate_hashes(ra) == crate_hashes(rb),
        "every Rust function is the same code in both binaries": funcs["rust"]["different"] == 0 and funcs["rust"]["in one build only"] == 0 and funcs["rust"]["identical"] + funcs["rust"]["address fields only"] > 1000,
        "every function that differs or is in one build only is outside the Rust code": all(not is_rust(x["name"]) for x in funcs["not_the_same_code_or_in_one_build_only"]),
        "both binaries import the same math functions from the same system library": A.imports.get(MATH_DLL) == B.imports.get(MATH_DLL) and bool(A.imports.get(MATH_DLL)),
        "both binaries import the same functions from python3.dll": A.imports.get("python3.dll") == B.imports.get("python3.dll"),
        "on the 90 rows no leaf of the record and no matrix handed to the envelope differs between the binaries": rows["rows"] == 90 and rows["leaves_that_differ"] == 0 and rows["matrices_that_differ"] == 0 and rows["raise_outcomes_that_differ"] == 0 and rows["telemetry_records_that_differ"] == 0 and rows["call_counts_that_differ"] == 0,
        "the shipped replay ran under the shipped binary, as installed in the project environment": [tuple(x) for x in rows["binary_used"]["shipped"]] == [(sa["binary_sha256"], True)],
        "the rebuilt replay ran under the rebuilt binary, loaded from outside the project environment": [tuple(x) for x in rows["binary_used"]["rebuilt"]] == [(sb["binary_sha256"], False)],
        "both replays ran with one accelerator thread": rows["rayon_threads"] == {"shipped": [1], "rebuilt": [1]},
        "the shipped replay reproduces the recording committed in Note 011": rows["the_shipped_replay_against_the_recording_committed_in_note_011"]["matrices_that_differ"] == 0 and rows["the_shipped_replay_against_the_recording_committed_in_note_011"]["raise_outcomes_that_differ"] == 0 and rows["the_shipped_replay_against_the_recording_committed_in_note_011"]["envelope_calls"] == 660,
        "the crate is unchanged between the commit that added the wheel and HEAD": subprocess.run(["git", "-C", str(REPO), "diff", "--quiet", wheel_commit, head, "--", "crates"]).returncode == 0,
    }
    second = None
    if a.second_rebuild:
        s2, _, _ = wheel(a.second_rebuild)
        second = {"wheel_sha256": s2["wheel_sha256"], "binary_sha256": s2["binary_sha256"], "binary_sha256_with_the_timestamp_zeroed": s2["binary_sha256_with_the_timestamp_zeroed"], "linked_at_utc": s2["linked_at_utc"]}
        claims["a second rebuild on this machine is the same binary apart from its timestamp"] = s2["binary_sha256_with_the_timestamp_zeroed"] == sb["binary_sha256_with_the_timestamp_zeroed"] and s2["binary_sha256"] != sb["binary_sha256"]
    weaver = None
    if a.weaver_checks.exists():
        wc = json.loads(a.weaver_checks.read_text(encoding="utf-8"))
        before = json.loads((a.recording.parent / "n11_weaver_checks.json").read_text(encoding="utf-8"))["the_two_test_files"]
        printed, tests, loaded = wc["parity_script"]["printed"] or {}, wc["the_two_test_files"], wc["binary_the_child_processes_load"]
        scene = printed.get("exp1010_plus_cvq_3rows_nnull99", {})
        weaver = {
            "binary_the_child_processes_loaded": {k: loaded.get(k) for k in ("binary_sha256", "binary_in_site_packages")},
            "parity_script": {"status": printed.get("status"), "resolved_backend": printed.get("resolved_backend"), "exact_verdict_and_reason_parity_3_of_3": scene.get("exact_verdict_and_reason_parity_3_of_3"),
                              "max_point_or_ci_abs_diff_um": scene.get("max_point_or_ci_abs_diff_um"), "rust_max_abs_diff_of_the_texture_generator": printed.get("f3_voronoi", {}).get("rust_max_abs_diff"),
                              "rayon_threads_in_the_child_workers": [g.get("rayon_threads") for g in printed.get("child_worker_rayon_guard", [])], "exit_code": wc["parity_script"]["exit_code"]},
            "the_two_test_files": {k: tests[k] for k in ("passed", "failed", "failed_tests")},
            "the_two_test_files_under_the_committed_wheel_in_note_011": {k: before[k] for k in ("passed", "failed", "failed_tests")},
            "left_in_the_repository": wc["cache_or_bytecode_directories_left_in_the_repository"],
        }
        claims["Weaver's parity script passes under the rebuilt binary, loaded from outside the project environment"] = (
            loaded.get("binary_sha256") == sb["binary_sha256"] and loaded.get("binary_in_site_packages") is False and printed.get("status") == "ALL_PARITY_AND_GOVERNANCE_CHECKS_PASSED"
            and printed.get("resolved_backend") == "rust" and scene.get("exact_verdict_and_reason_parity_3_of_3") is True and scene.get("max_point_or_ci_abs_diff_um") == 0.0 and wc["parity_script"]["exit_code"] == 0)
        claims["Weaver's two test files pass and fail the same tests under the rebuilt binary as under the committed wheel"] = (
            tests["passed"] == before["passed"] and tests["failed"] == before["failed"] and sorted(tests["failed_tests"]) == sorted(before["failed_tests"]) and not wc["cache_or_bytecode_directories_left_in_the_repository"])
    paths_a, paths_b = sa["paths_of_the_build_machine_in_the_binary"], sb["paths_of_the_build_machine_in_the_binary"]
    claims["the shipped binary holds paths under a user folder of the machine it was built on, all of them under the cargo folder"] = (
        paths_a["paths_under_a_user_folder"] > 0 and paths_a["paths_under_a_user_folder"] == paths_a["of_which_under_the_cargo_folder"] and paths_a["distinct_user_folder_names"] == 1)
    remapped = None
    if a.remapped_wheel:
        sm, M, _ = wheel(a.remapped_wheel)
        fm = compare_functions(B, M, "rebuilt", "remapped")
        rows_m = compare_rows(a.rows_shipped, a.rows_remapped, a.recording, "shipped", "remapped")
        rm = {n for _, _, n in M.syms if is_rust(n)}
        rb_plain, rm_plain = collections.Counter(without_llvm_suffix(n) for n in rb), collections.Counter(without_llvm_suffix(n) for n in rm)
        paths_m = sm["paths_of_the_build_machine_in_the_binary"]
        remapped = {
            "what_this_is": "A third build of the same source with --remap-path-prefix, to see whether the paths of the build machine can be kept out of the binary and whether the numbers stay the same.",
            "command": a.remap_command,
            "wheel": sm,
            "rust_names_in_this_build": len(rm), "rust_names_in_both_this_build_and_the_plain_rebuild": len(rb & rm),
            "rust_names_that_differ_only_in_the_suffix_llvm_gives_a_promoted_local_symbol": len(rb - rm) if rb_plain == rm_plain else None,
            "crate_hashes_in_both_this_build_and_the_plain_rebuild": len(crate_hashes(rb) & crate_hashes(rm)), "crate_hashes_in_this_build": len(crate_hashes(rm)),
            "functions_against_the_plain_rebuild": {k: fm[k] for k in ("functions_in_the_rebuilt_binary", "functions_in_the_remapped_binary", "rust", "not_rust", "rust_functions_of_another_size", "address_fields_accepted")},
            "how_to_read_the_function_comparison": "Functions are paired by name without the suffix LLVM gives a promoted local symbol, which moves with the source paths. "
                                                   "The path strings are shorter in this build, so constants behind them sit at other addresses; the code that points at them differs in those address fields only.",
            "replay_of_the_90_ribbed_rows_against_the_shipped_binary": {k: v for k, v in rows_m.items() if k != "the_shipped_replay_against_the_recording_committed_in_note_011"},
        }
        remapped["the_other_members_of_the_wheel"] = (
            "Path remapping acts on the binary only. The dependency list that maturin bundles in the wheel names the folder the crate was built in. "
            "In the committed wheel that folder is not under a user folder. In my builds it is, because they were made in a temporary folder, and remapping does not change that.")
        claims["a rebuild with path remapping holds no path under a user folder and no user name in its binary"] = paths_m["paths_under_a_user_folder"] == 0 and paths_m["other_occurrences_of_the_name_of_the_user_running_this_check"] == 0
        claims["outside its binary the committed wheel holds no path under a user folder and no user name"] = all(v in (0, None) for v in sa["paths_of_the_build_machine_in_the_other_members_of_the_wheel"].values())
        claims["the rebuild with path remapping has the same Rust symbol names apart from the suffix LLVM gives a promoted local symbol, the same crate hashes, and no Rust function of another size"] = (
            rb_plain == rm_plain and crate_hashes(rb) == crate_hashes(rm) and fm["rust_functions_of_another_size"] == 0 and fm["rust"]["in one build only"] == 0)
        claims["every function of the rebuild with path remapping, Rust or not, is the same code as in the plain rebuild"] = (
            all(fm[g]["different"] == 0 and fm[g]["in one build only"] == 0 for g in ("rust", "not_rust")) and fm["rust"]["identical"] + fm["rust"]["address fields only"] == funcs["rust"]["identical"] + funcs["rust"]["address fields only"])
        claims["on the 90 rows no leaf of the record and no matrix handed to the envelope differs between the shipped binary and the rebuild with path remapping"] = (
            rows_m["rows"] == 90 and rows_m["leaves_that_differ"] == 0 and rows_m["matrices_that_differ"] == 0 and rows_m["raise_outcomes_that_differ"] == 0 and rows_m["telemetry_records_that_differ"] == 0
            and rows_m["call_counts_that_differ"] == 0 and rows_m["scene_or_volume_digests_that_differ"] == 0)
        claims["the remapped replay ran under the remapped binary, loaded from outside the project environment, with one accelerator thread"] = (
            [tuple(x) for x in rows_m["binary_used"]["remapped"]] == [(sm["binary_sha256"], False)] and rows_m["rayon_threads"]["remapped"] == [1])
    failed = [k for k, v in claims.items() if not v]
    assert not failed, f"claims that do not hold: {failed}"

    record = {
        "what_this_is": "A check, made on 2026-12-25 after Fellowship Note 011 was committed, of whether the accelerator wheel committed in the repository is what the committed source builds. "
                        "Development evidence at 0.00 CU on local CPU. No world was drawn that had not been drawn before; no reserved root was used; nothing here is validation evidence.",
        "written_utc": utc(),
        "repository": {"head": head, "commit_that_added_the_wheel": wheel_commit, "lib_rs_sha256": sha((REPO / "crates/vesuvius_fast/src/lib.rs").read_bytes()),
                       "cargo_lock_sha256": sha((REPO / "crates/vesuvius_fast/Cargo.lock").read_bytes()), "packages_in_the_lock_file": len(lock_set)},
        "tools": tools,
        "how_the_rebuild_was_made": {"source": "git archive of crates/vesuvius_fast at HEAD, unpacked outside the repository", "command": a.build_command,
                                     "linker": "rust-lld, which ships in the toolchain, with the C runtime of its rust-mingw component", "dependencies": "the 30 crates of the committed lock file, fetched with --locked; the build itself ran with --offline"},
        "wheels": {"shipped": sa, "rebuilt": sb, "second_rebuild": second},
        "wheel_members": members, "sections": sections,
        "imports": {"libraries": imports, "math_functions": {"library": MATH_DLL, "shipped": A.imports.get(MATH_DLL), "rebuilt": B.imports.get(MATH_DLL)}},
        "symbols": {"rust_names_shipped": len(ra), "rust_names_rebuilt": len(rb), "rust_names_in_both": len(ra & rb), "crate_hashes_shipped": len(crate_hashes(ra)), "crate_hashes_in_both": len(crate_hashes(ra) & crate_hashes(rb)),
                    "other_names_only_in_the_shipped_binary": sorted((na - nb).elements()), "other_names_only_in_the_rebuilt_binary": sorted((nb - na).elements())},
        "functions": funcs,
        "replays_of_the_90_ribbed_rows": rows,
        "weavers_checks_under_the_rebuilt_binary": weaver,
        "rebuild_with_path_remapping": remapped,
        "claims": claims,
        "what_this_does_not_show": [
            "Which linker and C runtime the shipped wheel was linked with. Its start-up code and its unwinder carry names the runtime bundled with Rust 1.100.1 does not have, and it carries MinGW's own printf, "
            "so it was linked against another MinGW runtime, most likely that of an LLVM-MinGW toolchain. That is an inference from symbol names, not a finding.",
            "Equality of the C start-up, exit, printf and unwinder code: that code differs between the two binaries. None of it is on the numerical path, and the math functions are imported from the system library by both.",
            "Anything about rows other than the 90 replayed here: three units of one safety-only family on flat equal-grid worlds, every row an abstention.",
            "Another machine, processor or Windows version. The math functions come from the system C runtime, so two machines can differ there with either binary.",
            "The comparison of machine code accepts a 4-byte field as an address field when it points at the same named place, or at the same constant bytes, in both builds. No disassembler was used.",
            "Whether path remapping removes every trace of the build machine on another machine or with another layout of folders. The count is of paths under a Windows user folder and of the name of the user who ran this check, "
            "in the binary and in the other members of the wheel. Nothing else was searched for. A wheel with no such path in any member was not built here: that needs the remapping and a build folder outside the user folder together.",
        ],
        "files": {p.name: sha(p.read_bytes()) for p in sorted(HERE.iterdir()) if p.is_file() and p.name != a.out.name},
    }
    a.out.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    r = funcs["rust"]
    print("claims:", len(claims), "all hold")
    print("rust functions: identical", r["identical"], "| address fields only", r["address fields only"], "| different", r["different"], "| in one build only", r["in one build only"], "| bytes", r["identical, bytes"] + r["address fields only, bytes"])
    n = funcs["not_rust"]
    print("other functions: identical", n["identical"], "| address fields only", n["address fields only"], "| different", n["different"], "| in one build only", n["in one build only"])
    print("address fields accepted:", funcs["address_fields_accepted"])
    print("rows:", rows["rows"], "| leaves", rows["leaves"], "| differ", rows["leaves_that_differ"], "| matrices", rows["matrices"], "| differ", rows["matrices_that_differ"])
    print("paths under a user folder: shipped", paths_a["paths_under_a_user_folder"], "| rebuilt", paths_b["paths_under_a_user_folder"],
          "| remapped", remapped["wheel"]["paths_of_the_build_machine_in_the_binary"]["paths_under_a_user_folder"] if remapped else "not given")
    if remapped:
        f3, r3 = remapped["functions_against_the_plain_rebuild"], remapped["replay_of_the_90_ribbed_rows_against_the_shipped_binary"]
        print("remapped against the plain rebuild, rust functions:", f3["rust"], "| of another size", f3["rust_functions_of_another_size"])
        print("remapped rows: leaves differ", r3["leaves_that_differ"], "| matrices differ", r3["matrices_that_differ"], "| raise outcomes differ", r3["raise_outcomes_that_differ"])
    print("record sha256", sha(a.out.read_bytes()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
