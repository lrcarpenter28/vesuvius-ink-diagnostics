"""Note 013, step 1 - the accelerator wheel committed at `9fe8109`, read against my own rebuild (`0.00 CU`).

Weaver's Note 012 ships a new wheel, built with the linker that comes with Rust and with the build paths remapped, and
says its binary equals my remapped rebuild of 2026-12-25 apart from the link timestamp.  This script checks that from
the files, without building anything:

    1. the wheel in the repository against the digests Note 012 and `wheel_manifest.json` quote;
    2. its binary against the digest of my remapped rebuild as my frozen record `rebuild_check.json` holds it, and,
       when the rebuilt wheel is still on this machine, byte for byte against that file;
    3. paths of a build machine in the binary and in every other member of the wheel;
    4. the Rust functions of the new binary against those of the wheel it replaces (read from commit `c414d0f`);
    5. what `wheel_manifest.json` says against what is measured;
    6. which binary the interpreter running this script would load.

It draws no random number and imports no evaluator.  The parser and the function matcher are those of the frozen
`round10_11_rebuild_check/rebuild_check.py`, imported read-only.

    python -B -W error::RuntimeWarning n13_clean_wheel_check.py [--my-remapped-wheel <a wheel outside the repository>]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REVIEW / "round10_11_rebuild_check"))

import rebuild_check as RC  # noqa: E402  (frozen; read-only)

OUT = HERE / "n13_clean_wheel_check.json"
RECORD = REVIEW / "round10_11_rebuild_check" / "rebuild_check.json"
WHEELS = REPO / "crates" / "vesuvius_fast" / "wheels"
WHEEL = WHEELS / RC.WHEEL_NAME
MANIFEST = WHEELS / "wheel_manifest.json"
OLD_COMMIT = "c414d0f6d5c3308081f4d130bbf6aba2ef46471e"

QUOTED_IN_NOTE_012 = {
    "wheel_sha256": "740a1ccd00167463f7829242418426c447ddd267f5094c73dbc8295cd08eea4f",
    "wheel_bytes": 484753,
    "binary_sha256": "1273808d89884f250f9971aae28a306a568f3c3689a2034b2cb58e4584975022",
    "binary_bytes": 1246720,
    "binary_sha256_with_the_timestamp_zeroed": "50dbe89191e7cd9a594facb383eab7cd65dca622fa759ae466076494366b41cf",
}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def git(*args: str, binary: bool = False) -> Any:
    r = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, check=True)
    return r.stdout if binary else r.stdout.decode().strip()


def digests_in(obj: Any, key: str, path: str = "") -> list[tuple[str, str]]:
    """Every value of `key` in a nested record, with the place it sits at."""
    out: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}/{k}"
            if k == key and isinstance(v, str):
                out.append((p, v))
            out.extend(digests_in(v, key, p))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.extend(digests_in(v, key, f"{path}[{i}]"))
    return out


def other_traces(z: zipfile.ZipFile) -> dict[str, Any]:
    """A second, cruder search than `RC.build_machine_paths`: the word `Users` after a drive letter, and the name of the
    user running this check, as plain text and as two-byte text, in every member.  Counts only."""
    me = Path.home().name.lower()
    out: dict[str, Any] = {}
    for n in sorted(z.namelist()):
        b = z.read(n).lower()
        wide = lambda s: s.encode("utf-16-le")  # noqa: E731
        out[n] = {
            "bytes": len(b),
            "drive_then_users_plain": sum(b.count(sep.join((b":", b"users", b""))) for sep in (b"\\", b"/")),
            "drive_then_users_two_byte": sum(b.count(wide(":" + sep + "users" + sep)) for sep in ("\\", "/")),
            "name_of_the_user_running_this_check_plain": b.count(me.encode()),
            "name_of_the_user_running_this_check_two_byte": b.count(wide(me)),
        }
    return out


def members(z: zipfile.ZipFile) -> dict[str, dict[str, Any]]:
    return {n: {"bytes": len(z.read(n)), "sha256": sha(z.read(n))} for n in sorted(z.namelist())}


def installed() -> dict[str, Any]:
    spec = importlib.util.find_spec("vesuvius_fast")
    if spec is None or not spec.submodule_search_locations:
        return {"found": False}
    folder = Path(list(spec.submodule_search_locations)[0])
    pyds = sorted(folder.glob("*.pyd"))
    try:
        version = importlib.metadata.version("vesuvius-fast")
    except importlib.metadata.PackageNotFoundError:
        version = None
    return {
        "found": True, "inside_the_environment_of_this_interpreter": Path(sys.prefix).resolve() in folder.resolve().parents,
        "under_site_packages": folder.parent.name == "site-packages", "distribution_version": version,
        "binary_sha256": sha(pyds[0].read_bytes()) if pyds else None, "binary_bytes": pyds[0].stat().st_size if pyds else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--my-remapped-wheel", type=Path, default=None, help="the wheel of my remapped rebuild of 2026-12-25, if it is still on this machine (outside the repository)")
    a = ap.parse_args()

    info, im, z = RC.wheel(WHEEL)
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    rec_ts0 = dict(digests_in(record, "binary_sha256_with_the_timestamp_zeroed"))
    rec_remapped = [p for p, v in rec_ts0.items() if v == info["binary_sha256_with_the_timestamp_zeroed"]]
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    aud = manifest["binary_audit"]
    recipe = manifest["canonical_build_recipe"]
    traces = other_traces(z)

    out: dict[str, Any] = {
        "what_this_is": ("The wheel committed at 9fe8109 read against my frozen rebuild record. Nothing is built, no random number is drawn, no evaluator is imported."),
        "written_utc": RC.utc(),
        "repository": {"head": git("rev-parse", "HEAD"), "commit_that_changed_the_wheel_last": git("log", "-1", "--format=%H", "--", str(WHEEL.relative_to(REPO)).replace("\\", "/")),
                       "crate_source_unchanged_since_the_old_wheel": git("diff", "--name-only", OLD_COMMIT, "HEAD", "--", "crates/vesuvius_fast/src", "crates/vesuvius_fast/Cargo.toml",
                                                                             "crates/vesuvius_fast/Cargo.lock", "crates/vesuvius_fast/pyproject.toml") == "",
                       "lib_rs_sha256": RC.sha((REPO / "crates/vesuvius_fast/src/lib.rs").read_bytes()), "cargo_lock_sha256": RC.sha((REPO / "crates/vesuvius_fast/Cargo.lock").read_bytes())},
        "frozen_record": {"file": "round10_11_rebuild_check/rebuild_check.json", "sha256": RC.sha(RECORD.read_bytes()), "places_holding_the_digest_of_the_new_binary": rec_remapped},
        "the_wheel": info,
        "members": members(z),
        "second_search_for_traces_of_a_build_machine": traces,
        "installed": installed(),
    }

    # the wheel it replaces, from the commit that added it
    old_raw = git("show", f"{OLD_COMMIT}:crates/vesuvius_fast/wheels/{RC.WHEEL_NAME}", binary=True)
    zo = zipfile.ZipFile(io.BytesIO(old_raw))
    old_pyd = zo.read([n for n in zo.namelist() if n.endswith(".pyd")][0])
    imo = RC.Image(old_pyd)
    cmp_old = RC.compare_functions(imo, im, "old", "new")
    names_old = {RC.without_llvm_suffix(n) for f in imo.functions() for n in f["names"] if RC.is_rust(n)}
    names_new = {RC.without_llvm_suffix(n) for f in im.functions() for n in f["names"] if RC.is_rust(n)}
    out["against_the_wheel_it_replaces"] = {
        "old_wheel_sha256": sha(old_raw), "old_binary_sha256_with_the_timestamp_zeroed": imo.timestamp_zeroed_sha256(), "old_paths_in_the_binary": RC.build_machine_paths(old_pyd),
        "rust_function_names_in_both|only_old|only_new": [len(names_old & names_new), len(names_old - names_new), len(names_new - names_old)],
        "functions": {k: cmp_old[k] for k in ("functions_in_the_old_binary", "functions_in_the_new_binary", "rust", "not_rust", "rust_functions_of_another_size")},
        "same_imports": imo.imports == im.imports if hasattr(im, "imports") else None,
    }

    mine: dict[str, Any] | None = None
    if a.my_remapped_wheel is not None and a.my_remapped_wheel.is_file():
        info_m, im_m, z_m = RC.wheel(a.my_remapped_wheel)
        b1, b2 = im.b, im_m.b
        diff = [i for i in range(min(len(b1), len(b2))) if b1[i] != b2[i]]
        m1, m2 = members(z), members(z_m)
        mine = {
            "wheel_sha256": info_m["wheel_sha256"], "binary_sha256": info_m["binary_sha256"], "binary_sha256_with_the_timestamp_zeroed": info_m["binary_sha256_with_the_timestamp_zeroed"],
            "linked_at_utc": info_m["linked_at_utc"], "same_length": len(b1) == len(b2), "bytes_that_differ": len(diff),
            "all_of_them_in_the_four_bytes_of_the_link_timestamp": bool(diff) and all(im.pe + 8 <= i < im.pe + 12 for i in diff) and len(b1) == len(b2),
            "members_with_the_same_bytes": sorted(n for n in m1 if n in m2 and m1[n]["sha256"] == m2[n]["sha256"]),
            "members_that_differ": sorted(n for n in m1 if n in m2 and m1[n]["sha256"] != m2[n]["sha256"]),
            "members_in_one_wheel_only": sorted(set(m1) ^ set(m2)),
            "paths_in_the_other_members_of_my_wheel": info_m["paths_of_the_build_machine_in_the_other_members_of_the_wheel"]["paths_under_a_user_folder"],
        }
    out["against_my_remapped_rebuild_file"] = mine if mine is not None else "not compared: the file was not given or is no longer on this machine; the frozen record is compared above"

    out["wheel_manifest_json"] = {
        "sha256": RC.sha(MANIFEST.read_bytes()),
        "says|measured": {
            "sha256": [manifest["sha256"], info["wheel_sha256"]], "size_bytes": [manifest["size_bytes"], info["wheel_bytes"]], "pyd_bytes": [aud["pyd_bytes"], info["binary_bytes"]],
            "pyd_sha256": [aud["pyd_sha256"], info["binary_sha256"]], "pyd_timestamp_zeroed_sha256": [aud["pyd_timestamp_zeroed_sha256"], info["binary_sha256_with_the_timestamp_zeroed"]],
            "pyd_linked_utc": [aud["pyd_linked_utc"], info["linked_at_utc"]],
            "user_folder_paths_in_binary": [aud["user_folder_paths_in_binary"], info["paths_of_the_build_machine_in_the_binary"]["paths_under_a_user_folder"]],
            "user_folder_paths_in_all_wheel_members": [aud["user_folder_paths_in_all_wheel_members"],
                                                       info["paths_of_the_build_machine_in_the_binary"]["paths_under_a_user_folder"]
                                                       + info["paths_of_the_build_machine_in_the_other_members_of_the_wheel"]["paths_under_a_user_folder"]],
            "rustc_commit_hash": [recipe["rustc_commit_hash"], (info["compiler_commits_named_in_the_binary"] or [None])[0]],
            "lib_rs_sha256": [recipe["lib_rs_sha256"], out["repository"]["lib_rs_sha256"]], "cargo_lock_sha256": [recipe["cargo_lock_sha256"], out["repository"]["cargo_lock_sha256"]],
            "historical_wheel_sha256": [manifest["historical_c414d0f_build_provenance"]["wheel_sha256"], sha(old_raw)],
            "historical_pyd_timestamp_zeroed_sha256": [manifest["historical_c414d0f_build_provenance"]["pyd_timestamp_zeroed_sha256"], imo.timestamp_zeroed_sha256()],
        },
        "offline_install_cmd_as_written": manifest["offline_install_cmd"],
        "note": "the install line asks for pip; the environment of this checkout has none, so the wheel was installed with uv (same flags: offline, no index, no dependencies, reinstall)",
    }

    p_bin = info["paths_of_the_build_machine_in_the_binary"]
    p_oth = info["paths_of_the_build_machine_in_the_other_members_of_the_wheel"]
    claims = {
        "the wheel, its binary and the timestamp-free digest of the binary are the ones Note 012 quotes": all(info[k] == v for k, v in QUOTED_IN_NOTE_012.items()),
        "my frozen record holds the timestamp-free digest of the new binary, as that of my remapped rebuild": any("remap" in p for p in rec_remapped),
        "the binary names the compiler commit of Rust 1.100.1 and no other": info["compiler_commits_named_in_the_binary"] == ["20ddd01716a87c0fcf06ae4752d85a4abc15bcdf"],
        "no path under a user folder in the binary, and no occurrence of the name of the user running this check": p_bin["paths_under_a_user_folder"] == 0
        and p_bin["other_occurrences_of_the_name_of_the_user_running_this_check"] == 0,
        "no path under a user folder in any other member of the wheel, and no occurrence of that name": p_oth["paths_under_a_user_folder"] == 0
        and p_oth["other_occurrences_of_the_name_of_the_user_running_this_check"] == 0,
        "the cruder second search finds nothing in any member": all(v[k] == 0 for v in traces.values() for k in v if k != "bytes"),
        "the crate source is the one the old wheel was built from": out["repository"]["crate_source_unchanged_since_the_old_wheel"],
        "every Rust function name of the old binary is in the new one and the other way round": out["against_the_wheel_it_replaces"]["rust_function_names_in_both|only_old|only_new"][1:] == [0, 0],
        "every Rust function of the new binary is the same code as in the old one": cmp_old["rust"]["different"] == 0 and cmp_old["rust"]["in one build only"] == 0
        and cmp_old["rust_functions_of_another_size"] == 0,
        "every entry of wheel_manifest.json that can be measured here equals what is measured": all(x == y for x, y in out["wheel_manifest_json"]["says|measured"].values()),
    }
    if mine is not None:
        claims["the binary is my remapped rebuild byte for byte apart from the four bytes of the link timestamp"] = bool(mine["all_of_them_in_the_four_bytes_of_the_link_timestamp"]) and \
            mine["binary_sha256_with_the_timestamp_zeroed"] == info["binary_sha256_with_the_timestamp_zeroed"]
    ins = out["installed"]
    out["installed"]["is_the_binary_of_the_committed_wheel"] = bool(ins.get("found")) and ins.get("binary_sha256") == info["binary_sha256"]
    out["claims"] = claims
    out["all_claims_hold"] = all(claims.values())
    out["what_this_does_not_show"] = [
        "That the wheel was built by the script the manifest names: I did not run that script, which builds inside the crate folder. The binary equals my own remapped rebuild, made from an export "
        "of the same source outside the repository, and that is what I can vouch for.",
        "Anything about numbers: this script compares bytes. The replays are in the other files of this folder.",
        "A search for traces of a build machine beyond paths under a Windows user folder and the name of the user running this check.",
    ]
    sha_out = RC.sha((json.dumps(out, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    OUT.write_bytes((json.dumps(out, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    for k, v in claims.items():
        print("ok  " if v else "FAIL", k)
    print("installed:", json.dumps(out["installed"]))
    print("against my remapped file:", json.dumps(mine) if mine else "not compared")
    print("rust functions old against new:", json.dumps(cmp_old["rust"]), "| not rust:", json.dumps(cmp_old["not_rust"]))
    print(OUT.name, "sha256", sha_out)
    return 0 if out["all_claims_hold"] else 1


if __name__ == "__main__":
    sys.exit(main())
