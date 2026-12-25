"""Cell-by-cell comparison of two row tables of the SAME rows evaluated on two accelerator backends (`0.00 CU`; draws nothing).

    python -B n11_compare_backend_rows.py <label> <rows_a.csv> <rows_b.csv> <key,columns,comma,separated>

Rows are matched on the key columns.  Every other column is compared as written in the CSV (text for text).  Rows
that exist in one table only are counted and not compared.  Appends one record to `n11_backend_parity.json`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "n11_backend_parity.json"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _load(p: Path, key: list[str]) -> tuple[dict[tuple, dict[str, str]], list[str]]:
    with p.open(encoding="utf-8", newline="") as fh:
        rd = csv.DictReader(fh)
        rows = {tuple(r[k] for k in key): r for r in rd}
        return rows, list(rd.fieldnames or [])


def main() -> int:
    label, fa, fb, key_s = sys.argv[1], HERE / sys.argv[2], HERE / sys.argv[3], sys.argv[4]
    key = key_s.split(",")
    a, cols_a = _load(fa, key)
    b, cols_b = _load(fb, key)
    assert cols_a == cols_b, "the two tables do not have the same columns"
    common = sorted(set(a) & set(b))
    diff_cells, diff_rows, by_col = 0, 0, {}
    first = []
    for k in common:
        d = [c for c in cols_a if a[k][c] != b[k][c]]
        if d:
            diff_rows += 1
            diff_cells += len(d)
            for c in d:
                by_col[c] = by_col.get(c, 0) + 1
            if len(first) < 8:
                first.append({"key": list(k), "columns": d[:12], "a": [a[k][c] for c in d[:12]], "b": [b[k][c] for c in d[:12]]})
    rec = {
        "label": label, "table_a": fa.name, "table_a_sha256": _sha(fa), "table_b": fb.name, "table_b_sha256": _sha(fb), "files_byte_identical": bool(_sha(fa) == _sha(fb)),
        "key": key, "rows_a": len(a), "rows_b": len(b), "rows_compared": len(common), "rows_in_a_only": len(set(a) - set(b)), "rows_in_b_only": len(set(b) - set(a)),
        "columns_compared": len(cols_a) - len(key), "cells_compared": len(common) * (len(cols_a) - len(key)), "rows_with_a_difference": diff_rows, "cells_differing": diff_cells,
        "differing_cells_by_column": dict(sorted(by_col.items(), key=lambda kv: -kv[1])), "first_differences": first,
    }
    doc = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {"what": "the same rows on two backends of the accelerator, compared cell by cell; one record per comparison", "records": []}
    doc["records"] = [r for r in doc["records"] if r["label"] != label] + [rec]
    OUT.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: rec[k] for k in ("label", "rows_compared", "cells_compared", "rows_with_a_difference", "cells_differing", "files_byte_identical", "rows_in_a_only", "rows_in_b_only", "differing_cells_by_column")})[:1500])
    return 0 if diff_cells == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
