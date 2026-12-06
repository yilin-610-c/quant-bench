"""Post-processing only: audit saved comparisons and export inspectable tables."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from analyze import POLICIES, replay
from qkbench.harness.check import ulp_distance


def summarize(root):
    groups, csv_rows, versions = defaultdict(list), [], []
    for split in ("dev", "validation"):
        folder = root / split
        rows = replay(folder)
        assert rows == json.loads((folder / "analysis.json").read_text())
        manifest = json.loads((folder / "manifest.json").read_text())
        versions.append(manifest["source_sha256"])
        for filename, digest in manifest["source_sha256"].items():
            assert hashlib.sha256((folder / "source" / filename).read_bytes()).hexdigest() == digest
        for row in rows:
            assert row["structural_pass"]
            flat = {"split": split, "case": row["case"], "family": row["family"], "candidate": row["candidate"],
                    "archive": f"{split}/{row['archive']}", **row["pass"]}
            flat.update({key: row["metrics"][key] for key in ("max_ulp", "max_abs", "max_relative_nonzero")})
            csv_rows.append(flat)
            groups[(split, row["candidate"], row["family"])].append(row)
    assert versions[0] == versions[1], "Candidate/input/analyzer source changed between splits"
    summaries = []
    for (split, candidate, family), rows in groups.items():
        distances, errors, relatives = [], [], []
        for row in rows:
            with np.load(root / split / row["archive"], allow_pickle=False) as data:
                y, ref = data[f"Y__{candidate}"], data["reference"]
                distances.extend(ulp_distance(y, ref).ravel().tolist())
                error = np.abs(y.astype(np.float64) - ref.astype(np.float64))
                errors.extend(error.ravel().tolist())
                nz = ref != 0
                relatives.extend((error[nz] / np.abs(ref[nz].astype(np.float64))).tolist())
        summaries.append({"split": split, "candidate": candidate, "family": family, "cases": len(rows),
            "elements": len(distances), "max_ulp": max(distances), "max_abs": max(errors),
            "max_relative_nonzero": max(relatives) if relatives else None,
            "ulp_p50_p90_p99": np.quantile(distances, [.5, .9, .99]).tolist(),
            "pass_counts": {p: sum(r["pass"][p] for r in rows) for p in POLICIES}})
    with (root / "case_matrix.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    (root / "family_summary.json").write_text(json.dumps(summaries, indent=2, allow_nan=False) + "\n")
    audit = {"comparisons_replayed_exactly": len(csv_rows), "all_structural_checks_pass": True,
             "development_validation_source_identical": True, "source_snapshots_verified": True}
    (root / "replay_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root)
