"""Prints the tables of docs/tracking.md from the reports that `splatslam run` wrote.

The first table compares published.json, copied from the papers, with repeats.json, five runs of SplatSLAM.

python benchmarks/table.py outputs [outputs-without-readout]

With the reports of the eight rooms of Replica in the folder, it prints the table of Replica instead.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent


def reports(folder):
    found = {}
    for f in sorted(Path(folder).glob("*/report.json")):
        r = json.loads(f.read_text())
        found[r["sequence"].replace("rgbd_dataset_", "").replace("freiburg", "fr")] = r
    return found


def row(cells):
    return "| " + " | ".join(cells) + " |"


def number(x):
    return "" if x is None else f"{x:.2f}"


def against_papers():
    published = json.loads((HERE / "published.json").read_text())
    names = published["sequences"]
    print(row(["", "map", *[n.replace("_long_office_household", "_office") for n in names], "mean"]))
    print(row(["---"] * 2 + ["---:"] * (len(names) + 1)))
    for m in published["methods"]:
        a = m["ate"]
        print(row([f"[{m['name']}]({m['source']})", m["map"], *map(number, a), number(None if None in a else sum(a) / len(a))]))
    repeats = json.loads((HERE / "repeats.json").read_text())
    runs = [repeats[n] for n in names]
    a = [sum(r) / len(r) for r in runs]
    print(row(["**SplatSLAM**, mean of 5 runs", "Gaussians", *map(number, a), number(sum(a) / len(a))]))
    means = [sum(r) / len(r) for r in zip(*runs)]
    print(row(["lowest and highest", "", *[f"{min(r):.2f} to {max(r):.2f}" for r in (*runs, means)]]))


def replica(ours):
    published = json.loads((HERE / "published.json").read_text())["replica"]
    names = published["sequences"]
    print(row(["", *names, "mean"]))
    print(row(["---"] + ["---:"] * (len(names) + 1)))
    for m in published["methods"]:
        print(row([f"[{m['name']}]({m['source']})", *map(number, m["ate"]), number(sum(m["ate"]) / len(names))]))
    a = [ours[n]["ate"]["rmse_cm"] for n in names]
    print(row(["**SplatSLAM**, one run", *map(number, a), number(sum(a) / len(a))]))


def every_sequence(ours, without):
    print(row(["sequence", "frames", "error, cm", "without the readout", "as known live", "keyframes", "loops", "frames lost"]))
    print(row(["---"] + ["---:"] * 7))
    for n, r in ours.items():
        other = without[n]["ate"]["rmse_cm"] if n in without else None
        cells = [n, str(r["frames"]), number(r["ate"]["rmse_cm"]), number(other), number(r["ate_online"]["rmse_cm"])]
        print(row(cells + [str(r["keyframes"]), str(r["loops"]), str(r["frames_lost"])]))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    ours = reports(sys.argv[1])
    if "room0" in ours:
        sys.exit(replica(ours))
    against_papers()
    print()
    every_sequence(ours, reports(sys.argv[2]) if len(sys.argv) > 2 else {})
