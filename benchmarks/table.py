"""Prints the tables of docs/tracking.md from the reports that `splatslam run` wrote.

python benchmarks/table.py outputs [outputs-without-readout]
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


def against_papers(ours):
    published = json.loads((HERE / "published.json").read_text())
    names = published["sequences"]
    print(row(["", "map", *[n.replace("_long_office_household", "_office") for n in names], "mean"]))
    print(row(["---"] * 2 + ["---:"] * (len(names) + 1)))
    for m in published["methods"]:
        a = m["ate"]
        print(row([f"[{m['name']}]({m['source']})", m["map"], *map(number, a), number(None if None in a else sum(a) / len(a))]))
    a = [ours[n]["ate"]["rmse_cm"] if n in ours else None for n in names]
    print(row(["**SplatSLAM**", "Gaussians", *map(number, a), number(None if None in a else sum(a) / len(a))]))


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
    against_papers(ours)
    print()
    every_sequence(ours, reports(sys.argv[2]) if len(sys.argv) > 2 else {})
