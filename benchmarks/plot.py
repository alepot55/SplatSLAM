"""Draws docs/fr1-room.svg: the path of the camera seen from above, with and without the readout, on the ground truth.

python benchmarks/plot.py outputs outputs-without data/rgbd_dataset_freiburg1_room
"""

import sys
from pathlib import Path

import numpy as np

from splatslam.data import load
from splatslam.evaluate import align, associate, read_tum

W, H, PAD, TOP = 400, 380, 16, 66
STYLE = """text{font:14px -apple-system,Segoe UI,Helvetica,Arial,sans-serif;fill:#1f2328}.s{fill:#59636e}
.g{stroke:#9198a1;stroke-width:5;stroke-opacity:.55}.p{stroke:#cf3a1b;stroke-width:1.8}path{fill:none;stroke-linejoin:round}
@media(prefers-color-scheme:dark){text{fill:#f0f6fc}.s{fill:#9198a1}.p{stroke:#ff7b54}}"""


def panel(folder, truth, x0, title):
    times, poses = read_tum(folder / "trajectory.txt")
    k = associate(times, truth)
    ok = k >= 0
    p, g = poses[ok, :3, 3], truth[1][k[ok], :3, 3]
    R, t = align(p, g)
    p = p @ R.T + t
    error = 100 * np.sqrt(((p - g) ** 2).sum(1).mean())
    low, high = g[:, :2].min(0) - 0.1, g[:, :2].max(0) + 0.1
    scale = min((W - 2 * PAD) / (high - low)[0], (H - TOP - PAD - 24) / (high - low)[1])

    def line(q, kind):
        xy = (q[::3, :2] - low) * scale
        points = " ".join(f"{x0 + PAD + a:.1f} {H - PAD - 24 - b:.1f}" for a, b in xy)
        return f'<path class="{kind}" d="M{points}"/>'

    head = f'<text x="{x0 + PAD}" y="24">{title}</text><text class="s" x="{x0 + PAD}" y="45">{error:.1f} cm of error</text>'
    metre = (
        f'<path class="g" d="M{x0 + PAD} {H - 20}h{scale:.1f}"/><text class="s" x="{x0 + PAD + scale + 8:.1f}" y="{H - 15}">1 metre</text>'
    )
    return head + line(g, "g") + line(p, "p") + metre, error


def main(ours, without, data):
    name = Path(data).name
    truth = load(data).truth
    a, ea = panel(Path(without) / name, truth, 0, "Picture taken all at once")
    b, eb = panel(Path(ours) / name, truth, W, "Picture read row by row")
    alt = f"Path of the camera in fr1/room, from above, on the ground truth: {ea:.1f} cm of error without the readout, {eb:.1f} with it"
    head = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {2 * W} {H}" role="img" aria-label="{alt}">'
    out = Path(__file__).parent.parent / "docs" / "fr1-room.svg"
    out.write_text(f"{head}<style>{STYLE}</style>{a}{b}</svg>\n")
    print(alt)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
