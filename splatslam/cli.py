"""`splatslam run FOLDER`: tracks the camera, builds the map, writes both and, where there is a ground truth, the error."""

import argparse
import dataclasses
import json
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# The matrices here are small: with more than one thread each, NumPy only slows down. It reads this when it is imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from .data import load
from .evaluate import ate, write_tum
from .geometry import inverse, se3_log
from .tracker import Settings, Tracker


def parser():
    p = argparse.ArgumentParser(prog="splatslam", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="track the camera and build the map of a recorded RGB-D video")
    r.add_argument("folder", type=Path, help="a sequence of TUM RGB-D or Replica")
    r.add_argument("--out", type=Path, default=Path("outputs"), help="where to write (default: outputs/)")
    r.add_argument("--no-map", action="store_true", help="only the path of the camera: needs neither a GPU nor PyTorch")
    r.add_argument("--no-loops", action="store_true", help="do not correct the drift at places seen before")
    r.add_argument("--readout", type=float, help="share of the frame time a rolling shutter takes, 0 for none")
    r.add_argument("--depth-scale", type=float, help="units of the depth images in a metre, in place of the known ones")
    r.add_argument("--start", type=int, default=0, help="skip so many frames at the beginning")
    r.add_argument("--frames", type=int, help="read only so many frames")
    r.add_argument("--live-steps", type=int, default=30, help="training steps after each keyframe (default: 30)")
    r.add_argument("--final-steps", type=int, default=7000, help="training steps at the end (default: 7000)")
    r.add_argument("--workers", type=int, default=os.cpu_count(), help="threads that look for keypoints (default: one for each CPU)")
    r.add_argument("--device", default="cuda")
    r.add_argument("--seed", type=int, default=0)
    return p


def ahead(seq, detect, workers):
    """The frames in order, each with its keypoints: several are read at once, a few ahead of the tracker."""

    def read(i):
        t, rgb, depth = seq[i]
        return t, rgb, depth, detect(rgb, depth)

    with ThreadPoolExecutor(workers) as pool:
        waiting = deque()
        for i in range(len(seq)):
            waiting.append(pool.submit(read, i))
            if len(waiting) > 2 * workers:
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()


def run(a):
    seq = load(a.folder).cut(a.start, a.start + a.frames if a.frames else None)
    if len(seq) == 0:
        raise ValueError(f"{a.folder} has no frame with both a picture and a depth")
    if a.depth_scale:
        seq.depth_scale = a.depth_scale
    if a.readout is not None:
        seq.camera = dataclasses.replace(seq.camera, readout=a.readout)
    tracker = Tracker(seq.camera, Settings(loops=not a.no_loops))
    mapper = None
    if not a.no_map:
        try:
            import torch

            from .mapper import Mapper, MapSettings
        except ImportError as e:
            raise ValueError("the map needs PyTorch: pip install 'splatslam[map]', or add --no-map") from e
        if a.device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("no NVIDIA GPU found: the map needs one. With --no-map only the camera is tracked")
        torch.manual_seed(a.seed)
        settings = MapSettings(live_steps=a.live_steps, final_steps=a.final_steps, seed=a.seed)
        mapper = Mapper(seq.camera, settings, a.device)

    start, mapping = time.perf_counter(), 0.0
    for i, (t, rgb, depth, keypoints) in enumerate(ahead(seq, tracker.detect, a.workers)):
        before = len(tracker.keyframes)
        tracker.track(rgb, depth, keypoints)
        t0 = time.perf_counter()
        if mapper is not None and len(tracker.keyframes) > before:
            if len(mapper.views):
                mapper.move([k.T for k in tracker.keyframes[:-1]])
            mapper.add(rgb, depth, tracker.keyframes[-1].T, t, se3_log(tracker.motion))
            mapper.live()
        mapping += time.perf_counter() - t0
        if (i + 1) % 100 == 0 or i + 1 == len(seq):
            print(f"frame {i + 1} of {len(seq)}, {len(tracker.keyframes)} keyframes, {len(tracker.loops)} loops", file=sys.stderr)
    seconds = time.perf_counter() - start

    out = a.out / seq.name
    out.mkdir(parents=True, exist_ok=True)
    online = tracker.online_poses()
    tracker.adjust_all()
    poses = tracker.poses()
    write_tum(out / "trajectory.txt", seq.times, poses)
    write_tum(out / "trajectory-online.txt", seq.times, online)
    report = {
        "sequence": seq.name,
        "frames": len(seq),
        "keyframes": len(tracker.keyframes),
        "loops": len(tracker.loops),
        "frames_lost": sum(not f.tracked for f in tracker.frames),
        "tracking_fps": len(seq) / (seconds - mapping),
        "mapping_seconds": mapping,
        "cpus": os.cpu_count(),
    }
    if seq.truth:
        report["ate"] = ate(seq.times, poses, seq.truth)
        report["ate_online"] = ate(seq.times, online, seq.truth)
    if mapper is not None:
        t0 = time.perf_counter()
        speeds = speed(seq.times, inverse(poses))
        mapper.move([k.T for k in tracker.keyframes], [speeds[k.frame] for k in tracker.keyframes])
        mapper.refine(report=lambda i, loss, n: print(f"step {i}, loss {loss:.4f}, {n} Gaussians", file=sys.stderr))
        report["final_seconds"] = time.perf_counter() - t0
        report["gaussians"] = len(mapper)
        report["pictures"] = pictures(seq, mapper, inverse(poses), speeds, {f.frame for f in tracker.keyframes}, out)
        mapper.save_ply(out / "map.ply")
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


def speed(times, poses, frame=1 / 30):
    """How the camera moves in the time of a frame, at each frame, from the poses around it (world to camera)."""
    a, b = np.maximum(np.arange(len(times)) - 1, 0), np.minimum(np.arange(len(times)) + 1, len(times) - 1)
    return se3_log(poses[b] @ inverse(poses[a])) * (frame / np.maximum(times[b] - times[a], 1e-6))[:, None]


def pictures(seq, mapper, poses, speeds, keyframes, out, step=5):
    """How close the map is to the video: on every frame it was trained on, which is what papers give, on the others, and
    on both together as they come in the video. Of the frames it never saw, one in `step`. Three of those are written
    to `out`, the video at the left and the map at the right."""
    import cv2
    import torch

    from .mapper import psnr, ssim

    unseen = [i for i in range(0, len(seq), step) if i not in keyframes]
    shown = {unseen[len(unseen) * k // 4] for k in (1, 2, 3)} if unseen else set()
    found = {"trained": [], "unseen": [], "all": []}
    with torch.no_grad():
        for i in sorted(keyframes | set(range(0, len(seq), step))):
            t, rgb, depth = seq[i]
            v = mapper.view(rgb, depth, poses[i], t, speeds[i])
            made = mapper.picture(v.T, t, v)
            used = v.depth >= 0
            truth = v.rgb.float() / 255
            m = used[..., None].float()
            depth_error = float("nan")
            known = v.depth > 0
            if known.any():
                depth_error = float((mapper.seen(v).depth[known] - v.depth[known]).abs().mean() * 100)
            quality = [psnr(made, truth, used), float(ssim(made * m, truth * m)), depth_error]
            found["trained" if i in keyframes else "unseen"].append(quality)
            if i in shown:
                pair = (torch.cat([truth, made], 1) * 255).byte().cpu().numpy()
                cv2.imwrite(str(out / f"frame-{i:05d}.jpg"), pair[..., ::-1])
            if i % step == 0:
                found["all"].append(quality)
    names = ("psnr", "ssim", "depth_l1_cm")
    return {k: dict(zip(names, np.nanmean(v, 0).tolist()), count=len(v)) for k, v in found.items() if v}


def main(argv=None):
    a = parser().parse_args(argv)
    try:
        run(a)
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"splatslam: {e}")


if __name__ == "__main__":
    main()
