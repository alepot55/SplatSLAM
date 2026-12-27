# SplatSLAM

## Online RGB-D mapping in this fork

This branch adds an [incremental mapper](gaussian_splatting_slam/online.py)
to Alessandro Potenza's [SplatSLAM](https://github.com/alepot55/SplatSLAM).
The [parent launcher](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/blob/feat/splatslam-metric-rgbd/docker/README.md#online-splatslam)
streams UniDepthV2 depth and camera predictions. The
[RGB-D raster tracker](gaussian_splatting_slam/raster_tracking.py)
optimizes six camera motion parameters against a frozen Gaussian map.
Run `./scripts/start-splatslam.sh` from the parent checkout. The default
profile remains `splatslam`. All profiles run independently of MonoGS.

Add `--profile splatslam-window` to test the [MonoGS](https://github.com/muskie82/MonoGS)
RGB-D tracking and mapping design with this fork's renderer. It uses full
resolution tracking, [gradient masks](gaussian_splatting_slam/tracking_loss.py),
camera-frame pose increments and an eight-keyframe window. Each update on
a new keyframe accumulates gradients across active views and up to two
older views before stepping the Gaussian optimizer. Use
`--profile splatslam-keyframes` to replay one view per step. The parent
estimates fixed intrinsics from the first five images. These two profiles
keep accepted poses and exposure fixed by default. The joint window
also accepts `--local-ba` and `--exposure` independently.

Use `./scripts/start-splatslam.sh --profile splatslam-rgbd` from the
parent checkout to enable both camera optimizations alongside
keyframe-only insertion, raster visibility and MonoGS-style density
control. The [window optimizer](gaussian_splatting_slam/window_adjustment.py)
anchors the first view, refines three recent poses and fits log gain and
bias for active keyframes. The [comparison](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/blob/feat/splatslam-metric-rgbd/docs/monogs-native.md)
explains the scheduling and renderer differences.

In `splatslam-window` and `splatslam-keyframes`, `--near-plane 0.2` selects
a 20 cm tracking cutoff and `--stable-projection` differentiates the same clamped
covariance projection used in the forward pass. The parent also exposes
`--adaptive-seeds`, `--densify`, `--raster-overlap` and `--scheduled-pruning`.
The [density controller](gaussian_splatting_slam/refinement.py) uses
both RGB and depth gradients. Map edits preserve the Adam state of
surviving rows and stay within the configured Gaussian budget.

The parent Docker builder compiles the [tracking CUDA extension](gaussian_splatting_slam/cuda/tracking.cu)
for its pinned PyTorch and gsplat versions. It composites RGB and axial depth
in one pass and differentiates projected centres, conics and depth. The mapper
continues to use gsplat for training. For a standalone tracker in the same
environment with NVCC and Ninja, run the following once in the tracking
process from this checkout before calling `track`.

```python
import sys
from torch.utils.cpp_extension import load

sys.modules["_splatslam_rgbd"] = load(
    "_splatslam_rgbd", ["gaussian_splatting_slam/cuda/tracking.cu"], extra_cuda_cflags=["-O3"]
)
```

`OnlineMapper.update(camera, batch, iterations)` consumes one estimated
Nerfstudio camera, an H × W × 3 RGB8 tensor and aligned H × W × 1 float32
camera-axis depth in metres on CUDA. The first frame initializes the map.
Later frames add uncovered surfaces, retire low-opacity Gaussians and
optimize the current and recent views with persistent Adam state. All
updates require RGB and valid depth supervision. The parent supplies the
estimated intrinsics and per-frame iteration budgets. The mapper also prunes
poorly supported Gaussians that repeatedly contradict visible depth. The original upstream video method
below remains independently available.

## Original project

Rebuilds a room from ordinary video as a cloud of 3D Gaussians, with no depth sensor.

<p><a href="https://alepot55.github.io/alepot55/projects/slam-gaussian-splatting/"><picture><source media="(prefers-reduced-motion: reduce)" srcset=".github/readme/room-still.webp"><img src=".github/readme/room.webp" width="100%" alt="A camera moves through a living room rebuilt as 3D Gaussians: two sofas, a piano, a white column, then a dining table beside a bookcase"></picture></a></p>

Nine seconds inside the map of a living room. Every picture is rendered from the map, none is a frame of the video. The [whole clip](https://alepot55.github.io/alepot55/projects/slam-gaussian-splatting/) lasts 17 seconds and can be paused.

A bachelor's thesis (Honours Programme, Sapienza University of Rome, 2024), built on `splatfacto`, the Gaussian Splatting method of [Nerfstudio](https://docs.nerf.studio/).

## Try it

You need an NVIDIA GPU, Python 3.10 and the CUDA 11.8 toolkit: `gsplat` compiles its kernels on the first run, so `nvcc` has to be on the path.

```bash
pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 nerfstudio==1.0.1 "numpy<2" \
  --extra-index-url https://download.pytorch.org/whl/cu118

git clone https://github.com/alepot55/SplatSLAM.git
cd SplatSLAM
pip install -e .
```

Keep these versions. Later releases of Nerfstudio changed the functions this code calls.

Then film a room and train on the video. `ns-process-data` finds the camera positions, and needs COLMAP and `ffmpeg` installed:

```bash
ns-process-data video --data room.mp4 --output-dir data/room
ns-train gaussian_splatting_slam --data data/room
```

The terminal prints the address of the viewer. The map is saved under `outputs/room/`, and opens again with `ns-viewer --load-config` and the path of its `config.yml`. A capture from Polycam or Record3D works in place of the video, with `ns-process-data polycam` or `record3d`.

## What the map is made of

<p><picture><source media="(min-width: 768px)" srcset=".github/readme/gaussians-row.webp"><img src=".github/readme/gaussians.webp" width="100%" alt="The same view of the living room four times: a blur, rough shapes, a soft picture, and the sharp rendered view"></picture></p>

One view of the room, redrawn for this page with 8, 128 and 1,200 flat Gaussians, then the view as the map renders it. A Gaussian is a soft ellipse with a position, a shape, a colour and an opacity. The map holds them in three dimensions, with a colour that changes with the viewpoint.

Training renders the map from the position of a frame, compares the two pictures and corrects the Gaussians. Where the map is too coarse, it adds new ones.

## What it does not do

- **It is not live.** All the frames and their camera positions have to be there before training, which takes them in random order.
- **It does not track the camera.** `tracker.py` gives each frame a pose offset, but no optimiser receives it, so the camera positions stay the ones it was given.
- **It turns no frame away by default.** The overlap test gives two identical views a score of 0.5, and the threshold is 0.8. With `--pipeline.covisibility-threshold 0.4`, a frame is used only if it overlaps less than 80 percent with each of the last ten. If no frame passes, training waits forever.
- **It has no quality numbers.** It was tried on videos of a living room, a room and a kitchen, and the results were judged by eye.

<p><img src=".github/readme/column.webp" width="640" alt="Left, a white column torn into streaks. Right, the same column with clean edges"></p>

The same column, two seconds apart in the clip: torn from one viewpoint, whole from the other.

## Reference

<details>
<summary>Options</summary>

- `--max-num-iterations`, default 60,000: training steps
- `--pipeline.max-window`, default 10: how many recent frames a new one is compared with
- `--pipeline.covisibility-threshold`, default 0.8: the score at which a frame is turned away. Scores go from 0 to 0.5.
- `--pipeline.model.warmup-length`, default 1,000: steps before Gaussians are added or removed
- `--pipeline.model.refine-every`, default 199: a round of adding and removing at each multiple of this number, on odd steps only. An even number turns the rounds off.

The options of `splatfacto` work too. `ns-train gaussian_splatting_slam --help` lists them all.

</details>

<details>
<summary>What changes from splatfacto</summary>

| | `splatfacto` 1.0.1 | here |
| --- | --- | --- |
| training steps | 30,000 | 60,000 |
| Gaussians added and removed | every 100 steps, after 500 | every 398 steps, after 1,000 |
| learning rate of the positions, at the start | 0.00016 | 0.000016 |
| choice of the frame | random | random, then the overlap test |

| file | what is in it |
| --- | --- |
| `config.py` | the method that `ns-train` finds, with its defaults |
| `pipeline.py` | the window of ten frames and the choice of the next one |
| `model.py` | the overlap between two views, and steps that alternate between mapping and tracking |
| `tracker.py` | the pose offset of each frame |

</details>

<details>
<summary>The three rooms, as videos</summary>

Living room

<video src="https://github.com/alessandro-potenza/Gaussian_Splatting_SLAM/assets/61759069/91978c1e-f757-4e60-9f89-8a4325a594fb" controls width="100%"></video>

Room

<video src="https://github.com/alessandro-potenza/Gaussian_Splatting_SLAM/assets/61759069/3873ef02-11ca-4fdb-bbb8-a02bf7c55339" controls width="100%"></video>

Kitchen

<video src="https://github.com/alessandro-potenza/Gaussian_Splatting_SLAM/assets/61759069/efa44483-a665-41ca-8e2f-37018e24aff4" controls width="100%"></video>

</details>

<details>
<summary>Citation</summary>

```bibtex
@software{potenza2024splatslam,
  title  = {SplatSLAM},
  author = {Potenza, Alessandro},
  year   = {2024},
  url    = {https://github.com/alepot55/SplatSLAM},
  note   = {Bachelor's thesis, Sapienza University of Rome}
}
```

</details>

By Alessandro Potenza. [MIT](https://opensource.org/licenses/MIT) licence. Thanks to the [Nerfstudio](https://github.com/nerfstudio-project/nerfstudio) team, whose library this extends.
