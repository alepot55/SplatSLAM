# SplatSLAM

Follows a depth camera through a room and rebuilds the room as a cloud of 3D Gaussians.

<p><a href="https://alepot55.github.io/alepot55/projects/slam-gaussian-splatting/"><picture><source media="(prefers-reduced-motion: reduce)" srcset=".github/readme/room-still.webp"><img src=".github/readme/room.webp" width="100%" alt="A camera moves through a living room rebuilt as 3D Gaussians: two sofas, a piano, a white column, then a dining table beside a bookcase"></picture></a></p>

Nine seconds inside the map of a living room, from the first version of the project (2024). Every picture is rendered from the map, none is a frame of the video.

## How far off the camera is

| system | mean error |
| --- | ---: |
| **SplatSLAM** | **1.5** |
| ORB-SLAM2 (no Gaussians) | 2.0 |
| Photo-SLAM | 2.7 |
| VarSplat | 3.2 |
| LoopSplat | 3.3 |
| MonoGS | 4.0 |
| SplaTAM | 5.5 |

Mean error of the path on the five TUM RGB-D videos that papers on Gaussian SLAM report, in centimetres. Lower is better. SplatSLAM is the mean of five runs on a CPU, slower than real time; the numbers of the others come from published papers. [Every video, what differs between the systems, and how to run it again](docs/tracking.md).

On the eight rendered rooms of Replica the mean is 0.14 cm, level with the best published (0.15).

![The path of the camera in fr1/room seen from above, drawn on the ground truth. Without the correction the error is 4.6 cm, with it 2.3 cm](docs/fr1-room.svg)

A Kinect reads each picture row by row while the camera moves, so the bottom of a picture is seen from another place than the top. SplatSLAM moves every keypoint to where it would be in a picture taken all at once. The papers of the other systems in the table do not mention such a correction.

![A desk with two screens, cables, books and a telephone: the video at the left, the map at the right, almost the same](docs/fr1-desk.jpg)

A frame of fr1/desk that the map never used: the video at the left, the map at the right. The video is from [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) (CC BY 4.0).

The same correction is in the map. On the three videos that papers report, pictures drawn from it reach 27.0 dB of PSNR, against 23.1 for the best published system found that keeps one map for the whole video (VarSplat), and 26.5 on frames the map never used. Systems that tie Gaussians to each picture score higher on the pictures they were built from. [The map, measured](docs/mapping.md).

## Try it

The camera alone needs no GPU:

```bash
git clone https://github.com/alepot55/SplatSLAM.git
cd SplatSLAM
pip install -e .

mkdir data
curl -L https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz | tar xz -C data
splatslam run data/rgbd_dataset_freiburg1_desk --no-map
```

The path of the camera and the error are in `outputs/rgbd_dataset_freiburg1_desk/`.

The map needs an NVIDIA GPU, with PyTorch and [gsplat](https://github.com/nerfstudio-project/gsplat):

```bash
pip install -e ".[map]"
splatslam run data/rgbd_dataset_freiburg1_desk
```

`map.ply` opens in any viewer of Gaussian Splatting. `gsplat` compiles its kernels on the first run, so `nvcc` has to be on the path. [The versions that were used](docs/mapping.md#do-it-again) need no compiler.

## What is inside

| file | what it does |
| --- | --- |
| `splatslam/tracker.py` | where the camera is, the keyframes, the loops |
| `splatslam/features.py` | keypoints, how they are matched, which places look alike |
| `splatslam/optimize.py` | least squares: one pose, poses and points together, a graph of poses |
| `splatslam/mapper.py` | the Gaussians: they follow their keyframe when the tracker corrects it |
| `splatslam/raster.py` | `gsplat` on a GPU, a small renderer in plain PyTorch for the tests |

## What it does not do yet

- **It needs a depth image for every picture.** A phone video alone is not enough.
- **It is not real time.** The tracker reads about 22 frames a second on four CPU cores; the videos have 30.
- **It reads recorded videos**, in the formats of TUM RGB-D and Replica, not a live camera.

For a live system with ROS 2 that estimates the depth from colour images, see [RGBD-3DGS-SLAM](https://github.com/jagennath-hari/RGBD-3DGS-SLAM) by Jagennath Hari, which grew from the first version of this project.

## The thesis of 2024

A bachelor's thesis (Honours Programme, Sapienza University of Rome), built on `splatfacto`, the Gaussian Splatting method of [Nerfstudio](https://docs.nerf.studio/). It takes camera positions already computed by COLMAP and trains the map; it does not track the camera. The code is in `gaussian_splatting_slam/`, unchanged. [How to run it, and what it does](docs/thesis.md).

## Reference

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

By Alessandro Potenza. [MIT licence](LICENSE). Thanks to the [Nerfstudio](https://github.com/nerfstudio-project/nerfstudio) team, whose library this extends.
