# The map

A cloud of 3D Gaussians, built from the keyframes while the camera is tracked and refined at the end. It is drawn with [gsplat](https://github.com/nerfstudio-project/gsplat) on an NVIDIA GPU.

## How it works

1. **A keyframe adds Gaussians** where the map is empty, or where it has something behind what the camera sees.
2. **Gaussians follow their keyframe.** When a loop moves the keyframes, the map moves with them, so it is never built again.
3. **Each row of a picture has its own pose.** The map is drawn once, as a camera that takes the whole picture at once would see it, then each pixel is read where the rolling shutter saw it. The comparison with the video, and so the training, happens after that. It is the same correction that the [tracker](tracking.md#the-rolling-shutter) makes on its keypoints, with the same `readout`.
4. **Exposure.** Each keyframe has a gain and an offset for each colour, because these cameras change them on their own.
5. **The last pass**, 7,000 steps on all the keyframes, moves the Gaussians where they are needed (the MCMC strategy of gsplat), up to 400,000 of them.

## Results

PSNR on TUM RGB-D in decibels, higher is better: how close the pictures drawn from the map are to the video. The three videos are the ones that papers report. One run for each video, on an NVIDIA T4. A second run of fr1/desk and fr1/room gave the same values within 0.03 dB.

![A desk with two screens, cables, books and a telephone: the video at the left, the map at the right, almost the same](fr1-desk.jpg)

A frame of fr1/desk that the map never used: the video at the left, the map at the right. The video is from [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) (CC BY 4.0).

|  | one map | fr1_desk | fr2_xyz | fr3_office | mean |
| --- | --- | ---: | ---: | ---: | ---: |
| [LoopSplat](https://arxiv.org/abs/2603.09673) | yes | 22.03 | 22.68 | 23.47 | 22.73 |
| [SplaTAM](https://arxiv.org/abs/2603.09673) | yes | 22.00 | 24.50 | 21.90 | 22.80 |
| [VarSplat](https://arxiv.org/abs/2603.09673) | yes | 22.03 | 23.85 | 23.53 | 23.14 |
| [Gaussian-SLAM](https://arxiv.org/abs/2603.09673) | no | 24.01 | 25.02 | 26.13 | 25.05 |
| [VTGS-SLAM](https://arxiv.org/abs/2603.21055) | no | 27.09 | 33.01 | 30.50 | 30.20 |
| [SGAD-SLAM](https://arxiv.org/abs/2603.21055) | no | 39.21 | 36.74 | 39.86 | 38.60 |
| **SplatSLAM** | yes | 26.48 | 27.90 | 26.71 | 27.03 |
| **SplatSLAM**, frames never used | yes | 25.44 | 27.64 | 26.30 | 26.46 |

- **One map or many.** LoopSplat, SplaTAM, VarSplat and SplatSLAM draw every picture from one map of the whole video. Gaussian-SLAM is measured on separate pieces of the map; VTGS-SLAM and SGAD-SLAM tie Gaussians to each picture. They are closer to the pictures they were built from. On another dataset, ScanNet++, the paper of SGAD-SLAM gives 36.7 dB on the pictures used and 22.3 on new ones.
- **Frames used and never used.** Papers measure the pictures the map was trained on, which is the first row of SplatSLAM: every keyframe. The second row is one in five of the other frames. Their pose comes from the tracker, which did read them, and their exposure from the two keyframes around them.
- **The choice of keyframes** differs from system to system, and with it the pictures that are measured.
- **Exposure** helps the numbers of SplatSLAM. Not every system in the table corrects it.
- **The black border** that appears when the lens distortion is removed is left out of the measure: no camera saw it.
- The numbers of the others are copied from the linked papers, not measured again.

Every video that was run:

| sequence | trained, dB | unseen, dB | unseen, without the readout | SSIM, unseen | depth, unseen, cm |
| --- | ---: | ---: | ---: | ---: | ---: |
| fr1_desk | 26.48 | 25.44 | 24.10 | 0.86 | 2.62 |
| fr1_desk2 | 25.49 | 24.15 | 22.86 | 0.84 | 3.93 |
| fr1_room | 25.77 | 24.56 | 23.38 | 0.83 | 3.91 |
| fr2_xyz | 27.90 | 27.64 | 27.39 | 0.88 | 2.21 |
| fr3_long_office_household | 26.71 | 26.30 | 25.88 | 0.87 | 4.99 |

"Without the readout" is the same run with the rolling shutter corrected in the tracker but not in the map.

On a T4 the map takes 45 to 110 seconds while tracking, then about 3 minutes for the last pass.

## Do it again

`gsplat` has ready-made builds for Python 3.10. This is the set that was used, for CUDA 12.4:

```bash
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu124
pip install "numpy<2" ninja jaxtyping rich setuptools
pip install --no-deps "https://github.com/nerfstudio-project/gsplat/releases/download/v1.5.3/gsplat-1.5.3%2Bpt24cu124-cp310-cp310-linux_x86_64.whl"
pip install -e .
splatslam run data/rgbd_dataset_freiburg1_desk
```

`report.json` holds the numbers, `map.ply` the map, and three pictures put the video next to the map on frames it never used. `python benchmarks/table.py map` prints the tables above, from `benchmarks/map.json`.
