# Camera tracking

Everything here runs on the CPU, in NumPy, SciPy and OpenCV. PyTorch and the GPU are for the map alone.

## How it works

1. **Features.** SIFT keypoints with RootSIFT descriptors, up to 1,200 for each picture, each with its depth. A pixel on the edge of an object gets no depth: the sensor mixes there what is in front and what is behind.
2. **A first pose.** The picture is matched whole against the one before. Matches looked for only around a predicted position tend to agree with the prediction, right or wrong, and a fast turn breaks the tracker.
3. **The pose.** The points of the nearby keyframes are projected with that pose and matched within a few pixels, then the pose is refined on pixels and depths together.
4. **Keyframes.** A frame that sees less than 70% of what the best frame saw since the last keyframe becomes one. Its new points enter the map, and the ten keyframes around it are adjusted together with their points (bundle adjustment, with every other keyframe that sees those points held still).
5. **Loops.** Each keyframe is compared with the older ones by a VLAD vector. A match confirmed by geometry bends the path (pose graph), joins the points seen twice and adjusts everything.

## The rolling shutter

The colour camera of a Kinect reads a picture row by row, and that takes a good part of the time between two frames. When the camera turns, the bottom of the picture is seen from another pose than the top. The usual pinhole model puts that difference into the pose and into the map.

SplatSLAM moves each keypoint to where a camera that takes the whole picture at once would have seen it. The speed comes from the first pose of step 2, the delay from the row, the distance from the depth:

```
P  = exp(-(v / height - 0.5) * readout * speed) * back_project(u, v, z)
```

`readout` is the share of the time between two frames that the reading takes. It is 0.6 for all the TUM cameras, a value chosen on fr1/desk and fr1/desk2: the error is flat between 0.5 and 0.7, and a negative value, which is physically wrong, makes it worse. For a camera with a global shutter, or for rendered pictures, it is 0.

The effect is not new: [Kerl, Stückler and Cremers](https://openaccess.thecvf.com/content_iccv_2015/html/Kerl_Dense_Continuous-Time_Tracking_ICCV_2015_paper.html) modelled it in 2015 for dense tracking, with a continuous path. Here it is a correction of the keypoints, a few lines before the usual tracker.

## Results

Absolute trajectory error on TUM RGB-D: root mean square over every frame with a ground truth, after one rigid alignment, no scale. The numbers of the others are the ones of the linked papers, not measured again here.

|  | map | fr1_desk | fr1_desk2 | fr1_room | fr2_xyz | fr3_office | mean |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [SplaTAM](https://arxiv.org/abs/2312.02126) | Gaussians | 3.35 | 6.54 | 11.13 | 1.24 | 5.16 | 5.48 |
| [MonoGS](https://arxiv.org/abs/2603.09673) | Gaussians | 1.59 | 7.03 | 8.55 | 1.44 | 1.49 | 4.02 |
| [LoopSplat](https://arxiv.org/abs/2603.09673) | Gaussians | 2.08 | 3.54 | 6.24 | 1.58 | 3.22 | 3.33 |
| [LightSplat](https://arxiv.org/abs/2609.07274) | Gaussians | 2.02 | 3.90 | 5.29 | 1.91 | 3.54 | 3.33 |
| [VarSplat](https://arxiv.org/abs/2603.09673) | Gaussians | 1.80 | 3.40 | 6.05 | 1.41 | 3.36 | 3.20 |
| [Photo-SLAM](https://arxiv.org/abs/2609.25746) | Gaussians | 2.60 | 2.77 | 6.95 | 0.30 | 1.00 | 2.72 |
| [GO-SLAM](https://arxiv.org/abs/2603.09673) | neural | 1.50 |  | 4.64 | 0.60 | 1.30 |  |
| [ORB-SLAM2](https://arxiv.org/abs/2312.02126) | sparse points | 1.60 | 2.20 | 4.70 | 0.40 | 1.00 | 1.98 |
| [ORB-SLAM3](https://arxiv.org/abs/2609.25746) | sparse points | 1.70 | 2.23 | 6.47 | 0.40 | 1.70 | 2.50 |
| **SplatSLAM**, mean of 5 runs | Gaussians | 1.35 | 1.93 | 2.39 | 0.62 | 1.04 | 1.47 |
| lowest and highest |  | 1.32 to 1.38 | 1.71 to 2.07 | 2.29 to 2.54 | 0.62 to 0.63 | 0.97 to 1.09 | 1.44 to 1.50 |

Every sequence that was run:

| sequence | frames | error, cm | without the readout | as known live | keyframes | loops | frames lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fr1_360 | 755 | 2.41 | 5.58 | 2.87 | 152 | 5 | 0 |
| fr1_desk | 586 | 1.36 | 1.76 | 1.40 | 88 | 1 | 0 |
| fr1_desk2 | 633 | 1.89 | 2.25 | 2.35 | 133 | 3 | 0 |
| fr1_plant | 1132 | 1.29 | 2.08 | 1.65 | 174 | 2 | 0 |
| fr1_room | 1359 | 2.29 | 4.63 | 7.13 | 237 | 2 | 0 |
| fr1_teddy | 1414 | 2.26 | 3.44 | 3.81 | 227 | 2 | 3 |
| fr1_xyz | 794 | 0.58 | 1.04 | 0.59 | 48 | 0 | 0 |
| fr2_desk | 2940 | 0.70 | 0.83 | 2.93 | 175 | 1 | 0 |
| fr2_xyz | 3647 | 0.62 | 0.63 | 0.61 | 123 | 0 | 0 |
| fr3_long_office_household | 2488 | 1.05 | 1.23 | 1.64 | 191 | 1 | 0 |

"Error" and "without the readout" are one run each. **As known live** is the error of each pose at the moment it was computed, before any later correction.

fr1/360 turns on the spot, fast. On that video a [2026 comparison](https://arxiv.org/abs/2609.25746) of six systems gives errors from 17 to 80 cm, 21 for ORB-SLAM3. SplatSLAM is 2.4 cm off, on one run.

### What is the same, and what is not

The videos, the depth sensor and the measure are the same for every system in the table. These things differ:

- **The final path is the one compared.** It comes after a last adjustment of all the keyframes. The live path, averaged over the five videos, is 2.6 cm off.
- **Real time.** SplatSLAM reads every frame of the video and takes the time it needs: about 22 frames a second on four CPU cores (fr1/desk), for a video of 30. Photo-SLAM and the ORB-SLAM systems run in real time.
- **Repeated runs.** The tracker is deterministic, so the five runs start one frame later each time, which changes every keyframe after it. The papers say how they repeat theirs, or do not say it.
- **Which frames count.** Here every frame with a ground truth within 0.02 seconds. MonoGS measures its keyframes only. SplaTAM's code gives the mean of the error, which is lower than its root mean square.
- **The depth of fr2.** The depth images of fr2 are read with 5,208 units in a metre, as ORB-SLAM2 does. The published configurations of MonoGS and LoopSplat use 5,000, which leaves a scale error of 4%. With 5,000 the error on fr2/xyz is 1.29 cm in place of 0.62, and the mean of the five 1.6 in place of 1.5.
- **The rolling shutter.** Without the correction the mean of the five, on one run, is 2.1 cm: below every Gaussian system in the table, above ORB-SLAM2. The papers of the other systems do not say that they correct it.
- **Which sequences chose the settings.** The settings were chosen on the five videos of the first table, with their ground truth. fr1/xyz, fr1/plant, fr1/teddy, fr1/360 and fr2/desk were run only afterwards, with the settings already fixed.

On fr2/xyz, a slow and steady video, Photo-SLAM and ORB-SLAM are more precise.

## Replica

Eight rendered rooms, with a perfect depth and no rolling shutter (`readout` is 0). Same measure, in centimetres. The settings are the ones of TUM RGB-D; only the noise of the depth is lower, and it was set before the first run.

|  | room0 | room1 | room2 | office0 | office1 | office2 | office3 | office4 | mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [SplaTAM](https://arxiv.org/abs/2603.09673) | 0.31 | 0.40 | 0.29 | 0.47 | 0.27 | 0.29 | 0.32 | 0.72 | 0.38 |
| [MonoGS](https://arxiv.org/abs/2603.09673) | 0.33 | 0.22 | 0.29 | 0.36 | 0.19 | 0.25 | 0.12 | 0.81 | 0.32 |
| [Photo-SLAM](https://arxiv.org/abs/2603.09673) | 0.54 | 0.39 | 0.31 | 0.52 | 0.44 | 1.28 | 0.78 | 0.58 | 0.60 |
| [LoopSplat](https://arxiv.org/abs/2603.09673) | 0.28 | 0.22 | 0.17 | 0.22 | 0.16 | 0.49 | 0.20 | 0.30 | 0.26 |
| [VarSplat](https://arxiv.org/abs/2603.09673) | 0.20 | 0.23 | 0.19 | 0.26 | 0.15 | 0.34 | 0.15 | 0.35 | 0.23 |
| [GS-ICP SLAM](https://arxiv.org/abs/2609.25746) | 0.14 | 0.16 | 0.11 | 0.18 | 0.12 | 0.17 | 0.18 | 0.20 | 0.16 |
| [G2S-ICP SLAM](https://arxiv.org/abs/2609.25746) | 0.14 | 0.16 | 0.10 | 0.19 | 0.12 | 0.16 | 0.17 | 0.20 | 0.15 |
| **SplatSLAM**, one run | 0.12 | 0.12 | 0.11 | 0.15 | 0.13 | 0.15 | 0.15 | 0.17 | 0.14 |

Here the best systems are level: 0.01 cm between them is less than what a second run can change. Those that align the depth itself (GS-ICP, G2S-ICP) are strong on a perfect depth, and lose more with a real sensor: the same paper gives GS-ICP 13 cm on fr1/desk2 and 18 on fr1/room.

## Do it again

```bash
pip install -e .
mkdir -p data
curl -L https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz | tar xz -C data
splatslam run data/rgbd_dataset_freiburg1_desk --no-map
splatslam run data/rgbd_dataset_freiburg1_desk --no-map --readout 0 --out outputs-without
python benchmarks/table.py outputs outputs-without
```

`--start N` begins N frames later: the five runs of the first table are N from 0 to 4, and their numbers are in `benchmarks/repeats.json`.

Replica, as rendered by the authors of iMAP and packed by those of NICE-SLAM (12 GB): `https://cvg-data.inf.ethz.ch/nice-slam/data/Replica.zip`. After a run on each of the eight rooms, `python benchmarks/table.py outputs` prints their table.
