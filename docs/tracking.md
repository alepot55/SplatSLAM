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

`readout` is the share of the time between two frames that the reading takes. We chose 0.6 for all the TUM cameras, on fr1/desk, fr1/desk2 and fr1/room: the error is flat between 0.5 and 0.7, and a negative value, which is physically wrong, makes it worse. For a camera with a global shutter, or for rendered pictures, it is 0.

The effect is not new: [Kerl, Stückler and Cremers](https://openaccess.thecvf.com/content_iccv_2015/html/Kerl_Dense_Continuous-Time_Tracking_ICCV_2015_paper.html) modelled it in 2015 for dense tracking, with a continuous path. Here it is a correction of the keypoints, a few lines before the usual tracker.

## Results

Absolute trajectory error on TUM RGB-D: root mean square over every frame with a ground truth, after one rigid alignment, no scale. The numbers of the others are the ones of the linked papers, not measured again by us.

<!-- table: papers -->

Every sequence we ran:

<!-- table: every -->

- **Which sequences chose the settings.** The settings were chosen on fr1/desk, fr1/desk2, fr1/room, fr2/xyz and fr3/office, the five of the first table. fr1/xyz, fr1/plant, fr1/teddy, fr1/360 and fr2/desk were run only afterwards, with the settings already fixed.
- **The depth of fr2.** The depth images of fr2 are read with 5,208 units in a metre, as ORB-SLAM2 does. The published configurations of MonoGS and LoopSplat use 5,000, which leaves a scale error of 4%. With 5,000 our error on fr2/xyz is <!-- xyz5000 --> cm.
- **As known live** is the error of each pose at the moment it was computed, before any later correction.
- One run for each sequence. The tracker has no random choice that changes from run to run.

## Do it again

```bash
pip install -e .
curl -L https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz | tar xz -C data
splatslam run data/rgbd_dataset_freiburg1_desk --no-map
splatslam run data/rgbd_dataset_freiburg1_desk --no-map --readout 0 --out outputs-without
python benchmarks/table.py outputs outputs-without
```
