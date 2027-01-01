import json

import numpy as np
import pytest

from splatslam import cli
from splatslam.data import Sequence
from splatslam.geometry import Camera, inverse, se3_exp

from .conftest import Room


class Video(Sequence):
    """Twelve frames of the room, kept in memory."""

    def __init__(self, room, poses):
        times = np.arange(len(poses)) / 30
        super().__init__("room", room.camera, times, list(poses), list(poses), 1.0, (times, inverse(poses)))
        self.room = room

    def __getitem__(self, i):
        return (self.times[i], *self.room(self.rgb[i]))

    def cut(self, start=0, stop=None, step=1):
        return Video(self.room, np.array(self.rgb[start:stop:step]))


@pytest.fixture
def video(monkeypatch):
    poses = se3_exp([[0.02 * i, 0, 0, 0, 0.04 * i, 0] for i in range(12)])
    made = Video(Room(Camera(130.0, 130.0, 79.5, 59.5, 160, 120, depth_noise=0.002)), poses)
    monkeypatch.setattr(cli, "load", lambda folder: made)


def test_run_without_the_map(video, tmp_path):
    cli.main(["run", "room", "--no-map", "--out", str(tmp_path)])
    report = json.loads((tmp_path / "room" / "report.json").read_text())
    assert report["ate"]["rmse_cm"] < 2
    assert "gaussians" not in report
    assert not (tmp_path / "room" / "map.ply").exists()


def test_run_builds_and_writes_the_map(video, tmp_path):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    cli.main(["run", "room", "--device", "cpu", "--live-steps", "1", "--final-steps", "5", "--out", str(tmp_path)])
    report = json.loads((tmp_path / "room" / "report.json").read_text())
    assert report["gaussians"] > 100
    assert report["pictures"]["all"]["psnr"] > 10
    assert (tmp_path / "room" / "map.ply").exists()
    assert list((tmp_path / "room").glob("frame-*.jpg"))
