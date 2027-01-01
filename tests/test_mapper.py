import dataclasses

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from splatslam.geometry import Camera, se3_exp  # noqa: E402
from splatslam.mapper import Mapper, MapSettings, psnr, ssim  # noqa: E402
from splatslam.raster import Render  # noqa: E402

from .conftest import Room  # noqa: E402

CAMERA = Camera(26.0, 26.0, 15.5, 11.5, 32, 24)


def smooth_room():
    room = Room(CAMERA)
    room.walls = np.stack([np.stack([np.full((512, 512), 60 + 30 * k), *np.mgrid[:512, :512] // 3], -1) for k in range(6)]).astype(np.uint8)
    return room


@pytest.fixture(scope="module")
def built():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    room = smooth_room()
    T = se3_exp([[0.05 * i, 0, 0, 0, 0.06 * i, 0] for i in range(5)])
    m = Mapper(CAMERA, MapSettings(stride=2), "cpu")
    for i in (0, 1, 3, 4):
        m.add(*room(T[i]), T[i], i / 30)
        m.live(5)
    before = psnr(m.picture(T[2], 2 / 30), torch.tensor(room(T[2])[0]) / 255)
    m.refine(40)
    return m, T[2], torch.tensor(room(T[2])[0]) / 255, before


def test_shows_a_view_it_never_saw(built):
    m, T, truth, before = built
    after = psnr(m.picture(T, 2 / 30), truth)
    assert after > before
    assert after > 27


def test_new_gaussians_only_where_the_map_is_empty(built):
    owner = torch.bincount(built[0].owner)
    assert owner[1:].max() < 0.5 * owner[0]


def test_the_map_follows_its_keyframes(built):
    m, T, _, _ = built
    here = m.picture(T)
    M = se3_exp([0.5, 0.2, -0.3, 0.4, 0.1, 0.9])
    old = [v.T.numpy() for v in m.views]
    m.move([p @ M for p in old])
    assert psnr(m.picture(T @ M), here) > 45
    m.move(old)
    assert psnr(m.picture(T), here) > 45


def test_ply_opens_with_the_right_number_of_gaussians(built, tmp_path):
    m = built[0]
    m.save_ply(tmp_path / "map.ply")
    head, body = (tmp_path / "map.ply").read_bytes().split(b"end_header\n", 1)
    fields = head.count(b"property float")
    assert f"element vertex {len(m)}".encode() in head
    assert len(body) == 4 * fields * len(m)


def test_ssim_of_a_picture_with_itself():
    a = torch.rand(20, 30, 3)
    assert abs(float(ssim(a, a)) - 1) < 1e-5
    assert float(ssim(a, torch.rand(20, 30, 3))) < 0.3


def test_rolling_shutter_bends_the_picture_as_the_camera_does(monkeypatch, room, camera):
    camera = dataclasses.replace(camera, readout=0.8)
    speed = np.array([0.02, 0, 0, 0.03, 0.05, 0.04])
    T = se3_exp(np.array([0.1, 0, 0, 0, 0.2, 0]))
    rgb, depth = (torch.tensor(x).float() for x in room(T))
    rolling, rolling_depth = room(T, (camera.readout, speed))
    m = Mapper(camera, device="cpu")
    monkeypatch.setattr(m, "render", lambda T: Render(rgb / 255, depth, torch.ones_like(depth), {}))
    truth = torch.tensor(rolling) / 255
    v = m.view(rolling, rolling_depth, T, 0.0, speed)
    inside = (slice(20, -20), slice(20, -20))
    assert psnr(m.seen(v).rgb[inside], truth[inside]) > psnr(rgb[inside] / 255, truth[inside]) + 10
    assert (m.seen(v).depth[inside] - v.depth[inside]).abs().mean() < 0.05
