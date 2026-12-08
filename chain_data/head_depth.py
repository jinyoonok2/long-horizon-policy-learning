"""Head depth recording: lossless 16-bit millimetres (FFV1 in .mkv) instead of MolmoSpaces' wrist-range depth video.

MolmoSpaces writes every depth sensor with the wrist D405 encoding (0.05-0.55 m packed into H.264 RG, crf 23).
The added head depth camera (decision 7) looks across rooms, so before December 8 its video kept only the
~9 % of pixels closer than 0.55 m. From then on the head depth sensor is written as

    episode_<n>_head_depth_camera_depth<suffix>.mkv   uint16 millimetres, 0 = invalid, FFV1 lossless

with one frame per recorded step, like the other videos. Pixels outside 0.05-10 m or not finite are 0.
The h5 reference (obs/sensor_data/head_depth_camera_depth) still names the .mp4; `read` maps it to the
.mkv. Wrist depth keeps the MolmoSpaces encoding (its range matches the D405).

    python -m chain_data.head_depth check   # CPU round-trip test of the encoding
"""
from pathlib import Path

import numpy as np

SENSOR = "head_depth_camera_depth"
DEPTH_MIN_M, DEPTH_MAX_M = 0.05, 10.0


def to_millimetres(frames) -> np.ndarray:
    """(T, H, W) or (T, H, W, 1) depth in metres -> uint16 millimetres, 0 where invalid."""
    depth = np.asarray(frames, np.float32)
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if depth.ndim != 3:
        raise ValueError(f"head depth frames must be (T, H, W), got {depth.shape}")
    valid = np.isfinite(depth) & (depth >= DEPTH_MIN_M) & (depth <= DEPTH_MAX_M)
    return np.where(valid, np.rint(depth * 1000.), 0).astype(np.uint16)


def mkv_path(path) -> Path:
    return Path(path).with_suffix(".mkv")


def write(frames, path, fps: float) -> Path:
    """Write depth frames (metres) as a lossless 16-bit FFV1 video next to `path`, with suffix .mkv."""
    import imageio_ffmpeg
    mm = to_millimetres(frames)
    out = mkv_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    height, width = mm.shape[1:]
    writer = imageio_ffmpeg.write_frames(
        str(out), (width, height), pix_fmt_in="gray16le", pix_fmt_out="gray16le", codec="ffv1",
        fps=fps, quality=None, macro_block_size=1, output_params=["-level", "3", "-slices", "4"])
    writer.send(None)
    for frame in mm:
        writer.send(np.ascontiguousarray(frame.astype("<u2")).tobytes())
    writer.close()
    return out


def read(path, metres: bool = True) -> np.ndarray:
    """Read a head depth video (.mkv, or the .mp4 name stored in the h5) -> (T, H, W) metres or uint16 mm."""
    import imageio_ffmpeg
    reader = imageio_ffmpeg.read_frames(str(mkv_path(path)), pix_fmt="gray16le", bits_per_pixel=16)
    meta = next(reader)
    width, height = meta["size"]
    frames = [np.frombuffer(b, "<u2").reshape(height, width) for b in reader]
    mm = np.stack(frames) if frames else np.zeros((0, height, width), np.uint16)
    return mm.astype(np.float32) / 1000. if metres else mm


def install() -> None:
    """Route the head depth sensor through `write`; every other sensor keeps the MolmoSpaces path."""
    from molmo_spaces.utils import save_utils
    if getattr(save_utils._save_sensor_video, "_chain_head_depth", False):
        return
    original = save_utils._save_sensor_video

    def save_sensor_video(sensor_name, sensor_type, frames, video_path, fps, logger=None):
        if sensor_type == "depth" and sensor_name == SENSOR:
            frames = np.array(frames) if isinstance(frames, list) else frames
            out = write(frames, video_path, fps)
            if logger is not None:
                logger.debug(f"{sensor_name}: {len(frames)} frames -> {out} (uint16 mm, FFV1)")
            return None
        return original(sensor_name, sensor_type, frames, video_path, fps, logger)

    save_sensor_video._chain_head_depth = True
    save_utils._save_sensor_video = save_sensor_video


def check() -> None:
    """Round trip on synthetic room-like depth: exact to 1 mm inside the range, 0 outside."""
    import tempfile
    import time
    rng = np.random.default_rng(0)
    t, h, w = 60, 576, 1024
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    frames = []
    for i in range(t):
        floor = np.where(v > h * .55, 1.2 * h * .45 / np.maximum(v - h * .55, 1.), np.inf)
        wall = 3.0 + 0.002 * (u - w / 2) + 0.01 * i
        box = np.where((abs(u - 300 - 2 * i) < 120) & (abs(v - 380) < 90), 1.4, np.inf)
        frames.append(np.minimum(np.minimum(floor, wall), box) + rng.normal(0, 1e-4, (h, w)))
    frames = np.stack(frames).astype(np.float32)
    frames[:, :5, :5] = np.nan
    frames[:, 10:20, 10:20] = 0.01
    frames[:, 30:40, 30:40] = 25.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "episode_00000000_head_depth_camera_depth_test.mp4"
        start = time.time()
        out = write(frames, path, fps=20)
        seconds = time.time() - start
        back = read(path, metres=False)
        size = out.stat().st_size
    expect = to_millimetres(frames)
    assert back.shape == expect.shape, (back.shape, expect.shape)
    assert np.array_equal(back, expect), "FFV1 round trip is not exact"
    assert (back[:, :5, :5] == 0).all() and (back[:, 10:20, 10:20] == 0).all() and (back[:, 30:40, 30:40] == 0).all()
    inside = expect > 0
    err = np.abs(expect[inside] / 1000. - frames[inside])
    print(f"exact round trip, {t} frames {w}x{h}: {size / 2**20:.1f} MB ({size / t / 2**10:.0f} KB/frame), "
          f"write {seconds:.1f} s, max quantisation error {err.max() * 1000:.2f} mm")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["check"]:
        check()
    else:
        print(__doc__)
