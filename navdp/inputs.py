"""NavDP camera input, shared by the data export and the onboard runtime (one definition, so training and use match).

`head_depth_camera` records 1024 x 576 RGB and lossless depth in millimetres (vertical field of view 56 deg,
horizontal 87 deg). NavDP's RGB-D encoder takes 224 x 224 frames: the centre 576 x 576 square (56 deg x 56 deg)
is cut out and resized. RGB is handed to NavDP as BGR / 255 (as in the course NavDP profile); depth as metres with
readings outside 0.1-5 m set to 0.
"""
import numpy as np

SIZE = 224
DEPTH_RANGE_M = (0.1, 5.0)


def square(image: np.ndarray, size: int = SIZE) -> np.ndarray:
    """Centre square crop, resized to size x size (area filter for RGB, nearest for depth so no mixed edges)."""
    import cv2
    h, w = image.shape[:2]
    side = min(h, w)
    y0, x0 = (h - side) // 2, (w - side) // 2
    crop = np.ascontiguousarray(image[y0:y0 + side, x0:x0 + side])
    interpolation = cv2.INTER_AREA if crop.ndim == 3 else cv2.INTER_NEAREST
    return cv2.resize(crop, (size, size), interpolation=interpolation)


def navdp_rgb(rgb_uint8: np.ndarray) -> np.ndarray:
    """224 x 224 x 3 uint8 RGB -> float32 BGR / 255."""
    return np.ascontiguousarray(rgb_uint8[..., ::-1]).astype(np.float32) / 255.0


def navdp_depth(depth_mm: np.ndarray) -> np.ndarray:
    """224 x 224 uint16 millimetres -> 224 x 224 x 1 float32 metres, outside 0.1-5 m set to 0."""
    metres = depth_mm.astype(np.float32) / 1000.0
    metres[(metres < DEPTH_RANGE_M[0]) | (metres > DEPTH_RANGE_M[1])] = 0.0
    return metres[..., None]
