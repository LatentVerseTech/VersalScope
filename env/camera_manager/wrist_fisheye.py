"""Optional native RTX wrist lens; absent environment setting keeps pinhole."""
import math
import os

ENV_KEY = 'ROBODOJO_WRIST_FISHEYE_DIAGONAL_DEG'
WRIST_NAMES = ('cam_left_wrist', 'cam_right_wrist')


def requested_fov():
    value = os.environ.get(ENV_KEY)
    if not value:
        return None
    degrees = float(value)
    if not math.isfinite(degrees) or not 0 < degrees <= 180:
        raise ValueError(f'{ENV_KEY} must be in (0, 180]')
    return degrees


def apply(camera, name):
    degrees = requested_fov()
    if degrees is None or name not in WRIST_NAMES:
        return
    width, height = camera.get_resolution()
    # OpenCV fisheye with zero distortion coefficients is equidistant:
    # radial pixel distance = focal_px * angle from the optical axis.
    focal = math.hypot(width, height) / math.radians(degrees)
    cx, cy = width / 2., height / 2.
    coefficients = [0., 0., 0., 0.]
    camera.set_opencv_fisheye_properties(
        cx=cx, cy=cy, fx=focal, fy=focal, fisheye=coefficients)
    camera.robodojo_lens = dict(
        model='opencvFisheye', projection='equidistant',
        diagonal_fov_deg=degrees, resolution=[width, height],
        intrinsic_matrix=[[focal, 0., cx], [0., focal, cy], [0., 0., 1.]],
        distortion_coefficients=coefficients)
    print(f'[wrist camera] {name}: native RTX equidistant {degrees:g} deg diagonal, '
          f'{width}x{height}, focal={focal:.4f}px', flush=True)
