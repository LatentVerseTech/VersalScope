GEMINI_345LG = {
    "resolution": (640, 480),
    "focal_length": 10.0,
    "horizontal_aperture": 22.212,
    # Isaac Sim enforces square pixels for 640x480 pinhole cameras (22.212 * 480 / 640 = 16.659),
    # matching the recorded robodojo_3500 pretraining intrinsic fx = fy = 288.13254.
    "vertical_aperture": 16.659,
    "clipping_range": (0.005, 10.0),
}
THIRD_VIEW = {
    "resolution": (640, 480),
    "focal_length": 13.0,
    "horizontal_aperture": 20.955,
    "vertical_aperture": 15.71625,
    "clipping_range": (0.005, 10.0),
}
D435 = {
    "resolution": (640, 480),
    "focal_length": 13.0,
    "horizontal_aperture": 20.955,
    "vertical_aperture": 15.71625,
    "clipping_range": (0.0001, 10.0),
}
# The WUJI camera is mounted only 100--200 mm from its working fingertips.
# A standard D435 template crops either the open hand or the curled four-finger
# paddle because that motion sweeps roughly 90 mm across the near field.  Keep
# square pixels and use a 96-degree horizontal field of view so both endpoints
# remain observable in RGB without moving the sensor or tracking the garment.
WUJI_WRIST_RGB = {
    "resolution": (640, 480),
    "focal_length": 10.0,
    "horizontal_aperture": 22.212,
    "vertical_aperture": 16.659,
    "clipping_range": (0.0001, 10.0),
}
LARGE_D435 = {
    "resolution": (640, 480),
    "focal_length": 16.95,
    "horizontal_aperture": 20.955,
    "vertical_aperture": 15.71625,
    "clipping_range": (0.005, 10.0),
}
PINHOLE = {"position": (0.0, 0.0, 0.0), "orientation": (1.0, 0.0, 0.0, 0.0)}

# Regular dual-Panda profile only; not a calibrated RoboMIND camera replica.
# Square pixels, unchanged output size and physical mounts.
FRANKA_HEAD_RGB = {**GEMINI_345LG, "focal_length": 7.0, "vertical_aperture": 16.659}
FRANKA_WRIST_RGB = {**D435, "focal_length": 9.0}
