from .franka_wuji_common import get_robot_config as _get_robot_config


def get_robot_config():
    return _get_robot_config("right")
