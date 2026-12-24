"""Opt-in mounted-camera geometry audit and RGB close-ups; no policy inputs."""
from pathlib import Path
import json

import numpy as np
from PIL import Image
import transforms3d as t3d


def capture_palm_mounts(env, output_dir):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    names = env.camera_manager.camera_names[0]
    cameras = env.camera_manager.cameras[0]
    head = cameras[names.index("cam_head")]

    def array(value):
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.asarray(value)

    old_pos, old_quat = head.get_world_pose(camera_axes="usd")
    report = {}
    try:
        for side in ("left", "right"):
            robot = next(r for r in env.robot_manager.robot_list
                         if r.robot_name.endswith(f"wuji_{side}"))
            pose = array(env.robot_manager.get_link_pose(
                robot, link_name=f"{side[0]}_wrist", env_idx_list=[0],
                is_relative=False)[0]).reshape(7)
            rotation = t3d.quaternions.quat2mat(pose[3:])
            center = pose[:3] + rotation @ robot.wrist_camera_eye_offset_local
            optic_rotation = rotation @ robot.wrist_camera_rotation_local
            cam = cameras[names.index(f"cam_{side}_wrist")]
            actual_pos, actual_quat = cam.get_world_pose(camera_axes="usd")
            position_error = float(np.linalg.norm(array(actual_pos) - center))
            rotation_error = float(np.max(np.abs(
                t3d.quaternions.quat2mat(array(actual_quat)) - optic_rotation)))
            report[side] = {
                "optical_center_in_palm_m": robot.wrist_camera_eye_offset_local.tolist(),
                "sensor_world_position_m": array(actual_pos).tolist(),
                "expected_world_position_m": center.tolist(),
                "position_error_m": position_error,
                "rotation_matrix_max_error": rotation_error,
            }
            # Use the existing head RGB sensor for external diagnostic views,
            # restoring it before any frame can enter the policy bridge.
            # External palm close-ups are defined by the palm, independently
            # of the onboard camera's finger-facing optical direction.
            sign = -1 if side == "left" else 1
            palm_normal = rotation @ np.asarray([0, sign, 0])
            finger_direction = rotation @ np.asarray([0, 0, -1])
            for label, distance, lateral in (("front", .18, 0), ("oblique", .16, .10)):
                eye = center + palm_normal * distance + rotation[:, 0] * lateral
                forward = center - eye
                forward /= np.linalg.norm(forward)
                right = np.cross(forward, finger_direction)
                right /= np.linalg.norm(right)
                view_rotation = np.column_stack((right, np.cross(right, forward), -forward))
                head.set_world_pose(eye, t3d.quaternions.mat2quat(view_rotation), camera_axes="usd")
                for _ in range(5):
                    env.render()
                    rgba = array(env.obs_manager.get_obs()[0]["vision"]["cam_head"]["color"])
                Image.fromarray(rgba[:, :, :3].astype(np.uint8)).save(out / f"{side}_{label}.png")
        (out / "live_mount_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        head.set_world_pose(old_pos, old_quat, camera_axes="usd")
        for _ in range(5):
            env.render()
            env.obs_manager.get_obs()
    print(f"[WUJI_MOUNT_AUDIT] {report}")
