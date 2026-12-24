"""Map one driven gripper coordinate to explicitly controlled joints.

Robotiq's remaining joints follow the asset's physical mimic constraints.
Legacy two-joint grippers retain their original affine mapping.
"""


def joint_targets(robot, driven):
    if getattr(robot, "single_drive_gripper", False):
        return [float(driven)]
    mimic = robot.gripper_move["mimic"]
    return [float(driven), float(driven * mimic[1] + mimic[2])]


def reset_joint_positions(robot, driven):
    """Consistent RESET coordinates, including passive physical followers.

    During execution only the drive is commanded. A state reset must also
    place its constrained followers; resetting only finger_joint injects a
    large mimic-constraint impulse on the next physics step.
    """
    values = dict(zip(robot.gripper_joints_name, joint_targets(robot, driven)))
    if not getattr(robot, 'single_drive_gripper', False):
        return values
    if not hasattr(robot, '_reset_mimic_relations'):
        from pxr import Usd, UsdPhysics
        import math
        stage = Usd.Stage.Open(str(robot.SceneCfg.spawn.usd_path))
        relations = []
        for prim in stage.Traverse():
            if not prim.IsA(UsdPhysics.Joint):
                continue
            for rel in prim.GetRelationships():
                if not rel.GetName().startswith('physxMimicJoint:') or not rel.GetName().endswith(':referenceJoint'):
                    continue
                targets = rel.GetTargets()
                prefix = rel.GetName().removesuffix('referenceJoint')
                gear = prim.GetAttribute(prefix+'gearing').Get()
                offset = prim.GetAttribute(prefix+'offset').Get() or 0.
                if prim.IsA(UsdPhysics.RevoluteJoint):
                    offset = math.radians(offset)
                if len(targets) != 1 or gear is None:
                    raise ValueError('Incomplete native gripper mimic relation')
                relations.append((prim.GetName(), targets[0].name, float(gear), float(offset)))
        robot._reset_mimic_relations = relations
    pending = list(robot._reset_mimic_relations)
    while pending:
        rest = []
        for name, reference, gear, offset in pending:
            if reference not in values:
                rest.append((name, reference, gear, offset))
            else:
                values[name] = -gear*values[reference]-offset
        if len(rest) == len(pending):
            raise ValueError('Disconnected native gripper mimic relation')
        pending = rest
    return values
