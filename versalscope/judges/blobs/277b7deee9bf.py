"""Pure USD joint-chain and pad geometry; no evaluation/data dependencies."""
import numpy as np
from scipy.spatial.transform import Rotation


def matrix(pose):
    result = np.eye(4)
    result[:3, 3] = pose[:3]
    result[:3, :3] = Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix()
    return result


def pose(transform):
    return np.r_[transform[:3, 3], np.roll(Rotation.from_matrix(transform[:3, :3]).as_quat(), 1)]


def points_in(points, transform):
    return points @ transform[:3,:3].T + transform[:3,3]


def inner_pad(points, side, reference='pad'):
    """Inner surface of the distal half, from actual pad vertices, in EEF axes.

    Both installed grippers approach along +X and close along +/-Y. These
    hardware axes are explicit; no object-specific grasp offset is fitted.
    """
    low,high=points.min(0),points.max(0)
    distal=points[points[:,0] >= (low[0]+high[0])/2]
    inward=distal[:,1].min() if side=='left' else distal[:,1].max()
    face=distal[np.abs(distal[:,1]-inward)<.0005]
    center=(face.min(0)+face.max(0))/2
    if reference=='tip':center[0]=points[:,0].max()
    elif reference!='pad':raise ValueError('Unknown jaw reference')
    return center


class USDChain:
    """Read actual fixed/revolute joint frames; independent of the IK URDF."""
    def __init__(self, path, root, tool):
        from pxr import Usd, UsdPhysics
        stage = Usd.Stage.Open(str(path))
        joints = {}
        for prim in stage.Traverse():
            if not prim.IsA(UsdPhysics.Joint):
                continue
            joint = UsdPhysics.Joint(prim)
            parent, child = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            if not parent or not child:
                continue
            def local(n):
                p = getattr(joint, f'GetLocalPos{n}Attr')().Get()
                q = getattr(joint, f'GetLocalRot{n}Attr')().Get()
                return matrix([*p, q.GetReal(), *q.GetImaginary()])
            axis = None
            if prim.IsA(UsdPhysics.RevoluteJoint):
                axis = np.eye(3)['XYZ'.index(UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get())]
            joints[child[0].name] = (parent[0].name, prim.GetName(), local(0), local(1), axis)
        self.chain = []
        while tool != root:
            item = joints[tool]
            self.chain.insert(0, item)
            tool = item[0]

    def fk(self, joints):
        transform = np.eye(4)
        for _, name, a, b, axis in self.chain:
            rotate = np.eye(4)
            if axis is not None:
                rotate[:3, :3] = Rotation.from_rotvec(axis*joints.get(name, 0.)).as_matrix()
            transform = transform @ a @ rotate @ np.linalg.inv(b)
        return transform


