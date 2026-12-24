"""Frozen native pad readout for instruction observations only."""
import numpy as np

def grasp_frame(robot):
    """Orientation of the +X approach / +Y closing frame in native EEF axes."""
    if robot.robot_name.startswith('tianji_'):
        from versalscope.tianji_description import description
        from scipy.spatial.transform import Rotation
        native = np.asarray(description()['arms'][robot.side]['native_from_canonical'])
        base = native[:3, :3] @ Rotation.from_euler('z', 90, degrees=True).as_matrix()
        return base @ np.array([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])
    return np.eye(3)


def tianji_contact_geometry(robot, reference='pad'):
    """Read Marvin pad surfaces through the URDF chain into native Link7."""
    from pathlib import Path
    from xml.etree import ElementTree as ET
    from versalscope.tianji_description import origin
    from .instruction_robot_geometry import points_in
    path = Path(robot.urdf_path)
    root = ET.parse(path).getroot()
    joints = {j.find('child').get('link'): j for j in root.findall('joint')}
    frame = grasp_frame(robot)
    pads = [];finger_meshes=[]
    dtype = np.dtype([('normal', '<f4', (3,)), ('vertices', '<f4', (3, 3)), ('attribute', '<u2')])
    def tool_mesh(name):
        link = root.find(f"link[@name='{name}']")
        collision = link.find('collision')
        if collision is None:return None
        mesh = collision.find('geometry/mesh')
        if mesh is None:return None
        transform = np.eye(4)
        axis = np.zeros(3)
        current = name
        while current != robot.ee_link_name:
            if current not in joints:return None
            joint = joints[current]
            if joint.get('type') not in ('fixed','prismatic'):return None
            local = origin(joint.find('origin'))
            axis = local[:3, :3] @ axis
            if joint.get('type') == 'prismatic':
                mimic = joint.find('mimic')
                factor = float(mimic.get('multiplier', '1')) if mimic is not None else 1.
                axis += local[:3, :3] @ np.fromstring(joint.find('axis').get('xyz'), sep=' ') * factor
            transform = local @ transform
            current = joint.find('parent').get('link')
        points = np.frombuffer((path.parent/mesh.get('filename')).read_bytes(), dtype=dtype, offset=84)['vertices'].reshape(-1, 3)
        points = points * np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
        return points_in(points,transform@origin(collision.find('origin'))),axis
    for name in robot.contact_body_names:
        vertices,axis=tool_mesh(name)
        in_grasp = vertices @ frame
        side = 'left' if in_grasp[:, 1].mean() > 0 else 'right'
        # Marvin's inner skin slopes toward the closing axis by five degrees.
        # Its most inward vertices are the tip edge, not a pad FACE. Selecting
        # that extremum made pad==tip and reduced the cloth region to a plane.
        triangles = in_grasp.reshape(-1, 3, 3)
        normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
        areas = np.linalg.norm(normals, axis=1)/2
        normals /= np.maximum(2*areas[:, None], 1e-15)
        centers = triangles.mean(axis=1)
        distal = (in_grasp[:, 0].min()+in_grasp[:, 0].max())/2
        inward = -1. if side == 'left' else 1.
        candidates = ((triangles[:, :, 0].min(axis=1) >= distal)
                      & (normals[:, 1]*inward > .95) & (areas > 1e-12))
        indices = np.flatnonzero(candidates)
        if not len(indices):
            raise ValueError('Missing Marvin distal inner contact face')
        largest = indices[np.argmax(areas[indices])]
        surface = (candidates & (normals @ normals[largest] > 1.-1e-6)
                   & (np.abs((centers-centers[largest]) @ normals[largest]) < 1e-6))
        if reference == 'pad':
            center = np.average(centers[surface], axis=0, weights=areas[surface])
        elif reference == 'tip':
            points = triangles[surface].reshape(-1, 3)
            edge = points[np.abs(points[:, 0]-points[:, 0].max()) < 1e-6]
            center = (edge.min(axis=0)+edge.max(axis=0))/2
        else:
            raise ValueError('Unknown jaw reference')
        pads.append((center @ frame.T, axis));finger_meshes.append((vertices,axis))
    for link in root.findall('link'):
        if link.get('name') in robot.contact_body_names:continue
        geometry=tool_mesh(link.get('name'))
        if geometry is not None:finger_meshes.append(geometry)
    robot._instruction_finger_meshes=('prismatic',finger_meshes)
    openings = np.linspace(0., 1., 101)
    low, high = robot.gripper_scale
    positions = np.array([p for p, _ in pads])[None] + np.array([a for _, a in pads])[None] * (
        low + openings[:, None, None] * (high - low))
    widths = np.abs((positions[:, 0] - positions[:, 1]) @ frame[:, 1])
    if not np.all(np.diff(widths) > 0):
        raise ValueError('Nonmonotonic Marvin pad aperture')
    return openings, positions.mean(1), widths


def contact_geometry(robot=None, reference='pad'):
    """Actual distal pad FACE centers, not the Tip3 encoding's tip endpoints.

    Reuse only the USD joint-chain and pad-surface geometry helpers; no saved
    preparation, trajectory, robot state or policy is an input.
    """
    if robot is not None and robot.robot_name == 'x5':
        return x5_contact_geometry(robot, reference)
    if robot is not None and robot.robot_name.startswith('tianji_'):
        return tianji_contact_geometry(robot, reference)
    import os
    from pxr import Usd, UsdGeom, UsdPhysics
    from .instruction_robot_geometry import inner_pad, points_in, USDChain
    from pathlib import Path
    from env.global_configs import ROOT_DIR
    asset=os.environ.get('ROBODOJO_FRANKA_ROBOTIQ_USD',str(
        __import__('versalscope.paths', fromlist=['franka_robotiq_usd']).franka_robotiq_usd()))
    stage=Usd.Stage.Open(asset);gearing={'finger_joint':1.};pads=[];finger_meshes=[]
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.RevoluteJoint) and '/Gripper/' in str(prim.GetPath()):
            values=[a for a in prim.GetAttributes() if a.GetName().endswith(':gearing')]
            if values:gearing[prim.GetName()]=-float(values[0].Get())
    for side in ('left','right'):
        name=side+'_inner_finger';body=stage.GetPrimAtPath('/panda/Gripper/Robotiq_2F_85/'+name)
        meshes=[p for p in Usd.PrimRange(body) if p.IsA(UsdGeom.Mesh) and 'fingertipsstep' in p.GetName()]
        if len(meshes)!=1:raise ValueError('Expected one authored pad mesh per finger')
        world=np.asarray(UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
        mesh=meshes[0];transform=np.asarray(UsdGeom.Xformable(mesh).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
        local=points_in(np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get()),np.linalg.inv(world)@transform)
        chain=USDChain(asset,'base_link',name);zero=chain.fk({})
        face=inner_pad(points_in(local,zero),side,reference=reference)
        pads.append((points_in(face[None],np.linalg.inv(zero))[0],chain))
        finger_meshes.append((local,chain))
    if robot is not None:
        # The palm/knuckles can hit a tall bottle even when its pad corridor
        # is clear. Use all authored gripper colliders for the open approach.
        finger_meshes=[];cache=UsdGeom.XformCache();chains={}
        for collider in Usd.PrimRange(stage.GetPrimAtPath('/panda/Gripper/Robotiq_2F_85'),Usd.TraverseInstanceProxies()):
            if not collider.HasAPI(UsdPhysics.CollisionAPI):continue
            if not UsdPhysics.CollisionAPI(collider).GetCollisionEnabledAttr().Get():continue
            body=collider
            while not body.HasAPI(UsdPhysics.RigidBodyAPI):body=body.GetParent()
            inverse=np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(body)).T)
            name=body.GetName()
            if name not in chains:chains[name]=USDChain(asset,'base_link',name)
            for mesh in Usd.PrimRange(collider,Usd.TraverseInstanceProxies()):
                if not mesh.IsA(UsdGeom.Mesh):continue
                local=points_in(np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get()),
                    inverse@np.asarray(cache.GetLocalToWorldTransform(mesh)).T)
                finger_meshes.append((local,chains[name]))
        robot._instruction_finger_meshes=('robotiq',finger_meshes,gearing)
    openings=np.linspace(0,1,101);positions=[]
    for opening in openings:
        joints={name:scale*(1-opening)*np.pi/4 for name,scale in gearing.items()}
        positions.append([points_in(p[None],chain.fk(joints))[0] for p,chain in pads])
    positions=np.asarray(positions);widths=positions[:,0,1]-positions[:,1,1]
    if not np.all(np.diff(widths)>0):raise ValueError('Nonmonotonic pad aperture')
    return openings,positions.mean(1),widths


def garment_jaw_region(robot, opening):
    """Actual installed distal pad region in native EEF coordinates.

    The source X5 box is a hardware measurement, not a requested cloth pose.
    Keep material co-motion/lift criteria; use the new fingers' own pad region.
    """
    if not hasattr(robot, '_instruction_pad_geometry'):
        values, pads, widths = contact_geometry(robot)
        _, tips, _ = contact_geometry(robot, reference='tip')
        robot._instruction_pad_geometry = values, pads, tips, widths, grasp_frame(robot)
    values, pads, tips, widths, frame = robot._instruction_pad_geometry
    center = np.array([np.interp(opening, values, pads[:, i]) for i in range(3)])
    tip = np.array([np.interp(opening, values, tips[:, i]) for i in range(3)])
    length = abs(float((tip-center)@frame[:, 0]))
    width = float(np.interp(opening, values, widths))/2
    return dict(center=center.tolist(), rotation=frame.tolist(),
                approach_bounds=[-length, length], closing_bounds=[-width-.002, width+.002])


def x5_contact_geometry(robot, reference='pad'):
    """Actual X5 prismatic jaws in its native EEF/link6 frame.

    Read the installed URDF and finger meshes, not Robotiq's rotary linkage.
    The normalized command's zero is below the URDF limit: sample only the
    physically attainable aperture, while normal closure still commands zero.
    """
    from pathlib import Path
    from xml.etree import ElementTree
    from scipy.spatial.transform import Rotation
    from .instruction_robot_geometry import inner_pad
    path=Path(robot.urdf_path);urdf=ElementTree.parse(path).getroot()
    dtype=np.dtype([('normal','<f4',(3,)),('vertices','<f4',(3,3)),('attribute','<u2')])
    pads=[];axes=[];limits=[]
    for side,name in zip(('left','right'),robot.gripper_joints_name):
        joint=urdf.find(f"joint[@name='{name}']")
        if joint.get('type')!='prismatic' or joint.find('parent').get('link')!=robot.ee_link_name:
            raise ValueError('Expected native X5 finger-to-EEF prismatic joints')
        link=urdf.find(f"link[@name='{joint.find('child').get('link')}']")
        collision=link.find('collision');mesh=collision.find('geometry/mesh')
        blob=(path.parent/mesh.get('filename')).read_bytes()
        points=np.frombuffer(blob,dtype=dtype,offset=84)['vertices'].reshape(-1,3)
        points=points*np.fromstring(mesh.get('scale','1 1 1'),sep=' ')
        def transform(origin):
            if origin is None:return Rotation.identity(),np.zeros(3)
            return (Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')),
                    np.fromstring(origin.get('xyz','0 0 0'),sep=' '))
        local,offset=transform(collision.find('origin'));points=local.apply(points)+offset
        rot,offset=transform(joint.find('origin'));points=rot.apply(points)+offset
        pads.append(inner_pad(points,side,reference=reference));axes.append(rot.apply(np.fromstring(joint.find('axis').get('xyz'),sep=' ')))
        limits.append((float(joint.find('limit').get('lower')),float(joint.find('limit').get('upper'))))
    low,high=robot.gripper_scale
    openings=np.linspace((max(v[0] for v in limits)-low)/(high-low),1.,101)
    positions=np.asarray(pads)[None]+np.asarray(axes)[None]*(low+openings[:,None,None]*(high-low))
    widths=positions[:,0,1]-positions[:,1,1]
    if not np.all(np.diff(widths)>0):raise ValueError('Nonmonotonic X5 pad aperture')
    return openings,positions.mean(1),widths


