"""Deterministic collision-mesh pinch proposals for benchmark reset only.

No rollouts, model outputs, RGB models, or per-layout grasp coordinates are read.
A proposal is not a grasp: the simulator must establish and measure contact.
"""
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


def tabletop_orientation(orientation,frame):
    """Follow an object's yaw during open approach, not its free rolling."""
    direction=(orientation@frame)[:,2].copy();direction[2]=0.
    # The lateral direction lies along a horizontal rod's shaft and remains
    # defined when that rod rolls. Its radial closing vector can point straight
    # up or reverse during rolling, so it must not determine the wrist yaw.
    if np.linalg.norm(direction)>1e-8:
        closing=np.cross(direction,[0.,0.,-1.])
    else:
        closing=(orientation@frame)[:,1].copy();closing[2]=0.
    closing/=np.linalg.norm(closing)
    approach=np.array([0.,0.,-1.])
    return np.column_stack((approach,closing,np.cross(approach,closing)))@frame.T


def tianji_contact_geometry(robot, reference='pad'):
    """Read Marvin pad surfaces through the URDF chain into native Link7."""
    from pathlib import Path
    from xml.etree import ElementTree as ET
    from versalscope.tianji_description import origin
    from .robot_geometry import points_in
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
    robot._preparation_finger_meshes=('prismatic',finger_meshes)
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
    from .robot_geometry import inner_pad, points_in, USDChain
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
        robot._preparation_finger_meshes=('robotiq',finger_meshes,gearing)
    openings=np.linspace(0,1,101);positions=[]
    for opening in openings:
        joints={name:scale*(1-opening)*np.pi/4 for name,scale in gearing.items()}
        positions.append([points_in(p[None],chain.fk(joints))[0] for p,chain in pads])
    positions=np.asarray(positions);widths=positions[:,0,1]-positions[:,1,1]
    if not np.all(np.diff(widths)>0):raise ValueError('Nonmonotonic pad aperture')
    return openings,positions.mean(1),widths


def open_finger_boxes(robot,opening,pad):
    """Swept approach geometry of the installed fingers, in the grasp frame."""
    from .robot_geometry import points_in
    data=robot._preparation_finger_meshes;frame=grasp_frame(robot);boxes=[]
    cache=getattr(robot,'_preparation_box_cache',None)
    if cache is None or cache[0] is not data:
        cache=(data,{})
        robot._preparation_box_cache=cache
    opening=float(opening)
    offset=np.asarray(pad)@frame
    if opening in cache[1]:
        return [box-offset for box in cache[1][opening]]
    for vertices,kinematics in data[1]:
        if data[0]=='prismatic':
            low,high=robot.gripper_scale
            points=vertices+kinematics*(low+opening*(high-low))
        else:
            joints={name:scale*(1-opening)*np.pi/4 for name,scale in data[2].items()}
            points=points_in(vertices,kinematics.fk(joints))
        # The pad offset translates every section equally. Build the tool's
        # sections once per aperture, rather than transforming every mesh for
        # each candidate grasp direction and pad depth.
        points=points@frame
        # Separate the tip and proximal finger: their closing clearances differ.
        edges=np.linspace(points[:,0].min(),points[:,0].max(),5)
        for a,b in zip(edges[:-1],edges[1:]):
            section=points[(points[:,0]>=a-1e-9)&(points[:,0]<=b+1e-9)]
            if len(section):boxes.append(np.stack((section.min(0),section.max(0))))
    cache[1][opening]=boxes
    return [box-offset for box in boxes]


def clear_finger_entry(triangles,center,orientation,boxes):
    """Exclude grasps whose open fingers hit the object on vertical entry."""
    local=(triangles-center)@orientation
    for lo,hi in boxes:
        # Sweep each finger section from above the object to its grasp depth.
        inside=local[:,:,0]<=hi[0];counts=inside.sum(1)
        parts=[local[counts==3]]
        # Clip crossing faces at the final fingertip plane before projection.
        # Projecting their below-tip vertices falsely fills a bowl's opening.
        for count in (1,2):
            faces=local[counts==count]
            if not len(faces):continue
            order=np.argsort(inside[counts==count],axis=1)
            ordered=np.take_along_axis(faces,order[:,:,None],axis=1)
            if count==1:
                a=ordered[:,2];b=ordered[:,0];c=ordered[:,1]
                ab=a+(b-a)*((hi[0]-a[:,0])/(b[:,0]-a[:,0]))[:,None]
                ac=a+(c-a)*((hi[0]-a[:,0])/(c[:,0]-a[:,0]))[:,None]
                parts.append(np.stack((a,ab,ac),axis=1))
            else:
                a=ordered[:,1];b=ordered[:,2];c=ordered[:,0]
                bc=b+(c-b)*((hi[0]-b[:,0])/(c[:,0]-b[:,0]))[:,None]
                ac=a+(c-a)*((hi[0]-a[:,0])/(c[:,0]-a[:,0]))[:,None]
                parts.extend((np.stack((a,b,bc),axis=1),np.stack((a,bc,ac),axis=1)))
        faces=np.concatenate(parts)
        if not len(faces):continue
        xy=faces[:,:,1:]-(lo[1:]+hi[1:])/2;half=(hi[1:]-lo[1:])/2
        overlap=np.all(xy.min(1)<half,axis=1)&np.all(xy.max(1)>-half,axis=1)
        for i,j in ((0,1),(1,2),(2,0)):
            edge=xy[:,j]-xy[:,i];axis=np.column_stack((-edge[:,1],edge[:,0]))
            projections=np.einsum('ijk,ik->ij',xy,axis);radius=np.abs(axis)@half
            overlap&=(projections.min(1)<=radius)&(projections.max(1)>=-radius)
        if overlap.any():return False
    return True


def garment_jaw_region(robot, opening):
    """Actual installed distal pad region in native EEF coordinates.

    The source X5 box is a hardware measurement, not a requested cloth pose.
    Keep material co-motion/lift criteria; use the new fingers' own pad region.
    """
    if not hasattr(robot, '_preparation_pad_geometry'):
        values, pads, widths = contact_geometry(robot)
        _, tips, _ = contact_geometry(robot, reference='tip')
        robot._preparation_pad_geometry = values, pads, tips, widths, grasp_frame(robot)
    values, pads, tips, widths, frame = robot._preparation_pad_geometry
    center = np.array([np.interp(opening, values, pads[:, i]) for i in range(3)])
    tip = np.array([np.interp(opening, values, tips[:, i]) for i in range(3)])
    length = abs(float((tip-center)@frame[:, 0]))
    width = float(np.interp(opening, values, widths))/2
    return dict(center=center.tolist(), rotation=frame.tolist(),
                approach_bounds=[-length, length], closing_bounds=[-width-.002, width+.002])


def installed_garment_coordinates(relative, rows, side, source_bounds):
    bounds=np.broadcast_to(source_bounds,(len(rows),3,2)).copy()
    regions=[s['arms'][side].get('installed_jaw_region') for s in rows]
    if all(region is not None for region in regions):
        relative=np.asarray([(p-np.asarray(r['center']))@np.asarray(r['rotation'])
                             for p,r in zip(relative,regions)])
        for i,region in enumerate(regions):
            bounds[i,0]=region['approach_bounds']
            bounds[i,1]=region['closing_bounds']
    return relative,bounds


def installed_material_triangles(spec, rows, relative, bounds, faces, drift, travel, lift):
    """Same material and motion evidence, with actual triangle/pad overlap.

    Native X5 jaws and installed gripper contact strips can intersect a cloth
    triangle without containing all three vertices. Requiring every vertex
    to fit confuses mesh resolution with retention. The same face must
    intersect the real jaws in EVERY frame and its three material vertices
    must satisfy the original motion bounds. Coordinates and bounds are
    already resolved into the corresponding gripper's frame by the caller.
    """
    valid=((drift<=spec['max_relative_motion_m']) & (travel>=spec['min_gripper_travel_m'])
           & (lift>=spec['min_lift_m'])
           & (np.linalg.norm(relative,axis=-1).max(0)<=spec['max_anchor_distance_m']))
    if spec['max_lift_m'] is not None:valid &= lift<=spec['max_lift_m']
    retained=valid[faces].all(1)
    for vertices,box in zip(relative,bounds):
        triangles=vertices[faces]-box.mean(1)
        half=(box[:,1]-box[:,0])/2
        edges=np.roll(triangles,-1,axis=1)-triangles
        axes=np.concatenate((np.broadcast_to(np.eye(3),(len(faces),3,3)),
            np.cross(edges[:,0],edges[:,1])[:,None],
            np.cross(edges[:,:,None],np.eye(3)[None,None]).reshape(-1,9,3)),axis=1)
        projections=np.einsum('nvi,nai->nav',triangles,axes);radius=np.abs(axes)@half
        retained &= ~((projections.min(2)>radius)|(projections.max(2)<-radius)).any(1)
    return int(retained.sum())


def x5_contact_geometry(robot, reference='pad'):
    """Actual X5 prismatic jaws in its native EEF/link6 frame.

    Read the installed URDF and finger meshes, not Robotiq's rotary linkage.
    The normalized command's zero is below the URDF limit: sample only the
    physically attainable aperture, while normal closure still commands zero.
    """
    from pathlib import Path
    from xml.etree import ElementTree
    from scipy.spatial.transform import Rotation
    from .robot_geometry import inner_pad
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


def sections(triangles, z):
    """Intersect actual triangles with a horizontal plane; retain concavities."""
    result=[];normals=[]
    for triangle in triangles:
        points=[]
        for i,j in ((0,1),(1,2),(2,0)):
            a,b=triangle[i],triangle[j]
            if (a[2]<=z<b[2]) or (b[2]<=z<a[2]):
                points.append(a[:2]+(b[:2]-a[:2])*(z-a[2])/(b[2]-a[2]))
        if len(points)==2 and np.linalg.norm(points[0]-points[1])>1e-7:
            result.append(points)
            normal=np.cross(triangle[1]-triangle[0],triangle[2]-triangle[0])
            normals.append(normal/np.linalg.norm(normal))
    return np.asarray(result),np.asarray(normals)


def surface_pinch(triangles, center, axis, *, exterior=False):
    """Intersect a 3D line with both wall surfaces around an interior point."""
    e1=triangles[:,1]-triangles[:,0];e2=triangles[:,2]-triangles[:,0]
    h=np.cross(axis,e2);det=np.einsum('ij,ij->i',e1,h)
    valid=np.abs(det)>1e-10;inv=np.zeros_like(det);inv[valid]=1/det[valid]
    delta=center-triangles[:,0];u=inv*np.einsum('ij,ij->i',delta,h)
    q=np.cross(delta,e1);v=inv*(q@axis);t=inv*np.einsum('ij,ij->i',e2,q)
    valid&=(u>=-1e-6)&(v>=-1e-6)&(u+v<=1+1e-6)
    negative=np.flatnonzero(valid&(t<0));positive=np.flatnonzero(valid&(t>0))
    if not len(negative) or not len(positive):return None
    i=negative[np.argmin(t[negative]) if exterior else np.argmax(t[negative])]
    j=positive[np.argmax(t[positive]) if exterior else np.argmin(t[positive])]
    normals=np.cross(e1[[i,j]],e2[[i,j]]);normals/=np.linalg.norm(normals,axis=1)[:,None]
    alignment=float(np.min(np.abs(normals@axis)))
    if alignment<.9:return None
    return center+axis*(t[i]+t[j])/2,float(t[j]-t[i]),alignment


def shaft_axis(triangles):
    """Surface-area principal axis, independent of mesh tessellation density."""
    triangles=np.asarray(triangles)
    weights=np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=1)
    weights/=weights.sum()
    mean=np.einsum('i,ij->j',weights,triangles.mean(1))
    vertices=triangles-mean;sums=vertices.sum(1)
    covariance=(np.einsum('i,ijk,ijl->kl',weights,vertices,vertices)
                +np.einsum('i,ik,il->kl',weights,sums,sums))/12
    values,vectors=np.linalg.eigh(covariance)
    return vectors[:,-1] if values[-1]>4*max(values[-2],1e-12) else None


def pinch_candidates(triangles, home, maximum_width=.075, minimum_width=.003, *, align_surfaces=False):
    triangles=np.asarray(triangles,float)
    if triangles.ndim!=3 or triangles.shape[1:]!=(3,3) or not np.isfinite(triangles).all():
        raise ValueError('Finite triangulated collision surfaces required')
    vertices=triangles.reshape(-1,3);lo,hi=vertices.min(0),vertices.max(0)
    candidates=[];shaft=shaft_axis(triangles)
    # Handles of flat tools can lie below every slice of a taller head.
    # Include surface-height quantiles instead of sampling only box height.
    heights=np.unique(np.r_[lo[2]+np.array([.75,.55,.9,.35])*(hi[2]-lo[2]),
                            np.quantile(triangles.mean(1)[:,2],[.1,.25,.5,.75,.9])])
    for z in heights:
        segments,normals=sections(triangles,z)
        if not len(segments):continue
        center=(lo[:2]+hi[:2])/2
        for angle in np.linspace(0,np.pi,12,endpoint=False):
            closure=np.array([np.cos(angle),np.sin(angle)])
            if shaft is not None and abs(np.r_[closure,0.]@shaft)>.5:continue
            cross=np.array([-closure[1],closure[0]])
            points=segments-center;u=points@closure;v=points@cross
            for lateral in np.linspace(v.min()*.8,v.max()*.8,5):
                hits=[]
                for uv,vv,normal3d in zip(u,v,normals):
                    if not ((vv[0]<=lateral<vv[1]) or (vv[1]<=lateral<vv[0])):continue
                    normal=abs(vv[1]-vv[0])/np.hypot(uv[1]-uv[0],vv[1]-vv[0])
                    value=uv[0]+(uv[1]-uv[0])*(lateral-vv[0])/(vv[1]-vv[0])
                    if not any(abs(value-h[0])<1e-5 for h in hits):hits.append((value,normal,normal3d))
                hits.sort(key=lambda hit:hit[0])
                if len(hits)<2:continue
                # A tube's two thin walls are not its grasp width. Include
                # opposing EXTERNAL surfaces, as well as individual walls of
                # a wide bowl/handle. Odd mesh seams need not discard a valid
                # pair of external contact faces.
                pairs=[(0,len(hits)-1)]
                if len(hits)%2==0:pairs += [(i,i+1) for i in range(0,len(hits),2)]
                for i,j in dict.fromkeys(pairs):
                    a,b=hits[i],hits[j];width=b[0]-a[0]
                    if not minimum_width<=width<=maximum_width or min(a[1],b[1])<.75:continue
                    if i and a[0]-hits[i-1][0]<.015:continue
                    if j+1<len(hits) and hits[j+1][0]-b[0]<.015:continue
                    position=np.r_[center+closure*(a[0]+b[0])/2+cross*lateral,z]
                    # Keep a tabletop entry vertical. Tapered walls should not
                    # tip the entire long gripper into the table or cup rim.
                    axis=np.r_[closure,0.]
                    alignment=min(abs(a[2]@axis),abs(b[2]@axis))
                    if alignment<.7:continue
                    approach=np.array([0.,0.,-1.])
                    variants=[(position,approach,axis,width,alignment)]
                    if (align_surfaces and shaft is None and alignment<.94
                            and abs(a[2]@b[2])>.9):
                        # A horizontal squeeze on a sloping vessel wall ejects
                        # it upwards. Align the closing axis with BOTH contact
                        # normals and re-intersect the actual wall at that angle.
                        # Opposite exterior sides of a bowl have divergent
                        # normals; keep that enclosing pinch as its own option.
                        # Do not overwrite the entire slice's `normals` with
                        # this pair: later rays still need ALL slice faces.
                        pair_normals=np.asarray([a[2],b[2]])
                        aligned=(pair_normals*np.sign(pair_normals@axis)[:,None]).sum(0)
                        aligned/=np.linalg.norm(aligned)
                        pinch=surface_pinch(triangles,position,aligned)
                        if pinch is not None and minimum_width<=pinch[1]<=maximum_width:
                            entry=approach-aligned*(approach@aligned)
                            entry/=np.linalg.norm(entry)
                            # Merely aligning point normals does not improve
                            # the finite fingers' support of a loaded rim.
                            variants.append((pinch[0],entry,aligned,pinch[1],pinch[2]))
                    for point,entry,closing,gap,match in variants:
                        orientation=np.column_stack((entry,closing,np.cross(entry,closing)))
                        margin=max(gap-minimum_width,0.)
                        score=float(np.linalg.norm(point-(lo+hi)/2)+
                                    .1*np.linalg.norm(point-np.asarray(home))+abs(lateral)*.2-gap*.1+
                                    .1*(1-match)+.0001/(margin+.001))
                        candidates.append((score,point,orientation,gap))
    return sorted(candidates,key=lambda c:c[0])


def collision_triangles(obj, origin):
    from pxr import Usd,UsdGeom,UsdPhysics,Gf
    from scipy.spatial.transform import Rotation
    root=obj.prim;cache=UsdGeom.XformCache();triangles=[]
    # Fabric can leave authored USD transforms stale after physics settles.
    # Keep mesh scale/local geometry, but use the live rigid-body pose.
    authored=Gf.Transform(cache.GetLocalToWorldTransform(root))
    authored_position=np.asarray(authored.GetTranslation(),float)
    authored_rotation=np.asarray(Gf.Matrix3d(authored.GetRotation()),float)
    position,quaternion=obj.get_world_pose()
    def array(x):return np.asarray(x.detach().cpu().numpy() if hasattr(x,'detach') else x,float)
    position=array(position);R=Rotation.from_quat(np.roll(array(quaternion),-1)).as_matrix()
    for prim in Usd.PrimRange(root,Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():continue
        if prim.IsA(UsdGeom.Cube):
            # Native key teeth use actual box colliders. Triangulate their six
            # faces, not the bounding box of a mesh or the whole object.
            from itertools import product
            half=float(UsdGeom.Cube(prim).GetSizeAttr().Get())/2
            if not np.isfinite(half) or half<=0:raise ValueError('Invalid native cube size')
            points=list(product((-half,half),repeat=3))
            faces=((0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3))
            counts=[4]*6;indices=[i for face in faces for i in face]
        elif prim.IsA(UsdGeom.Mesh):
            mesh=UsdGeom.Mesh(prim);points=mesh.GetPointsAttr().Get()
            counts=mesh.GetFaceVertexCountsAttr().Get();indices=mesh.GetFaceVertexIndicesAttr().Get()
        else:
            raise ValueError('Unsupported grasp collider '+str(prim.GetTypeName())+': '+str(prim.GetPath()))
        transform=cache.GetLocalToWorldTransform(prim)
        vertices=np.asarray([transform.Transform(Gf.Vec3d(*map(float,p))) for p in points],float)
        vertices=(vertices-authored_position)@authored_rotation.T@R.T+position-origin
        offset=0
        for count in counts:
            face=indices[offset:offset+count];offset+=count
            # Native collider polygons are triangulated as a fan; no convex hull replacement.
            for i in range(1,count-1):triangles.append(vertices[[face[0],face[i],face[i+1]]])
    if not triangles:raise ValueError('No collision mesh for initial grasp synthesis')
    return np.asarray(triangles)
