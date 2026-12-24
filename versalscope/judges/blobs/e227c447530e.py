"""Deterministic collision-mesh pinch proposals for benchmark reset only.

No rollouts, model outputs, RGB models, or per-layout grasp coordinates are read.
A proposal is not a grasp: the simulator must establish and measure contact.
"""
import numpy as np


def contact_geometry(robot=None):
    """Actual distal pad FACE centers, not the Tip3 encoding's tip endpoints.

    Reuse only the USD joint-chain and pad-surface geometry helpers; no saved
    preparation, trajectory, robot state or policy is an input.
    """
    if robot is not None and robot.robot_name == 'x5':
        return x5_contact_geometry(robot)
    import os
    from pxr import Usd, UsdGeom, UsdPhysics
    from .robot_geometry import inner_pad, points_in, USDChain
    asset=os.environ['ROBODOJO_FRANKA_ROBOTIQ_USD']
    stage=Usd.Stage.Open(asset);gearing={'finger_joint':1.};pads=[]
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
        face=inner_pad(points_in(local,zero),side,reference='pad')
        pads.append((points_in(face[None],np.linalg.inv(zero))[0],chain))
    openings=np.linspace(0,1,101);positions=[]
    for opening in openings:
        joints={name:scale*(1-opening)*np.pi/4 for name,scale in gearing.items()}
        positions.append([points_in(p[None],chain.fk(joints))[0] for p,chain in pads])
    positions=np.asarray(positions);widths=positions[:,0,1]-positions[:,1,1]
    if not np.all(np.diff(widths)>0):raise ValueError('Nonmonotonic pad aperture')
    return openings,positions.mean(1),widths


def x5_contact_geometry(robot):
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
        pads.append(inner_pad(points,side));axes.append(rot.apply(np.fromstring(joint.find('axis').get('xyz'),sep=' ')))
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


def surface_pinch(triangles, center, axis):
    """Intersect a 3D line with both wall surfaces around an interior point."""
    e1=triangles[:,1]-triangles[:,0];e2=triangles[:,2]-triangles[:,0]
    h=np.cross(axis,e2);det=np.einsum('ij,ij->i',e1,h)
    valid=np.abs(det)>1e-10;inv=np.zeros_like(det);inv[valid]=1/det[valid]
    delta=center-triangles[:,0];u=inv*np.einsum('ij,ij->i',delta,h)
    q=np.cross(delta,e1);v=inv*(q@axis);t=inv*np.einsum('ij,ij->i',e2,q)
    valid&=(u>=-1e-6)&(v>=-1e-6)&(u+v<=1+1e-6)
    negative=np.flatnonzero(valid&(t<0));positive=np.flatnonzero(valid&(t>0))
    if not len(negative) or not len(positive):return None
    i=negative[np.argmax(t[negative])];j=positive[np.argmin(t[positive])]
    normals=np.cross(e1[[i,j]],e2[[i,j]]);normals/=np.linalg.norm(normals,axis=1)[:,None]
    alignment=float(np.min(np.abs(normals@axis)))
    if alignment<.9:return None
    return center+axis*(t[i]+t[j])/2,float(t[j]-t[i]),alignment


def pinch_candidates(triangles, home, maximum_width=.075, minimum_width=.003):
    triangles=np.asarray(triangles,float)
    if triangles.ndim!=3 or triangles.shape[1:]!=(3,3) or not np.isfinite(triangles).all():
        raise ValueError('Finite triangulated collision surfaces required')
    vertices=triangles.reshape(-1,3);lo,hi=vertices.min(0),vertices.max(0)
    candidates=[]
    for fraction in (.75,.55,.9):
        z=lo[2]+fraction*(hi[2]-lo[2]);segments,normals=sections(triangles,z)
        if not len(segments):continue
        center=(lo[:2]+hi[:2])/2
        for angle in np.linspace(0,np.pi,12,endpoint=False):
            closure=np.array([np.cos(angle),np.sin(angle)])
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
                # Odd intersections imply an open/ambiguous collision surface.
                if len(hits)%2:continue
                for i in range(0,len(hits),2):
                    a,b=hits[i:i+2];width=b[0]-a[0]
                    if not minimum_width<=width<=maximum_width or min(a[1],b[1])<.75:continue
                    if i and a[0]-hits[i-1][0]<.015:continue
                    if i+2<len(hits) and hits[i+2][0]-b[0]<.015:continue
                    position=np.r_[center+closure*(a[0]+b[0])/2+cross*lateral,z]
                    # Align jaws to both actual surface normals, including
                    # wall slope. A horizontal slice alone loses this slope.
                    direction=np.r_[closure,0.]
                    axis=sum(n if n@direction>=0 else -n for n in (a[2],b[2]))
                    axis/=np.linalg.norm(axis)
                    pinch=surface_pinch(triangles,position,axis)
                    if pinch is None:continue
                    position,width,alignment=pinch
                    if not minimum_width<=width<=maximum_width:continue
                    approach=np.array([0.,0.,-1.]);approach-=axis*(approach@axis)
                    if np.linalg.norm(approach)<.5:continue
                    approach/=np.linalg.norm(approach)
                    rotation=np.column_stack((approach,axis,np.cross(approach,axis)))
                    score=float(np.linalg.norm(position-np.asarray(home))+abs(lateral)*.2-width*.1+.1*(1-alignment))
                    candidates.append((score,position,rotation,width))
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
