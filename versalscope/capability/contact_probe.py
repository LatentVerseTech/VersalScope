"""Opt-in private contact observations. No policy output or physics tuning.

The native sensor's default disables stabilization: ALWAYS override it. Adding
contact reporters records contacts; it must not edit mass/friction/geometry.
The probe deliberately does not confer grasp success before physical validation.
Reporting can nevertheless perturb contact numerics: freeze its profile apart
from the set of force readouts, and do not assume observed/unobserved tapes agree.
"""
import numpy as np
from .temporal import contact_labels


def configure_static_reporting(card):
    """Authoring only: paired counterfactuals must share the scene readout."""
    card['native_contact_reporting']='all_bodies_and_colliders_v2'
    card['native_contact_report_timing']='before_rigid_construction_v1'
    for alternative in card.get('diagnostics',{}).get('alternatives',[]):
        configure_static_reporting(alternative)


def reporting_enabled(card):
    """Scene setup is an explicit contract, not an incidental judge dependency."""
    profile = card.get('native_contact_reporting', 'task_required_legacy')
    if profile not in ('task_required_legacy', 'all_bodies_v1', 'all_bodies_and_colliders_v2'):
        raise ValueError('Unknown native contact reporting profile')
    from .physical_evidence import pair_specs
    return (profile in ('all_bodies_v1','all_bodies_and_colliders_v2') or bool(list(pair_specs(card)))
            or bool(card.get('judge_contact_labels'))
            or bool(set(contact_labels(card))))


def observation_contract(card):
    """Effective private scene observer, including shadow-judge dependencies."""
    from .physical_evidence import pair_specs
    from .behavior_contract import nodes
    # Turn goals need object/hand interaction for the existing instruction
    # observer even when their success predicate only measures rotation.
    # Only add readouts to an already fully reporting scene; do not silently
    # enable a different physics reporting profile for legacy cards.
    turn_targets = ({s['label'] for s in nodes(card) if s.get('kind') == 'extension_turn'}
                    if card.get('native_contact_reporting') == 'all_bodies_and_colliders_v2' else set())
    result = dict(reporting_enabled=reporting_enabled(card),
                  contact_targets=sorted(set(contact_labels(card)) | set(card.get('judge_contact_labels', []))
                                         | turn_targets))
    if card.get('native_contact_reporting')=='all_bodies_and_colliders_v2':
        result['static_collision_reporting']=True
    if card.get('native_contact_report_timing'):
        result['rigid_contact_report_timing']=card['native_contact_report_timing']
    pairs = {(s['tool'],s['label'],s['contact_force_n']) for s in pair_specs(card)}
    if pairs:
        result['tool_contact_pairs'] = sorted(pairs)
    selected = {(s['tool'], s['label'], s['tool_functional_tag'])
                for s in pair_specs(card) if 'tool_functional_tag' in s}
    if selected:
        result['tool_contact_links'] = sorted(selected)
    return result


def prepare_reports():
    """Before physics starts: report flags ONLY, no sleep or solver edits."""
    import json
    import os
    from pathlib import Path
    path = os.environ.get('ROBODOJO_CAPABILITY_CASE_PATH')
    if not path:
        return
    card = json.loads(Path(path).read_text())
    if not reporting_enabled(card):
        return
    # Same required reporting initialization as IsaacLab ContactSensor.__init__.
    # SimulationContext disables it by default; RigidContactView does not undo it.
    import carb
    carb.settings.get_settings().set_bool('/physics/disableContactProcessing', False)
    import omni.usd
    from pxr import PhysxSchema, UsdPhysics
    stage = omni.usd.get_context().get_stage()
    count = 0
    for prim in stage.Traverse():
        # RigidContactView prepares BOTH observers and filter prims. Static
        # tables have CollisionAPI but no RigidBodyAPI; the v1 setup omitted
        # their reporter. Opt in via a new frozen profile; historical
        # campaigns keep their exact setup. No geometry/sleep/solver edits.
        collision=(card.get('native_contact_reporting')=='all_bodies_and_colliders_v2'
                   and prim.HasAPI(UsdPhysics.CollisionAPI)
                   and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get())
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) or collision:
            report = PhysxSchema.PhysxContactReportAPI.Apply(prim)
            report.CreateThresholdAttr().Set(0.)
            count += 1
    if not count:
        raise ValueError('No bodies available for pre-physics contact reporting')


def prepare_spawned_reports(prim):
    """Enable the requested reporter BEFORE native rigid-body construction.

    Native layout loading can already step physics before the post-reload
    hook. Adding reporters afterwards can miss an existing object/object
    contact even though newly created finger/table contacts are reported.
    This only enables observation: no body, collider or material is changed.
    """
    import json
    import os
    from pathlib import Path
    path=os.environ.get('ROBODOJO_CAPABILITY_CASE_PATH')
    if not path:
        return
    card=json.loads(Path(path).read_text())
    if (card.get('native_contact_report_timing')!='before_rigid_construction_v1'
            or not reporting_enabled(card)):
        return
    import carb
    from pxr import PhysxSchema
    carb.settings.get_settings().set_bool('/physics/disableContactProcessing',False)
    PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.)


def vector(force):
    if hasattr(force, 'detach'):
        force = force.detach().cpu().numpy()
    value = np.asarray(force, float)
    if value.ndim != 3 or value.shape[1:] != (1, 3) or not np.isfinite(value).all():
        raise ValueError('Invalid native pair-contact force matrix')
    return value[:, 0, :].sum(axis=0).tolist()


def readback_arrays(values):
    """Copy native tensors once per device, retaining each dtype and shape.

    Packing bytes avoids a CUDA synchronization per small force/count array
    and leaves the existing NumPy reductions numerically unchanged. CPU
    backends retain their native arrays; no sample survives this call.
    """
    import torch
    result, devices = [None]*len(values), {}
    for index, value in enumerate(values):
        if isinstance(value, torch.Tensor):
            value = value.detach()
            if value.device.type == 'cuda':
                devices.setdefault(value.device, []).append((index, value))
            else:
                result[index] = value.numpy()
        else:
            result[index] = np.asarray(value)
    for device, tensors in devices.items():
        chunks, slices, offset = [], [], 0
        for index, value in tensors:
            size = value.element_size()
            padding = (-offset) % size
            if padding:
                chunks.append(torch.empty(padding, dtype=torch.uint8, device=device))
                offset += padding
            count = value.numel()*size
            chunks.append(value.contiguous().reshape(-1).view(torch.uint8))
            slices.append((index, value, offset, count))
            offset += count
        packed = torch.cat(chunks).cpu()
        for index, value, offset, count in slices:
            result[index] = packed[offset:offset+count].view(value.dtype).reshape(value.shape).numpy()
    return result


def prepare_reloaded_reports():
    """New profile only: a native reset recreates Table and static objects.

    Called by the existing post-reload admission hook before settling. This
    never advances physics or edits the simulator's reset implementation.
    """
    import json
    import os
    from pathlib import Path
    path=os.environ.get('ROBODOJO_CAPABILITY_CASE_PATH')
    if path and json.loads(Path(path).read_text()).get('native_contact_reporting')==\
            'all_bodies_and_colliders_v2':
        prepare_reports()


class ContactProbe:
    def __init__(self, env, labels, *, optional_labels=(), env_idx=0):
        from isaacsim.core.api.sensors import RigidContactView
        from isaacsim.core.simulation_manager import SimulationManager
        import omni.usd
        from pxr import Usd, UsdPhysics

        if not isinstance(labels, list) or not labels or len(labels) != len(set(labels)):
            raise ValueError('Declare unique native contact labels')
        self.dt = float(env.sim.sim.get_physics_dt())
        self.env_idx = env_idx
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError('Invalid native physics dt')
        stage = omni.usd.get_context().get_stage()
        physics_view = SimulationManager.get_physics_sim_view()
        if physics_view is None:
            raise ValueError('Contact observation requires the existing native physics view')
        self.views, self.paths, self.unavailable = {}, {}, {}
        optional_labels = set(optional_labels)
        layout = env.scene_manager.layout_manager
        objects, static_labels = {}, set()
        for label in labels:
            name = layout.get_instance_name(env_idx=env_idx, label=label)
            kind = layout.instance_type_by_env[env_idx].get(name)
            if kind == 'garment' and label in optional_labels:
                # Garment predicates use deforming material landmarks. An
                # extra scene readout must not bind cloth to RigidContactView
                # or invent zero contact forces for it. Required contacts
                # still fail below if they lack a supported native sensor.
                self.unavailable[label] = 'garment_uses_material_observer_not_rigid_contact'
                continue
            if kind not in ('rigid', 'geometry', 'articulation'):
                raise ValueError('Contact probe needs native rigid, static or articulated collision geometry: '
                                 + label + ': ' + str(kind))
            obj = layout.get_scene_object(env_idx, name)
            if kind in ('geometry', 'articulation'):
                # Reuse the actual enabled static shapes or articulated links,
                # not a visual root or an invented rigid body. The same resolver
                # already binds static supports for ToolContactProbe.
                from .physical_evidence import contact_entity
                entity = contact_entity(layout, label,
                    allow_empty_geometry=label in optional_labels, env_idx=env_idx)
                if not entity['paths']:
                    # Some extra readout lists include visual-only reference
                    # markers. Absence is explicit, never a zero-force sample.
                    self.unavailable[label] = 'no_enabled_native_collision_geometry'
                    continue
                objects[label] = entity['paths']
                if kind == 'geometry':
                    static_labels.add(label)
                continue
            # Reuse the simulator's actual body binding. Asset descendants may
            # carry additional schemas; counting those is not a body identity.
            body_view = obj._rigid_prim_view
            paths = body_view.prim_paths
            if body_view.count != 1 or len(paths) != 1:
                raise ValueError('Expected one native object body binding: ' + str(paths))
            objects[label] = str(paths[0])
        if not objects:
            return  # Only optional visual markers; there is no force to read.
        rm = env.robot_manager
        for index, robot in enumerate(rm.robot_list):
            if robot.arm_name not in ('left_arm', 'right_arm'):
                continue
            side = robot.arm_name.split('_')[0]
            articulation = rm.robot_key[index]
            row = rm.articulation_index(articulation, env_idx)
            roots = articulation.root_physx_view.prim_paths
            root = stage.GetPrimAtPath(roots[row])
            children = list(Usd.PrimRange(root))
            fingers = []
            if getattr(robot, 'contact_body_names', None):
                for name in robot.contact_body_names:
                    # URDF articulation roots can be a base LINK whose sibling
                    # links are outside its USD subtree (e.g. Tianji/Marvin).
                    # The native articulation already binds all actual bodies.
                    matches = [str(p) for p in articulation.root_physx_view.link_paths[row]
                               if str(p).rsplit('/',1)[-1] == name]
                    if len(matches) != 1:
                        raise ValueError('Cannot resolve unique contact pad body: ' + name)
                    fingers.append(matches[0])
            else:
                for joint_name in robot.gripper_joints_name:
                    matches = [p for p in children if p.GetName() == joint_name and p.IsA(UsdPhysics.Joint)]
                    if len(matches) != 1:
                        raise ValueError('Cannot resolve unique native gripper joint: ' + joint_name)
                    targets = UsdPhysics.Joint(matches[0]).GetBody1Rel().GetTargets()
                    if len(targets) != 1:
                        raise ValueError('Ambiguous gripper joint child body')
                    fingers.append(str(targets[0]))
            if len(fingers) != 2 or len(set(fingers)) != 2:
                raise ValueError('Expected two distinct parallel-jaw fingers')
            groups = {}
            for label, target in objects.items():
                filters = target if isinstance(target, list) else [target]
                group = groups.setdefault(label not in static_labels, dict(filters=[], labels={}))
                indices = []
                for path in filters:
                    if path not in group['filters']:
                        group['filters'].append(path)
                    indices.append(group['filters'].index(path))
                group['labels'][label] = indices
                self.paths[side, label] = dict(fingers=fingers, target=target)
            for prepare, group in groups.items():
                pair = []
                for finger in fingers:
                    # Finger reporters were prepared before physics starts.
                    # Static filters can be instance proxies: binding a readout
                    # must not try to apply report schemas to them at runtime.
                    # Keep the historical rigid/articulated path unchanged.
                    view = RigidContactView(prim_paths_expr=finger, filter_paths_expr=group['filters'],
                        prepare_contact_sensors=prepare,
                        disable_stablization=False, max_contact_count=128*len(group['labels']))
                    view.initialize(physics_sim_view=physics_view)
                    if (not view.is_physics_handle_valid() or view.num_filters != len(group['filters'])
                            or view.num_shapes < 1):
                        raise ValueError('Native pair-contact view did not initialize')
                    pair.append(view)
                for label, indices in group['labels'].items():
                    self.views[side, label] = [(view, indices) for view in pair]
        if {side for side, _ in self.views} != {'left', 'right'}:
            raise ValueError('Missing arm contact observation')

    def include(self, env, labels, *, optional_labels=(), env_idx=0):
        """Add only new pairs; existing views retain the current PhysX sample."""
        optional_labels = set(optional_labels)
        observed = {label for _, label in self.views}
        missing = sorted(set(labels)-observed-(set(self.unavailable) & optional_labels))
        if missing:
            # A previously optional marker becoming required is resolved again
            # strictly, rather than treating its earlier absence as no contact.
            extra = ContactProbe(env, missing, optional_labels=optional_labels, env_idx=env_idx)
            self.views.update(extra.views)
            self.paths.update(extra.paths)
            self.unavailable.update(extra.unavailable)
            for _, label in extra.views:
                self.unavailable.pop(label, None)

    def read(self):
        import carb
        contacts = {'left': {}, 'right': {}}
        net, paths = {'left': {}, 'right': {}}, {'left': {}, 'right': {}}
        samples, matrices, totals = [], {}, {}
        # Labels share a finger's filter matrix. Its unfiltered net force is
        # also identical across static/rigid filter groups and live additions.
        for key, pair in self.views.items():
            for finger, (view, _) in zip(self.paths[key]['fingers'], pair):
                if id(view) not in matrices:
                    matrices[id(view)] = len(samples)
                    samples.append(view._physics_view.get_contact_force_matrix(self.dt))
                if finger not in totals:
                    totals[finger] = len(samples)
                    samples.append(view._physics_view.get_net_contact_forces(self.dt))
        samples = readback_arrays(samples)
        for (side, label), pair in self.views.items():
            def target_force(view, indices):
                matrix = samples[matrices[id(view)]][:, indices, :]
                if len(indices)>1:
                    matrix=matrix.sum(axis=1,keepdims=True)
                return vector(matrix)
            contacts[side][label] = [target_force(view, indices) for view, indices in pair]
            net[side][label] = [vector(samples[totals[finger]].reshape(-1,1,3))
                                for finger in self.paths[side,label]['fingers']]
            paths[side][label] = self.paths[side,label]
        result = dict(unit='N', sample='last_physics_step', physics_dt=self.dt,
                    scope='private_judge_only_not_grasp_verdict', pairs=contacts, net=net, bindings=paths,
                    processing_disabled=carb.settings.get_settings().get_as_bool('/physics/disableContactProcessing'))
        if self.unavailable:
            result['unavailable'] = dict(self.unavailable)
        return result
