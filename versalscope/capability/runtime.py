"""Opt-in simulator-side judge. Never imported by the model or returned in obs."""
from copy import deepcopy
import errno
import json
import os
from pathlib import Path
import re
import time
import numpy as np

from .catalog import validate
from .engine import TrialScorer, condition
from .temporal import required_window, contact_labels, rotation
from .trace_io import TraceWriter, GEOMETRY

ARTICULATED_CLEARANCE_SUPPORTED = True


def apply_judge_functional_region_overrides(env, card, env_idx=0):
    """Apply explicit benchmark regions to this env's private metadata copy.

    No USD, collision, joint, source metadata or policy observation is changed.
    Both the native predicates and reset composer read this same instance.
    """
    layout=env.scene_manager.layout_manager
    # A same-world continuation can reuse this LayoutManager. Restore only
    # metadata installed by this adapter, never a newly reset native record.
    copies=getattr(layout,'_benchmark_region_copies_by_env',{})
    for kind,name,original,updated in copies.get(env_idx,[]):
        records=layout.object_records_by_type[kind].metadata_by_env[env_idx]
        if records.get(name) is updated:records[name]=original
    copies[env_idx]=[]
    layout._benchmark_region_copies_by_env=copies
    overrides=card.get('judge_functional_region_overrides',{})
    if not overrides:return
    if card.get('score_scope')!='custom_subtask':
        raise ValueError('Functional region overrides belong to local benchmark trials')
    for label,override in overrides.items():
        if (label!='toaster' or set(override)!={'category','category_idx','passive_functional'}
                or override['category']!='toaster' or override['category_idx']!=4
                or set(override['passive_functional'])!={'toast_slot1','toast_slot2'}):
            raise ValueError('Unsupported benchmark functional-region override')
        name=layout.get_instance_name(label=label,env_idx=env_idx)
        original=layout.get_instance_metadata(inst_name=name,env_idx=env_idx)
        if original.get('model_name')!='toaster' or original.get('model_id')!=4:
            raise ValueError('Functional-region override must match toaster/00004')
        updated=deepcopy(original)
        for tag,region in override['passive_functional'].items():
            frames=np.asarray(region.get('frame'),float)
            if set(region)!={'frame'} or frames.shape!=(4,7) or not np.isfinite(frames).all():
                raise ValueError('Functional-region override needs four finite native frames')
            updated['passive']['functional'][tag]['frame']=frames.tolist()
        kind=layout.instance_type_by_env[env_idx][name].capitalize()
        layout.object_records_by_type[kind].metadata_by_env[env_idx][name]=updated
        copies[env_idx].append((kind,name,original,updated))


def object_labels(value):
    """All declared judge objects, including native binary/list predicates."""
    if isinstance(value, dict):
        for key, child in value.items():
            if key in ("label", "label_A", "label_B", "label_C", "reference", "reference_label", "tool") and isinstance(child, str):
                yield child
            elif key in ("labels", "label_list", "label_A_list", "label_B_list", "label_A", "label_B") and isinstance(child, list):
                yield from child
            else:
                yield from object_labels(child)
    elif isinstance(value, list):
        for child in value:
            yield from object_labels(child)


def judge_objects(layout, labels, env_idx=0):
    """Private typed measurements; fluid particles are not rigid-body poses.

    Particle conversion matches native is_A_fluid_in_B. No simulator state is
    modified and nothing from this function enters the policy observation.
    """
    from .physical_evidence import TABLE_LABEL
    objects, fluids = {}, {}
    plain = lambda v: v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
    for label in sorted(set(labels)):
        if label == TABLE_LABEL:
            # The native table is a contact/support entity, not a layout
            # object with a movable root pose. Its real geometry and forces
            # are read by table_surface and ToolContactProbe separately.
            continue
        name = layout.get_instance_name(label=label, env_idx=env_idx)
        if name is None:
            raise ValueError('Missing declared judge object: ' + label)
        kind = layout.instance_type_by_env[env_idx].get(name)
        if kind == 'garment':
            continue  # Deformation belongs to typed landmarks, never a root pose.
        if kind == 'fluid':
            obj = layout.get_scene_object(inst_name=name, env_idx=env_idx)
            measured = obj.get_particle_positions()[0]
            points = plain(measured).astype(float) if measured is not None else np.empty((0, 3))
            origin = plain(obj.init_pos).astype(float)
            if (points.ndim != 2 or points.shape[1:] != (3,) or not len(points)
                    or origin.shape != (3,) or not np.isfinite(points).all() or not np.isfinite(origin).all()):
                raise ValueError('Missing/nonfinite native fluid particles: ' + label)
            positions = points @ rotation(plain(obj.init_ori)).T + origin
            fluids[label] = dict(frame='env', positions=positions.tolist(), count=len(positions))
        elif kind == 'dynamic':
            # Native DynamicObject (e.g. the conveyor) is an XForm wrapper;
            # layout.get_instance_pose has no dynamic branch. Read its real
            # root pose in the same env frame, without changing the asset or
            # passing this judge-only measurement to the policy.
            obj = layout.get_scene_object(inst_name=name, env_idx=env_idx)
            position, quaternion = obj.get_world_pose()
            position = plain(position)-plain(obj.env_origin)
            objects[label] = dict(position=position.tolist(), quaternion=plain(quaternion).tolist())
        else:
            position, quaternion = layout.get_instance_pose(inst_name=name, env_idx=env_idx)
            objects[label] = dict(position=plain(position).tolist(), quaternion=plain(quaternion).tolist())
    return objects, fluids


class PreparationRejected(ValueError):
    """Valid execution that did not establish the requested handoff state."""


class Runtime:
    def __init__(self, env, path, *, preparation_observer=None, action_transform=None,
                 preparation_action_adapter=None, continuation_history=None, progress_interval_steps=1,
                 continuation_contact_probe=None, continuation_tool_contact_probe=None,
                 observation_history_steps=0, checkpoint_context=None, env_idx=0):
        self.env = env
        # Episode counters stay local to EnvSlot; managers expose the complete
        # native world and must be addressed with its actual environment index.
        self.env_idx = int(getattr(env, 'env_index', env_idx))
        self.preparation_observer = preparation_observer
        # Synthesis scene entrances can replay an existing command tape without
        # recording its RGB a second time. Benchmark preparation keeps RGB.
        self.preparation_rgb = True
        self.preparation_last_action = None
        self.action_transform = action_transform
        self.preparation_action_adapter = preparation_action_adapter
        self.preparation_stream = None  # Optional synthesis-only feedback preparation.
        self.continuation_history = continuation_history
        self.checkpoint_context = checkpoint_context
        # Continuous play can propose a new temporal condition after this task.
        # Retain real observations for that successor without awarding this
        # task preparation credit or introducing any extra physics steps.
        self.observation_history_steps = observation_history_steps
        self.contact_probe = continuation_contact_probe
        self.tool_contact_probe = continuation_tool_contact_probe
        self.garment_probe = None
        self.progress_interval_steps = max(1, int(progress_interval_steps))
        self.card = json.loads(Path(path).read_text())
        validate(self.card, {env.task_name})
        from .robustness import check_embodiment
        check_embodiment(env, self.card)
        from .gripper_contract import VERSION
        if self.card.get('gripper_measurement_contract') not in (None,VERSION):
            raise ValueError('Unknown gripper measurement contract')
        self.gripper_contracts={}
        if env.num_envs != 1:
            raise ValueError("Capability adapter requires an episode EnvSlot for a batched world")
        if getattr(env, "_active_plan_oracle", None) is not None:
            raise ValueError("Capability trials do not use the active-plan oracle")
        self.custom = self.card["score_scope"] == "custom_subtask"
        self.original_limit = env.step_lim
        self.scorer = None
        self.preparing = False
        self.policy_start = 0
        self.last_recorded = -1
        self.requested_action = None
        self.policy_start_public_action = None
        self.active = False
        self.execution_trace = None
        self.rigid_bbox_vertices = {}
        self.rigid_support_vertices = {}
        self._state_labels = None
        self.reference_initial_head = None
        self.reference_objects = None
        self._reference_render_aa = None
        if os.environ.get('ROBODOJO_CAPABILITY_EXECUTION_TRACE') == '1':
            from .execution_trace import ExecutionTrace
            self.execution_trace = ExecutionTrace.attach(env.robot_manager)
        self.directory = Path(env.save_dir) / "capability"
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "case.json").write_text(json.dumps(self.card, indent=2))
        (self.directory / "implementation.json").write_text(json.dumps(dict(
            runtime_module=str(Path(__file__).resolve()),
            private_execution_trace=self.execution_trace is not None,
            scope='actual_capability_module_origin_not_entire_simulator_snapshot'), indent=2))

    def state(self):
        from env.scene_manager.objects.rigid import native_pose_snapshot
        with native_pose_snapshot():
            return self._state()

    def _state(self):
        rm = self.env.robot_manager
        arms = {}
        for robot in rm.robot_list:
            if robot.robot_type != "arm" or robot.arm_name not in ("left_arm", "right_arm"):
                continue
            side = robot.arm_name.split("_")[0]
            pose = np.asarray(rm.get_real_endpose(robot, [self.env_idx], is_relative=True)[self.env_idx], float)
            # Use the driven joint, not the average of oppositely signed mimic fingers.
            joint = np.asarray(rm.get_end_effector_real_val(robot, [self.env_idx])[self.env_idx], float)
            lo, hi = robot.gripper_scale
            opening = (joint[0]-lo)/(hi-lo)
            if robot.gripper_move["sign"] != 1:
                opening = 1-opening
            arms[side] = dict(position=pose[:3].tolist(), quaternion=pose[3:].tolist(), open=float(opening))
            if getattr(self,'garment_probe',None) is not None and robot.robot_name != 'x5':
                from .synthetic_geometry import garment_jaw_region
                arms[side]['installed_jaw_region'] = garment_jaw_region(robot, float(opening))
            if (getattr(self, 'instruction_observation_requests', None) or {}).get('garments'):
                from .instruction_gripper_geometry import garment_jaw_region
                # Separate private observer field, including X5's open pads.
                # Do not change installed_jaw_region or the frozen success judge.
                arms[side]['instruction_jaw_region'] = garment_jaw_region(robot, float(opening))
            # Judge-only raw readings. The native release predicate averages
            # both fingers, which cannot be recovered from driven-joint open.
            arms[side]['native_gripper_joints'] = joint.tolist()
            arms[side]['native_gripper_scale'] = list(map(float, robot.gripper_scale))
            arms[side]['native_gripper_target'] = robot.type == 'target'
            if self.execution_trace is not None:
                from .execution_trace import plain
                arms[side]['joint_positions'] = plain(rm.get_joint(robot, [self.env_idx])[self.env_idx])
                arms[side]['joint_names'] = list(robot.arm_joints_name)
            if self.card.get('gripper_measurement_contract'):
                if side not in self.gripper_contracts:
                    from .gripper_contract import describe
                    articulation=rm.robot_key[rm.robot_list.index(robot)]
                    row=rm.articulation_index(articulation,self.env_idx)
                    limits=articulation.data.joint_pos_limits[row,robot.gripper_joint_indices[0]].detach().cpu().tolist()
                    self.gripper_contracts[side]=describe(robot.gripper_scale,limits,robot.gripper_move['sign'])
                arms[side]['gripper_contract']=self.gripper_contracts[side]
                arms[side]['gripper_measured_joint']=float(joint[0])
        if set(arms) != {"left", "right"}:
            raise ValueError("Capability physical-state adapter requires two declared gripper arms")
        layout = self.env.scene_manager.layout_manager
        if self._state_labels is None:
            # The card is immutable between probe bindings. Walking its mesh
            # arrays and every historical condition at each physics tick is
            # redundant; only object poses/contact readback change per frame.
            conditions = [self.card.get(k, []) for k in ("phases", "constraints", "forbidden", "phase_constraints")]
            conditions += [self.card["initialization"].get(k, []) for k in ("preconditions", "postconditions")]
            conditions += [c["conditions"] for c in self.card["initialization"].get("checkpoints", [])]
            conditions += [self.card.get('diagnostics', {}).get('alternatives', []),
                           self.card.get('judge_measurements', []), self.card.get('handoff_contract', {})]
            labels = set(object_labels(conditions))
            labels.update(self.card.get('synthesis_observed_labels', []))
            if self.card['initialization']['kind']=='synthesized':
                from .synthetic_start import labels as synthetic_labels
                labels.update(synthetic_labels(self.card['initialization']))
            self._state_labels = frozenset(labels)
        labels = set(self._state_labels)
        for group in getattr(self, 'native_label_groups', {}).values():labels.update(group)
        objects, fluids = judge_objects(layout, labels, self.env_idx)
        value = dict(arms=arms, objects=objects)
        if self.reference_objects is not None:
            # Judge-private reset anchors. Only the separately captured RGB
            # enters observe(); these poses never cross the policy boundary.
            value['reference_objects'] = self.reference_objects
        if getattr(self,'native_snapshot_specs',None):
            # Compact booleans, not copied simulator objects. The initial_native
            # judge reads the frozen handoff's values even after the scene changes.
            value['native_snapshot_checks']={name:bool(condition(dict(kind='all',conditions=checks),
                value,value,self.predicate)[0]) for name,checks in self.native_snapshot_specs.items()}
        if getattr(self,'record_native_stage_state',False):
            reward=self.env.reward_manager
            value['native_task_state']=dict(task=self.env.task_name,
                pending_checks=len(reward.check_list[self.env_idx]),
                query_counts=[int(q[2]) for q in reward.query_list[self.env_idx]],
                support_turns=int(getattr(self.env,'query_support_times',[0])[0]),
                support_idle=not bool(getattr(self.env,'support_arm_action',[[]])[0]),
                native_valid=bool(self.env.success[0]),
                discard_label=getattr(self.env,'push',[None])[0])
        if getattr(self, 'record_native_reset', False):
            # Live play can introduce a target long after native reset. Record
            # the native judge's actual baseline, not the later task-entry pose.
            baseline = self.env.reward_manager.func_parser.pre_state[self.env_idx]
            poses = {}
            for label in objects:
                name = layout.get_instance_name(label=label, env_idx=self.env_idx)
                pose = baseline.get(name, {}).get('pose')
                if pose is not None:
                    poses[label] = np.asarray(pose, float).tolist()
            if poses:
                value['native_reset_poses'] = poses  # Private trace, never policy state.
        if getattr(self, 'behavior_frame_requests', []):
            from .behavior_contract import read_frames
            value['behavior_functional_frames'] = read_frames(layout, self.behavior_frame_requests, self.env_idx)
        if self.rigid_bbox_vertices or self.articulated_clearance_vertices:
            from .rigid_measurements import support_snapshot
            # Preserve rigid boxes, but read hinged link transforms at this
            # tick. A toaster/lid envelope must not be frozen at binding time.
            value['native_rigid_bbox_vertices'] = (dict(self.rigid_bbox_vertices,
                **support_snapshot(self.articulated_clearance_vertices))
                if self.articulated_clearance_vertices else self.rigid_bbox_vertices)
        if getattr(self, 'rigid_collision_geometry', None):
            value['native_rigid_collision_geometry'] = self.rigid_collision_geometry
            value['native_rigid_enclosure_pairs'] = self.rigid_enclosure_pairs
            value['native_rigid_collision_target_bounds'] = self.rigid_collision_target_bounds
        if getattr(self, 'table_contact_unavailable', None):
            value['native_table_contact_unavailable'] = self.table_contact_unavailable
        if self.rigid_support_vertices:
            from .rigid_measurements import support_snapshot
            value['native_rigid_support_vertices'] = support_snapshot(self.rigid_support_vertices)
            proof = getattr(self.rigid_support_vertices, 'metadata', None)
            if proof:
                value['native_rigid_support_metadata'] = proof  # Private judge/trace only; no policy obs.
        if fluids:
            value['fluids'] = fluids
        if getattr(self, 'garment_probe', None) is not None:
            value['garments'] = self.garment_probe.read(arms)
        if getattr(self, 'contact_probe', None) is not None:
            value['contacts'] = self.contact_probe.read()
        if getattr(self, 'tool_contact_probe', None) is not None:
            value['tool_contacts'] = self.tool_contact_probe.read()
        if getattr(self, 'native_table_surface', None) is not None:
            value['native_table_surface'] = self.native_table_surface
        if getattr(self, 'native_support_specs', None):
            from .physical_evidence import native_supports
            value['native_support_surfaces'] = native_supports(layout, self.native_support_specs, self.env_idx)
        if getattr(self, 'joint_ratio_probe', None) is not None:
            value['native_joint_ratios'] = self.joint_ratio_probe.read()
        if getattr(self, 'joint_interaction_probe', None) is not None:
            value['instruction_joint_interactions'] = self.joint_interaction_probe.read()
        if getattr(self, 'instruction_observation_requests', None):
            from .instruction_behavior import read_observations
            value.update(read_observations(layout, self.instruction_observation_requests, value, self.env_idx))
        return value

    def predicate(self, name, args):
        from .native_groups import arguments
        from env.scene_manager.objects.rigid import native_pose_snapshot
        with native_pose_snapshot():
            rm = self.env.reward_manager
            parsed_name, full_args = getattr(rm, name)(**arguments(args, getattr(self, 'native_label_groups', {})))
            full_args["env_idx"] = self.env_idx
            return getattr(rm.func_parser, parsed_name)(full_args)

    def bind_measurements(self):
        """Refresh read-only probes when a live play library grows; no physics step."""
        self._state_labels = None
        from .behavior_contract import frame_requests, nodes
        self.behavior_frame_requests = frame_requests(self.card)
        from .instruction_behavior import observation_requests
        self.instruction_observation_requests = (
            observation_requests(self.card)
            # Legacy task cards also need these read-only fields for the
            # independent offline scorer. Their frozen success rule is unchanged.
            if self.card.get('diagnostics', {}).get('instruction_following') else None)
        synthetic = self.card.get('execution_role') == 'synthetic_expert'
        self.record_native_stage_state=any(s.get('kind')=='native_task_state' for s in nodes(self.card))
        self.native_snapshot_specs={}
        for s in nodes(self.card):
            if s.get('kind')=='initial_native':
                previous=self.native_snapshot_specs.setdefault(s['name'],s['conditions'])
                if previous!=s['conditions']:raise ValueError('Conflicting native handoff measurement name')
        self.record_native_reset = synthetic or any(s.get('kind') == 'native' and s.get('name') == 'is_lift'
                                       for s in nodes(self.card))
        layout = self.env.scene_manager.layout_manager
        rigid_labels = [label for label in self.card.get('synthesis_observed_labels', [])
                        if synthetic and layout.instance_type_by_env[self.env_idx].get(
                            layout.get_instance_name(env_idx=self.env_idx, label=label)) == 'rigid']
        if not synthetic:
            if self.tool_contact_probe is not None:
                self.tool_contact_probe.close()
            self.tool_contact_probe = None
        self.native_table_surface = None
        from .native_groups import bind
        self.native_label_groups = bind(self.card, self.env.reward_manager.func_parser, self.env_idx)
        from .rigid_measurements import (bind as bind_bounds, targets as bound_targets,
                                        bind_support, support_targets, clearance_targets)
        clearances = set(clearance_targets(self.card))
        articulated = {label for label in clearances if layout.instance_type_by_env[self.env_idx].get(
            layout.get_instance_name(env_idx=self.env_idx, label=label)) == 'articulation'}
        requested_bounds = sorted(set(bound_targets(self.card)) | set(rigid_labels) | (clearances-articulated))
        self.rigid_bbox_vertices = (bind_bounds(self.env.scene_manager.layout_manager, requested_bounds, self.env_idx)
                                   if requested_bounds else {})
        self.articulated_clearance_vertices = (bind_support(layout, articulated, self.env_idx) if articulated else {})
        requested_support = list(support_targets(self.card))
        self.rigid_support_vertices = (bind_support(self.env.scene_manager.layout_manager, requested_support, self.env_idx)
                                       if requested_support else {})
        from .collision_geometry import bind as bind_collisions, bind_target_bounds, enclosure_pairs
        self.rigid_enclosure_pairs = enclosure_pairs(self.card) if synthetic else []
        self.rigid_collision_geometry = (bind_collisions(layout, [b for _, b in self.rigid_enclosure_pairs], self.env_idx)
                                        if self.rigid_enclosure_pairs else {})
        self.rigid_collision_target_bounds = (bind_target_bounds(layout,
            [a for a, _ in self.rigid_enclosure_pairs], self.rigid_bbox_vertices, self.env_idx)
            if self.rigid_enclosure_pairs else {})
        from .joint_measurements import JointRatios, targets
        joint_targets = list(targets(self.card))
        self.joint_ratio_probe = (JointRatios(self.env.scene_manager.layout_manager, joint_targets, self.env_idx)
                                  if joint_targets else None)
        if getattr(self, 'joint_interaction_probe', None) is not None:
            self.joint_interaction_probe.close()
        self.joint_interaction_probe = None
        from .garment_measurements import GarmentLandmarks, targets as garment_targets
        requested_garments = list(garment_targets(self.card))
        self.garment_probe = (GarmentLandmarks(self.env.scene_manager.layout_manager,
            self.env.scene_manager.env_origins[self.env_idx], requested_garments,
            previous=self.garment_probe, env_idx=self.env_idx) if requested_garments else self.garment_probe)
        from .contact_probe import observation_contract
        labels = observation_contract(self.card)['contact_targets']
        # Extra scene readouts may name a visual-only reference. Only extras
        # not consumed by a contact predicate can be reported as unavailable;
        # actual grasp/release/held-tool requirements remain strict.
        optional_labels = set(self.card.get('judge_contact_labels', [])) - set(contact_labels(self.card))
        if labels:
            from .contact_probe import ContactProbe
            if self.contact_probe is None:
                self.contact_probe = ContactProbe(self.env, labels, optional_labels=optional_labels, env_idx=self.env_idx)
            else:
                self.contact_probe.include(self.env, labels, optional_labels=optional_labels, env_idx=self.env_idx)
        from .physical_evidence import (conditions, table_surface, ToolContactProbe, pair_specs,
                                        contact_entity, TABLE_LABEL)
        self.native_support_specs = list(conditions(self.card, 'object_on_native_support'))
        self.table_contact_unavailable = {}
        table = self.env.scene_manager._tables[self.env_idx]
        observe_table = synthetic and table is not None and table.is_static
        if observe_table or list(conditions(self.card, 'garment_on_table')):
            self.native_table_surface = table_surface(self.env, self.env_idx)
        tool_specs = list(pair_specs(self.card))
        if observe_table:
            # Read actual target/table forces through the existing observer.
            # The acquisition floor counts contacts; it is not a success rule.
            observed_pairs = {(s['tool'], s['label']) for s in tool_specs}
            for label in rigid_labels:
                if (TABLE_LABEL, label) in observed_pairs:
                    continue  # Reuse the task's readout instead of adding a conflicting threshold.
                entity = contact_entity(layout, label, env_idx=self.env_idx)
                if entity['report_paths']:
                    tool_specs.append(dict(tool=TABLE_LABEL, label=label, contact_force_n=.001))
                else:
                    # Layouts can contain reference markers without a native
                    # reporter. Record that absence, never a fabricated zero.
                    self.table_contact_unavailable[label] = 'no_native_contact_reporter'
        if tool_specs:
            if self.tool_contact_probe is None:
                self.tool_contact_probe = ToolContactProbe(self.env, tool_specs, self.env_idx)
            else:
                self.tool_contact_probe.include(self.env, tool_specs, self.env_idx)
        if joint_targets and self.card.get('native_contact_reporting') == 'all_bodies_and_colliders_v2':
            from .joint_interactions import JointInteractions
            self.joint_interaction_probe = JointInteractions(self.env, joint_targets, self.env_idx)

    def begin(self):
        self._restore_reference_rendering()
        if getattr(self, 'trace_writer', None) is not None:
            self.trace_writer.close()
        # A reset invalidates body bindings. Only a same-world continuation
        # may reuse force views; rebuilding those at a live boundary produces
        # zeros until the next physics step and erases real held-object contact.
        if self.continuation_history is None:
            self.contact_probe = None
            self.garment_probe = None
            if self.tool_contact_probe is not None:
                self.tool_contact_probe.close()
            self.tool_contact_probe = None
        self.native_table_surface = None
        self.native_support_specs = []
        self.scorer = None
        self._geometry_json_cache = None
        self.rejected_handoff = None
        self._initial_json_cache = None
        self.layout = int(self.env.env_seeds[0])
        self.path = self.directory / f"layout_{self.layout}.json"
        if self.path.exists():
            raise ValueError("Refusing to overwrite a capability verdict")
        self.initial = None
        self.preparation_checks = []
        self.active = True
        self.policy_start = 0
        self.last_recorded = -1
        self.requested_action = None
        self.policy_start_public_action = None
        self.reference_initial_head = None
        self.reference_objects = None
        self.trace_path = self.directory / f"layout_{self.layout}_trace.jsonl"
        if self.execution_trace is not None:
            self.execution_trace.clear()
        if self.trace_path.exists():
            raise ValueError("Refusing to overwrite physical trace")
        self.trace_writer = TraceWriter(self.trace_path)
        try:
            apply_judge_functional_region_overrides(self.env,self.card,self.env_idx)
            if self.checkpoint_context is not None:
                from src.synthesis.checkpoint import restore_observers
                restore_observers(self, self.checkpoint_context, before_bind=True)
            self.bind_measurements()
            if self.checkpoint_context is not None:
                restore_observers(self, self.checkpoint_context)
            self.initial = self.state()
            TrialScorer._validate_state(self.initial)
            if self.card['initialization'].get('recipe')=='conveyor_basket_and_target':
                import carb
                # As for the T-block dedicated reset, temporal AA must not
                # leave old object/arm silhouettes after reset-only setters.
                # No additional image or privileged state enters the model.
                settings=carb.settings.get_settings()
                self._reference_render_aa=settings.get('/rtx/post/aa/op')
                settings.set('/rtx/post/aa/op',0)
            if self.card.get('public_reference'):
                import carb
                from PIL import Image
                # DLAA kept a false T silhouette after the dedicated reset.
                # Use the same non-temporal RGB for reference and live views;
                # only these explicitly declared trials change AA, not optics,
                # geometry, physics, state, or images after capture.
                settings = carb.settings.get_settings()
                self._reference_render_aa = settings.get('/rtx/post/aa/op')
                settings.set('/rtx/post/aa/op', 0)
                # Render the unmodified native scene before preparation. Do
                # not stream an extra video frame or step physics for history.
                for _ in range(max(4, int(self.env.obs_manager.obs_config.get('render_passes', 1)))):
                    self.env.render()
                raw = self.env.obs_manager.get_obs(env_idx_list=[self.env_idx])[self.env_idx]
                vision = raw['vision']
                head = vision.get('cam_head', vision.get('cam_high'))
                rgb = np.asarray(head['color'])
                if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] not in (3,4):
                    raise ValueError('Missing real native initial RGB')
                self.reference_initial_head = rgb[:,:,:3].copy()
                Image.fromarray(self.reference_initial_head).save(
                    self.directory / f'layout_{self.layout}_reference_initial_head.png')
                self.reference_objects = deepcopy({label:self.initial['objects'][label] for label in ('t0','t1')})
                self.initial['reference_objects'] = self.reference_objects
            from .behavior_revision import initialize_memoryless_swap_reference
            initialize_memoryless_swap_reference(self)
            self.native_initial = deepcopy(self.checkpoint_context['native_initial']
                if self.checkpoint_context is not None else self.initial)
            self.prepare()
            self.check_physical_validity()
            from .robustness import apply_cameras
            apply_cameras(self.env, self.card)
            if self.custom:
                self.env.step_lim = self.policy_start + self.card["control_steps"]
                self.scorer = TrialScorer(self.card, self.initial, self.predicate,
                                          preparation_history=self.preparation_history,
                                          preparation_initial=self.native_initial)
                self.scorer.history_limit = max(self.scorer.history_limit,
                                                self.observation_history_steps+1)
        except Exception as error:
            self._restore_reference_rendering()
            from .behavior_contract import InvalidHandoff
            if isinstance(error, InvalidHandoff):
                self.rejected_handoff = error.evidence
            # All preparation failures have one admission boundary, including
            # reset preconditions, malformed prefixes and physical failures.
            # No model control step has been admitted, so none is scored.
            self.active = False
            if self.tool_contact_probe is not None:
                self.tool_contact_probe.close()
            try:
                TrialScorer._validate_state(self.initial)
            except (ValueError, TypeError, KeyError):
                # An invalid measurement cannot be emitted as valid JSON state.
                # Preserve the reason, never sanitize NaN into a plausible pose.
                self.initial = None
            # Preserve preparation diagnostics before the supervisor tears down
            # this rejected episode. Never mark it as a policy success/failure.
            save_video = getattr(self.env, "save_video", None)
            if callable(save_video):
                try:
                    save_video(0, str(self.directory / f"layout_{self.layout}_preparation.mp4"),
                               "initialization_invalid")
                except Exception as video_error:
                    print(f"[Capability] Failed to preserve preparation video: {video_error}", flush=True)
            # The supervisor terminates this client when it sees the terminal
            # rejection. Publish only after the diagnostic writer has closed.
            self.write(dict(status="initialization_invalid", success=None, control_steps=0,
                            reason=f"{type(error).__name__}: {error}"))
            raise
        self.write(dict(status="running", control_steps=0))

    def check_physical_validity(self):
        native_env = getattr(self.env, 'native_env', self.env)
        if self.env_idx in getattr(native_env, 'unstable_envs', set()):
            raise ValueError('Native simulator marked this environment unstable')
        manager = getattr(getattr(self.env, 'scene_manager', None), 'layout_manager', None)
        validity = getattr(manager, 'layout_valid', None)
        if validity is not None and not bool(validity[self.env_idx]):
            raise ValueError('Native simulator marked this layout invalid')

    def measured_state(self):
        state = self.state()
        try:
            self.check_physical_validity()
            TrialScorer._validate_state(state)
        except ValueError as error:
            self.active = False
            self.write(dict(status='physical_invalid', success=None,
                            control_steps=self.env.take_action_cnt[0]-self.policy_start,
                            reason=str(error)))
            raise
        return state

    def _state_json(self, state):
        # Full trace schema is retained. Encode immutable reset-time geometry
        # once, not megabytes of the same vertices at every control step.
        from .trace_io import GEOMETRY
        keys = GEOMETRY
        geometry = {key: state[key] for key in keys if key in state}
        identity = tuple((key, id(value)) for key, value in geometry.items())
        cached = getattr(self, '_geometry_json_cache', None)
        if cached is None or cached[0] != identity:
            encoded = json.dumps(geometry, separators=(",", ":"), allow_nan=False)[1:-1]
            self._geometry_json_cache = (identity, encoded, geometry)
        else:
            encoded = cached[1]
        dynamic = {key: value for key, value in state.items() if key not in keys}
        head = json.dumps(dynamic, separators=(",", ":"), allow_nan=False)
        return head[:-1] + ((',' if dynamic else '') + encoded if encoded else '') + '}'

    def trace(self, stage, state, verdict=None, *, public_native_action=None):
        diagnostic = ({'native_ik': self.execution_trace.records}
                      if self.execution_trace is not None else {})
        if public_native_action is not None:
            # Public obs.action contains the native controller's last applied
            # targets, which can differ from raw requests under grip limiting.
            # Copy the already captured observation; never sample get_obs here.
            public_native_action = {key: np.asarray(value).tolist()
                                    for key, value in public_native_action.items()}
            if stage == 'policy_start':
                self.policy_start_public_action = deepcopy(public_native_action)
        elif stage == 'policy' and self.env.take_action_cnt[0] == self.policy_start:
            # Offline consumers select stage=policy, including its step-zero
            # boundary. Preserve the same evidence on that duplicate boundary.
            public_native_action = self.policy_start_public_action
        if public_native_action is not None:
            diagnostic['public_native_action'] = deepcopy(public_native_action)
        self.trace_writer.append(dict(stage=stage, native_step=self.env.take_action_cnt[0],
            task=self.env.task_name, case_id=self.card['id'], seed=self.env.eval_seed,
            layout=self.layout, run_id=self.env.run_id, requested_native_action=self.requested_action,
            policy_step=self.env.take_action_cnt[0]-self.policy_start,
            verdict=verdict, state=state, **diagnostic),
            # Unobserved synthesis replay keeps every state row, but batches
            # PFS writes until the existing progress tick or handoff. Policy
            # recording and benchmark preparation retain immediate visibility.
            flush=(stage!='preparation' or self.preparation_rgb or
                   self.env.take_action_cnt[0] % self.progress_interval_steps == 0))

    def record_requested_action(self, action):
        def numpy_value(value):
            if isinstance(value, (np.ndarray, np.generic)):
                return value.tolist()
            raise TypeError(f"Unsupported native action value: {type(value).__name__}")
        # Normalize the AUDIT COPY only; never mutate the command sent to physics.
        self.requested_action = json.loads(json.dumps(action, default=numpy_value, allow_nan=False))
        if self.execution_trace is not None:
            self.execution_trace.clear()

    def record_official_step(self):
        if not self.active or self.custom or self.preparing:
            return
        step = self.env.take_action_cnt[0]
        if step != self.last_recorded and step > 0:
            state = self.measured_state()
            self.trace("policy", state)
            self.last_recorded = step

    def prepare(self):
        init = self.card["initialization"]
        self.preparation_native_task_failure_steps = []
        self.preparation_history = [deepcopy(self.initial)]
        if init['kind']=='synthesized':
            from .synthetic_start import prepare
            self.env.step_lim=init['max_steps']+self.card['control_steps']
            self.trace('native_reset',self.initial)
            prepare(self)
            return
        continuing = (init['kind'] in ('current_state', 'native_checkpoint') or
                      self.checkpoint_context is not None)
        if init['kind'] == 'native_checkpoint' and self.checkpoint_context is None:
            raise PreparationRejected('Physical checkpoint was not restored')
        if continuing:
            if not self.continuation_history:
                raise PreparationRejected('Live play needs the preceding physical history')
            # Both endpoint readings are at the same native step. Re-read that
            # endpoint with this task's observers, never add a fake hold frame.
            self.preparation_history = [*self.continuation_history[:-1], deepcopy(self.initial)]
            self.policy_start = self.env.take_action_cnt[0]
        self.trace("policy_start" if continuing else "native_reset", self.initial)
        for check in init.get("preconditions", []):
            passed, measured = condition(check, self.initial, self.initial, self.predicate, self.preparation_history)
            self.preparation_checks.append(dict(stage='reset_precondition', passed=bool(passed), measured=measured))
            if not passed:
                raise PreparationRejected("Preparation precondition failed")
        if init["kind"] in ("native_reset", "current_state", "native_checkpoint"):
            return
        identity = f"{self.env.eval_seed}:{self.layout}"
        from versalscope.paths import resolve_suite_file as _vs_resolve_suite_file
        source = _vs_resolve_suite_file(init["by_identity"][identity])
        if not source.is_file():
            raise FileNotFoundError(f"Prefix actions file not found: {source}")
        if source.suffix == ".gz":
            import gzip as _gzip
            with _gzip.open(source, "rt", encoding="utf-8") as _gzf:
                prefix = json.load(_gzf)
        else:
            prefix = json.loads(source.read_text(encoding="utf-8"))
        from .robustness import environment, EMBODIMENT_CONDITIONS
        embodiment = environment(self.card)
        if embodiment in EMBODIMENT_CONDITIONS.values() and prefix.get('embodiment') != embodiment:
            raise ValueError('Changed embodiment may not replay an unbound or X5 preparation')
        if (prefix.get("task"), prefix.get("seed"), prefix.get("layout")) != (self.env.task_name, self.env.eval_seed, self.layout):
            raise ValueError("Preparation source does not match exact task/seed/layout")
        actions = prefix.get("actions", [])
        if not 1 <= len(actions) <= init["max_steps"]:
            raise ValueError("Empty or unbounded preparation")
        ready_after=init.get('handoff_when_ready',{}).get(identity)
        if ready_after is not None and ready_after>len(actions):
            raise ValueError('Conditional handoff cannot begin after the actual preparation tape ends')
        checkpoints = {c["step"]: c["conditions"] for c in init.get("checkpoints", [])}
        if any(step > len(actions) for step in checkpoints):
            raise ValueError("Preparation checkpoint exceeds actual prefix length")
        for action in actions:
            self.env.validate_action_dict(action)
        saved = self.directory / f"layout_{self.layout}_prefix.json"
        saved.write_text(json.dumps(prefix, allow_nan=False))
        self.preparing = True
        history = list(self.preparation_history)
        history_limit = max(2, required_window(self.card)+1, self.observation_history_steps+1)
        budget = init['max_steps'] if self.preparation_stream is not None else len(actions)
        self.env.step_lim = self.env.take_action_cnt[0] + budget + self.card["control_steps"]
        try:
            observation = self.env.get_obs() if self.preparation_rgb else None
            if self.preparation_rgb and self.preparation_observer is not None:
                self.preparation_observer(observation, None)
            commands = self.preparation_stream(actions) if self.preparation_stream is not None else actions
            for prefix_step, action in enumerate(commands, 1):
                if self.preparation_action_adapter is not None:
                    action = self.preparation_action_adapter(action)
                executed=self.action_transform(action) if self.action_transform is not None else deepcopy(action)
                self.env.take_action(executed)
                self.preparation_last_action = deepcopy(action)
                if self.preparation_rgb:
                    observation = self.env.get_obs()
                    if self.preparation_observer is not None:
                        self.preparation_observer(observation, action, executed)
                else:
                    # The same articulation/Fabric synchronization used by
                    # render(), without RTX work, image copies or encoding.
                    # Physics, control ticks, contacts and state history remain.
                    sync = getattr(self.env, 'sync_physics', None)
                    if sync is not None:
                        sync()
                    else:
                        self.env.sim.sim.forward()
                state = self.state()
                # As in the task controller, immutable geometry can be shared;
                # poses, contacts and other changing measurements are copied.
                history.append(deepcopy(state, {id(state[k]): state[k]
                                                for k in GEOMETRY if k in state}))
                history = history[-history_limit:]
                self.preparation_history = history
                TrialScorer._validate_state(state)
                self.check_physical_validity()
                # Native task failure (e.g. too many button presses) is not
                # physics corruption. Preserve it separately; never reset it.
                if not self.env.success[0]:
                    self.preparation_native_task_failure_steps.append(int(self.env.take_action_cnt[0]))
                self.trace("preparation", state)
                for check in checkpoints.get(prefix_step, []):
                    passed, measured = condition(check, state, self.native_initial, self.predicate, history)
                    self.preparation_checks.append(dict(stage="checkpoint", step=prefix_step,
                                                        passed=bool(passed), measured=measured))
                    if not passed:
                        raise PreparationRejected(f"Preparation checkpoint {prefix_step} failed; no policy rollout allowed")
                if ready_after is not None and prefix_step>=ready_after:
                    checks=[condition(check,state,self.native_initial,self.predicate,history)
                            for check in init['postconditions']]
                    if all(ok for ok,_ in checks):
                        self.preparation_checks.append(dict(stage='handoff_ready',step=prefix_step,
                            passed=True,measured=[value for _,value in checks]))
                        break
        finally:
            self.preparing = False
        # No physics step occurs between the last observed frame and handoff.
        # Reuse that observation: reading a cumulative contact probe twice at
        # the same tick can change its counters without any physical motion.
        self.initial = deepcopy(history[-1])
        self.preparation_history=history
        for check in init["postconditions"]:
            passed, measured = condition(check, self.initial, self.native_initial, self.predicate, history)
            self.preparation_checks.append(dict(passed=bool(passed), measured=measured))
            if not passed:
                raise PreparationRejected("Preparation postcondition failed; no policy rollout allowed")
        self.policy_start = self.env.take_action_cnt[0]
        if observation is None:
            # RTX history still belongs to the scene before the replay. Flush
            # it at this same physics tick before handing RGB to the author.
            for _ in range(max(4, int(self.env.obs_manager.obs_config.get('render_passes', 1)))):
                self.env.render()
            observation = self.env.get_obs()
        self.trace("policy_start", self.initial,
                   public_native_action=observation.get('action'))

    def write(self, result):
        if result.get('status') not in (None, 'running') and getattr(self, 'trace_writer', None) is not None:
            self.trace_writer.close()
        value = dict(case_id=self.card["id"], layout=self.layout,
                     score_scope=self.card["score_scope"],
                     policy_start_control_step=self.policy_start,
                     preparation_video_frames=(self.policy_start+1
                         if self.policy_start and self.preparation_rgb else 0),
                     preparation_checks=self.preparation_checks,
                     initial_goal_check=self.scorer.initial_goal_check if self.scorer else getattr(self, 'rejected_handoff', None),
                     preparation_native_task_failure_steps=getattr(self, 'preparation_native_task_failure_steps', []),
                     original_task_limit=self.original_limit, trial_limit=self.env.step_lim, **result)
        pending = self.path.with_suffix(".pending")
        cached = getattr(self, '_initial_json_cache', None)
        if cached is None or cached[0] is not self.initial:
            encoded = self._state_json(self.initial) if self.initial is not None else 'null'
            self._initial_json_cache = (self.initial, encoded)
        else:
            encoded = cached[1]
        header = json.dumps(value, separators=(",", ":"), allow_nan=False)
        pending.write_text(header[:-1] + ',"initial_robot_state":' + encoded + '}')
        # PFS can briefly reject rename even with a closed writer. Keep the
        # complete pending payload and retry only this atomic publication;
        # never rerun an action, overwrite a partial result or skip an audit.
        for attempt in range(7):
            try:
                pending.replace(self.path)
                break
            except OSError as exc:
                if exc.errno not in (errno.EBUSY, errno.EAGAIN) or attempt == 6:
                    raise
                time.sleep(min(.02 * 2**attempt, .5))

    def observe(self, obs):
        # Optional user-approved real history RGB; no judge poses/labels/depth.
        if self.reference_initial_head is not None:
            obs['vision']['reference_initial_head'] = dict(color=self.reference_initial_head.copy())
        # Only this public caption crosses the policy boundary. No judge fields.
        caption = self.card.get("caption")
        if caption is None:
            return obs
        for label in re.findall(r"<([^<>]+)>", caption):
            names = self.env.scene_manager.layout_manager.get_label_descriptions(label=label, env_idx=self.env_idx)
            if not names:
                raise ValueError("Public target description unavailable; cannot expose internal label")
            caption = caption.replace(f"<{label}>", str(names[0]))
        obs["instruction"] = caption
        return obs

    def end(self):
        # A tiled peer may still step after this slot has finished and closed
        # its trace. Return the retained result without observing/writing again.
        if not self.active:
            return bool(self.scorer is not None and self.scorer.result
                        and self.scorer.result['done'])
        if self.preparing or self.scorer is None:
            return False
        step = self.env.take_action_cnt[0]-self.policy_start
        # take_action already evaluates this control step; the deployment loop
        # asks again without advancing physics. TrialScorer itself also returns
        # its previous result for this step. Do not re-read/re-write that state.
        if step == self.last_recorded:
            return bool(self.scorer.result and self.scorer.result["done"])
        state = self.measured_state()
        ready=getattr(self,'completion_ready',None)
        result = self.scorer.update(step, state, self.predicate,
                                   completion_ready=True if ready is None else bool(ready()))
        if result is not None and result['done']:
            from .diagnostics import leaves, scalars
            components = []
            contracts = [self.card] + self.card.get('diagnostics', {}).get('alternatives', [])
            for contract in contracts:
                phase = len(contract['phases']) - 1
                constraints = contract.get('constraints', []) + contract.get(
                    'phase_constraints', [[] for _ in contract['phases']])[phase]
                for role, specs in [('goal', contract['phases'][phase]), ('constraint', constraints)]:
                    for i, spec in enumerate(specs):
                        passed, measured = condition(spec, state, self.initial, self.predicate,
                                                     self.scorer.history, self.scorer.bindings)
                        for path, leaf, value, ok in leaves(spec, measured, passed, f'{role}/{i}'):
                            components.append(dict(path=path, contract=contract['id'],
                                condition=leaf, passed=bool(ok),
                                measurements=scalars(leaf, value, state, self.initial)))
            # An observation only: does not advance phase, physics, hold streak,
            # RNG or success. Missing future-phase predicates are now recorded.
            result['terminal_observation'] = dict(version=2, control_steps=step,
                scope='all_declared_outcomes_at_actual_terminal_state', components=components)
        if step != self.last_recorded:
            self.trace("policy", state, result)
            self.last_recorded = step
        if result is None:
            return False
        # Judge and trace still run every tick; only the polling status file is
        # throttled for offline synthesis on shared storage. Always flush ends.
        if result['done'] or step % self.progress_interval_steps == 0:
            self.write(dict(status="complete" if result["done"] else "running", **result))
        if result["done"] and not self.env.end_flag[0]:
            self.env.end_flag[0] = True
            self.env.success[0] = bool(result["success"])
            # Synthesis records this same terminal observation immediately
            # after take_action; its native video stream is disabled.
            if self.env.eval_cfg.get('execution_role') != 'synthetic_expert':
                self.env.get_obs_batch(env_idx_list=[0], last_frame=True)
        return result["done"]

    def _restore_reference_rendering(self):
        if self._reference_render_aa is not None:
            import carb
            carb.settings.get_settings().set('/rtx/post/aa/op', self._reference_render_aa)
            self._reference_render_aa = None

    def finish(self, success, score):
        if not self.custom:
            self.trace("final", self.measured_state(), dict(done=True, success=bool(success), score=float(score)))
            self.write(dict(status="complete", success=bool(success), score=float(score),
                            control_steps=self.env.take_action_cnt[0]))
        self.active = False
        self._restore_reference_rendering()
        if getattr(self, 'trace_writer', None) is not None:
            self.trace_writer.close()
        if getattr(self, 'tool_contact_probe', None) is not None:
            self.tool_contact_probe.close()
