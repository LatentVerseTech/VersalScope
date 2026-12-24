from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from curobo.batch_motion_planner import BatchMotionPlanner, MotionPlannerCfg
from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
from curobo.motion_planner import MotionPlanner
import curobo.runtime as _curobo_runtime
from curobo.types import (
    DeviceCfg,
    GoalToolPose,
    JointState,
    Pose,
    ToolPoseCriteria,
)
import numpy as np
import torch
import transforms3d as t3d
import yaml

from env.global_configs import BATCH_NUM
from utils.transformer import calculate_target_pose

_curobo_runtime.cuda_graph_reset = True


@lru_cache(maxsize=8)
def native_collision_ignores(usd_path):
    """Use the articulation's collision exclusions, not permissive URDF guesses.

    Fixed-link clusters are one body for this purpose. Adjacent clusters may
    overlap at a joint; a camera on the wrist is not adjacent to the forearm.
    Read only joint topology/filter relationships, never change the USD.
    """
    from pxr import Usd, UsdPhysics
    stage = Usd.Stage.Open(str(usd_path))
    parent, edges, explicit = {}, [], []
    def root(name):
        parent.setdefault(name, name)
        if parent[name] != name:
            parent[name] = root(parent[name])
        return parent[name]
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            bodies = [r.GetTargets() for r in (joint.GetBody0Rel(), joint.GetBody1Rel())]
            if not all(bodies):
                continue
            a, b = (str(paths[0]) for paths in bodies)
            root(a); root(b)
            if prim.IsA(UsdPhysics.FixedJoint):
                parent[root(b)] = root(a)
            if not joint.GetCollisionEnabledAttr().Get():
                edges.append((a, b))
        for rel in prim.GetRelationships():
            if rel.GetName() == 'physics:filteredPairs':
                explicit.extend((str(prim.GetPath()), str(p)) for p in rel.GetTargets())
    adjacent = {frozenset((root(a), root(b))) for a, b in edges}
    excluded = {frozenset(pair) for pair in explicit}
    result = {}
    for a in list(parent):
        result[a.rsplit('/', 1)[-1]] = [b.rsplit('/', 1)[-1] for b in parent if a != b and
            (root(a) == root(b) or frozenset((root(a), root(b))) in adjacent or
             frozenset((a, b)) in excluded)]
    return result


class CuroboPlanner:
    supports_direct_joint_routes = True
    supports_geometric_joint_route = True
    supports_geometric_joint_route_batch = True
    supports_plan_attempt_budget = True
    supports_pose_attempt_budget = True
    supports_graph_first = True
    supports_joint_graph_first = True
    supports_plan_deadline = getattr(MotionPlanner, 'supports_plan_deadline', False)
    supports_cspace_finetune = getattr(MotionPlanner, 'supports_cspace_finetune', False)

    def __init__(
        self,
        robot_origin_pose,
        active_joints_name,
        all_joints,
        dt=None,
        yml_path=None,
        table_height=0.74,
        table_dims=None,
        table_pose=None,
        ik_phase_yml_paths=None,
        native_usd_path=None,
        use_graph_planner=False,
        device=None,
    ):
        if yml_path is not None:
            self.yml_path = yml_path
        else:
            raise ValueError("[Planner.py]: CuroboPlanner yml_path is None!")
        self.dt = dt
        self.robot_origin_pose = robot_origin_pose
        self.active_joints_name = active_joints_name
        self.all_joints = all_joints
        self._table_height = table_height
        self._table_dims = table_dims
        self._table_pose = table_pose
        self._native_usd_path = native_usd_path
        self.use_graph_planner = bool(use_graph_planner)
        self._ik_phase_yml_paths = {
            str(name): str(Path(path).expanduser().resolve())
            for name, path in (ik_phase_yml_paths or {}).items()
        }
        self._phase_ik_solver = None
        self._phase_ik_name = None
        # translate from baselink to arm's base
        with open(self.yml_path) as f:
            yml_data = yaml.safe_load(f)
        # Native cuRobo robot YAMLs (for example the shipped UR10e config)
        # do not carry RoboDojo's optional Maniverse frame-bias section.  A
        # composed UR10e+WUJI asset emits a side-specific config with a zero
        # frame bias at the WUJI wrist, so native configs remain usable while
        # avoiding a mandatory RoboDojo-only planner section.
        self.frame_bias = yml_data.get("planner", {}).get("frame_bias", [0.0, 0.0, 0.0])

        self.robot_cfg, self.scene_model = self._build_robot_and_scene_cfg(
            yml_data,
            table_height,
            table_dims=table_dims,
            table_pose=table_pose,
        )
        cspace_cfg = self.robot_cfg["robot_cfg"]["kinematics"].get("cspace", {})
        self.cspace_joint_names = list(cspace_cfg.get("joint_names", list(self.active_joints_name)))
        retract_config = cspace_cfg.get("default_joint_position", None)
        if retract_config is None:
            self.cspace_retract_config = np.zeros(len(self.cspace_joint_names), dtype=np.float32)
        else:
            self.cspace_retract_config = np.asarray(retract_config, dtype=np.float32).reshape(-1)
        if self.cspace_retract_config.shape[0] != len(self.cspace_joint_names):
            raise ValueError(
                "curobo cspace config mismatch: "
                f"{self.cspace_retract_config.shape[0]} retract values for "
                f"{len(self.cspace_joint_names)} joints in {self.yml_path}"
            )
        self._active_to_cspace_idx = []
        for joint_name in self.active_joints_name:
            if joint_name not in self.cspace_joint_names:
                raise ValueError(
                    f"Active joint {joint_name} not found in curobo cspace joints {self.cspace_joint_names}"
                )
            self._active_to_cspace_idx.append(self.cspace_joint_names.index(joint_name))

        import torch
        self.device_cfg = DeviceCfg(device=torch.device(device) if device is not None
                                    else torch.device('cuda', torch.cuda.current_device()))

        self.use_cuda_graph = True

        self._batch_max_size = int(BATCH_NUM)

        self.motion_planner = MotionPlanner(self._build_motion_planner_cfg(1))
        self.motion_planner.warmup(enable_graph=self.use_graph_planner, num_warmup_iterations=5)
        self.motion_planner_batch = None

        planner_joint_names = list(self.motion_planner.joint_names)
        if planner_joint_names != self.cspace_joint_names:
            new_retract = np.zeros(len(planner_joint_names), dtype=np.float32)
            for i, name in enumerate(planner_joint_names):
                if name in self.cspace_joint_names:
                    new_retract[i] = self.cspace_retract_config[self.cspace_joint_names.index(name)]
            self.cspace_joint_names = planner_joint_names
            self.cspace_retract_config = new_retract
            self._active_to_cspace_idx = [
                self.cspace_joint_names.index(n) for n in self.active_joints_name
            ]
        self._retract_active = np.asarray(
            self.cspace_retract_config[self._active_to_cspace_idx], dtype=np.float64
        )
        # On 6-DoF ARX-X5 (X5A.urdf), link3 has origin=(0.245, 0, -0.056), placing the
        # straight-arm elbow singularity at theta3* = pi - atan2(0.056, 0.245) = 2.917 rad.
        # Crossing theta3* into elbow-down (theta3 > 2.98 or < -0.20) traps continuous IK
        # against base self-collision on retract/homing. Preserve the home-connected elbow-up
        # manifold ([-0.20, 2.91] preferred, hard no-cross ceiling 2.98) for ARX-X5 only.
        self._elbow_up_joint_bounds = (
            (2, -0.20, 2.91, 2.98)
            if (
                len(self.active_joints_name) == 6
                and Path(self.yml_path).parent.name.lower() == "x5"
            )
            else None
        )

        self.tool_frames = list(self.motion_planner.tool_frames)
        if not self.tool_frames:
            raise ValueError("No tool_frames found in curobo robot configuration.")

        self.ee_link = self.tool_frames[0]
        self.ik_solver = InverseKinematics(self._build_ik_cfg())
        self._default_tool_pose_criteria = {f: ToolPoseCriteria(device_cfg=self.device_cfg) for f in self.tool_frames}

        if self.use_cuda_graph:
            self._prewarm_alternate_modes()

    def __del__(self):
        try:
            if getattr(self, "_step_ik_solver", None) is not None:
                self._step_ik_solver.destroy()
            if getattr(self, "_phase_ik_solver", None) is not None:
                self._phase_ik_solver.destroy()
            if hasattr(self, "ik_solver"):
                self.ik_solver.destroy()
            if hasattr(self, "motion_planner"):
                self.motion_planner.destroy()
            if getattr(self, "motion_planner_batch", None) is not None:
                self.motion_planner_batch.destroy()
        except Exception:
            pass

    def _get_ik_solver(self, hand_phase=None):
        """Return an IK solver whose locked WUJI pose matches ``hand_phase``.

        Only one non-default phase solver is retained.  Rebuilding on a real
        phase transition is slower than mutating a locked-joint tensor, but it
        is correct: cuRobo bakes locked-joint transforms into the reduced
        kinematic tree, so changing the tensor alone would leave stale finger
        collision transforms.
        """
        if hand_phase in (None, "open"):
            return self.ik_solver
        if hand_phase not in self._ik_phase_yml_paths:
            raise ValueError(
                f"Unknown IK hand phase {hand_phase!r}; available="
                f"{sorted(self._ik_phase_yml_paths)}"
            )
        if self._phase_ik_name == hand_phase and self._phase_ik_solver is not None:
            return self._phase_ik_solver

        if self._phase_ik_solver is not None:
            self._phase_ik_solver.destroy()
            self._phase_ik_solver = None
            self._phase_ik_name = None

        phase_path = self._ik_phase_yml_paths[hand_phase]
        with open(phase_path) as stream:
            phase_data = yaml.safe_load(stream)
        phase_robot_cfg, _ = self._build_robot_and_scene_cfg(
            phase_data,
            self._table_height,
            table_dims=self._table_dims,
            table_pose=self._table_pose,
        )
        phase_cspace = phase_robot_cfg["robot_cfg"]["kinematics"]["cspace"]
        if list(phase_cspace["joint_names"]) != list(self.cspace_joint_names):
            raise ValueError(
                f"Phase IK cspace mismatch in {phase_path}: "
                f"{phase_cspace['joint_names']} != {self.cspace_joint_names}"
            )
        phase_solver = InverseKinematics(self._build_ik_cfg(robot_cfg=phase_robot_cfg))
        self._prewarm_ik_solver(phase_solver)
        self._phase_ik_solver = phase_solver
        self._phase_ik_name = hand_phase
        return phase_solver

    def _build_cspace_joint_values(self, active_joint_values):
        active_joint_values = self._extract_active_joint_values(active_joint_values)
        full_joint_values = self.cspace_retract_config.copy()
        for src_idx, dst_idx in enumerate(self._active_to_cspace_idx):
            full_joint_values[dst_idx] = active_joint_values[src_idx]
        return full_joint_values

    def _extract_active_joint_values(self, joint_values):
        joint_array = np.asarray(joint_values, dtype=np.float32).reshape(-1)
        if joint_array.shape[0] == len(self.active_joints_name):
            return joint_array
        if joint_array.shape[0] == len(self.all_joints):
            indices = [self.all_joints.index(n) for n in self.active_joints_name]
            return joint_array[indices]
        raise ValueError(
            f"Joint state size {joint_array.shape[0]} does not match active joints "
            f"{len(self.active_joints_name)} or all joints {len(self.all_joints)} for planner."
        )

    def _build_joint_state(self, joint_pos):
        cspace_pos = self._build_cspace_joint_values(joint_pos)
        device = self.device_cfg.device
        joint_pos_tensor = torch.as_tensor(cspace_pos, dtype=torch.float32, device=device).reshape(1, -1)
        return JointState.from_position(joint_pos_tensor, joint_names=self.cspace_joint_names)

    def _build_goal_pose(self, target_pose_p, target_pose_q):
        device = self.device_cfg.device
        pos = torch.as_tensor(target_pose_p, dtype=torch.float32, device=device).reshape(-1, 3)
        quat = torch.as_tensor(target_pose_q, dtype=torch.float32, device=device).reshape(-1, 4)
        return GoalToolPose.from_poses(
            {self.ee_link: Pose(position=pos, quaternion=quat)},
            ordered_tool_frames=self.tool_frames,
            num_goalset=1,
        )

    def plan_path(
        self,
        curr_joint_pos,
        target_ee_pose,
        real_robot_pose,
        constraint_pose=None,
        *,
        max_attempts=5,
        graph_first=False,
        deadline=None,
    ):
        target_pose = deepcopy(target_ee_pose)
        target_pose = calculate_target_pose(real_robot_pose, self.robot_origin_pose, target_pose)
        # transformation from world to arm's base
        world_base_pose = np.array(self.robot_origin_pose, dtype=np.float32)
        world_target_pose = np.array(target_pose, dtype=np.float32)
        target_pose_p, target_pose_q = self._trans_from_world_to_base(world_base_pose, world_target_pose)
        target_pose_p[0] += self.frame_bias[0]
        target_pose_p[1] += self.frame_bias[1]
        target_pose_p[2] += self.frame_bias[2]
        goal_tool_poses = self._build_goal_pose(target_pose_p, target_pose_q)
        start_joint_states = self._build_joint_state(curr_joint_pos)

        # plan
        enable_graph_attempt = (0 if graph_first else 1) if self.use_graph_planner else max_attempts
        budget = {} if deadline is None else dict(deadline=deadline)
        result = self._run_with_constraint(
            self.motion_planner,
            constraint_pose,
            lambda: self.motion_planner.plan_pose(
                goal_tool_poses=goal_tool_poses,
                current_state=start_joint_states,
                max_attempts=max_attempts,
                enable_graph_attempt=enable_graph_attempt,
                **budget,
            ),
        )

        # output
        res_result = dict()
        if result is None or not self._is_success(result.success):
            res_result["status"] = "Fail"
            res_result["reason"] = str(getattr(result, 'status', None) or 'No collision-free converged path')
            res_result["solver_evidence"] = self.planning_evidence(result)
            return res_result
        else:
            interpolated = result.get_interpolated_plan()
            jnames = getattr(interpolated, "joint_names", None)
            res_result["status"] = "Success"
            res_result["position"] = self._extract_trajectory(
                interpolated.position, batched=False, traj_joint_names=jnames
            )
            res_result["velocity"] = self._extract_trajectory(
                interpolated.velocity, batched=False, traj_joint_names=jnames
            )
            if res_result["velocity"] is None and res_result["position"] is not None:
                res_result["velocity"] = np.zeros_like(res_result["position"])
            return res_result

    def plan_joint(
        self,
        start_joint_pos,
        goal_joint_pos,
        *,
        max_attempts=5,
        deadline=None,
        graph_first=False,
        finetune_attempts=None,
    ):
        start_joint_state = self._build_joint_state(start_joint_pos)
        goal_joint_state = self._build_joint_state(goal_joint_pos)

        budget = {} if deadline is None else dict(deadline=deadline)
        if finetune_attempts is not None:
            budget['finetune_attempts'] = finetune_attempts
        result = self.motion_planner.plan_cspace(
            current_state=start_joint_state,
            goal_state=goal_joint_state,
            max_attempts=max_attempts,
            enable_graph_attempt=(0 if graph_first else 1) if self.use_graph_planner else max_attempts,
            **budget,
        )

        res_result = dict()
        if result is None or not self._is_success(result.success):
            res_result["status"] = "Fail"
            res_result["reason"] = str(getattr(result, 'status', None) or 'No collision-free converged joint route')
            res_result["solver_evidence"] = self.planning_evidence(result)
            return res_result

        interpolated = result.get_interpolated_plan()
        jnames = getattr(interpolated, "joint_names", None)
        res_result["status"] = "Success"
        res_result["position"] = self._extract_trajectory(interpolated.position, batched=False, traj_joint_names=jnames)
        res_result["velocity"] = self._extract_trajectory(interpolated.velocity, batched=False, traj_joint_names=jnames)
        res_result["acceleration"] = self._extract_trajectory(
            interpolated.acceleration, batched=False, traj_joint_names=jnames
        )
        if res_result["velocity"] is None and res_result["position"] is not None:
            res_result["velocity"] = np.zeros_like(res_result["position"])
        if res_result["acceleration"] is None and res_result["position"] is not None:
            res_result["acceleration"] = np.zeros_like(res_result["position"])
        return res_result

    def direct_joint_routes(self, start_joint_pos, goal_joint_positions):
        """Batch native straight connections before spending time on detours.

        Return original candidate indices and collision-sampled joint lines.
        The executor still owns smooth timing and the final native mesh query.
        Includes the start and endpoint in the native feasibility calculation.
        """
        graph = self.motion_planner.graph_planner
        start = self._build_joint_state(start_joint_pos).position
        goals = start.expand(len(goal_joint_positions), -1).clone()
        goals[:, self._active_to_cspace_idx] = self.device_cfg.to_device(goal_joint_positions)
        pad = torch.zeros_like(goals[:, :1])
        lines = graph.linear_connector._compute_steering_line_points(
            torch.cat((start.expand_as(goals), pad), dim=-1), torch.cat((goals, pad), dim=-1))
        feasible = graph.check_samples_feasibility(lines.reshape(-1, graph.action_dim))
        feasible = feasible.reshape(lines.shape[:2]).all(dim=1)
        # A finite native steering buffer may stop short of a very long query.
        # Such a prefix is not a connection; leave it to ordinary graph search.
        feasible &= torch.isclose(lines[:, -1], goals, rtol=0., atol=1e-6).all(dim=-1)
        indices = torch.where(feasible)[0]
        return (indices.cpu().tolist(),
                lines[indices][:, :, self._active_to_cspace_idx].detach().cpu().numpy())

    def plan_joint_geometry(self, start_joint_pos, goal_joint_pos, *, deadline=None):
        """Reuse native PRM geometry when the synthesis executor owns timing.

        No optimizer success is invented: this returns a geometric route only.
        Its consumer must retime it and query the resulting continuous curve.
        """
        graph = self.motion_planner.graph_planner
        start = self._build_joint_state(start_joint_pos)
        goal = self._build_joint_state(goal_joint_pos)
        result = graph.find_path(start.position, goal.position,
                                 interpolate_waypoints=False, deadline=deadline)
        self.motion_planner.last_graph_result = result
        evidence = self.planning_evidence(None)
        if not self._is_success(result.success):
            return dict(status='Fail', reason=result.debug_info or 'Native graph found no route',
                        solver_evidence=evidence)
        points = result.plan_waypoints[0].reshape(-1, graph.action_dim)
        # Preserve every graph corner without inserting timing knots along
        # straight edges. PlannedMotion samples the fitted curve at the native
        # collision resolution; geometry sampling must not dictate its clock.
        return dict(status='Success', route_kind='native_graph_geometry', solver_evidence=evidence,
                    position=self._extract_trajectory(points,batched=False,traj_joint_names=graph.joint_names))

    def seed_joint_roadmap(self, route):
        """Reuse measured route nodes through the current native feasibility hook."""
        graph = self.motion_planner.graph_planner
        # The native default-node heuristic must initialize before any hint
        # nodes; it requires an empty roadmap when its default is feasible.
        graph.graph_constructor.initialize_default_node(graph.default_joint_state)
        joints = self.device_cfg.to_device(self.cspace_retract_config).expand(len(route), -1).clone()
        joints[:, self._active_to_cspace_idx] = self.device_cfg.to_device(route)
        ids = torch.where(graph.check_samples_feasibility(joints).reshape(-1))[0]
        if not len(ids):
            return
        # Reuse cuRobo's own roadmap resolution/deduplication. Each retained
        # representative is an actually recorded, currently feasible node.
        unique, inverse = graph.distance_calculator.get_unique_nodes(
            joints[ids], graph.config.cspace_similarity_threshold)
        manager = graph.node_manager
        nodes = (manager.add_initial_exact_nodes_to_roadmap(unique) if not manager.n_nodes else
                 manager.add_nodes_to_roadmap(unique, add_exact_node=True))[inverse]
        adjacent = (ids[1:]==ids[:-1]+1) & (nodes[1:,-1]!=nodes[:-1,-1])
        first, second = nodes[:-1][adjacent], nodes[1:][adjacent]
        if len(first):
            # Registration uses the native connector, including every sampled
            # edge point. Use its normal node matching: float32 interpolation
            # can differ from an already-inserted endpoint by one ULP; exact
            # registration would create disconnected copies of source nodes.
            graph.graph_constructor.steer_and_register_edges(
                torch.cat((first, second)), torch.cat((second, first)))

    def plan_joint_geometry_batch(self, start_joint_pos, goal_joint_positions, *, deadline=None):
        """Connect equivalent endpoints through one native shared roadmap.

        Native PRM rejects an entire batch when any terminal is invalid. Use
        its existing feasibility hook first, so one rejected endpoint cannot
        hide routes to the others. Successful paths still require the caller's
        continuous retiming and complete native-solid collision validation.
        """
        graph = self.motion_planner.graph_planner
        start = self._build_joint_state(start_joint_pos).position
        goals = start.expand(len(goal_joint_positions), -1).clone()
        goals[:, self._active_to_cspace_idx] = self.device_cfg.to_device(goal_joint_positions)
        clear = graph.check_samples_feasibility(torch.cat((start, goals))).reshape(-1)
        ids = torch.where(clear[1:])[0]
        if not bool(clear[0]) or not len(ids):
            return dict(status='Fail', reason='No native-clear graph terminals', routes=[])
        original = ids.cpu().tolist()
        if graph.node_manager.n_nodes:
            # The native terminal initializer defaults to start/goal/default
            # edges, NOT nearest-roadmap connections. Those long direct lines
            # left source hints disconnected and consumed the route budget.
            # Connect one start and small goal batches to the existing graph;
            # query ANY goal after each batch instead of waiting for all.
            manager = graph.node_manager
            constructor = graph.graph_constructor
            def connect(points):
                # Query neighbours before inserting the terminals, so a dense
                # batch of disconnected goals cannot crowd out source nodes.
                nearest=graph.distance_calculator.find_nearest_neighbors(
                    points,manager.valid_node_buffer,neighbors_per_node=1)[:,0]
                distance=graph.distance_calculator.calculate_weighted_distance(
                    points,nearest[:,:graph.action_dim])
                matched=(distance<=graph.config.cspace_similarity_threshold).cpu().tolist()
                node_ids=nearest[:,graph.action_dim].to(dtype=torch.int64,device='cpu').tolist()
                finder=graph.graph_path_finder
                finder.update_graph()
                # Reuse the SDK's existing node equivalence only where that
                # node already has a checked edge. An isolated hint still
                # needs its normal connection. Exact query endpoints are
                # restored below and the complete route remains validated.
                reuse=[same and finder.graph.has_node(node) and
                       any(peer!=node for peer in finder.graph.neighbors(node))
                       for same,node in zip(matched,node_ids)]
                remaining=points[torch.tensor([not value for value in reuse],
                                               device=points.device,dtype=torch.bool)]
                if len(remaining):
                    constructor.connect_nodes(remaining,neighbors_per_node=graph.config.neighbors_per_node)
                return manager.add_nodes_to_roadmap(points)[:, graph.action_dim].to(
                    dtype=torch.int64, device='cpu').tolist()
            start_id = connect(start)[0]
            for offset in range(0, len(ids), self._batch_max_size):
                if deadline is not None and perf_counter() >= deadline:
                    break
                group = ids[offset:offset+self._batch_max_size]
                ends = connect(goals[group])
                starts = [start_id]*len(ends)
                connected, mask = graph._check_paths_exist(starts, ends, require_all_paths=False)
                if connected:
                    rows = [i for i, yes in enumerate(mask) if yes]
                    paths = graph._find_path_for_index_pairs([starts[i] for i in rows],
                                                            [ends[i] for i in rows])
                    points = manager.get_nodes_in_path(paths)
                    # Roadmap deduplication uses its own resolution. Restore
                    # exact query endpoints; the caller still checks the full
                    # retimed path, including these short terminal connections.
                    return dict(status='Success', routes=[dict(
                        candidate=original[offset+i], status='Success',
                        position=self._extract_trajectory(
                            torch.cat((start, q, goals[group[i:i+1]])), batched=False,
                            traj_joint_names=graph.joint_names)) for i,q in zip(rows,points)])
        result = graph.find_path(start.expand(len(ids), -1), goals[ids],
                                 interpolate_waypoints=False, deadline=deadline)
        self.motion_planner.last_graph_result = result
        routes = []
        for row in torch.where(result.success)[0].cpu().tolist():
            points = result.plan_waypoints[row].reshape(-1, graph.action_dim)
            routes.append(dict(candidate=original[row], status='Success',
                position=self._extract_trajectory(points, batched=False,
                                                 traj_joint_names=graph.joint_names)))
        return dict(status='Success' if routes else 'Fail', routes=routes,
                    reason=result.debug_info or 'Native graph found no route',
                    solver_evidence=self.planning_evidence(None))

    def planning_evidence(self, result):
        """Read the failed solve's existing constraints; do not run it again.

        Native weighted constraint values are diagnostics, not contact forces.
        Preserve start/path/end separately so a blocked start is not reported
        as an unreachable goal. Success still belongs to the native solver.
        """
        evidence = dict(result_available=result is not None)
        graph = getattr(self.motion_planner, 'last_graph_result', None)
        if graph is not None:
            evidence['graph_search'] = dict(valid_query=bool(graph.valid_query),
                success=graph.success.detach().cpu().tolist(), solve_s=float(graph.solve_time),
                reason=graph.debug_info,
                waypoint_counts=[len(path) if path is not None else 0 for path in (graph.plan_waypoints or [])])
        if result is None:
            return evidence
        evidence.update(solve_s=float(result.solve_time), total_s=float(result.total_time))
        rows = []
        retained = (result.debug_info or {}).get('failure_metrics', {})
        evidence['metrics_available'] = False
        for field in ('metrics', 'interpolated_metrics'):
            metrics = getattr(result, field, None)
            if metrics is None:
                metrics = retained.get(field)
            if metrics is None:
                continue
            evidence['metrics_available'] = True
            constraints = metrics.costs_and_constraints.constraints
            for name, value in zip(constraints.names, constraints.values):
                if not value.numel():
                    continue
                # The SDK keeps horizon/components as the final two axes,
                # with either flattened or separate batch/seed axes before it.
                values = value.detach().reshape(-1, *value.shape[-2:])
                finite = torch.isfinite(values)
                positive = torch.where(finite, values.clamp_min(0), 0.)
                peak, start, end, invalid = torch.stack((positive.amax(),
                    positive[:, 0].amax(), positive[:, -1].amax(),
                    (~finite).sum().to(positive.dtype))).cpu().tolist()
                if peak or invalid:
                    rows.append(dict(source=field, name=name, peak=peak,
                                     start=start, end=end, nonfinite=int(invalid)))
        evidence['violated_constraints'] = rows
        # No violated constraints does not imply convergence to the endpoint.
        evidence['pose_errors'] = {key: value.detach().cpu().tolist()
            for key in ('position_error', 'rotation_error')
            if (value := getattr(result, key, None)) is not None}
        return evidence

    def plan_batch(
        self,
        curr_joint_pos,
        target_ee_pose_list,
        real_robot_pose,
        constraint_pose=None,
    ):
        """
        Plan a batch of trajectories for multiple target poses.

        Input:
            - curr_joint_pos: List of current joint angles (1 x n)
            - target_ee_pose_list: List of target poses [sapien.Pose, sapien.Pose, ...]

        Output:
            - result['status']: numpy array of string values "Success"/"Fail" for each pose
            - result['position']: numpy array of joint positions with shape (n x m x l)
                where n is number of target poses, m is number of waypoints, l is number of joints
            - result['velocity']: numpy array of joint velocities with same shape as position
        """
        num_poses = len(target_ee_pose_list)
        if num_poses == 0:
            return {"status": np.asarray([], dtype=object)}
        if num_poses > self._batch_max_size:
            raise ValueError(
                f"plan_batch: {num_poses} targets exceeds BATCH_NUM="
                f"{self._batch_max_size}; rebuild planner with larger BATCH_NUM."
            )
        self._ensure_batch_planner()

        # transformation from world to arm's base
        world_base_pose = np.array(self.robot_origin_pose, dtype=np.float32)
        poses_list = []
        for target_ee_pose in target_ee_pose_list:
            target_pose = deepcopy(target_ee_pose)
            target_pose = calculate_target_pose(real_robot_pose, self.robot_origin_pose, target_pose)
            world_target_pose = np.array(target_pose, dtype=np.float32)
            base_target_pose_p, base_target_pose_q = self._trans_from_world_to_base(world_base_pose, world_target_pose)
            base_target_pose_list = list(base_target_pose_p) + list(base_target_pose_q)
            base_target_pose_list[0] += self.frame_bias[0]
            base_target_pose_list[1] += self.frame_bias[1]
            base_target_pose_list[2] += self.frame_bias[2]
            poses_list.append(base_target_pose_list)
        poses_tensor = torch.as_tensor(poses_list, dtype=torch.float32, device=self.device_cfg.device)
        goal_tool_poses = GoalToolPose.from_poses(
            {self.ee_link: Pose(position=poses_tensor[:, :3], quaternion=poses_tensor[:, 3:])},
            ordered_tool_frames=self.tool_frames,
            num_goalset=1,
        )
        cspace_pos = self._build_cspace_joint_values(curr_joint_pos)
        cspace_tensor = torch.as_tensor(cspace_pos, dtype=torch.float32, device=self.device_cfg.device).reshape(1, -1)
        cspace_tensor = cspace_tensor.repeat(num_poses, 1)
        start_joint_states = JointState.from_position(cspace_tensor, joint_names=self.cspace_joint_names)

        # pad to BATCH_NUM (TrajOpt requires inputs at exactly max_batch_size)
        padded_goal, padded_state, actual = self._pad_to_batch_size(goal_tool_poses, start_joint_states)

        # plan
        max_attempts = 5
        try:
            result = self._run_with_constraint(
                self.motion_planner_batch,
                constraint_pose,
                lambda: self.motion_planner_batch.plan_pose(
                    goal_tool_poses=padded_goal,
                    current_state=padded_state,
                    max_attempts=max_attempts,
                    success_ratio=0.1,
                    enable_graph_attempt=0,
                ),
            )
        except Exception:
            return {"status": np.asarray(["Fail"] * num_poses, dtype=object)}

        # output
        res_result = dict()
        if result is None:
            return {"status": np.asarray(["Fail"] * num_poses, dtype=object)}
        success_array = self._success_to_bool_array(result.success, actual)
        status_array = np.asarray(["Success" if s else "Fail" for s in success_array], dtype=object)
        res_result["status"] = status_array
        if np.all(status_array == "Fail"):
            return res_result

        interp = result.interpolated_trajectory
        if interp is None or interp.position is None:
            return res_result
        jnames = getattr(interp, "joint_names", None)
        position = self._extract_trajectory(interp.position, batched=True, traj_joint_names=jnames)
        velocity = self._extract_trajectory(interp.velocity, batched=True, traj_joint_names=jnames)
        if position is None:
            return res_result
        if velocity is None:
            velocity = np.zeros_like(position)
        res_result["position"] = position[:actual]
        res_result["velocity"] = velocity[:actual]
        return res_result

    def forward_native_pose(self, joint_pos, real_robot_pose):
        """Public joint targets -> native EEF pose, inverse of the IK frame map."""
        tool = self.ik_solver.compute_kinematics(
            self._build_joint_state(joint_pos)).tool_poses.get_link_pose(self.ee_link)
        local_p = tool.position.detach().cpu().numpy().reshape(-1, 3)[0] - np.asarray(self.frame_bias)
        local_q = tool.quaternion.detach().cpu().numpy().reshape(-1, 4)[0]
        base = np.asarray(real_robot_pose)
        rotation = t3d.quaternions.quat2mat(base[3:])
        return np.r_[base[:3] + rotation @ local_p,
                     t3d.quaternions.qmult(base[3:], local_q)]

    def seed_matches_pose(self, joint_pos, target_ee_pose, real_robot_pose):
        """Reuse an already-converged configuration with the native IK tolerances."""
        target = calculate_target_pose(real_robot_pose, self.robot_origin_pose, target_ee_pose)
        p, q = self._trans_from_world_to_base(
            np.asarray(self.robot_origin_pose, np.float32), np.asarray(target, np.float32))
        goal = Pose(position=self.device_cfg.to_device(p+np.asarray(self.frame_bias)).reshape(1, 3),
                    quaternion=self.device_cfg.to_device(q).reshape(1, 4))
        current = self.ik_solver.compute_kinematics(self._build_joint_state(joint_pos)).tool_poses
        position_error, rotation_error = current.get_link_pose(self.ee_link).distance(goal)
        cfg = self.ik_solver.config
        return bool((position_error <= cfg.position_tolerance).all() &
                    (rotation_error <= cfg.orientation_tolerance).all())

    def propose_ik_batch(self, curr_joint_pos, target_ee_poses, real_robot_pose, *, seed_joint_pos=None):
        """Reuse cuRobo's batched LM seeds; native solids own feasibility.

        These are pose-converged proposals, never collision-free IK verdicts.
        No second optimizer, scene cache or solver configuration is created.
        The caller must check joint limits, both arms, payloads and scene solids.
        """
        solver = self.ik_solver.seed_ik_solver
        poses = []
        for requested in target_ee_poses:
            target = calculate_target_pose(real_robot_pose, self.robot_origin_pose, requested)
            p, q = self._trans_from_world_to_base(
                np.asarray(self.robot_origin_pose, np.float32), np.asarray(target, np.float32))
            poses.append(np.r_[p+np.asarray(self.frame_bias), q])
        poses = np.asarray(poses)
        current = self._build_joint_state(curr_joint_pos)
        ids = [current.joint_names.index(name) for name in solver.joint_names]
        current = JointState.from_position(current.position[:, ids].expand(len(poses), -1).clone(),
                                           joint_names=list(solver.joint_names))
        seeds = None
        if seed_joint_pos is not None:
            prior = self._build_joint_state(seed_joint_pos).position[:, ids].expand(len(poses), -1)
            # Reuse the measured arrival branch without replacing current
            # state or increasing the native solver's total seed count.
            seeds = torch.stack((prior, current.position), dim=1)[:, :solver.config.num_seeds]
        result = solver.solve_batch(self._build_goal_pose(poses[:, :3], poses[:, 3:]),
                                    current_state=current, seed_config=seeds,
                                    return_seeds=solver.config.num_seeds)
        cfg = self.ik_solver.config
        valid = (torch.isfinite(result.solution).all(-1) &
                 (result.position_error <= cfg.position_tolerance) &
                 (result.rotation_error <= cfg.orientation_tolerance))
        ids = [result.js_solution.joint_names.index(name) for name in self.active_joints_name]
        q = result.js_solution.position[..., ids].detach().cpu().numpy()
        valid = valid.detach().cpu().numpy()
        return [values[mask] for values, mask in zip(q, valid)]

    def _extract_valid_active_solutions(self, ik_result) -> np.ndarray:
        """Extract all converged IK joint solutions in ``self.active_joints_name`` order."""
        joint_solution = np.asarray(ik_result.js_solution.position.detach().cpu(), dtype=np.float64)
        dof = joint_solution.shape[-1]
        joint_solution = joint_solution.reshape(-1, dof)
        valid = np.asarray(ik_result.success.detach().cpu(), dtype=bool).reshape(-1)
        joint_solution = joint_solution[valid]
        n_active = len(self.active_joints_name)
        n_cspace = len(self.cspace_joint_names)
        js_names = list(getattr(ik_result.js_solution, "joint_names", None) or [])

        if len(js_names) == dof:
            try:
                indices = [js_names.index(n) for n in self.active_joints_name]
            except ValueError as exc:
                raise ValueError(
                    f"IK solution joint_names {js_names} do not contain all "
                    f"active joints {self.active_joints_name}: {exc}"
                ) from None
            joint_solution = joint_solution[:, indices]
        elif dof == n_cspace:
            joint_solution = joint_solution[:, self._active_to_cspace_idx]
        elif dof != n_active:
            raise ValueError(
                "Unexpected IK solution dimension from curobo: "
                f"got {dof}, expected either {n_active} active joints or "
                f"{n_cspace} cspace joints (and no usable joint_names "
                f"on js_solution)."
            )
        return joint_solution

    @staticmethod
    def _select_nearest_branch(
        candidates: np.ndarray,
        curr_active: np.ndarray,
        max_joint_step_rad: float,
        joint_limits: np.ndarray | None = None,
        retract_active: np.ndarray | None = None,
        elbow_up_joint: tuple[int, float, float, float] | None = None,
    ) -> tuple[np.ndarray | None, float]:
        """Choose the converged solution nearest ``curr_active`` within ``max_joint_step_rad``.

        When ``elbow_up_joint = (joint_idx, lo, pref_hi, hard_hi)`` is set, preserves the
        home-connected elbow-up kinematic manifold so near-extension poses never slip across
        the straight-arm singularity into an irrecoverable elbow-down branch.
        """
        if candidates.size == 0:
            return None, float("inf")
        curr = np.asarray(curr_active, dtype=np.float64).reshape(1, -1)
        wrapped = np.asarray(candidates, dtype=np.float64).copy()
        turn = 2.0 * np.pi
        if joint_limits is not None and np.asarray(joint_limits).shape == (curr.shape[1], 2):
            lim = np.asarray(joint_limits, dtype=np.float64)
            lo = np.ceil((lim[:, 0][None, :] - wrapped) / turn)
            hi = np.floor((lim[:, 1][None, :] - wrapped) / turn)
            shifts = np.where(lo <= hi, np.clip(np.round((curr - wrapped) / turn), lo, hi), 0.0)
            wrapped = wrapped + turn * shifts
        else:
            wrapped = wrapped + turn * np.round((curr - wrapped) / turn)
        diffs = wrapped - curr
        max_jumps = np.max(np.abs(diffs), axis=1)
        min_max_jump = float(np.min(max_jumps))
        in_branch = np.isfinite(max_jumps) & (max_jumps <= float(max_joint_step_rad))
        if not np.any(in_branch):
            return None, min_max_jump
        valid_idx = np.flatnonzero(in_branch)
        pool = valid_idx
        if elbow_up_joint is not None:
            j_idx, arc_lo, pref_hi, hard_hi = elbow_up_joint
            if 0 <= j_idx < curr.shape[1]:
                curr_arc = float(np.mod(curr[0, j_idx] - arc_lo, turn))
                cand_arc = np.mod(wrapped[valid_idx, j_idx] - arc_lo, turn)
                pref_mask = cand_arc <= (pref_hi - arc_lo)
                hard_mask = cand_arc <= (hard_hi - arc_lo)
                curr_is_up = curr_arc <= (hard_hi - arc_lo)
                if np.any(pref_mask):
                    pool = valid_idx[pref_mask]
                elif curr_is_up:
                    if np.any(hard_mask):
                        pool = valid_idx[hard_mask]
                    else:
                        # Refuse silently crossing from elbow-up into dead-end elbow-down;
                        # let solve_ik_to_joint run elbow-up-seeded local refinement instead.
                        return None, min_max_jump
        score = np.linalg.norm(diffs[pool], axis=1)
        if retract_active is not None and np.asarray(retract_active).size == curr.shape[1]:
            ret = np.asarray(retract_active, dtype=np.float64).reshape(1, -1)
            # Small tie-breaker toward home/retract config breaks near-singularity symmetry
            # toward the home-connected branch without disturbing normal tracking.
            score = score + 0.025 * np.linalg.norm(wrapped[pool] - ret, axis=1)
        best = int(pool[int(np.argmin(score))])
        return wrapped[best], float(max_jumps[best])

    def solve_ik_to_joint(
        self,
        curr_joint_pos,
        target_ee_pose,
        real_robot_pose,
        num_seeds: int = 32,
        hand_phase=None,
        return_seeds: int = 1,
        control_dt: float | None = None,
        max_joint_step_rad: float | None = None,
        joint_limits: np.ndarray | None = None,
    ):
        target_pose = deepcopy(target_ee_pose)
        target_pose = calculate_target_pose(real_robot_pose, self.robot_origin_pose, target_pose)
        world_base_pose = np.array(self.robot_origin_pose, dtype=np.float32)
        world_target_pose = np.array(target_pose, dtype=np.float32)
        target_pose_p, target_pose_q = self._trans_from_world_to_base(world_base_pose, world_target_pose)
        target_pose_p[0] += self.frame_bias[0]
        target_pose_p[1] += self.frame_bias[1]
        target_pose_p[2] += self.frame_bias[2]
        goal_tool_poses = self._build_goal_pose(target_pose_p, target_pose_q)
        current_state = self._build_joint_state(curr_joint_pos)

        # ``num_seeds`` is accepted for API compat but ignored: the dedicated
        # ``InverseKinematics`` has its num_seeds fixed at construction time
        # (CUDA graphs are sized against it). Returning more optimized seeds
        # lets synthesis try another actual IK branch without a new model call.
        if control_dt is None:
            ik_solver = self._get_ik_solver(hand_phase)
        else:
            # Keep the velocity-aware goal buffer separate: native global IK
            # must not retain a previous preparation step's dt/bounds.
            if not np.isfinite(control_dt) or control_dt <= 0 or hand_phase is not None:
                raise ValueError('Step IK requires a positive dt and a fixed gripper model')
            if getattr(self, '_step_ik_solver', None) is None:
                cfg = self._build_ik_cfg()
                cfg.optimization_dt = float(control_dt)
                self._step_ik_solver = InverseKinematics(cfg)
                self._prewarm_ik_solver(self._step_ik_solver)
            ik_solver = self._step_ik_solver
            current_state.dt = torch.full((current_state.position.shape[0],),
                float(control_dt), device=current_state.device, dtype=current_state.dtype)
        eff_return_seeds = (
            max(int(return_seeds), int(ik_solver.config.num_seeds))
            if (max_joint_step_rad is not None and float(max_joint_step_rad) > 0.0)
            else int(return_seeds)
        )
        ik_result = ik_solver.solve_pose(
            goal_tool_poses=goal_tool_poses,
            current_state=current_state,
            return_seeds=eff_return_seeds,
        )

        solved = ik_result.success is not None and self._is_success(ik_result.success)
        if not solved:
            # A feasible near-solution can miss the pose tolerance on the first
            # optimization. Refine it once with native GPU IK, keeping the exact
            # goal, reference state, collision model and convergence thresholds.
            # ``solution`` is in optimizer active-joint order; ``js_solution``
            # additionally contains locked joints and is not an IK seed tensor.
            seeds = ik_result.solution
            feasible = ik_result.feasible
            if seeds is not None and feasible is not None:
                valid = feasible & torch.isfinite(seeds).all(dim=-1)
                if bool(valid.any()):
                    ik_result = ik_solver.solve_pose(
                        goal_tool_poses=goal_tool_poses,
                        current_state=current_state,
                        seed_config=seeds[valid].reshape(1, -1, seeds.shape[-1]).clone(),
                        return_seeds=eff_return_seeds,
                    )
                    solved = ik_result.success is not None and self._is_success(ik_result.success)

        if max_joint_step_rad is not None and float(max_joint_step_rad) > 0.0:
            curr_active = self._extract_active_joint_values(curr_joint_pos)
            max_step = float(max_joint_step_rad)
            best_jump = float("inf")
            retract_active = getattr(self, "_retract_active", None)
            elbow_up_joint = getattr(self, "_elbow_up_joint_bounds", None)
            if solved:
                joint_solution = self._extract_valid_active_solutions(ik_result)
                chosen, best_jump = self._select_nearest_branch(
                    joint_solution,
                    curr_active,
                    max_step,
                    joint_limits=joint_limits,
                    retract_active=retract_active,
                    elbow_up_joint=elbow_up_joint,
                )
                if chosen is not None:
                    return {
                        "status": "Success",
                        "joint_names": self.active_joints_name,
                        "joint_value": chosen,
                        "ik_branch_max_jump_rad": best_jump,
                        **({"joint_candidates": joint_solution} if eff_return_seeds > 1 else {}),
                    }
            # No global seed stayed on the current branch (or global solve missed):
            # run one local refinement seeded tightly around curr_joint_pos on the same solver.
            cs_names = list(current_state.joint_names or [])
            opt_names = list(getattr(ik_solver, "joint_names", None) or [])
            if opt_names and all(n in cs_names for n in opt_names):
                opt_ids = [cs_names.index(n) for n in opt_names]
                base_seed = current_state.position[:, opt_ids].reshape(1, 1, -1).clone()
                n_opt = base_seed.shape[-1]
                n_local = int(ik_solver.config.num_seeds)
                local_seeds = base_seed.expand(1, n_local, n_opt).clone()
                # Deterministic tiny axial perturbations + retract-nudged seeds so LM/L-BFGS
                # cleanly recovers the home-connected branch near full extension or wrist limits.
                slot = 1
                if retract_active is not None and len(self.active_joints_name) == len(retract_active):
                    ret_opt = base_seed.clone()
                    for a_idx, a_name in enumerate(self.active_joints_name):
                        if a_name in opt_names:
                            ret_opt[0, 0, opt_names.index(a_name)] = float(retract_active[a_idx])
                    for alpha in (0.08, 0.18, 0.30):
                        if slot >= n_local:
                            break
                        local_seeds[0, slot, :] = base_seed[0, 0, :] * (1.0 - alpha) + ret_opt[0, 0, :] * alpha
                        slot += 1
                if elbow_up_joint is not None and elbow_up_joint[0] < len(self.active_joints_name):
                    ej_name = self.active_joints_name[elbow_up_joint[0]]
                    if ej_name in opt_names:
                        ej_opt = opt_names.index(ej_name)
                        for delta in (-0.12, -0.25, -0.40):
                            if slot >= n_local:
                                break
                            local_seeds[0, slot, ej_opt] += delta
                            slot += 1
                for eps in (0.02, -0.02, 0.05, -0.05):
                    for j in range(n_opt):
                        if slot >= n_local:
                            break
                        local_seeds[0, slot, j] += eps
                        slot += 1
                    if slot >= n_local:
                        break
                if joint_limits is not None and np.asarray(joint_limits).shape == (n_opt, 2):
                    lim_t = torch.as_tensor(joint_limits, dtype=local_seeds.dtype, device=local_seeds.device)
                    local_seeds = torch.clamp(local_seeds, min=lim_t[:, 0], max=lim_t[:, 1])
                local_res = ik_solver.solve_pose(
                    goal_tool_poses=goal_tool_poses,
                    current_state=current_state,
                    seed_config=local_seeds,
                    return_seeds=eff_return_seeds,
                )
                if local_res.success is not None and self._is_success(local_res.success):
                    local_sols = self._extract_valid_active_solutions(local_res)
                    chosen, local_jump = self._select_nearest_branch(
                        local_sols,
                        curr_active,
                        max_step,
                        joint_limits=joint_limits,
                        retract_active=retract_active,
                        elbow_up_joint=elbow_up_joint,
                    )
                    best_jump = min(best_jump, local_jump)
                    if chosen is not None:
                        return {
                            "status": "Success",
                            "joint_names": self.active_joints_name,
                            "joint_value": chosen,
                            "ik_branch_max_jump_rad": local_jump,
                            "ik_local_refined": True,
                            **({"joint_candidates": local_sols} if eff_return_seeds > 1 else {}),
                        }
            return {
                "status": "Fail",
                "joint_names": self.active_joints_name,
                "reason": (
                    f"Continuous IK rejected branch jump "
                    f"(min_max_jump={best_jump:.3f} rad > {max_step:.3f} rad)"
                    if np.isfinite(best_jump)
                    else "Continuous IK did not converge on current joint branch"
                ),
            }

        if not solved:
            # Report the remaining failure without relaxing pose/collision
            # tolerances or substituting an approximate solution for success.
            evidence = {}
            for name, field in (('min_position_error_m', 'position_error'),
                                ('min_native_rotation_error', 'rotation_error')):
                value = getattr(ik_result, field, None)
                if value is not None:
                    finite = value[torch.isfinite(value)]
                    if finite.numel():
                        evidence[name] = float(finite.min())
            feasible = getattr(ik_result, 'feasible', None)
            if feasible is not None:
                evidence['any_returned_seed_feasible'] = bool(feasible.any())
                position = getattr(ik_result, 'position_error', None)
                rotation = getattr(ik_result, 'rotation_error', None)
                if position is not None and rotation is not None:
                    valid = feasible & torch.isfinite(position) & torch.isfinite(rotation)
                    if bool(valid.any()):
                        # Report one feasible seed's paired errors. Independent
                        # minima can come from colliding seeds or different
                        # branches and mislead the author into retrying a pose.
                        p, r = position[valid], rotation[valid]
                        index = (p/ik_solver.config.position_tolerance +
                                 r/ik_solver.config.orientation_tolerance).argmin()
                        evidence['best_feasible_pose_errors'] = dict(
                            position_m=float(p[index]), native_rotation=float(r[index]))
            reason = ('Returned IK solutions violate collision/joint constraints'
                      if evidence.get('any_returned_seed_feasible') is False else
                      'IK did not converge to the requested pose within configured tolerances')
            # Preserve already computed rejected endpoints in the existing
            # failure receipt. Otherwise an exact but obstructed pose looks
            # like a reachability problem and prompts blind pose retries.
            js = ik_result.js_solution
            if js is not None:
                names = list(js.joint_names or [])
                if all(name in names for name in self.active_joints_name):
                    indices = [names.index(name) for name in self.active_joints_name]
                    evidence['joint_candidates_rad'] = js.position.reshape(
                        -1, js.position.shape[-1])[:, indices].detach().cpu().tolist()
                    for key, value in (('candidate_feasible', ik_result.feasible),
                                       ('candidate_position_error_m', ik_result.position_error),
                                       ('candidate_rotation_error', ik_result.rotation_error)):
                        if value is not None:
                            evidence[key] = value.reshape(-1).detach().cpu().tolist()
            return {
                "status": "Fail",
                "joint_names": self.active_joints_name,
                "reason": reason,
                "solver_evidence": evidence,
            }

        joint_solution = self._extract_valid_active_solutions(ik_result)

        return {
            "status": "Success",
            "joint_names": self.active_joints_name,
            "joint_value": joint_solution[0],
            **({"joint_candidates": joint_solution} if return_seeds > 1 else {}),
        }

    def _trans_from_world_to_base(self, base_pose, target_pose):
        """
        transform target pose from world frame to base frame
        base_pose: np.array([x, y, z, qw, qx, qy, qz])
        target_pose: np.array([x, y, z, qw, qx, qy, qz])
        """
        base_p, base_q = base_pose[0:3], base_pose[3:]
        target_p, target_q = target_pose[0:3], target_pose[3:]
        rel_p = target_p - base_p
        wRb = t3d.quaternions.quat2mat(base_q)
        wRt = t3d.quaternions.quat2mat(target_q)
        result_p = wRb.T @ rel_p
        result_q = t3d.quaternions.mat2quat(wRb.T @ wRt)
        return result_p, result_q

    def _build_robot_and_scene_cfg(self, yml_data, table_height, table_dims=None, table_pose=None):
        """Translate a Maniverse-style yml into v2 robot_cfg + scene_model."""
        kinematics = deepcopy(yml_data.get("robot_cfg", {}).get("kinematics", {}))
        if self._native_usd_path is not None:
            kinematics['self_collision_ignore'] = native_collision_ignores(self._native_usd_path)
            # The fixed mount intentionally rests on the tabletop; its coarse
            # spheres protrude below its mesh. It is not a moving world obstacle.
            # Synthesis's native mesh sweep still checks moving links against
            # this base, and the peer planner still sees its actual mesh.
            kinematics['collision_link_names'] = [name for name in kinematics['collision_link_names']
                                                  if name != kinematics['base_link']]
        ee_link = kinematics.get("ee_link", None)
        tool_frames = kinematics.get("tool_frames", None)
        if tool_frames is None:
            if ee_link is None:
                raise ValueError(f"robot_cfg.kinematics in {self.yml_path} requires ee_link or tool_frames.")
            tool_frames = [ee_link]
        kinematics["tool_frames"] = list(tool_frames)
        kinematics["format_version"] = 2.0
        if self.use_graph_planner:
            # Planning geometry only: no USD joint, attachment or physics edit.
            # Reserve before CUDA capture; synthesis fills these slots from the
            # currently held native body and clears them after each query.
            payload = 'synthesis_payload'
            kinematics['extra_links'] = dict(kinematics.get('extra_links') or {})
            kinematics['extra_collision_spheres'] = dict(kinematics.get('extra_collision_spheres') or {})
            kinematics['self_collision_ignore'] = dict(kinematics.get('self_collision_ignore') or {})
            kinematics['extra_links'][payload] = dict(
                parent_link_name=tool_frames[0], link_name=payload,
                joint_name='synthesis_payload_joint', joint_type='FIXED',
                fixed_transform=[0., 0., 0., 1., 0., 0., 0.])
            kinematics['extra_collision_spheres'][payload] = 64
            kinematics['collision_link_names'] = list(dict.fromkeys(
                kinematics.get('collision_link_names', []) + [payload]))
            kinematics.setdefault('self_collision_ignore', {}).setdefault(
                payload, []).append(tool_frames[0])
            # Synthesis binds the installed wrist camera, palm and fingers at
            # their measured aperture. Finger DOFs must not silently close in
            # IK to clear an obstacle while execution keeps the hand open.
            from src.synthesis.payload import TOOL_SPHERES
            tool = 'synthesis_tool_geometry'
            kinematics['extra_links'][tool] = dict(
                parent_link_name=tool_frames[0], link_name=tool,
                joint_name=tool+'_joint', joint_type='FIXED',
                fixed_transform=[0., 0., 0., 1., 0., 0., 0.])
            kinematics['extra_collision_spheres'][tool] = TOOL_SPHERES
            kinematics['self_collision_ignore'][tool] = list(kinematics['collision_link_names'])
            kinematics['collision_link_names'].append(tool)
            # This is a duplicate world-collision representation. Native mesh
            # self/inter-arm sweeps continue to own robot/robot separation.

        cspace = deepcopy(kinematics.get("cspace", {}))
        if "default_joint_position" not in cspace and "retract_config" in cspace:
            cspace["default_joint_position"] = cspace["retract_config"]
        cspace.pop("retract_config", None)
        cspace_allowed = {
            "joint_names",
            "default_joint_position",
            "cspace_distance_weight",
            "null_space_weight",
            "null_space_maximum_distance",
            "max_acceleration",
            "max_jerk",
            "velocity_scale",
            "acceleration_scale",
            "jerk_scale",
            "position_limit_clip",
        }
        cspace = {k: v for k, v in cspace.items() if k in cspace_allowed}
        if "joint_names" not in cspace:
            cspace["joint_names"] = list(self.active_joints_name)
        if "default_joint_position" not in cspace:
            cspace["default_joint_position"] = [0.0 for _ in cspace["joint_names"]]
        kinematics["cspace"] = cspace

        kinematics_allowed = {
            "format_version",
            "base_link",
            "tool_frames",
            "collision_link_names",
            "collision_spheres",
            "collision_sphere_buffer",
            "extra_collision_spheres",
            "self_collision_ignore",
            "self_collision_buffer",
            "asset_root_path",
            "mesh_link_names",
            "lock_joints",
            "extra_links",
            "cspace",
            "urdf_path",
            "use_global_cumul",
            "grasp_contact_link_names",
        }
        kinematics = {k: v for k, v in kinematics.items() if k in kinematics_allowed}
        robot_cfg_v2 = {
            "robot_cfg": {"kinematics": kinematics},
            "load_dynamics": bool(yml_data.get("load_dynamics", False)),
        }

        # Default: 5cm-thick table; pose[2] is the cuboid centre, so the *top*
        # surface sits at table_height when centre = table_height - 0.025.
        dims = [3.0, 3.0, 0.05] if table_dims is None else [float(x) for x in table_dims]
        pose = (
            [0.0, 0.0, float(table_height) - 0.025, 1.0, 0.0, 0.0, 0.0]
            if table_pose is None
            else [float(x) for x in table_pose]
        )
        if len(dims) != 3:
            raise ValueError(f"table_dims must contain 3 values, got {dims}")
        if len(pose) != 7:
            raise ValueError(f"table_pose must contain 7 values, got {pose}")
        scene_model = {
            "cuboid": {
                "table": {
                    "dims": dims,
                    "pose": pose,
                },
            }
        }
        return robot_cfg_v2, scene_model

    def _build_motion_planner_cfg(self, max_batch_size):
        cfg = MotionPlannerCfg.create(
            robot=self.robot_cfg,
            scene_model=self.scene_model,
            device_cfg=self.device_cfg,
            num_ik_seeds=32,
            num_trajopt_seeds=4,
            self_collision_check=True,
            use_cuda_graph=self.use_cuda_graph,
            max_batch_size=max_batch_size,
            multi_env=False,
            max_goalset=1,
            # Reserve live robot-mesh obstacles before CUDA graph capture.
            collision_cache={"cuboid": 64, "mesh": 256},
        )
        if self.dt is not None:
            cfg.trajopt_solver_config.interpolation_dt = float(self.dt)
        if not self.use_graph_planner:
            cfg.graph_planner_config = None
        return cfg

    def _build_ik_cfg(self, robot_cfg=None):
        return InverseKinematicsCfg.create(
            robot=self.robot_cfg if robot_cfg is None else robot_cfg,
            scene_model=self.scene_model,
            device_cfg=self.device_cfg,
            num_seeds=32,
            seed_solver_num_seeds=32,
            position_tolerance=0.001,
            orientation_tolerance=0.02,
            self_collision_check=True,
            use_cuda_graph=self.use_cuda_graph,
            max_batch_size=1,
            multi_env=False,
            max_goalset=1,
            collision_cache={"cuboid": 64, "mesh": 256},
        )

    @staticmethod
    def _prewarm_ik_solver(ik_solver):
        ik_retract = ik_solver.default_joint_state.clone().unsqueeze(0)
        ik_js = JointState.from_position(
            ik_retract.position,
            joint_names=list(ik_solver.joint_names),
        )
        ik_kin = ik_solver.compute_kinematics(ik_js)
        ik_goal = GoalToolPose.from_poses(
            ik_kin.tool_poses.to_dict(),
            ordered_tool_frames=list(ik_solver.tool_frames),
            num_goalset=1,
        )
        ik_solver.solve_pose(
            goal_tool_poses=ik_goal,
            current_state=ik_js,
            return_seeds=1,
        )

    def _build_batch_pad_templates(self):
        """Pre-compute pad-slot tensors for ``BatchMotionPlanner.plan_pose``.

        Use the retract joint state as both start state and (via FK) goal pose
        for every pad slot; this yields a zero-displacement problem TrajOpt
        solves in a single iteration, so pad slots never fail and contribute
        negligible compute.
        """
        retract = self.motion_planner_batch.default_joint_state
        retract_pos = retract.position.view(1, -1)
        retract_js = JointState.from_position(retract_pos, joint_names=list(self.motion_planner_batch.joint_names))
        retract_kin = self.motion_planner_batch.compute_kinematics(retract_js)
        retract_goal = GoalToolPose.from_poses(
            retract_kin.tool_poses.to_dict(),
            ordered_tool_frames=list(self.motion_planner_batch.tool_frames),
            num_goalset=1,
        )
        self._batch_pad_position = retract_pos
        self._batch_pad_goal_position = retract_goal.position
        self._batch_pad_goal_quaternion = retract_goal.quaternion

    def _ensure_batch_planner(self):
        # Single-world synthesis uses plan_path/plan_joint/IK. Do not allocate
        # and capture a second ten-world solver in every native GPU worker.
        if self.motion_planner_batch is not None:
            return
        self.motion_planner_batch = BatchMotionPlanner(self._build_motion_planner_cfg(self._batch_max_size))
        self.motion_planner_batch.warmup(enable_graph=self.use_graph_planner, num_warmup_iterations=5)
        self._build_batch_pad_templates()
        if not self.use_cuda_graph:
            return
        try:
            batch_position = self.motion_planner_batch.default_joint_state.position.view(1, -1).repeat(
                self._batch_max_size, 1
            )
            batch_js = JointState.from_position(
                batch_position,
                joint_names=list(self.motion_planner_batch.joint_names),
            )
            batch_kin = self.motion_planner_batch.compute_kinematics(batch_js)
            batch_goal = GoalToolPose.from_poses(
                batch_kin.tool_poses.to_dict(),
                ordered_tool_frames=list(self.motion_planner_batch.tool_frames),
                num_goalset=1,
            )
            self.motion_planner_batch.plan_pose(
                goal_tool_poses=batch_goal,
                current_state=batch_js,
                max_attempts=1,
                success_ratio=0.0,
            )
        except Exception:
            pass

    def _prewarm_alternate_modes(self):
        """Capture the single-world joint and IK modes omitted by pose warmup.

        Batch capture stays with its lazy constructor. A warmup failure is
        surfaced by the actual request, with the original native result.
        """
        try:
            single_retract = self.motion_planner.default_joint_state.clone().unsqueeze(0)
            single_js = JointState.from_position(
                single_retract.position,
                joint_names=list(self.motion_planner.joint_names),
            )
            goal_state = single_js.clone()
            goal_state.position[..., 0] += 0.05
            self.motion_planner.plan_cspace(
                goal_state=goal_state,
                current_state=single_js,
                max_attempts=1,
            )
        except Exception:
            pass

        try:
            self._prewarm_ik_solver(self.ik_solver)
        except Exception:
            pass

    def _pad_to_batch_size(self, goal_tool_poses, current_state):
        """Pad goal/current to exactly ``self._batch_max_size``.

        v2 ``BatchMotionPlanner`` requires inputs at exactly max_batch_size:
        IK pads internally, but TrajOpt does not, so a partial batch
        triggers a broadcast error inside ``plan_pose``.  Returns
        ``(padded_goal, padded_state, actual_batch_size)``.
        """
        max_batch = self._batch_max_size
        actual = current_state.position.shape[0]
        if actual > max_batch:
            raise ValueError(f"plan_batch: got {actual} problems but BATCH_NUM={max_batch}")
        if actual == max_batch:
            return goal_tool_poses, current_state, actual

        pad_n = max_batch - actual
        padded_pos = torch.cat(
            [current_state.position, self._batch_pad_position.expand(pad_n, -1)],
            dim=0,
        )
        padded_state = JointState.from_position(padded_pos, joint_names=list(self.motion_planner_batch.joint_names))

        padded_goal_pos = torch.cat(
            [
                goal_tool_poses.position,
                self._batch_pad_goal_position.expand(pad_n, -1, -1, -1, -1),
            ],
            dim=0,
        ).contiguous()
        padded_goal_quat = torch.cat(
            [
                goal_tool_poses.quaternion,
                self._batch_pad_goal_quaternion.expand(pad_n, -1, -1, -1, -1),
            ],
            dim=0,
        ).contiguous()
        padded_goal = GoalToolPose(
            tool_frames=list(goal_tool_poses.tool_frames),
            position=padded_goal_pos,
            quaternion=padded_goal_quat,
        )
        return padded_goal, padded_state, actual

    def _run_with_constraint(self, planner, constraint_pose, plan_fn):
        """v2 equivalent of v1's ``MotionGenPlanConfig.pose_cost_metric``.

        v2 carries the per-tool axis weights on a ``ToolPoseCriteria`` dict
        registered on the planner via ``update_tool_pose_criteria`` rather
        than passing them per-call.  We snapshot the default criteria, apply
        the constrained ones for the duration of ``plan_fn``, and restore the
        defaults in a try/finally.
        """
        if constraint_pose is None:
            return plan_fn()
        hold_vec = np.asarray(constraint_pose, dtype=np.float32).reshape(-1)
        if hold_vec.shape[0] != 6:
            raise ValueError(f"constraint_pose should be 6D, got shape {hold_vec.shape}")
        planner_frames = list(planner.tool_frames)
        criteria = {f: ToolPoseCriteria(device_cfg=self.device_cfg) for f in planner_frames}
        criteria[self.ee_link] = ToolPoseCriteria(
            terminal_pose_axes_weight_factor=hold_vec.tolist(),
            non_terminal_pose_axes_weight_factor=hold_vec.tolist(),
            device_cfg=self.device_cfg,
        )
        default_criteria = {f: ToolPoseCriteria(device_cfg=self.device_cfg) for f in planner_frames}
        planner.update_tool_pose_criteria(criteria)
        try:
            return plan_fn()
        finally:
            planner.update_tool_pose_criteria(default_criteria)

    def _is_success(self, success):
        if success is None:
            return False
        if isinstance(success, torch.Tensor):
            return bool(success.any().item())
        return bool(np.asarray(success).any())

    def _success_to_bool_array(self, success, batch_size):
        if success is None:
            return np.zeros(batch_size, dtype=bool)
        if isinstance(success, torch.Tensor):
            success = success.detach().cpu().numpy()
        success = np.asarray(success)
        if success.ndim == 0:
            return np.full(batch_size, bool(success), dtype=bool)
        if success.ndim == 1:
            flags = success.astype(bool)
        else:
            flags = success.any(axis=tuple(range(1, success.ndim)))
        if flags.shape[0] < batch_size:
            flags = np.pad(flags, (0, batch_size - flags.shape[0]), constant_values=False)
        return flags[:batch_size]

    def _extract_trajectory(self, tensor, batched, traj_joint_names=None):
        """Pull active-joint columns out of an interpolated trajectory tensor.

        cuRobo v2 returns trajectories with ALL robot joints (incl. gripper)
        in a robot-specific order that may differ from cspace.joint_names.
        ``traj_joint_names`` (from ``interp.joint_names``) is used to locate
        active joints by name when the trajectory DOF exceeds the active DOF.
        """
        if tensor is None:
            return None
        arr = np.asarray(tensor.detach().cpu())
        target_ndim = 3 if batched else 2
        while arr.ndim > target_ndim:
            arr = arr[:, 0] if batched else arr[0]
        if not batched and arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if batched and arr.ndim == 2:
            arr = arr.reshape(1, arr.shape[0], arr.shape[1])

        dof = arr.shape[-1]
        n_active = len(self.active_joints_name)
        n_cspace = len(self.cspace_joint_names)

        if dof == n_cspace:
            return arr[..., self._active_to_cspace_idx]
        if dof == n_active:
            return arr
        if traj_joint_names is not None and len(traj_joint_names) == dof:
            traj_names = list(traj_joint_names)
            try:
                indices = [traj_names.index(n) for n in self.active_joints_name]
                return arr[..., indices]
            except ValueError:
                raise ValueError(
                    f"Trajectory joint_names {traj_names} do not contain all active joints {self.active_joints_name}"
                ) from None
