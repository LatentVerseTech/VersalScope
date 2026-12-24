"""Private contact evidence on the commanded joint's actual moving link.

Read the existing PhysX reporters, including short contacts between control
observations. Reuse the existing contact callback; never change physics or
policy inputs. All robot links are observed so a palm press remains allowed.
"""
from copy import deepcopy
import numpy as np

class JointInteractions:
    def __init__(self, env, requested, env_idx=0):
        import omni.usd
        from pxr import Usd, UsdPhysics, PhysxSchema
        from isaacsim.core.api.sensors import RigidContactView
        from isaacsim.core.simulation_manager import SimulationManager

        self.sim = env.sim.sim
        self.dt = float(self.sim.get_physics_dt())
        self.name = 'capability_joint_contacts_'+str(id(self))
        self.error = None
        self.entries, self.views = {}, {}
        self.last_tick = None
        self.active = True
        layout, manager = env.scene_manager.layout_manager, env.robot_manager
        stage = omni.usd.get_context().get_stage()
        physics = SimulationManager.get_physics_sim_view()
        robots = set()
        for i, robot in enumerate(manager.robot_list):
            if robot.arm_name not in ('left_arm', 'right_arm'):
                continue
            articulation = manager.robot_key[i]
            row = manager.articulation_index(articulation, env_idx)
            robots.update(map(str, articulation.root_physx_view.link_paths[row]))
        robots = sorted(robots)
        if not robots:
            raise ValueError('No native robot bodies for joint interaction observation')
        for label, tag in sorted(set(requested)):
            metadata = layout.get_instance_metadata(env_idx=env_idx, label=label)
            names = metadata['passive']['functional'][tag]['parent_joint']
            names = [names] if isinstance(names, str) else names
            name = layout.get_instance_name(env_idx=env_idx, label=label)
            obj = layout.get_scene_object(env_idx, name)
            prims = list(Usd.PrimRange(stage.GetPrimAtPath(obj.usd_prim_path)))
            links = set()
            for joint in names:
                matches = [p for p in prims if p.GetName()==joint and p.IsA(UsdPhysics.Joint)]
                if len(matches)!=1:
                    raise ValueError('Ambiguous native joint body: '+label+'/'+str(joint))
                links.update(map(str, UsdPhysics.Joint(matches[0]).GetBody1Rel().GetTargets()))
            if not links:
                raise ValueError('Missing native moving link: '+label+'/'+tag)
            key = label+'>'+tag
            self.entries[key] = dict(label=label, tag=tag, data=dict(events=0,
                last_contact_tick=None, peak_load_n=0., last_load_n=0.,
                moving_links=sorted(links), robot_bodies=robots))
            for link in sorted(links):
                if not stage.GetPrimAtPath(link).HasAPI(PhysxSchema.PhysxContactReportAPI):
                    raise ValueError('Moving-link reporter was not enabled in the frozen scene: '+link)
                sensor = RigidContactView(prim_paths_expr=link, filter_paths_expr=robots,
                    prepare_contact_sensors=False, disable_stablization=False,
                    max_contact_count=4096*len(robots))
                sensor.initialize(physics_sim_view=physics)
                paths = list(sensor._physics_view.sensor_paths)
                rows = [i for i,p in enumerate(paths) if p==link or p.startswith(link+'/')]
                if not sensor.is_physics_handle_valid() or not rows or sensor.num_filters!=len(robots):
                    raise ValueError('Invalid native moving-link contact view')
                self.views[len(self.views)] = dict(path=link, targets=robots, sensor=sensor,
                    rows=rows, pairs={key:(list(range(len(robots))), 1)})
        # Chain the existing post-solver observer; do not read CUDA inside a
        # PhysX pre-step callback. Older frozen judges share this same hook.
        self.previous = getattr(self.sim, '_capability_tool_post_step', None)
        self.callback = self._callback
        if str(self.sim.device).startswith('cuda'):
            self.sim._capability_tool_post_step = self.callback
        else:
            self.sim.add_physics_callback(self.name, self.callback)

    def _callback(self, dt):
        if str(self.sim.device).startswith('cuda') and self.previous is not None:
            self.previous(dt)
        if self.active:
            try:
                self._sample()
            except Exception as exc:
                self.error = exc

    def _sample(self):
        tick = int(self.sim.current_time_step_index)
        if tick == self.last_tick:
            return
        loads = {k:0. for k in self.entries}
        def plain(value):
            return np.asarray(value.detach().cpu().numpy() if hasattr(value,'detach') else value)
        for group in self.views.values():
            normal, _, _, _, counts, starts = group['sensor']._physics_view.get_contact_data(self.dt)
            normal, counts, starts = plain(normal).reshape(-1), plain(counts), plain(starts)
            rows = group['rows']
            counts, starts = counts[rows], starts[rows]
            for key, (indices, _) in group['pairs'].items():
                for count, start in zip(counts[:,indices].flat, starts[:,indices].flat):
                    count, start = int(count), int(start)
                    if not count:continue
                    if count<0 or start<0 or start+count>len(normal):
                        raise ValueError('Incomplete native joint-contact buffer')
                    loads[key] += float(np.abs(normal[start:start+count]).sum())
        for key, load in loads.items():
            if not np.isfinite(load):
                raise ValueError('Nonfinite native joint contact')
            data = self.entries[key]['data']
            data['last_load_n'] = load
            data['peak_load_n'] = max(data['peak_load_n'], load)
            if load >= .001:  # Existing tool-contact acquisition floor.
                data['events'] += 1
                data['last_contact_tick'] = tick
        self.last_tick = tick

    def read(self):
        if self.error is not None:
            raise ValueError('Native joint-contact observation failed') from self.error
        self._sample()
        targets = {}
        for entry in self.entries.values():
            targets.setdefault(entry['label'], {})[entry['tag']] = deepcopy(entry['data'])
        return dict(version=1, sample='physics_substeps', physics_tick=self.last_tick,
                    targets=targets)

    def close(self):
        self.active = False
        if str(self.sim.device).startswith('cuda'):
            if getattr(self.sim, '_capability_tool_post_step', None) is self.callback:
                self.sim._capability_tool_post_step = self.previous
        elif self.sim.physics_callback_exists(self.name):
            self.sim.remove_physics_callback(self.name)
