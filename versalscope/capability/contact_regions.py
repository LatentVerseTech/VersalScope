"""Opt-in native contact localization. Private judge measurements only.

Use actual contact points at the physics sample's object poses, not a later
EEF pose or an aggregate force from a different part of the tool. No physics
or policy observation is changed. Geometry is from the native asset metadata.
"""
from copy import deepcopy
import numpy as np
from .temporal import rotation


def array(value):
    return np.asarray(value.detach().cpu().numpy() if hasattr(value, 'detach') else value, float)


def validate(spec):
    region = spec.get('contact_region')
    if not isinstance(region, dict) or set(region) != {'kind', 'key_tag', 'tolerance_m'}:
        raise ValueError('Explicit native contact-region contract required')
    if (region['kind'] != 'native_xylophone_mallet_head'
            or spec.get('tool') != 'xylophone' or spec.get('label') != 'mallet'
            or region['key_tag'] not in {f'bbox_{i}' for i in range(8)}):
        raise ValueError('Unsupported contact-region binding')
    tol = region['tolerance_m']
    if type(tol) not in (int, float) or not np.isfinite(tol) or not 0 < tol <= .002:
        raise ValueError('Explicit contact-localization tolerance at most 2mm required')


def selected_load(points, forces, tool_pose, target_pose, origin, bounds, center, radius, tolerance):
    """Pure geometry helper: both regions must contain the SAME loaded point."""
    points, forces = array(points), array(forces).reshape(-1)
    if points.shape != (len(forces), 3) or not np.isfinite(np.r_[points.ravel(), forces]).all():
        raise ValueError('Invalid native pair contact-point data')
    local = []
    for pos, quat in (tool_pose, target_pose):
        pos = array(pos).reshape(-1) + array(origin).reshape(-1)
        if pos.shape != (3,) or not np.isfinite(pos).all():
            raise ValueError('Invalid physics-sample object pose')
        local.append((points-pos) @ rotation(array(quat)))
    low, high = bounds
    key = np.all((local[0] >= low-tolerance) & (local[0] <= high+tolerance), axis=1)
    head = np.linalg.norm(local[1]-center, axis=1) <= radius+tolerance
    mask = key & head
    return float(np.abs(forces[mask]).sum()), int(mask.sum())


class Probe:
    def __init__(self, env, specs, env_idx=0):
        self.layout = env.scene_manager.layout_manager
        self.env_idx = env_idx
        self.origin = array(env.scene_manager.env_origins[env_idx])
        self.regions = {}
        for spec in specs:
            if 'contact_region' not in spec:
                continue
            validate(spec)
            pair = spec['tool']+'>'+spec['label']
            region = spec['contact_region']; key = region['key_tag']
            tool = self.layout.get_instance_metadata(env_idx=env_idx, label=spec['tool'])
            target = self.layout.get_instance_metadata(env_idx=env_idx, label=spec['label'])
            corners = array(tool['passive']['functional'][key]['frame'])[:, :3]
            beats = array(target['active']['functional']['beat']['frame'])[:, :3]
            extents = array(target['geometry']['aligned_bbox']['extents'])
            if (corners.shape != (4,3) or beats.shape != (2,3)
                    or not np.isfinite(np.r_[corners.ravel(),beats.ravel(),extents]).all()
                    or extents.shape != (3,) or abs(extents[0]-extents[2]) > .001):
                raise ValueError('Native key/head geometry does not match the reviewed asset')
            # The native round head occupies the transverse X/Z diameter;
            # the long +Y handle must not be accepted as the striking head.
            radius = float(min(extents[0],extents[2])/2)
            center = beats.mean(axis=0)
            if not .005 < radius < .04:
                raise ValueError('Invalid native mallet head size')
            item = dict(spec=deepcopy(spec),bounds=(corners.min(axis=0),corners.max(axis=0)),
                center=center,radius=radius,last_tick=None,
                data=dict(region=deepcopy(region),events=0,last_tick=None,
                          last_load_n=0.,last_points=0,peak_load_n=0.,
                          native_key_bounds=[corners.min(axis=0).tolist(),corners.max(axis=0).tolist()],
                          native_head_center=center.tolist(),native_head_radius_m=radius))
            old = self.regions.setdefault(pair, {}).get(key)
            if old and old['spec'] != spec:
                raise ValueError('Conflicting localized contact contracts')
            self.regions[pair][key] = item

    def sample(self, pair, points, forces, tick):
        for item in self.regions.get(pair, {}).values():
            if item['last_tick'] == tick:
                continue
            if item['last_tick'] is not None and tick < item['last_tick']:
                raise ValueError('Native physics contact time went backwards')
            spec = item['spec']
            poses = [self.layout.get_instance_pose(env_idx=self.env_idx, label=spec[name]) for name in ('tool','label')]
            load, count = selected_load(points,forces,*poses,self.origin,item['bounds'],
                item['center'],item['radius'],spec['contact_region']['tolerance_m'])
            item['last_tick'] = tick
            data = item['data']
            data.update(last_tick=int(tick),last_load_n=load,last_points=count,
                        peak_load_n=max(data['peak_load_n'],load))
            data['events'] += int(load >= spec['contact_force_n'])

    def read(self, pair):
        return {key:deepcopy(item['data']) for key,item in self.regions.get(pair,{}).items()}


def event(spec, history):
    validate(spec)
    if not history or len(history) < 2:
        return False, dict(required_frames=2,available_frames=len(history or []))
    pair = spec['tool']+'>'+spec['label']; tag = spec['contact_region']['key_tag']
    observations = []
    for state in history[-2:]:
        observed = state.get('tool_contacts', {})
        if observed.get('version') != 2:
            raise ValueError('Missing native localized contact observations')
        data = observed.get('pairs', {}).get(pair, {}).get('localized_contacts', {}).get(tag)
        if data is None or data['region'] != spec['contact_region']:
            raise ValueError('Missing/mismatched contact region: '+pair+'/'+tag)
        observations.append(data)
    delta = observations[1]['events']-observations[0]['events']
    if type(delta) is not int or delta < 0:
        raise ValueError('Invalid localized event counter')
    return delta > 0, dict(new_localized_contact_samples=delta,key=tag,
        evidence_scope='same_loaded_native_contact_point_in_key_and_mallet_head_at_physics_sample')
