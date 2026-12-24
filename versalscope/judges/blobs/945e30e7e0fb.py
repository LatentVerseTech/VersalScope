"""Private native-bbox particle retention relative to the policy handoff.

Uses stable native particle array indices, not nearest-neighbour reassignment.
Existing exterior particles are reported separately, never hidden as new leaks.
No scatter removal, residual subtraction, physics edits or policy observations.
"""
import math
import numpy as np
from .temporal import rotation


def validate(spec):
    for key in ('label_A','label_B'):
        if not isinstance(spec.get(key),str) or not spec[key]:
            raise ValueError('Explicit fluid and container labels required')
    minimum=spec.get('min_initial_fraction')
    if type(minimum) not in (int,float) or not math.isfinite(minimum) or not 0<minimum<=1:
        raise ValueError('Explicit finite initial contained fraction required')
    if 'window_steps' in spec and (type(spec['window_steps']) is not int or not 3<=spec['window_steps']<=128):
        raise ValueError('Stop-flow observation needs a finite history window')
    if spec.get('kind') == 'fluid_retained' and 'min_fraction' in spec:
        fraction = spec['min_fraction']
        if type(fraction) not in (int, float) or not math.isfinite(fraction) or not 0 < fraction <= 1:
            raise ValueError('Explicit finite retained fraction required')
        if 'window_steps' in spec:
            raise ValueError('Whole-action retention tolerance is not a stop-flow window')
    if spec.get('kind') == 'fluid_initial_contents':
        if not isinstance(spec.get('label_C'), str) or not spec['label_C']:
            raise ValueError('Explicit current receiving container required')
        fraction = spec.get('min_fraction')
        if type(fraction) not in (int, float) or not math.isfinite(fraction) or not 0 < fraction <= 1:
            raise ValueError('Explicit finite fraction of the initial contents required')
        if 'window_steps' in spec:
            raise ValueError('Initial-contents fraction uses the fixed policy handoff, not a sliding baseline')


def contents_fraction(spec, state, initial):
    """Fraction of the handoff source contents now in the named destination.

    The same native particle indices are followed. Particles already outside
    the source at handoff neither inflate the denominator nor replace lost
    contents. label_B == label_C measures retention during a loaded handover.
    This is native bbox containment, not an exact cavity or fluid-velocity test.
    """
    validate(spec)
    masks = []
    for frame, container in ((initial, spec['label_B']), (state, spec['label_C'])):
        fluid = frame['fluids'][spec['label_A']]
        points = np.asarray(fluid['positions'], float)
        vertices = np.asarray(frame['native_rigid_bbox_vertices'][container], float)
        pose = frame['objects'][container]
        if (fluid.get('frame') != 'env' or points.ndim != 2 or points.shape[1:] != (3,)
                or not len(points) or len(points) != fluid.get('count')
                or vertices.ndim != 2 or vertices.shape[1:] != (3,) or len(vertices) < 4
                or not np.isfinite(points).all() or not np.isfinite(vertices).all()):
            raise ValueError('Invalid native fluid/bounding geometry')
        local = (points - np.asarray(pose['position'])) @ rotation(pose['quaternion'])
        masks.append(np.all((local >= vertices.min(0)) & (local <= vertices.max(0)), axis=1))
    before, now = masks
    if before.shape != now.shape:
        raise ValueError('Native particle count changed; no identity-preserving measurement')
    inside = int(before.sum())
    reached = int((before & now).sum())
    fraction = reached / max(inside, 1)
    baseline = inside / len(before)
    return bool(baseline >= spec['min_initial_fraction'] and fraction >= spec['min_fraction']), dict(
        total_particles=len(before), initial_inside_particles=inside,
        initial_outside_particles=len(before)-inside, initial_inside_fraction=baseline,
        initial_contents_in_target_particles=reached, initial_contents_in_target_fraction=fraction,
        target_fraction=spec['min_fraction'],
        evidence_scope='same_handoff_particle_indices_native_bbox_no_scatter_filter_or_new_denominator')


def window_retained(spec, history):
    """Stop-flow goal: no originally contained particle leaves during the tail.

    Unlike the no-spill constraint, liquid may leave BEFORE this window while
    the robot rights the bottle. The minimum remainder prevents an empty bottle
    passing. This measures native-bbox containment, not fluid velocity or an
    exact cavity surface; the upright/held conditions remain separate goals.
    """
    count=spec['window_steps']+1
    if history is None or len(history)<count:
        return False,dict(history_frames=len(history or []),required_frames=count)
    frames=history[-count:]
    values=[retained(spec,frame,frames[0]) for frame in frames]
    return all(ok for ok,_ in values),dict(
        window_steps=spec['window_steps'],
        initial_inside_fraction=values[0][1]['initial_inside_fraction'],
        max_newly_outside_particles=max(v['newly_outside_particles'] for _,v in values),
        current_inside_particles=values[-1][1]['current_inside_particles'],
        evidence_scope='no_native_bbox_outflow_during_tail_window_not_entire_trajectory')


def window_outflow(spec, history):
    """Observe outward crossings of the native container's local +Z top plane.

    A side/bottom bbox escape is NOT a pour. Intersect consecutive positions
    in the moving container frame with its top plane, retaining particle IDs.
    The top rectangle is the native bounding opening envelope, not an exact
    aperture mesh. Only use for explicitly reviewed open, local-Z bottles.
    """
    count = spec['window_steps'] + 1
    if history is None or len(history) < count:
        return False, dict(history_frames=len(history or []), required_frames=count)
    frames = history[-count:]
    # Reuse the original finite-geometry/count checks and remainder semantics.
    _, first = retained(spec, frames[0], frames[0])
    crossed = set()
    lateral = set()
    previous = None
    previous_inside = None
    bounds = None
    for frame in frames:
        retained(spec, frame, frames[0])
        vertices = np.asarray(frame['native_rigid_bbox_vertices'][spec['label_B']], float)
        low, high = vertices.min(0), vertices.max(0)
        if bounds is not None and not (np.array_equal(low, bounds[0]) and np.array_equal(high, bounds[1])):
            raise ValueError('Container local bounding geometry changed')
        bounds = low, high
        pose = frame['objects'][spec['label_B']]
        points = np.asarray(frame['fluids'][spec['label_A']]['positions'], float)
        local = (points - np.asarray(pose['position'])) @ rotation(pose['quaternion'])
        inside = np.all((local >= low) & (local <= high), axis=1)
        if previous is not None:
            for idx in np.flatnonzero(previous_inside & ~inside):
                delta = local[idx] - previous[idx]
                top = False
                if delta[2] > 0 and local[idx, 2] > high[2]:
                    alpha = (high[2] - previous[idx, 2]) / delta[2]
                    intersection = previous[idx] + alpha * delta
                    top = bool(0 <= alpha <= 1 and np.all(
                        (intersection[:2] >= low[:2]) & (intersection[:2] <= high[:2])))
                (crossed if top else lateral).add(int(idx))
        previous, previous_inside = local, inside
    return bool(crossed and first['initial_inside_fraction'] >= spec['min_initial_fraction']), dict(
        window_steps=spec['window_steps'], top_outflow_particles=len(crossed),
        side_or_bottom_outflow_particles=len(lateral),
        initial_inside_fraction=first['initial_inside_fraction'],
        evidence_scope='native_local_top_plane_outward_crossing_not_side_leak_or_exact_aperture_mesh')


def retained(spec, state, initial):
    masks=[]
    for frame in (initial,state):
        fluid=frame['fluids'][spec['label_A']]
        points=np.asarray(fluid['positions'],float)
        vertices=np.asarray(frame['native_rigid_bbox_vertices'][spec['label_B']],float)
        pose=frame['objects'][spec['label_B']]
        if (fluid.get('frame')!='env' or points.ndim!=2 or points.shape[1:]!=(3,)
                or len(points)!=fluid.get('count') or not len(points)
                or vertices.ndim!=2 or vertices.shape[1:]!=(3,) or len(vertices)<4
                or not np.isfinite(points).all() or not np.isfinite(vertices).all()):
            raise ValueError('Invalid native fluid/bounding geometry')
        local=(points-np.asarray(pose['position']))@rotation(pose['quaternion'])
        masks.append(np.all((local>=vertices.min(0))&(local<=vertices.max(0)),axis=1))
    before,now=masks
    if before.shape!=now.shape:
        raise ValueError('Native particle count changed; no identity-preserving measurement')
    total=len(before);inside=int(before.sum());escaped=int((before&~now).sum())
    fraction = (inside-escaped)/max(inside,1)
    # Absence preserves historical zero-loss definitions. New frozen cards
    # declare their tolerance; the same baseline and particle IDs are retained.
    minimum = spec.get('min_fraction', 1.)
    return bool(inside/total>=spec['min_initial_fraction'] and fraction>=minimum),dict(
        total_particles=total,initial_inside_particles=inside,initial_outside_particles=total-inside,
        initial_inside_fraction=inside/total,newly_outside_particles=escaped,
        newly_outside_fraction=escaped/max(inside,1),current_inside_particles=int(now.sum()),
        retained_initial_fraction=fraction, min_retained_fraction=minimum,
        evidence_scope='stable_particle_indices_native_bbox_not_exact_cavity')


def initial_baseline_failures(card, initial):
    """Unconditional retention baselines that no future action can repair.

    Shared by live admission and retrospective reporting. Do not assert an
    optional branch of an OR condition; only top-level requirements apply.
    """
    failures=[]
    for check in card.get('constraints', []):
        if check['kind']=='fluid_retained':
            valid, measured=retained(check, initial, initial)
            if not valid:failures.append(dict(condition=check, measured=measured))
    # These baselines explicitly refer to handoff even when the transfer goal
    # is in a later phase. Only unconditional top-level conditions are used;
    # do not turn an optional entity/OR branch into a new admission condition.
    checks = card.get('constraints', []) + [s for phase in card.get('phases', []) for s in phase]
    for check in checks:
        if check['kind'] == 'fluid_initial_contents':
            _, measured = contents_fraction(check, initial, initial)
            if measured['initial_inside_fraction'] < check['min_initial_fraction']:
                failures.append(dict(condition=check, measured=measured))
    return failures


def native_fraction(spec, state):
    """Observe the native NO residual/scatter-removal branch, never rejudge it."""
    if spec.get('kind')!='native' or spec.get('name')!='is_A_fluid_in_B':return {}
    args=spec.get('args',{})
    if args.get('ignore_scattered') is not False or args.get('label_C') is not None:return {}
    a,b=args.get('label_A'),args.get('label_B')
    if (a not in state.get('fluids',{}) or b not in state.get('objects',{})
            or b not in state.get('native_rigid_bbox_vertices',{})):return {}
    fluid=state['fluids'][a];points=np.asarray(fluid['positions'],float)
    vertices=np.asarray(state['native_rigid_bbox_vertices'][b],float)
    if (fluid.get('frame')!='env' or points.ndim!=2 or points.shape[1:]!=(3,)
            or not len(points) or len(points)!=fluid.get('count')
            or vertices.ndim!=2 or vertices.shape[1:]!=(3,) or len(vertices)<4
            or not np.isfinite(points).all() or not np.isfinite(vertices).all()):
        raise ValueError('Invalid native fluid-fraction observations')
    pose=state['objects'][b]
    local=(points-np.asarray(pose['position']))@rotation(pose['quaternion'])
    buffer=float(args.get('B_buffer',.005));bottom=float(args.get('B_z_threshold',0.))
    low=vertices.min(0)-buffer;high=vertices.max(0)+buffer
    mask=np.all((local>=low)&(local<=high),axis=1)&((local[:,2]-low[2])>=bottom)
    inside=int(mask.sum());fraction=inside/len(points)
    threshold=float(args.get('percentage_threshold',.5))
    return dict(fluid_total_particles=len(points),fluid_in_target_particles=inside,
        fluid_in_target_fraction=fraction,fluid_target_threshold_fraction=threshold,
        fluid_target_shortfall_fraction=max(0.,threshold-fraction))
