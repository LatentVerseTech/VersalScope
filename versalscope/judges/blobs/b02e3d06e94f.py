"""Private judge calibration: native command scale is NOT the physical limit.

ARX deliberately commands negative finger travel to squeeze at the zero stop.
Never modify those actions, policy observations, or simulator limits. Only map
judge targets into the actual joint range supplied by the native articulation.
"""
import math
from copy import deepcopy

VERSION='physical_joint_limits_v1'


def describe(command_scale,physical_limits,sign):
    lo,hi=map(float,command_scale);lower,upper=map(float,physical_limits)
    if not all(math.isfinite(v) for v in (lo,hi,lower,upper)) or not lo<hi or not lower<upper or sign not in (-1,1):
        raise ValueError('Finite ordered native command scale and physical joint limits required')
    bounds=[(q-lo)/(hi-lo) for q in (lower,upper)]
    if sign==-1:bounds=[1-v for v in bounds]
    bounds=sorted(bounds)
    if bounds[0]>1 or bounds[1]<0:raise ValueError('Command range does not overlap physical joint range')
    return dict(version=VERSION,native_command_scale=[lo,hi],physical_joint_limits=[lower,upper],
                attainable_open=bounds,sign=sign)


def target(command,contract):
    if contract.get('version')!=VERSION:raise ValueError('Unknown gripper measurement contract')
    lo,hi=contract['attainable_open']
    return min(max(float(command),lo),hi)


def upgrade_closing_cases(spec):
    """Create a NEW definition; do not relabel already frozen legacy results."""
    def closes(value):
        if isinstance(value,dict):
            return value.get('kind')=='gripper' and value.get('open')==0 or any(closes(v) for v in value.values())
        return isinstance(value,list) and any(closes(v) for v in value)
    result=deepcopy(spec);changed=[]
    for card in result['cases']:
        if closes(card) and card.get('gripper_measurement_contract')!=VERSION:
            card['gripper_measurement_contract']=VERSION;changed.append(card['id'])
    return result,changed
