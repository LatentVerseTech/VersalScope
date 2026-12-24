"""Opt-in support-force verdict for NEW cards, on the frozen v4 observer.

Old condition kinds delegate unchanged. The native pair-force probe already
exists in v4; new cards request it in judge_only_measurements, never policy obs.
"""
from importlib import import_module
import math
import sys

KIND = 'generalization_supported_by'


def module(name):
    package = (__package__ if __package__ == 'capability' or __package__.endswith('.capability')
               else 'versalscope.capability')
    return import_module(package+'.'+name)


def validate(spec):
    if (any(not isinstance(spec.get(k), str) or not spec[k] for k in ('label','reference'))
            or spec['label']==spec['reference']):
        raise ValueError('Support must name two different rigid bodies')
    if type(spec.get('window_steps')) is not int or not 3<=spec['window_steps']<=128:
        raise ValueError('Explicit bounded support observation window required')
    force=spec.get('min_upward_force_n')
    if type(force) not in (int,float) or not math.isfinite(force) or force<=0:
        raise ValueError('Positive finite support force threshold required')


def supported(spec, history):
    validate(spec)
    count=spec['window_steps']+1
    if history is None or len(history)<count:
        return False,dict(reason='insufficient_support_history',required_frames=count)
    key=spec['reference']+'>'+spec['label'];forces=[]
    for state in history[-count:]:
        probe=state.get('tool_contacts',{})
        if probe.get('version')!=2 or key not in probe.get('pairs',{}):
            raise ValueError('Missing native support measurements; not a model failure')
        value=probe['pairs'][key]['last_force_n']
        if len(value)!=3 or not all(math.isfinite(v) for v in value):
            raise ValueError('Nonfinite native support force')
        forces.append(value[2])
    fraction=sum(v>=spec['min_upward_force_n'] for v in forces)/count
    return fraction>=.5,dict(upward_contact_fraction=fraction,
        mean_upward_force_n=sum(forces)/count,
        evidence_scope='native_force_on_target_from_named_support_not_xy_overlap')


def install():
    engine=module('engine');temporal=module('temporal')
    if getattr(engine,'_generalization_support_installed',False):return
    old_condition,old_validate=engine.condition,engine.validate_condition
    old_window=temporal.required_window
    def condition(spec,state,initial,predicate=None,history=None,bindings=None):
        if spec.get('kind')==KIND:return supported(spec,history)
        return old_condition(spec,state,initial,predicate,history,bindings)
    def validator(spec):
        if spec.get('kind')==KIND:return validate(spec)
        return old_validate(spec)
    def window(value):
        # The original function already recurses through its module-global
        # required_window, now this wrapper. Do not traverse each child twice.
        result=old_window(value)
        if isinstance(value,dict) and value.get('kind')==KIND:
            result=max(result,value['window_steps'])
        return result
    engine.condition=condition;engine.validate_condition=validator
    temporal.required_window=window
    for name in ('catalog','runtime'):
        consumer=sys.modules.get(engine.__package__+'.'+name)
        if consumer is not None:
            if hasattr(consumer,'condition'):consumer.condition=condition
            if hasattr(consumer,'validate_condition'):consumer.validate_condition=validator
            if hasattr(consumer,'required_window'):consumer.required_window=window
    engine._generalization_support_installed=True
