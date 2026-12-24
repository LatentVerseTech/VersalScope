"""Matched direct-vs-semantic instruction analysis, using existing trials only.

Initial scene truth is used OFFLINE to match equivalent judge goals, never to
produce policy instructions. This is association, not access to internal intent.
"""
from collections import Counter
import json

from .diagnostics import initial_spread
from .engine import condition
from .contact_probe import observation_contract


def resolve(spec, initial):
    kind = spec['kind']
    if kind == 'initial_rank':
        return bool(condition(spec, initial, initial, None)[0])
    if kind == 'initial_if':
        branch = 'then' if resolve(spec['test'], initial) else 'else'
        return resolve(spec[branch], initial)
    if kind in ('all', 'any'):
        children = [resolve(c, initial) for c in spec['conditions']]
        decisive = False if kind == 'all' else True
        neutral = not decisive
        if any(c is decisive for c in children):
            return decisive
        children = [c for c in children if c is not neutral]
        if not children:
            return neutral
        if len(children) == 1:
            return children[0]
        return dict(kind=kind, conditions=children)
    if kind == 'not':
        child = resolve(spec['conditions'][0], initial)
        return not child if type(child) is bool else dict(kind='not', conditions=[child])
    return spec


def conjunction(specs, initial):
    def flatten(spec):
        value = resolve(spec, initial)
        if value is True:
            return []
        if isinstance(value, dict) and value['kind'] == 'all':
            return [x for c in value['conditions'] for x in flatten(c)]
        return [json.dumps(value, sort_keys=True, separators=(',', ':'))]
    return frozenset(x for spec in specs for x in flatten(spec))


def contract(card, initial):
    # This semantic/goal contract also serves shadow judging on ONE trace.
    # Observation equality is required separately in build for TWO real runs.
    if not initial or not card.get('phases'):
        return None
    constraints = card.get('constraints', []) + [dict(kind='not', conditions=[c]) for c in card.get('forbidden', [])]
    global_checks = conjunction(constraints, initial)
    # Requiring a global constraint also at the terminal goal is redundant.
    goals = tuple(conjunction(phase, initial) - global_checks for phase in card['phases'])
    phase_checks = tuple(conjunction(p, initial) for p in card.get('phase_constraints', [[] for _ in goals]))
    timing = tuple(card.get(k, default) for k, default in [
        ('control_steps',None),('hold_steps',3),('min_steps',1),
        ('completion_min_steps',1),('allow_initial_goal',False)])
    # These switches affect physics / the meaning of measured opening. Equal
    # predicates alone do not make different execution contracts comparable.
    execution = (card.get('score_scope'), card.get('rigid_body_contract','strict'),
                 card.get('gripper_measurement_contract'))
    return card['task'], card['initialization'], execution, timing, goals, global_checks, phase_checks


def build(rows, cards, models):
    by_id = {c['id']: c for c in cards}
    index = {(r['model'],r['case'],r['seed'],r['layout']):r for r in rows}
    challenges = [c for c in cards if c.get('equivalence') in by_id or c.get('skill') in (
        'spatial_selection', 'spatial_paraphrase', 'conditional_selection')]
    output = []
    for challenge in challenges:
        candidates = [by_id[challenge['equivalence']]] if challenge.get('equivalence') in by_id else [
            c for c in cards if c.get('skill')=='color_selection' and c['task']==challenge['task']
            and c.get('phases')]
        identities = sorted({(r['seed'], r['layout']) for r in rows if r['case']==challenge['id']})
        matched = []
        reasons = Counter()
        for seed, layout in identities:
            chosen = {}
            reason = None
            for model in models:
                tested = index.get((model, challenge['id'], seed, layout))
                if not tested or tested['status'] != 'complete':
                    reason = 'challenge_incomplete'; break
                if not tested.get('_diagnostic_initial'):
                    reason = 'initial_measurement_missing'; break
                try:
                    expected = contract(challenge, tested['_diagnostic_initial'])
                    equivalent = [c for c in candidates if contract(c, tested['_diagnostic_initial']) == expected]
                except (ValueError, KeyError):
                    reason = 'initial_semantics_unresolved'; break
                if len(equivalent) != 1:
                    reason = 'not_exactly_one_equivalent_control'; break
                if observation_contract(equivalent[0]) != observation_contract(challenge):
                    reason = 'observation_contract_mismatch'; break
                control = index.get((model, equivalent[0]['id'], seed, layout))
                if not control or control['status'] != 'complete':
                    reason = 'direct_control_incomplete'; break
                if not control.get('_diagnostic_initial'):
                    reason = 'initial_measurement_missing'; break
                try:
                    if contract(equivalent[0], control['_diagnostic_initial']) != expected:
                        reason = 'control_contract_mismatch'; break
                except (ValueError, KeyError):
                    reason = 'control_initial_semantics_unresolved'; break
                chosen[model] = tested, control
            if not reason and len({control['case'] for _, control in chosen.values()}) != 1:
                reason = 'models_resolve_different_targets'
            if reason:
                reasons[reason] += 1
            else:
                matched.append((seed, layout, chosen))
        for model in models:
            cells = Counter()
            evidence = []
            for seed, layout, chosen in matched:
                tested, control = chosen[model]
                key = ('both_success' if tested['success'] and control['success'] else
                       'direct_success_challenge_failure' if control['success'] else
                       'direct_failure_challenge_success' if tested['success'] else 'both_failure_unresolved')
                cells[key] += 1
                evidence.append(dict(seed=seed, layout=layout, direct_case=control['case'], outcome=key,
                                     initial_geometry=initial_spread([tested,control])))
            n = cells['both_success'] + cells['direct_success_challenge_failure']
            output.append(dict(layer=challenge['layer'], challenge=challenge['id'], model=model,
                control_kind='original_wording' if challenge.get('equivalence') in by_id else 'explicit_object_identity',
                planned=len(identities), common_completed=len(matched), unmatched_reasons=dict(reasons),
                cells=dict(cells), direct_success_n=n,
                challenge_success_given_direct_success=cells['both_success']/n if n else None,
                direct_success_challenge_failure_rate=cells['direct_success_challenge_failure']/n if n else None,
                evidence=evidence, interpretation='instruction_form_association_not_proof_of_internal_understanding'))
    return output
