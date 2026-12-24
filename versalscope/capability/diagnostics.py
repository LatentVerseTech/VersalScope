"""Judge-only behavioral diagnosis; never a policy observation or controller.

Cross-scoring observes prefixes of ONE trajectory. It does not replace running
each instruction, establish a model's internal intent, or prove held-out status.
"""
from collections import defaultdict
from copy import deepcopy
import math
import re
from itertools import combinations

from .instruction_behavior import VERSION as INSTRUCTION_FOLLOWING_VERSION

RELAXED_SUCCESS_VERSION = 'target_action_chain_v4_required_outcomes'
LEGACY_CLOTH_FOLLOWING_VERSION = 'target_action_chain_v3_cloth'
LEGACY_FOLLOWING_VERSIONS = (
    'target_action_chain_v1', 'target_action_chain_v2', LEGACY_CLOTH_FOLLOWING_VERSION,
    RELAXED_SUCCESS_VERSION)


def _required_outcomes_contract(card):
    """Keep the performed action and destination; omit final settling only.

    A placement must reach its named support while released in the SAME
    observation. Current support/release checks permit an unsettled landing,
    but cannot certify hovering, the wrong destination or an unfinished
    handover. Earlier phases and all constraints retain their full meaning.
    """
    support = {'object_supported_by', 'extension_table_supported', 'generalization_supported_by'}
    cloth = {'garment_local_rest', 'garment_patch_rest', 'garment_on_table'}

    def terminal(spec):
        if spec.get('instruction_role') == 'preserve_context':
            return deepcopy(spec)
        kind = spec['kind']
        if kind == 'object_settled':
            return None
        if kind in support:
            result = dict(deepcopy(spec), window_steps=0)
            # Both spellings read the same native pair-force measurement;
            # object_supported_by also supports a current observation.
            if kind == 'generalization_supported_by':
                result['kind'] = 'object_supported_by'
            return result
        if kind == 'no_bilateral_gripper_contact':
            return dict(deepcopy(spec), window_steps=0)
        if kind in cloth:
            return dict(deepcopy(spec), require_stable=False)
        if kind == 'all':
            children = [item for child in spec['conditions']
                        if (item := terminal(child)) is not None]
            return dict(deepcopy(spec), conditions=children) if children else None
        if kind == 'any':
            children = [terminal(child) for child in spec['conditions']]
            if all(child is None for child in children):
                return None
            # An optional settling-only alternative must not become TRUE or
            # disappear from a mixed OR and change its declared meaning.
            if any(child is None for child in children):
                return deepcopy(spec)
            return dict(deepcopy(spec), conditions=children)
        if kind in ('bind_entity', 'bound_entity'):
            return dict(deepcopy(spec), entities={
                key: terminal(child) or deepcopy(child)
                for key, child in spec['entities'].items()})
        if kind == 'initial_if':
            return dict(deepcopy(spec), **{
                branch: terminal(spec[branch]) or deepcopy(spec[branch])
                for branch in ('then', 'else')})
        # Negation, counts, selectors and non-placement action predicates are
        # not weakened by recursively removing one of their operands.
        return deepcopy(spec)

    follow = deepcopy({key: value for key, value in card.items() if key != 'diagnostics'})
    final = [item for spec in card['phases'][-1]
             if (item := terminal(spec)) is not None]
    # A task consisting solely of settling still needs its stated operation.
    follow['phases'][-1] = final or deepcopy(card['phases'][-1])
    follow['id'] = card['id'] + '-instruction-following'
    return follow


def instruction_contract(card):
    """Select the declared following contract without rewriting older versions."""
    version = card.get('diagnostics', {}).get('instruction_following', 'target_action_chain_v1')
    if version == INSTRUCTION_FOLLOWING_VERSION:
        raise ValueError('Observed behavior is not a relaxed task-success contract')
    if version == RELAXED_SUCCESS_VERSION:
        return _required_outcomes_contract(card)
    # Legacy versions below deliberately retain their historical semantics.
    # Liquid retention is a material outcome (possibly an explicit no-spill
    # requirement), not optional endpoint settling.
    finish = {'object_settled'}
    support = {'object_supported_by', 'extension_table_supported', 'generalization_supported_by'}
    from .behavior_contract import nodes

    def prune(spec, placement):
        # An existing assembly that the instruction says to preserve is not
        # the placed object's optional final settling. Keep its full stated
        # outcome in the following score as well as in the success verdict.
        # In a bridge/ramp task, support IS the requested relation, not an
        # optional final settling check. Keep explicitly authored relations.
        if spec.get('instruction_role') in ('preserve_context', 'required_relation'):
            return deepcopy(spec)
        kind = spec['kind']
        if (version == LEGACY_CLOTH_FOLLOWING_VERSION and kind in
                ('garment_local_rest', 'garment_patch_rest', 'garment_on_table')):
            # Keep the actual fold, material face, layer order and tabletop
            # relation. Only the endpoint's temporal settling is optional.
            return dict(deepcopy(spec), require_stable=False)
        if kind in finish or placement and kind in support | {'no_bilateral_gripper_contact'}:
            return None
        if kind == 'all':
            children = [x for s in spec['conditions'] if (x := prune(s, placement)) is not None]
            return dict(spec, conditions=children) if children else None
        if kind == 'any':
            children = [prune(s, placement) for s in spec['conditions']]
            # An OR consisting entirely of terminal checks is itself a
            # terminal check. Keep mixed ORs intact: removing just one branch
            # could discard an alternative action/target requirement. Preserve
            # v1 when explicitly reading an older contract.
            if version in ('target_action_chain_v2', LEGACY_CLOTH_FOLLOWING_VERSION) and all(x is None for x in children):
                return None
            # A removed branch must not make an OR unconditionally true.
            return deepcopy(spec) if any(x is None for x in children) else dict(spec, conditions=children)
        if kind in ('bind_entity', 'bound_entity'):
            return dict(spec, entities={k: prune(s, placement) or deepcopy(s)
                                        for k, s in spec['entities'].items()})
        if kind == 'initial_if':
            return dict(spec, **{k: prune(spec[k], placement) or deepcopy(spec[k])
                                for k in ('then', 'else')})
        # NOT, selectors and other predicates retain their original meaning.
        return deepcopy(spec)

    follow = deepcopy({k: v for k, v in card.items() if k != 'diagnostics'})
    phases = []
    for phase in card['phases']:
        placement = any(s.get('kind') in support for s in nodes(phase))
        stripped = [x for s in phase if (x := prune(s, placement)) is not None]
        phases.append(stripped or deepcopy(phase))
    follow.update(id=card['id']+'-instruction-following', phases=phases)
    return follow


def comparison_groups(cards):
    by_id = {c['id']: c for c in cards}
    groups = defaultdict(set)
    for c in cards:
        if c.get('pair') and c.get('pair_kind') != 'standard_random':
            groups[c['layer'], c['pair_kind'], c['pair']].add(c['id'])
        if c.get('equivalence') in by_id:
            groups[c['layer'], 'paraphrase', c['id']].update((c['id'], c['equivalence']))
        # Same signed motion, changing only which arm is instructed to move.
        compiled_metric = (c.get('source_definition_id') and c.get('skill') in
                           ('direction_and_arm', 'orientation_and_arm'))
        if c.get('family') in ('metric_translation', 'metric_rotation') or compiled_metric:
            # A text compiler can rename both the display family and case ID.
            # Use its explicit original motion identity, not a v2 name guess.
            identifier = c.get('source_definition_id', c['id'])
            match = re.fullmatch(r'(move|rotate)-(left|right)-([xyz])-(positive|negative)', identifier)
            if match is None:
                raise ValueError('Metric comparison requires its declared source motion identity')
            verb, side, axis, sign = match.groups()
            track = c.get('instruction_track')
            group = f'arm-{verb}-{axis}-{sign}' + (f'-{track}' if track else '')
            groups[c['layer'], 'counterfactual', group].add(c['id'])
    return {key: sorted(ids) for key, ids in sorted(groups.items()) if len(ids) > 1}


def attach(cards):
    """Compile fixed contracts, not model-dependent candidate selection."""
    from .contact_probe import reporting_enabled, observation_contract
    by_id = {c['id']: c for c in cards}
    alternatives = defaultdict(set)
    for (_, kind, _), ids in comparison_groups(cards).items():
        members = [by_id[i] for i in ids]
        if len({reporting_enabled({k:v for k,v in c.items() if k != 'diagnostics'}) for c in members}) != 1:
            raise ValueError('Instruction comparison changes non-language contract: native contact reporting')
        for key in ('task', 'initialization', 'control_steps', 'hold_steps', 'min_steps', 'completion_min_steps'):
            if any(c.get(key) != members[0].get(key) for c in members):
                raise ValueError('Instruction comparison changes non-language contract: ' + key)
        if kind == 'counterfactual':
            for i in ids:
                alternatives[i].update(set(ids) - {i})
    # Equivalent wording must expose the same wrong-goal diagnostics. It is
    # not itself an alternative goal, and never contributes copied model scores.
    for c in cards:
        source = c.get('equivalence')
        if source in by_id:
            if by_id[source].get('equivalence'):
                raise ValueError('Chained equivalent-instruction diagnostics are not supported')
            alternatives[c['id']].update(alternatives[source])
    # Snapshot before adding diagnostics: never recursively embed observers.
    originals = {key: deepcopy({k: v for k, v in c.items() if k != 'diagnostics'})
                 for key, c in by_id.items()}
    for c in cards:
        if c.get('score_scope') == 'custom_subtask':
            c['diagnostics'] = dict(version=1,
                alternatives=[originals[i] for i in sorted(alternatives[c['id']])],
                instruction_following=INSTRUCTION_FOLLOWING_VERSION)
            # Use the same direct controls as the matched semantic report.
            # Initial geometry resolves equivalence once in the judge only.
            if c.get('skill') in ('spatial_selection', 'spatial_paraphrase', 'conditional_selection'):
                c['diagnostics']['direct_instruction_controls'] = [
                    dict(control=originals[d['id']], alternatives=[originals[i] for i in sorted(alternatives[d['id']])])
                    for d in cards if d.get('skill') == 'color_selection' and d['task'] == c['task']
                    and d.get('instruction_track') == c.get('instruction_track')]
    for ids in comparison_groups(cards).values():
        signatures=[observation_contract(by_id[i]) for i in ids]
        if any(s != signatures[0] for s in signatures):
            raise ValueError('Instruction comparison changes non-language contract: native contact probe labels')


def leaves(spec, evidence, passed, path):
    """Preserve the actual evaluated branch and the native predicate's units."""
    if spec['kind'] in ('bind_entity', 'bound_entity'):
        eligible = set(evidence['eligible_entities'])
        for entity, value, ok in zip(evidence['entities'], evidence['children'], evidence['child_passed']):
            if entity in eligible:
                yield from leaves(spec['entities'][entity], value, ok, f'{path}/entity-{entity}')
    elif spec['kind'] in ('all', 'any', 'not', 'count'):
        for i, (child, value, ok) in enumerate(zip(spec['conditions'], evidence['children'], evidence['child_passed'])):
            yield from leaves(child, value, ok, f'{path}/{i}')
    elif spec['kind'] == 'initial_if':
        branch = evidence['branch']
        yield from leaves(spec[branch], evidence['evidence'], passed, f'{path}/{branch}')
    else:
        yield path, spec, evidence, bool(passed)


def scalars(spec, evidence, state=None, initial=None):
    """No unit-mixing, normalized scores or guessed grasp poses."""
    out = {k: float(v) for k, v in evidence.items()
           if type(v) in (int, float) and math.isfinite(v)}
    if state is not None:
        from .joint_measurements import scalars as joint_scalars
        out.update(joint_scalars(spec, state))
        from .garment_measurements import scalars as garment_scalars
        out.update(garment_scalars(spec, state))
        from .rigid_measurements import scalars as rigid_scalars
        out.update(rigid_scalars(spec, state))
        from .fluid_measurements import native_fraction
        out.update(native_fraction(spec, state))
    for key in ('delta_m', 'min_finger_contact_force_n'):
        if key in evidence:
            for i, value in enumerate(evidence[key]):
                if not math.isfinite(value):
                    raise ValueError('Nonfinite diagnostic measurement')
                out[f'{key}[{i}]'] = float(value)
    if spec['kind'] in ('object_motion', 'object_relative'):
        delta = evidence['delta_m']
        out['distance_to_allowed_box_m'] = math.sqrt(sum(
            max(lo - value, 0, value - hi)**2
            for value, lo, hi in zip(delta, spec['min_m'], spec['max_m'])))
    if spec['kind'] == 'native' and state is not None:
        args = spec.get('args', {})
        objects = state.get('objects', {})
        label = args.get('label')
        if spec['name'] == 'is_axis_up' and isinstance(label, str) and label in objects:
            # Same raw quaternion/axis convention and angle helper as Func_Parser.
            # This observes orientation; it does not evaluate a different goal.
            import numpy as np
            from utils.transformer import quat_to_mat, cal_two_axis_angle
            axis = quat_to_mat(objects[label]['quaternion']) @ np.asarray(args['axis'], dtype=float)
            degrees = float(cal_two_axis_angle(axis, np.asarray([0., 0., 1.])))
            threshold = float(args.get('threshold', 15))
            if not math.isfinite(degrees) or not math.isfinite(threshold):
                raise ValueError('Nonfinite native axis diagnostic')
            out.update(axis_to_world_up_angle_deg=degrees, axis_up_threshold_deg=threshold,
                       axis_up_margin_deg=threshold-degrees)
        if isinstance(label, str) and label in objects and label in initial.get('objects', {}):
            out['object_z_displacement_m'] = objects[label]['position'][2] - initial['objects'][label]['position'][2]
        a, b = args.get('label_A'), args.get('label_B')
        if isinstance(a, str) and isinstance(b, str) and a in objects and b in objects:
            delta = [x-y for x, y in zip(objects[a]['position'], objects[b]['position'])]
            out['object_origins_xy_distance_m'] = math.hypot(*delta[:2])
            out['object_origins_z_offset_m'] = delta[2]
    return out


class Observer:
    def __init__(self, card, initial, predicate, preparation_history=None, preparation_initial=None):
        from .engine import TrialScorer, condition
        from .behavior_contract import InvalidHandoff
        self.components = {}
        self.alternatives = {}
        self.ineligible = {}
        self.initial_goal_checks = {}
        self.initial = deepcopy(initial)
        self.following = None
        self.behavior = None
        self.following_version = card['diagnostics'].get('instruction_following')
        if card['diagnostics'].get('version') != 1:
            raise ValueError('Unknown diagnosis protocol')
        candidates = {c['id']: c for c in card['diagnostics']['alternatives']}
        controls = card['diagnostics'].get('direct_instruction_controls')
        if controls is not None:
            from .controlled_comparison import contract
            expected = contract(card, initial)
            matched = [c for c in controls if contract(c['control'], initial) == expected]
            if len(matched) == 1:
                candidates.update((c['id'], c) for c in matched[0]['alternatives'])
            else:
                self.ineligible['direct_instruction_control'] = 'not_exactly_one_equivalent_control'
        # The assigned and counterfactual contracts see the SAME real handoff
        # window. A single frame cannot establish a temporal settling goal.
        # This history is admission evidence only, never policy credit.
        history = preparation_history if preparation_history is not None else [initial]
        if self.following_version == INSTRUCTION_FOLLOWING_VERSION:
            from .instruction_behavior import Observer as BehaviorObserver
            self.behavior = BehaviorObserver(card, initial, condition)
            initial_specs = (card['handoff_contract']['required'] if card.get('handoff_contract')
                             else card['phases'][0])
            try:
                measured = [condition(s, initial, preparation_initial if preparation_initial is not None
                    and s.get('kind')=='extension_clear_of_initial_support' else initial,
                    predicate, history)[1] for s in initial_specs]
                self.behavior.initial_observed = self.behavior.load_observations(initial_specs, measured)
            except (KeyError, ValueError, TypeError) as exc:
                self.behavior.missing.add(str(exc))
        elif self.following_version in LEGACY_FOLLOWING_VERSIONS:
            self.following = TrialScorer(instruction_contract(card), initial, predicate,
                                        preparation_history=history,
                                        **({'preparation_initial': preparation_initial}
                                           if preparation_initial is not None else {}))
        for other in candidates.values():
            other = deepcopy(other)
            # The budget migration already changes this diagnostic's control
            # horizon. Its old "observe through the end" value must follow
            # that horizon, not exceed the available episode length.
            if other.get('completion_min_steps', 1) > other['control_steps']:
                other['completion_min_steps'] = other['control_steps']
            checks = [condition(c, initial, initial, predicate, history) for c in other['phases'][0]]
            self.initial_goal_checks[other['id']] = dict(history_frames=len(history),
                child_passed=[bool(ok) for ok, _ in checks], measured=[e for _, e in checks])
            if all(ok for ok, _ in checks):
                self.ineligible[other['id']] = 'first_phase_already_satisfied_at_start'
                continue
            try:
                self.alternatives[other['id']] = TrialScorer(other, initial, predicate,
                                                            preparation_history=history,
                                                            **({'preparation_initial': preparation_initial}
                                                               if preparation_initial is not None else {}))
            except InvalidHandoff as error:
                # A counterfactual may require a different start. It is then
                # inapplicable to THIS rollout, not a failure of the assigned
                # task. The primary scorer still enforces its own handoff.
                self.ineligible[other['id']] = 'handoff_requirements_not_met'
                self.initial_goal_checks[other['id']]['handoff_error'] = str(error)

    def observe(self, step, state, predicate, phase, phase_specs, checks, constraint_specs, constraints):
        if self.behavior is not None:
            try:
                self.behavior.update(step, state, dict(stages_completed=phase,
                    phase_completion_steps=[], measured_checks=[e for _,e in checks]))
            except (KeyError, ValueError, TypeError) as exc:
                # Diagnosis failure must not terminate a valid original task
                # or change its success. Report the missing evidence instead.
                self.behavior.missing.add(str(exc))
        for role, specs, values in (('goal', phase_specs, checks), ('constraint', constraint_specs, constraints)):
            for i, (spec, (passed, evidence)) in enumerate(zip(specs, values)):
                for path, leaf, value, ok in leaves(spec, evidence, passed, f'phase/{phase}/{role}/{i}'):
                    component = self.components.setdefault(path, dict(path=path, role=role, phase=phase,
                        condition=deepcopy(leaf), observations=0, passed_steps=0, first_pass_step=None,
                        root_condition=deepcopy(spec), root_passed_steps=0, root_final_passed=None,
                        last_pass_step=None, final_passed=None, measurements={}))
                    component['observations'] += 1
                    component['passed_steps'] += int(ok)
                    component['root_passed_steps'] += int(bool(passed))
                    component['root_final_passed'] = bool(passed)
                    component['final_passed'] = ok
                    if ok:
                        if component['first_pass_step'] is None:
                            component['first_pass_step'] = step
                        component['last_pass_step'] = step
                    for key, number in scalars(leaf, value, state, self.initial).items():
                        series = component['measurements'].setdefault(key, dict(min=number, max=number, final=number))
                        series.update(min=min(series['min'], number), max=max(series['max'], number), final=number)
        for scorer in self.alternatives.values():
            if not scorer.done:
                scorer.update(step, state, predicate)
        if self.following is not None and not self.following.done:
            self.following.update(step, state, predicate)

    def result(self, verdict):
        alternatives = {name: {k: (scorer.result or {}).get(k) for k in (
            'success', 'goal_achieved', 'constraints_satisfied', 'stages_completed', 'stages_total',
            'control_steps', 'phase_completion_steps')}
            for name, scorer in self.alternatives.items()}
        witnessed = sorted(k for k, v in alternatives.items() if v['success'] is True)
        if verdict['success']:
            label = 'assigned_success'
        elif verdict['goal_achieved']:
            label = 'assigned_goal_with_constraint_failure'
        elif witnessed:
            label = 'alternative_goal_prefix_observed'
        else:
            label = 'unresolved_execution_or_interpretation'
        following = None
        if self.behavior is not None:
            following = self.behavior.result(verdict)
        elif self.following is not None:
            observed = self.following.result or {}
            followed = bool(verdict['success'] or
                            observed.get('success') is True and verdict['constraints_satisfied'])
            following = dict(version=self.following_version, score=100 if followed else 0,
                followed=followed, operation_steps=observed.get('phase_completion_steps', []),
                stages_completed=observed.get('stages_completed', 0),
                stages_total=observed.get('stages_total', len(self.following.phases)),
                scope='legacy_relaxed_terminal_success_not_independent_instruction_following',
                deprecated_for_instruction_following=True)
        return dict(version=1, scope='judge_only_observed_behavior_not_internal_intent',
                    instruction_following=following,
                    diagnosis=label, alternative_goal_prefixes=witnessed,
                    causal_attribution='not_identified_from_behavior_alone',
                    alternatives=alternatives, ineligible_alternatives=self.ineligible,
                    alternative_initial_goal_checks=self.initial_goal_checks,
                    components=list(self.components.values()),
                    phase_completion_steps=verdict['phase_completion_steps'],
                    cross_score_scope='prefix_until_assigned_trial_terminates_not_a_new_rollout')


def initial_spread(rows):
    """Pairwise measured reset differences; NOT pixel identity or an OOD test."""
    from .engine import angle
    states = [r.get('_diagnostic_initial') for r in rows]
    if not states or any(s is None for s in states):
        return dict(status='missing_measured_initial_state')
    dp = dq = opening = 0.
    for a, b in combinations(states, 2):
        for kind in ('arms', 'objects'):
            if set(a.get(kind, {})) != set(b.get(kind, {})):
                return dict(status='different_observed_entities')
            for name, left in a.get(kind, {}).items():
                right = b[kind][name]
                distance = math.sqrt(sum((x-y)**2 for x,y in zip(left['position'], right['position'])))
                dp = max(dp, distance)
                dq = max(dq, angle(left['quaternion'], right['quaternion']))
                if kind == 'arms':
                    opening = max(opening, abs(left['open']-right['open']))
    return dict(status='measured_geometry_not_pixel_identity', max_position_difference_m=dp,
                max_rotation_difference_deg=dq, max_opening_difference=opening)


def episode_evidence(row):
    """Observed stage/constraint facts, deliberately not a causal classifier.

    Root pass counts preserve NOT/ANY semantics. A false negated leaf is not
    a violated constraint. Missing observations never become zero errors.
    """
    result = {k: row.get(k) for k in ('case','model','task','seed','layout','status',
        'success','goal_achieved','constraints_satisfied','stages_completed','stages_total',
        'control_steps','terminal_reason')}
    diagnostic = row.get('diagnostics') or {}
    result.update(available=row.get('status')=='complete' and diagnostic.get('version')==1,
        causal_attribution='not_identified_from_behavior_alone',
        phases=[],violated_constraints=[],alternative_goal_prefixes=[])
    if not result['available']:
        result['evidence_status']='invalid_or_missing_observation_not_model_failure'
        return result
    stages = {}
    constraints = {}
    for item in diagnostic['components']:
        node = {k:deepcopy(item.get(k)) for k in ('path','condition','root_condition',
            'first_pass_step','last_pass_step','passed_steps','observations','final_passed','measurements',
            'root_passed_steps','root_final_passed')}
        if item['role']=='goal':
            stages.setdefault(item['phase'],[]).append(node)
        elif item['role']=='constraint' and item['root_passed_steps']<item['observations']:
            # Several leaves may describe the same violated root condition.
            root_path='/'.join(item['path'].split('/')[:4])
            value=constraints.setdefault(root_path,dict(phase=item['phase']+1,
                condition=deepcopy(item['root_condition']),
                violated_observations=item['observations']-item['root_passed_steps'],
                observations=item['observations'],components=[]))
            value['components'].append(node)
    completed=diagnostic.get('phase_completion_steps',[])
    total=row.get('stages_total') or 0
    result['phases']=[dict(phase=i+1,observed=i in stages,
        completed_at_step=completed[i] if i<len(completed) else None,
        goals=stages.get(i,[])) for i in range(total)]
    result['violated_constraints']=list(constraints.values())
    result['alternative_goal_prefixes']=diagnostic.get('alternative_goal_prefixes',[])
    result['evidence_status']='measured_behavior_not_internal_intent'
    return result


def tables(rows, models):
    """Aligned diagnostics, with unsupported and absent observations explicit."""
    output, measurements = [], []
    layers = sorted({r['layer'] for r in rows})
    for layer in layers:
        subsets = {m: {(r['case'], r['seed'], r['layout']): r for r in rows
                       if r['model'] == m and r['layer'] == layer and r['status'] == 'complete'} for m in models}
        common = set.intersection(*(set(v) for v in subsets.values())) if models else set()
        diagnosed = {i for i in common if all(subsets[m][i].get('diagnostics', {}).get('version') == 1 for m in models)}
        for m in models:
            counts = defaultdict(int)
            for identity in sorted(diagnosed):
                r = subsets[m][identity]
                d = r['diagnostics']
                counts[d['diagnosis']] += 1
                for c in d['components']:
                    for key, series in c['measurements'].items():
                        measurements.append(dict(model=m, layer=layer, case=r['case'], seed=r['seed'], layout=r['layout'],
                            component=c['path'], role=c['role'], condition=c['condition'], measurement=key,
                            root_condition=c['root_condition'], root_passed_steps=c['root_passed_steps'],
                            observations=c['observations'], passed_steps=c['passed_steps'],
                            first_pass_step=c['first_pass_step'], final_passed=c['final_passed'], **series))
            output.append(dict(layer=layer, model=m, common_completed=len(common),
                               diagnosed=len(diagnosed), unknown_or_legacy=len(common)-len(diagnosed),
                               counts=dict(counts), internal_understanding_claim=False))
    return dict(diagnoses=output, measurements=measurements)
