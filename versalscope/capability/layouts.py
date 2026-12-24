"""Fixed scene identities, shared by planning, execution and qualification."""
from pathlib import Path
from copy import deepcopy
import json
import re
import shutil


def selected(spec, task, seed):
    return list(spec.get("layout_overrides", {}).get(str(seed), {}).get(task, spec["layout_ids"]))


def for_case(spec, card, seed):
    """The same per-card selection for planning and display; not the fallback alone."""
    return list(card.get('layout_ids_by_seed', {}).get(str(seed),
                selected(spec, card['task'], seed)))


def resolve(card, seed, layout):
    """Resolve authored layout nouns/geometry BEFORE sending a job to the sim.

    A variant is a complete ordinary card, not a runtime prompt substitution.
    Policy input, preparation, contact observers and judge thus see the same
    binding. The original card remains the definition for its original layouts.
    """
    value=deepcopy(card.get('layout_variants',{}).get(f'{seed}:{layout}',card))
    value.pop('layout_variants',None)
    value['layout_ids_by_seed']={str(seed):[layout]}
    return value


def bind_jobs(jobs):
    """Split only variant-bearing jobs; all runtime consumers receive flat cards."""
    result=[]
    for job in jobs:
        if not job['case'].get('layout_variants'):
            result.append(job)
            continue
        for layout in job['layouts']:
            item=deepcopy(job)
            item.update(id=f"{job['id']}--l{layout}",layouts=[layout],
                        case=resolve(job['case'],job['seed'],layout))
            result.append(item)
    return result


def same_contract_candidates(project, task, seed, original, captions, *, cache=None):
    """Native layouts retaining the authored nouns and visible ordering.

    No outcome or model score is consulted. This intentionally does not transfer
    demonstrations or change labels. Asset-changing layouts need a newly bound
    instruction/judge, rather than blindly reusing the layout-11 contract.
    """
    cache={} if cache is None else cache
    key=(task, seed)
    if key not in cache:
        directory=Path(project)/'Assets/Eval_Layout/RoboDojo/arx_x5'/str(seed)
        paths=sorted((p for p in directory.glob(task+'_*.json')
                      if p.stem.removeprefix(task+'_').isdigit()),
                     key=lambda p:int(p.stem.rsplit('_',1)[1]))
        cache[key]=[(i,p,json.loads(p.read_text())) for i,p in enumerate(paths)]
    layouts=cache[key]
    source=next(scene for i,_,scene in layouts if i==original)

    def objects(scene):
        return {o['label']:(kind,o) for kind in ('Rigid','Geometry','Articulation','Garment','Fluid')
                for group in scene.get(kind,{}).values() if isinstance(group,list)
                for o in group if o.get('label')}

    def signature(scene):
        return {label:(kind,{k:o.get(k) for k in
                    ('category','category_idx','scale','physics','visual','qpos')})
                for label,(kind,o) in objects(scene).items()}

    # Spatial selection words can name a different object even when all assets
    # are identical. Preserve ordering for these unchanged captions. Ignore
    # hand/arm references: those are robot sides, not object-order selectors.
    text=re.sub(r'\b(left|right)[ -](hand|arm|gripper)\b','', ' '.join(captions).lower())
    axes=[]
    if re.search(r'\b(left|right|leftmost|rightmost|middle|between|center|centre)\b',text):axes.append(0)
    if re.search(r'\b(front|behind|back|nearest|closest|farthest|furthest)\b',text):axes.append(1)

    def order(scene):
        oo=objects(scene)
        return tuple(tuple(sorted(oo,key=lambda name:(oo[name][1]['default_pos'][axis],name)))
                     for axis in axes)

    def poses(scene):
        return {name:(o.get('default_pos'),o.get('default_ori'))
                for name,(_,o) in objects(scene).items()}

    shape, ordering, original_poses=signature(source), order(source), poses(source)
    preferred={original:0,19:1,27:2,11:3}
    eligible=[];seen=[]
    for i,p,scene in sorted(layouts,key=lambda row:(preferred.get(row[0],4),row[0])):
        position=poses(scene)
        if signature(scene)!=shape or order(scene)!=ordering or position in seen:
            continue
        if i!=original and position==original_poses:
            continue
        seen.append(position);eligible.append((i,p))
    return eligible


def expand_same_contract_starts(records, project, count=3):
    """Portable resets/scene-relative recipes only, never a recorded trajectory."""
    from .synthetic_start import NATIVE_INTERMEDIATE_RECIPES
    groups={};cache={};captions={}
    for row in records:
        card=row['card']
        groups.setdefault((card['task'],card['instruction_pair_id']),[]).append(card)
        if card['initialization']['kind'] in ('native_reset','synthesized'):
            for layout in card['layout_ids_by_seed']['0']:
                captions.setdefault((card['task'],layout),[]).append(card['caption'])
    for cards in groups.values():
        card=cards[0]
        ids=card['layout_ids_by_seed']['0']
        init=card['initialization']
        portable=(init['kind']=='native_reset' or
                  (init['kind']=='synthesized' and init.get('recipe') in NATIVE_INTERMEDIATE_RECIPES))
        if (len(ids)>=count or not portable
                or card['initialization'].get('scene_fixture')
                or card['id'].startswith('scene-synthesis-')):
            continue
        candidates=same_contract_candidates(project,card['task'],0,ids[0],
            captions[card['task'],ids[0]],cache=cache)
        extra=[i for i,_ in candidates if i not in ids]
        if len(ids)+len(extra)<count:
            continue
        chosen=ids+extra[:count-len(ids)]
        for item in cards:
            item['layout_ids_by_seed']={'0':list(chosen)}


def validate(spec):
    names = {t["task"] for t in spec["tasks"]}
    for seed, tasks in spec.get("layout_overrides", {}).items():
        if seed not in {str(s) for s in spec["seeds"]} or not isinstance(tasks, dict):
            raise ValueError("Layout overrides require a declared seed and task mapping")
        for task, ids in tasks.items():
            if (task not in names or not isinstance(ids, list) or not ids
                    or any(type(x) is not int or x < 0 for x in ids) or len(ids) != len(set(ids))):
                raise ValueError("Invalid fixed task layout override")


def sources(project, task, seed, ids):
    directory = Path(project) / "Assets/Eval_Layout/RoboDojo/arx_x5" / str(seed)
    files = sorted((p for p in directory.glob(task+"_*.json")
                    if p.stem.removeprefix(task+"_").isdigit()),
                   key=lambda p:int(p.stem.rsplit("_", 1)[1]))
    # Match SeedManager: layout identity is the index in numerically sorted files.
    if any(i >= len(files) or i < 0 for i in ids):
        raise ValueError(f"Unavailable native layout: {task}/seed{seed}, ids={ids}, count={len(files)}")
    return [(i, files[i]) for i in ids]


def freeze(project, root, jobs):
    result = {}; resolved = {}; copied = set()
    for job in jobs:
        files = []
        key=(job["task"],job["seed"],tuple(job["layouts"]))
        if key not in resolved:
            resolved[key]=sources(project,*key)
        for identity, source in resolved[key]:
            target = Path(root) / "scene_inputs" / str(job["seed"]) / job["task"] / f"layout_{identity}.json"
            if target not in copied:
                if target.exists() and target.read_bytes() != source.read_bytes():
                    raise ValueError("Native layout changed after plan freezing")
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
                copied.add(target)
            files.append((source, target))
        result[job["id"]] = files
    return result


def unchanged(files):
    if any(source.read_bytes() != saved.read_bytes() for source, saved in files):
        raise ValueError("Native scene changed before job launch")


def expand_native_reset(spec, project, task_counts, shard_size=8):
    """Freeze additional native layouts without changing any evaluated card.

    The original small suite stays intact. Prepared starts are listed as gaps,
    never replayed on another identity. Qualification is NOT inherited across
    layouts. Returned modules use the existing dispatcher/reporting interface.
    """
    from copy import deepcopy
    from .catalog import jobs_for
    if type(shard_size) is not int or shard_size < 1:
        raise ValueError('Positive integer layout shard size required')
    if any(c['score_scope'] != 'custom_subtask' or
           c.get('instruction_regime') != 'fixed_subtask' for c in spec['cases']):
        raise ValueError('Only fixed local subtasks may use this expansion')
    if any(m['config'].get('luna_subtask') or m['config'].get('luna_enabled')
           for m in spec['models'].values()):
        raise ValueError('Luna is not allowed in fixed-subtask expansion')
    plans, modules = [], {}
    for task in sorted({c['task'] for c in spec['cases']}):
        count = task_counts[task]
        if type(count) is not int or count < 1:
            raise ValueError('Positive native task eval_nums required')
        cards = [c for c in spec['cases'] if c['task'] == task]
        native = [c for c in cards if c['initialization']['kind'] == 'native_reset']
        for seed in spec['seeds']:
            original = selected(spec, task, seed)
            official = list(range(count))
            sources(project, task, seed, sorted(set(official + original)))
            added = [i for i in official if i not in original]
            for c in cards:
                plans.append(dict(case=c['id'], task=task, seed=seed,
                    original_layouts=original, official_layouts=official,
                    retained_development_only_layouts=[i for i in original if i not in official],
                    additional_layouts=added,
                    status='frozen_native_expansion' if c in native else 'needs_identity_specific_preparation',
                    qualification_inherited=False))
            if not native or not added:
                continue
            module = deepcopy(spec)
            for key in ('design_module', 'qualification', 'qualified', 'additional_cases'):
                module.pop(key, None)
            module.update(name='Fixed-subtask additional native layouts: '+task,
                cases=deepcopy(native), case_selection=[c['id'] for c in native],
                tasks=[deepcopy(t) for t in spec['tasks'] if t['task'] == task],
                seeds=[seed], layout_ids=added, layout_overrides={},
                construction_status='expanded_layouts_not_physics_qualified',
                evaluation_scope='local_subtasks_only_no_luna',
                default_layers=list(dict.fromkeys(c['layer'] for c in native)),
                enabled_layers=list(dict.fromkeys(c['layer'] for c in native)))
            jobs = jobs_for(module, module['default_layers'], 'all', list(module['models']))
            sharded = []
            for start in range(0, len(added), shard_size):
                layouts = added[start:start+shard_size]
                for job in jobs:
                    item = deepcopy(job)
                    item.update(id=job['id']+f'--layouts-{layouts[0]}-{layouts[-1]}', layouts=layouts)
                    sharded.append(item)
            modules[f'native-{task}-s{seed}'] = (module, sharded)
    return modules, plans
