"""Reject explicitly invalid rigid-body hierarchies before any policy action.

This mirrors the PhysX nested-enabled-body diagnostic. It does not repair
assets or certify the absence of every other possible physical defect.
"""
from pathlib import Path, PurePosixPath
import json
import re


if __package__.startswith('scripts.'):
    from versalscope.physics_utils import native_failure_lines
else:
    from versalscope.physics_utils import native_failure_lines


def native_log_failure(path):
    """Known hard native diagnostic only; absence is NOT physical certification.

    Client logs cover the whole job. Without a reliable layout delimiter the
    contamination scope must remain job-wide, including partial results.
    """
    path = Path(path)
    if path.is_file():
        with path.open(errors='replace') as stream:
            return native_failure_lines(stream)
    return None


def native_start_rejections(directory, job):
    """Exact pre-policy native refusals, not guessed missing model outcomes.

    The original native resume manifest survives incomplete evaluation. Keep
    its rejected identities separate while retaining actual completed trials.
    Unknown truncation, post-action rejection and fatal physics are not accepted.
    """
    if job.get('case', {}).get('initialization', {}).get('kind') not in ('native_reset', 'native_prefix'):
        return set()
    directory = Path(directory)
    try:
        read = lambda p: json.loads(p.read_text())
        payload = directory / 'payload'
        status = read(payload / 'status.json')
        run_id = status['run_id']
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', run_id):
            return set()
        result_path = Path(status.get('result_path') or status['expected_result_path'])
        if result_path.parent.name != run_id or (status.get('task'), status.get('seed'), status.get('case_id')) != (
                job['task'], job['seed'], job['case']['id']):
            return set()
        manifest = read(result_path.parent.parent / ('_resume_' + run_id + '.json'))
        if (manifest.get('run_id'), manifest.get('task_name'), manifest.get('eval_seed'), manifest.get('policy_name')) != (
                run_id, job['task'], job['seed'], status.get('policy_name')):
            return set()
        # Native evaluation only writes _result after at least one episode.
        # If every reset is refused, its terminal resume manifest is the
        # evidence. Never fabricate an empty performance result in that case.
        all_refused = not result_path.exists()
        if all_refused:
            if (type(status.get('client_returncode')) is not int or status['client_returncode'] != 0
                    or manifest.get('completed_layout_ids') != [] or manifest.get('details') != {}
                    or manifest.get('success_nums') != 0 or manifest.get('fail_nums') != 0):
                return set()
            result = dict(details={})
        else:
            result = read(result_path)
        completed = [row['layout_id'] for row in result['details'].values()]
        rejected = manifest['abandoned_layout_ids']
        expected = set(job['layouts'])
        if (not rejected or any(type(x) is not int for x in completed + rejected)
                or len(completed) != len(set(completed)) or len(rejected) != len(set(rejected))
                or set(completed) & set(rejected) or set(completed) | set(rejected) != expected
                or sorted(completed) != manifest['completed_layout_ids']
                or manifest.get('unstable_nums') != len(rejected)
                or manifest.get('details') != result['details']):
            return set()
        if native_log_failure(payload / 'client.log'):
            return set()
        log = (payload / 'client.log').read_text(errors='replace')
        if not all_refused and ('Unstable envs:' not in log or 'No more seeds to run, exiting.' not in log):
            return set()
        for layout in rejected:
            if any((result_path.parent / 'capability' / name).exists() for name in (
                    f'layout_{layout}.json', f'layout_{layout}_trace.jsonl')):
                return set()
        action_file = payload / 'audit/actions.jsonl'
        if action_file.exists():
            with action_file.open() as stream:
                if any(json.loads(line)['layout_id'] in rejected for line in stream):
                    return set()
        return set(rejected)
    except (OSError, ValueError, KeyError, TypeError):
        return set()


def nested_enabled_bodies(nodes):
    """nodes maps absolute USD paths to enabled-rigid / reset-xform flags."""
    conflicts = []
    for path, node in sorted(nodes.items()):
        if not node['rigid_enabled']:
            continue
        current = path
        while current != '/':
            if nodes.get(current, {}).get('reset_xform', False):
                break
            parent = str(PurePosixPath(current).parent)
            if nodes.get(parent, {}).get('rigid_enabled', False):
                conflicts.append(dict(child=path, parent=parent))
                break
            current = parent
    return conflicts


def check_current_stage():
    import omni.usd
    from pxr import UsdPhysics, UsdGeom
    nodes = {}
    for prim in omni.usd.get_context().get_stage().Traverse():
        rigid = (bool(UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get())
                 if prim.HasAPI(UsdPhysics.RigidBodyAPI) else False)
        xform = UsdGeom.Xformable(prim)
        nodes[str(prim.GetPath())] = dict(rigid_enabled=rigid,
            reset_xform=bool(xform.GetResetXformStack()) if xform else False)
    conflicts = nested_enabled_bodies(nodes)
    if conflicts:
        raise ValueError('Invalid native rigid-body hierarchy (missing xform-stack reset): ' +
                         '; '.join(f"{x['child']} under {x['parent']}" for x in conflicts))
    # The native reset recreates Table AFTER its setup-scene hook. Bind the
    # v2 readout to those new static colliders before settling/model control.
    from .contact_probe import prepare_reloaded_reports
    prepare_reloaded_reports()
