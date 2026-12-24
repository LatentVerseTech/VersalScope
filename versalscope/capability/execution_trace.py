"""Opt-in private observation of native IK; never an alternative controller."""
from functools import wraps
from inspect import signature


def plain(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu()
    if hasattr(value, 'tolist'):
        return value.tolist()
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    return value


class ExecutionTrace:
    def __init__(self, manager):
        self.records = []
        original = manager.solve_ik
        parameters = signature(original)

        @wraps(original)
        def observe(*args, **kwargs):
            bound = parameters.bind(*args, **kwargs).arguments
            robot = bound['robot']
            record = dict(arm=robot.arm_name, env_idx=bound['env_idx'],
                          target_pose=plain(bound['target_pose']),
                          trans=bound.get('trans', 'world'))
            try:
                result = original(*args, **kwargs)
            except Exception as error:
                record['exception'] = type(error).__name__ + ': ' + str(error)
                self.records.append(record)
                raise
            record['result'] = plain(result)
            self.records.append(record)
            return result

        manager.solve_ik = observe

    def clear(self):
        self.records.clear()

    @classmethod
    def attach(cls, manager):
        observer = getattr(manager, '_capability_execution_trace', None)
        if observer is None:
            observer = cls(manager)
            manager._capability_execution_trace = observer
        observer.clear()
        return observer
