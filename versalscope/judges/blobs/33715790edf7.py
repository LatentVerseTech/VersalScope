"""Runtime hook for memoryless swap reference initialization."""
from copy import deepcopy

VERSION = 'versalscope-behaviors-v4'
PREFIX = 'r4-'


def unversioned(value):
    return value.removeprefix('r4-').removeprefix('r3-')


def initialize_memoryless_swap_reference(runtime):
    if (runtime.card.get('native_stage_context', {}).get('memoryless_adaptation') !=
            'visible_relative_placement_not_exact_historical_swap'):
        return
    import carb
    settings = carb.settings.get_settings()
    runtime._reference_render_aa = settings.get('/rtx/post/aa/op')
    settings.set('/rtx/post/aa/op', 0)
    runtime.reference_objects = deepcopy({k: runtime.initial['objects'][k] for k in ('t0', 't1')})
    runtime.initial['reference_objects'] = runtime.reference_objects
