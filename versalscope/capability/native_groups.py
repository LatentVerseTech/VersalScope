"""Static native scene-label binding for PRIVATE aggregate judges only."""
from copy import deepcopy

GROUP_PREDICATES = {'is_all_A_in_B_support_circle', 'is_all_pointA_in_B_functional_bbox'}


def descriptors(value):
    if isinstance(value, dict):
        if value.get('kind') == 'object_group_still':
            prefix=value.get('prefix')
            if not isinstance(prefix,str) or not prefix:
                raise ValueError('Explicit nonempty object-group prefix required')
            yield prefix
        if value.get('kind') == 'native':
            for key,arg in value.get('args',{}).items():
                if isinstance(arg,dict) and 'prefix' in arg:
                    if (value.get('name') not in GROUP_PREDICATES or key!='label_A'
                            or set(arg)!={'prefix'} or not isinstance(arg['prefix'],str)
                            or not arg['prefix']):
                        raise ValueError('Unsupported native label-group descriptor')
                    yield arg['prefix']
        for child in value.values():yield from descriptors(child)
    elif isinstance(value,list):
        for child in value:yield from descriptors(child)


def bind(card, parser, env_idx=0):
    result={}
    for prefix in sorted(set(descriptors(card))):
        groups=parser.get_label_by_prefix(prefix)
        group=groups[env_idx]
        if (not group or len(set(group))!=len(group)
                or any(not isinstance(label,str) or not label.startswith(prefix) for label in group)):
            raise ValueError('Empty, duplicate or invalid native judge object group: '+prefix)
        result[prefix]=list(group)
    return result


def arguments(args, groups):
    args=deepcopy(args)
    for key,value in args.items():
        if isinstance(value,dict) and set(value)=={'prefix'}:
            args[key]=list(groups[value['prefix']])
    return args
