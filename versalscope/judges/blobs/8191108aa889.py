"""Closed-loop capability cases, independent scoring, and coverage reporting."""
import os as _os
from pathlib import Path as _Path

_source = _os.environ.get('VERSALSCOPE_CAPABILITY_SOURCE') or _os.environ.get('ROBODOJO_CAPABILITY_SOURCE')
if _source:
    _root = _Path(_source).resolve()
    if not _root.is_dir() or not all(
            (_root / name).is_file() for name in ('__init__.py', 'runtime.py', 'protocol.json')):
        raise ImportError(f'Incomplete VersalScope capability snapshot: {_root}')
    __path__ = [str(_root)]
