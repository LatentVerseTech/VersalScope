"""Self-contained lossless traces: unchanged geometry is stored only once.

References are byte offsets to earlier JSONL records in the SAME file. No
sidecars, float conversion, frame sampling, or changes to scoring evidence.
Consumers receive the original row dictionaries (storage metadata removed).
"""
from collections import OrderedDict
from contextlib import contextmanager
import io
import json
import pickle
import shutil
import weakref
from pathlib import Path

GEOMETRY = ('native_rigid_bbox_vertices', 'native_rigid_support_vertices',
            'native_rigid_collision_geometry', 'native_rigid_collision_target_bounds',
            'instruction_native_bbox_vertices')
REFERENCE = '_trace_geometry_offsets_v1'


def resolve(path):
    path = Path(path)
    return path if path.exists() or path.suffix == '.zst' else Path(str(path) + '.zst')


@contextmanager
def source(path):
    path = resolve(path)
    with path.open('rb') as raw:
        if path.suffix == '.zst':
            import zstandard
            with zstandard.ZstdDecompressor().stream_reader(raw) as decoded:
                with io.BufferedReader(decoded) as buffered:
                    yield buffered
        else:
            yield raw


class TraceWriter:
    def __init__(self, path):
        self.path = Path(path)
        if resolve(self.path).exists():
            raise FileExistsError(self.path)
        self.geometry = {}
        # This file has exactly one writer. Keep one sequential descriptor:
        # reopening with O_APPEND each frame failed on this PFS for both fluid
        # traces at about 17 MB. Immediate flushing remains the default;
        # unobserved replay can batch writes without dropping state rows.
        self.stream = self.path.open('xb')
        self._close = weakref.finalize(self, self.stream.close)

    def close(self):
        self._close()

    def append(self, row, *, flush=True):
        if REFERENCE in row:
            raise ValueError('Reserved trace storage field')
        row = dict(row)
        state = row['state'] = dict(row['state'])
        references = {}
        out = self.stream
        offset = out.tell()
        updates = {}
        for key in GEOMETRY:
            if key not in state:
                continue
            value = state[key]
            # Fast typed comparison only; never load pickle from disk.
            # Preserve signed zero/int-vs-float, not merely Python ==.
            encoded = pickle.dumps(value, protocol=5)
            old = self.geometry.get(key)
            if old is not None and encoded == old[1]:
                references[key] = old[0]
                del state[key]
            else:
                updates[key] = (offset, encoded)
        if references:
            row[REFERENCE] = references
        out.write((json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n').encode())
        if flush:
            out.flush()
        self.geometry.update(updates)


def _decode(row, offset, cache, lookup=None):
    state = row.get('state', {})
    for key, target in row.pop(REFERENCE, {}).items():
        if key not in GEOMETRY or type(target) is not int or target < 0 or target >= offset or key in state:
            raise ValueError('Invalid trace geometry reference')
        identity = (target, key)
        if identity not in cache:
            if lookup is None:
                raise ValueError('Missing earlier trace geometry')
            lookup.seek(target)
            original = json.loads(lookup.readline())
            cache[identity] = original['state'][key]
        state[key] = cache[identity]
    for key in GEOMETRY:
        if key in state:
            # Only inline values need their own offset entry.
            cache[(offset, key)] = state[key]
    return row


def iter_rows(path):
    cache, previous, offset = {}, {}, 0
    with source(path) as stream:
        for line in stream:
            position, offset = offset, offset + len(line)
            if not line.strip():
                continue
            row = json.loads(line)
            # Share legacy repeated geometry without changing any values.
            for key in GEOMETRY:
                state = row.get('state', {})
                if key in state:
                    value = state[key]
                    encoded = pickle.dumps(value, protocol=5)
                    if key in previous and encoded == previous[key][0]:
                        state[key] = previous[key][1]
                    else:
                        previous[key] = (encoded, value)
            yield _decode(row, position, cache)


@contextmanager
def open_rows(path):
    rows = iter_rows(path)
    try:
        yield rows
    finally:
        rows.close()


def reverse_rows(path):
    """Seekable plain traces only; decode references via a separate handle."""
    path = resolve(path)
    if path.suffix == '.zst':
        raise ValueError('Compressed traces require tail_rows with a bounded window')
    cache = {}
    with path.open('rb') as stream, path.open('rb') as lookup:
        position = stream.seek(0, 2)
        suffix = b''
        while position:
            size = min(position, 4 * 1024 * 1024)
            position -= size
            stream.seek(position)
            data = stream.read(size) + suffix
            parts = data.split(b'\n')
            suffix = parts[0]
            end = position + len(data)
            for line in reversed(parts[1:]):
                start = end - len(line)
                if line.strip():
                    yield _decode(json.loads(line), start, cache, lookup)
                end = start - 1
        if suffix.strip():
            yield _decode(json.loads(suffix), 0, cache, lookup)


def tail_rows(path, count, predicate=None, key=None):
    """Last matching records, newest first; compressed input uses bounded RAM."""
    if count < 1:
        return
    if resolve(path).suffix == '.zst':
        tail = OrderedDict()
        for index, row in enumerate(iter_rows(path)):
            if predicate is None or predicate(row):
                identity = key(row) if key is not None else index
                tail.pop(identity, None)
                tail[identity] = row
                if len(tail) > count:
                    tail.popitem(last=False)
        yield from reversed(tail.values())
    else:
        seen = set()
        for row in reverse_rows(path):
            if predicate is None or predicate(row):
                if key is not None:
                    identity = key(row)
                    if identity in seen:
                        continue
                    seen.add(identity)
                yield row
                count -= 1
                if count == 0:
                    break


def copy_trace(original, destination):
    """Self-contained JSONL copy, including byte-offset references unchanged."""
    with source(original) as incoming, Path(destination).open('xb') as output:
        shutil.copyfileobj(incoming, output, 4 * 1024 * 1024)


def same_trace_bytes(left, right):
    with source(left) as a, source(right) as b:
        while block := a.read(4 * 1024 * 1024):
            if b.read(len(block)) != block:
                return False
        return not b.read(1)
