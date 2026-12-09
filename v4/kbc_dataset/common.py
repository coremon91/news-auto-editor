"""Shared helpers: hashing, strict JSON, write-once files."""
import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path

SHA256_RE = re.compile(r'[0-9a-f]{64}')
DATE_RE = re.compile(r'\d{4}-\d{2}-\d{2}')


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def canonical_json(value):
    """Stable bytes for hashing: sorted keys, no NaN, UTF-8."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'),
                      allow_nan=False).encode('utf-8')


def _reject_constant(value):
    raise ValueError('non-finite JSON number: ' + value)


def read_json(path):
    text = Path(path).read_text(encoding='utf-8-sig')
    return json.loads(text, parse_constant=_reject_constant)


def check_sha256(value, name):
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value.lower()):
        raise ValueError(f'{name}: 64-hex sha256 required')
    return value.lower()


def check_number(value, name, minimum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name}: finite number required')
    if minimum is not None and value < minimum:
        raise ValueError(f'{name}: must be >= {minimum}')
    return float(value)


def check_frame(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f'{name}: nonnegative integer frame required')
    return value


def atomic_write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix='.' + path.name + '.')
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_once(path, data):
    """Write bytes; if the file exists it must already hold identical bytes (never overwrite)."""
    path = Path(path)
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f'refusing to overwrite existing file with different content: {path}')
        return False
    atomic_write_bytes(path, data)
    return True


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
