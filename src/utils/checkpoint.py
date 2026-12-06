"""Verify explicitly local SegFormer checkpoints without importing ML packages."""
import copy
import hashlib
from pathlib import Path


CHECKPOINT_FILES = ('config.json', 'model.safetensors', 'preprocessor_config.json')
SETUP_HINT = 'Run python scripts/setup_finetuned_model.py --checkpoint /path/to/best'


def checkpoint_spec(config, config_path):
    """Return an explicit local path and its required file hashes, or None."""
    if not isinstance(config, dict) or not isinstance(config.get('segmentation', {}), dict):
        raise ValueError('Configuration and segmentation must be mappings')
    segmentation = config.get('segmentation', {})
    local = segmentation.get('local_files_only', False)
    if type(local) is not bool:
        raise ValueError('segmentation.local_files_only must be a bool')
    hashes = segmentation.get('checkpoint_sha256')
    if not local:
        if hashes is not None:
            raise ValueError('checkpoint_sha256 requires local_files_only: true')
        return None
    if not isinstance(hashes, dict) or set(hashes) != set(CHECKPOINT_FILES):
        raise ValueError('checkpoint_sha256 must include config.json, model.safetensors and preprocessor_config.json')
    if any(not isinstance(value, str) or len(value) != 64 or
           any(char not in '0123456789abcdef' for char in value) for value in hashes.values()):
        raise ValueError('checkpoint_sha256 values must be lowercase SHA-256 hex digests')
    name = segmentation.get('model_name')
    if not isinstance(name, str) or not name.strip():
        raise ValueError('Local checkpoint requires segmentation.model_name as a directory path')
    path = Path(name).expanduser()
    if not path.is_absolute():
        path = Path(config_path).resolve().parent / path
    return path.resolve(), hashes


def verify_checkpoint(directory, expected):
    """Hash the three inference files; never substitute a Hub model on failure."""
    directory = Path(directory)
    actual = {}
    for name in CHECKPOINT_FILES:
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f'Missing checkpoint file: {path}. {SETUP_HINT}')
        hasher = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                hasher.update(chunk)
        actual[name] = hasher.hexdigest()
        if actual[name] != expected[name]:
            raise ValueError(f'Checkpoint SHA-256 mismatch for {path}; expected {expected[name]}, '
                             f'got {actual[name]}. Use the original selected best/ checkpoint.')
    return actual


def resolve_local_checkpoint_config(config, config_path):
    """Resolve local paths before config relocation, and verify before model loading."""
    spec = checkpoint_spec(config, config_path)
    if spec is None:
        return config
    path, expected = spec
    verify_checkpoint(path, expected)
    resolved = copy.deepcopy(config)
    resolved['segmentation']['model_name'] = str(path)
    return resolved
