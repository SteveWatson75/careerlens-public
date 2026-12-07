"""Local research adapter validation and byte-level provenance; no inference."""
import fnmatch
import hashlib
import json
import math
from pathlib import Path

# Mirror the files mlx_lm actually loads for a local base snapshot so the
# provenance hash covers the same inputs (mlx_lm.utils.DEFAULT_ALLOW_PATTERNS).
BASE_ALLOW_PATTERNS = (
    '*.json',
    'model*.safetensors',
    '*.py',
    'tokenizer.model',
    '*.tiktoken',
    'tiktoken.model',
    '*.txt',
    '*.jsonl',
    '*.jinja',
)
LORA_TENSOR_SUFFIXES = ('lora_a', 'lora_b')


def _safetensors_tensor_names(path: Path) -> list[str]:
    """Read a safetensors header and return the declared tensor names."""
    size = path.stat().st_size
    with path.open('rb') as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise ValueError(
                f'Adapter tensor file is truncated: {path}'
            )
        length = int.from_bytes(raw, 'little')
        if length < 2 or length > size - 8:
            raise ValueError(
                f'Adapter tensor header is invalid: {path}'
            )
        try:
            header = json.loads(stream.read(length))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ValueError(
                f'Adapter tensor header is not valid JSON: {path}'
            ) from None
    if not isinstance(header, dict):
        raise ValueError(
            f'Adapter tensor header is not an object: {path}'
        )
    return [name for name in header if name != '__metadata__']


def adapter_fingerprint(directory: Path) -> dict:
    directory = Path(directory)
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError(
            f'Adapter directory is missing or is a symlink: {directory}'
        )
    paths = [
        directory / 'adapter_config.json',
        directory / 'adapters.safetensors',
    ]
    if any(
        not path.is_file() or path.is_symlink() or path.stat().st_size == 0
        for path in paths
    ):
        raise ValueError(
            'Adapter requires nonempty local config and weights files: '
            f'{directory}'
        )
    config = json.loads(paths[0].read_text())
    if not isinstance(config, dict) or config.get(
        'fine_tune_type', 'lora'
    ) != 'lora':
        raise ValueError(
            f'Only a local LoRA adapter is supported: {directory}'
        )
    layers = config.get('num_layers')
    parameters = config.get('lora_parameters')
    if (
        type(layers) is not int
        or layers < 1
        or not isinstance(parameters, dict)
    ):
        raise ValueError(
            f'Invalid adapter layer configuration: {directory}'
        )
    rank, scale, dropout = (
        parameters.get(name) for name in ('rank', 'scale', 'dropout')
    )
    if type(rank) is not int or rank < 1:
        raise ValueError(f'Invalid adapter rank: {directory}')
    if (
        type(scale) not in (int, float)
        or not math.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError(f'Invalid adapter scale: {directory}')
    if (
        type(dropout) not in (int, float)
        or not math.isfinite(dropout)
        or not 0 <= dropout < 1
    ):
        raise ValueError(f'Invalid adapter dropout: {directory}')
    # A header-only or tensor-less file would make mlx load nothing and silently
    # fall back to the base model, so require at least one real LoRA tensor.
    tensor_names = _safetensors_tensor_names(paths[1])
    if not any(name.endswith(LORA_TENSOR_SUFFIXES) for name in tensor_names):
        raise ValueError(
            f'Adapter weights contain no LoRA tensors: {paths[1]}'
        )
    hashes = {}
    for path in paths:
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        hashes[path.name] = digest.hexdigest()
    return hashes


def base_snapshot_fingerprint(directory: Path) -> str:
    """Hash the base files mlx_lm reads; A/B manifests keep their own fields."""
    directory = Path(directory)
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError(
            'Local base model directory is missing or is a symlink: '
            f'{directory}'
        )
    files = [
        path
        for path in sorted(directory.iterdir())
        if any(
            fnmatch.fnmatch(path.name, pattern)
            for pattern in BASE_ALLOW_PATTERNS
        )
    ]
    for path in files:
        if path.is_symlink() or not path.is_file():
            raise ValueError(
                'Local base model file is a symlink or not a file: '
                f'{path}'
            )
    if not any(
        fnmatch.fnmatch(path.name, 'model*.safetensors') for path in files
    ):
        raise ValueError(f'Local base model weights are missing: {directory}')
    digest = hashlib.sha256()
    for path in files:
        digest.update(b'file\0' + path.name.encode() + b'\0')
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
    return digest.hexdigest()
