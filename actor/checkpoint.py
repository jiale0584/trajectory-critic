"""Exclusive, hash-verified LoRA/old-LoRA/optimizer/RNG resume at update boundaries."""
import copy
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel

from .schema import file_sha, write_new
from .transport import Actor,reload_adapter_exact


def state_sha(value):
    """Device-independent fingerprint of nested optimizer/RNG state."""
    h = hashlib.sha256()

    def visit(v):
        if isinstance(v, torch.Tensor):
            t = v.detach().cpu().contiguous()
            h.update(str((t.dtype, tuple(t.shape))).encode())
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(v, np.ndarray):
            h.update(str((v.dtype, v.shape)).encode())
            h.update(v.tobytes())
        elif isinstance(v, dict):
            for key in sorted(v, key=repr):
                visit(key)
                visit(v[key])
        elif isinstance(v, (tuple, list)):
            h.update(type(v).__name__.encode())
            for item in v:
                visit(item)
        else:
            h.update(repr(v).encode())
        h.update(b'\0')

    visit(value)
    return h.hexdigest()


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def save(actor, optimizer, path, *, cursor):
    path = Path(path)
    path.mkdir(exist_ok=False)
    actor.model.save_pretrained(path / 'adapters', selected_adapters=['default', 'behavior'],
                                safe_serialization=True)
    actor.tokenizer.save_pretrained(path / 'tokenizer')
    torch.save({'optimizer': optimizer.state_dict(), 'python_rng': random.getstate(),
        'numpy_rng': np.random.get_state(), 'torch_rng': torch.get_rng_state(),
        'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, path / 'training.pt')
    files = {str(p.relative_to(path)): file_sha(p) for p in path.rglob('*') if p.is_file()}
    manifest = {'schema': 'tc-actor-checkpoint-v1', 'config': copy.deepcopy(actor.config),
        'base_identity': actor.base_identity, 'tokenizer_sha': actor.tokenizer_sha,
        'update_index': actor.update_index, 'behavior_update_index': actor.behavior_update_index,
        'actor_version': actor.version(), 'behavior_version': actor.behavior_version,
        'cursor': cursor, 'files': files, 'boundary': 'after_optimizer_step_or_explicit_skip'}
    # Manifest appears only after all payloads are complete. Never overwrite.
    write_new(path / 'manifest.json', manifest)
    return manifest


def verify(path):
    path = Path(path)
    manifest = json.loads((path / 'manifest.json').read_text())
    if manifest['schema'] != 'tc-actor-checkpoint-v1':
        raise ValueError('unsupported checkpoint')
    for name, expected in manifest['files'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts or file_sha(path / name) != expected:
            raise ValueError('checkpoint payload identity mismatch')
    return manifest


def restore(path, *, model_path=None, device='cuda', dtype='bfloat16', base_factory=None):
    """training.pt is trusted LOCAL optimizer state, not arbitrary imported data."""
    path = Path(path)
    m = verify(path)
    if base_factory is None:
        actor = Actor.load(m['config'], model_path=model_path, device=device, dtype=dtype,
                           adapter_path=path / 'adapters')
        # Actor.load created an initial old snapshot; replace it from saved old.
        actor.model.delete_adapter('behavior')
        actor.model.load_adapter(path / 'adapters/behavior', adapter_name='behavior', is_trainable=False)
        reload_adapter_exact(actor.model,path/'adapters/behavior','behavior')
    else:
        base, tokenizer = base_factory()
        model = PeftModel.from_pretrained(base, path / 'adapters', is_trainable=True)
        reload_adapter_exact(model,path/'adapters','default')
        model.load_adapter(path / 'adapters/behavior', adapter_name='behavior', is_trainable=False)
        reload_adapter_exact(model,path/'adapters/behavior','behavior')
        actor = Actor(model, tokenizer, m['config'], base_identity=m['base_identity'], initialize_old=False)
    if actor.base_identity != m['base_identity'] or actor.tokenizer_sha != m['tokenizer_sha']:
        raise ValueError('resume requires same base identity, tokenizer, and numerical dtype')
    actor.update_index, actor.behavior_update_index = m['update_index'], m['behavior_update_index']
    actor.behavior_version = m['behavior_version']
    actor._activate('default', training=False)
    if actor.version() != m['actor_version'] or actor.version('behavior') != m['behavior_version']:
        raise ValueError('restored base/tokenizer/LoRA/version mismatch')
    from .train_step import make_optimizer
    optimizer = make_optimizer(actor)
    state = torch.load(path / 'training.pt', map_location='cpu', weights_only=False)
    optimizer.load_state_dict(state['optimizer'])
    random.setstate(state['python_rng'])
    np.random.set_state(state['numpy_rng'])
    torch.set_rng_state(state['torch_rng'])
    if state['cuda_rng'] is not None:
        if not torch.cuda.is_available():
            raise ValueError('CUDA RNG checkpoint cannot resume on CPU')
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    return actor, optimizer, m['cursor']
