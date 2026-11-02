"""Observe the EXISTING CISPO backward, before clipping. No second optimizer/loss."""
import math
from pathlib import Path

import torch

from .schema import digest, write_new


def norm(vector):
    return float(torch.linalg.vector_norm(vector.double()))


class GradientCapture:
    capture_decisions = True

    def __init__(self, actor, steps):
        self.names = [n for n, p in actor.model.named_parameters() if p.requires_grad]
        self.sizes = [p.numel() for p in actor.model.parameters() if p.requires_grad]
        self.previous = torch.zeros(sum(self.sizes), dtype=torch.float32)
        self.categories, self.per_step, self.total = {}, {}, self.previous.clone()
        self.steps = steps
        self.initial = {s['episode_id']: s['environment_only_sha256'] for s in steps if s['step_id'] == 0}

    def vector(self, actor):
        params = [(n, p) for n, p in actor.model.named_parameters() if p.requires_grad]
        if [n for n, _ in params] != self.names:
            raise RuntimeError('gradient parameter identity changed')
        return torch.cat([torch.zeros(p.numel()) if p.grad is None else p.grad.detach().float().cpu().reshape(-1).clone()
                          for _, p in params])

    def category(self, step):
        if step['step_id'] == 0:
            state = 'first_action'
        elif step['environment_only_sha256'] == self.initial[step['episode_id']]:
            state = 'initial_environment_revisit'
        else:
            state = 'noninitial_environment'
        return step['task_id'] + ':' + state

    def __call__(self, event, index, actor):
        current = self.vector(actor)
        if event == 'step':
            delta = current - self.previous
            category = self.category(self.steps[index])
            if category not in self.categories:
                self.categories[category] = torch.zeros_like(delta)
            self.categories[category].add_(delta)
            self.per_step[index] = {'gradient_l2': norm(delta), 'category': category,
                'episode_id': self.steps[index]['episode_id'], 'step_id': self.steps[index]['step_id']}
            self.previous = current
        else:
            self.total = current

    def save(self, actor, path):
        path = Path(path)
        # Also handles zero-advantage batches, where update legitimately did no backward.
        if not self.per_step:
            self.total = self.vector(actor)
        payload = {'names': self.names, 'sizes': self.sizes, 'total': self.total,
                   'categories': self.categories, 'per_step': self.per_step}
        torch.save(payload, path)
        stats = {'gradient_l2': norm(self.total), 'parameter_layout_sha256': digest(list(zip(self.names, self.sizes))),
                 'categories': {key: norm(value) for key, value in self.categories.items()},
                 'per_step': self.per_step, 'stage': 'unclipped_gradient_before_optimizer_step'}
        write_new(path.with_suffix('.json'), stats)
        return stats


def compare(a_path, b_path, steps, ae, ab):
    a = torch.load(a_path, map_location='cpu', weights_only=True)
    b = torch.load(b_path, map_location='cpu', weights_only=True)
    if a['names'] != b['names'] or a['sizes'] != b['sizes']:
        raise ValueError('A/B gradient layouts differ')
    ga, gb = a['total'], b['total']
    delta = gb - ga
    na, nb, nd = norm(ga), norm(gb), norm(delta)
    cosine = float(torch.dot(ga.double(), gb.double())) / (na * nb) if na and nb else None
    categories, residual = {}, torch.zeros_like(delta)
    for key in sorted(set(a['categories']) | set(b['categories'])):
        av = a['categories'].get(key, torch.zeros_like(delta))
        bv = b['categories'].get(key, torch.zeros_like(delta))
        dv = bv - av
        residual.add_(dv)
        categories[key] = {'A_l2': norm(av), 'B_l2': norm(bv), 'difference_l2': norm(dv),
            'difference_dot_total_difference': float(torch.dot(dv.double(), delta.double()))}
    per_step = []
    for i, s in enumerate(steps):
        av = a['per_step'].get(i, {}).get('gradient_l2', 0.)
        bv = b['per_step'].get(i, {}).get('gradient_l2', 0.)
        # For fixed theta/old/mask CISPO is linear in the scalar step advantage.
        # Norm prediction is NOT substituted for the measured aggregate difference.
        expected = abs(ab[i] / ae[i]) * av if ae[i] else (0. if not ab[i] else None)
        per_step.append({'episode_id': s['episode_id'], 'step_id': s['step_id'],
            'A_advantage': ae[i], 'B_advantage': ab[i], 'A_step_gradient_l2': av,
            'B_step_gradient_l2': bv, 'B_norm_predicted_by_scalar_linearity': expected,
            'linearity_norm_error': abs(expected - bv) if expected is not None else None,
            'local_advantage': ab[i] - ae[i]})
    return {'A_gradient_l2': na, 'B_gradient_l2': nb, 'gradient_difference_l2': nd,
        'cosine_similarity': cosine, 'relative_difference_to_A': nd / na if na else None,
        'both_zero': na == nb == 0., 'category_differences': categories,
        'category_sum_vs_total_difference_residual_l2': norm(residual - delta),
        'per_step': per_step, 'same_initial_actor_optimizer_separate_restores': True,
        'A_optimizer_step': False, 'comparison_scope': 'single on-policy batch mechanism only; not policy performance',
        'finite': all(math.isfinite(x) for x in (na, nb, nd))}
