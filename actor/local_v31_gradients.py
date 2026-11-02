"""Same-B-batch mechanism measurement using existing filtered CISPO updates."""
from .checkpoint import state_sha
from .gradient_compare import GradientCapture, compare
from .schema import write_new
from .train_step import update


def save_capture(capture, actor, result, path):
    # filtered_update emits SUM gradients at each decision, then normalizes once.
    count = result['valid_tokens_after']
    if count:
        for value in capture.categories.values():
            value.div_(count)
        for row in capture.per_step.values():
            row['gradient_l2'] /= count
    return capture.save(actor, path)


def attributed_update(actor, optimizer, steps, ae, combined, rule, masks, output):
    before = actor.version(), state_sha(optimizer.state_dict())
    a = GradientCapture(actor, steps)
    baseline = update(actor, optimizer, steps, ae, numeric_rule=rule,
        training_masks=masks, gradient_observer=a, apply_optimizer=False)
    if (actor.version(), state_sha(optimizer.state_dict())) != before:
        raise RuntimeError('gradient-only counterfactual changed policy or optimizer')
    save_capture(a, actor, baseline, output/'gradient-A-counterfactual.pt')
    b = GradientCapture(actor, steps)
    result = update(actor, optimizer, steps, combined, numeric_rule=rule,
        training_masks=masks, gradient_observer=b)
    save_capture(b, actor, result, output/'gradient-B-actual.pt')
    def exclusions(report):
        return [p for p in report['paths'] if p['path'] == 'optimizer_train']
    comparable = exclusions(baseline) == exclusions(result)
    report = compare(output/'gradient-A-counterfactual.pt', output/'gradient-B-actual.pt',
                     steps, ae, combined) if comparable else {'comparison_scope': 'unequal masks; no gradient attribution claim'}
    report.update(comparable=comparable, same_B_policy_batch=True,
        same_initial_actor_optimizer_separate_restores=False,
        baseline_optimizer_unchanged=True, B_optimizer_step=result['optimizer_step'],
        category_normalization='final retained token count; before gradient clipping')
    write_new(output/'gradient-comparison.json', report)
    return result
