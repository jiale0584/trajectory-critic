"""CPU-only archive diagnosis. No model inference, fitting or calibration.

Run from repository root: .venv-prep/bin/python training/analysis/diagnose_first_run.py
Uses archived evaluation implementation and saved baseline coefficients.
"""
import csv
import hashlib
import importlib.util
import json
import sys
import types
from collections import defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

# Keep even Python bytecode caches out of the immutable experiment archive.
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / 'first-run-diagnostics'
ARCH = ROOT / 'training/artifacts/gpu-execution-gpu-instance-e59af4d7/run-archive'
RUN = ARCH / 'training/outputs/critic-first-001'
DATA = ROOT / 'training/artifacts/critic-v1/8702da81749d0851'
# Import the archived modules under a separate package, without training/model imports.
pkg = types.ModuleType('frozen_diagnosis')
pkg.__path__ = [str(ARCH / 'training')]
sys.modules[pkg.__name__] = pkg
for name in ('data', 'metrics', 'baselines'):
    spec = importlib.util.spec_from_file_location(f'{pkg.__name__}.{name}', ARCH / f'training/{name}.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    globals()[name] = mod


def read(p):
    return json.loads(p.read_text())


def rows(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s]


def write_csv(name, records):
    if not records:
        return
    with (OUT / f'{name}.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def table(records, cols):
    def fmt(v):
        return '—' if v is None else f'{v:.6f}' if isinstance(v, float) else str(v)
    return '| ' + ' | '.join(cols) + ' |\n|' + '|'.join(['---'] * len(cols)) + '|\n' + '\n'.join(
        '| ' + ' | '.join(fmt(r[c]) for c in cols) + ' |' for r in records) + '\n'


def correlation(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 and np.std(a) and np.std(b) else None


def ranking(rs, ps, key):
    y = np.array([r['label'] for r in rs])
    g = np.array([r[key] for r in rs])
    pi, ni = np.where(y == 1)[0], np.where(y == 0)[0]
    credit = (ps[pi, None] > ps[ni]).astype(float) + .5 * (ps[pi, None] == ps[ni])
    same = g[pi, None] == g[ni]
    return [{'scope': scope, 'comparisons': int(mask.sum()),
             'weight': float(mask.mean()) if mask.size else None,
             'auc': float(credit[mask].mean()) if mask.any() else None,
             'credit_sum': float(credit[mask].sum())}
            for scope, mask in [('within', same), ('cross', ~same)]]


def main():
    OUT.mkdir(exist_ok=True)
    exp, baseline = read(RUN / 'experiment.json'), read(RUN / 'baselines.json')
    verified = {}
    for name in ['config.json', 'train.first_action.jsonl', 'validation.first_action.jsonl',
                 'test.first_action.jsonl', 'validation.pairs.jsonl', 'test.pairs.jsonl']:
        h = hashlib.sha256((DATA / name).read_bytes()).hexdigest()
        assert h == exp['dataset_manifest']['files'][name], name
        verified[name] = h
    tok = Tokenizer.from_file(str(RUN / 'final-adapter/tokenizer.json'))

    class Adapter:
        def encode(self, s, add_special_tokens=False):
            return tok.encode(s, add_special_tokens=add_special_tokens).ids

    token = Adapter()
    config = exp['config']
    distribution, groups, calibration, ranks, lengths, samples, pair_records = [], [], [], [], [], [], []
    checks, split_info, associations, task_mapping = {}, {}, [], {}
    examples = []
    train = rows(DATA / 'train.first_action.jsonl')
    for split in ('train', 'validation', 'test'):
        rs = train if split == 'train' else rows(DATA / f'{split}.first_action.jsonl')
        pairs = rows(DATA / f'{split}.pairs.jsonl')
        ts = sorted({r['task_id'] for r in rs})
        aliases = {t: f'{"R" if split == "train" else split[0].upper()}{i+1}' for i, t in enumerate(ts)}
        task_mapping.update({aliases[t]: t for t in ts})
        split_info[split] = dict(n=len(rs), tasks=len(ts), positives=sum(r['label'] for r in rs),
                                 states=len({r['state_id'] for r in rs}),
                                 parents=len({r['parent_run_id'] for r in rs}), pairs=len(pairs),
                                 pair_tasks=len({p['task_id'] for p in pairs}))
        if split != 'train':
            pred = rows(RUN / f'{split}.predictions.jsonl')
            predmap = {r['sample_id']: r for r in pred}
            assert len(predmap) == len(rs) and set(predmap) == {r['sample_id'] for r in rs}
            for r in rs:
                assert all(r[k] == predmap[r['sample_id']][k] for k in ('label', 'state_id', 'task_id'))
            scores = {'critic': np.array([predmap[r['sample_id']]['probability'] for r in rs]),
                      'visible_shallow': baselines.predict(baseline['models']['visible_shallow'], rs),
                      'constant_prior': np.full(len(rs), baseline['train_task_weighted_prior'])}
            for model, ps in scores.items():
                report = metrics.evaluate(rs, ps, pairs)
                historical = read(RUN / f'{split}.json') if model == 'critic' else baseline['evaluations'][split][model]
                delta = max(abs(report['pooled'][k] - historical['pooled'][k])
                            for k in report['pooled'] if report['pooled'][k] is not None)
                assert delta < 1e-12 and abs(report['macro_task_brier'] - historical['macro_task_brier']) < 1e-12
                checks[f'{split}.{model}'] = dict(max_pooled_delta=delta, macro_task_brier=report['macro_task_brier'],
                                                 macro_task_log_loss=report['macro_task_log_loss'])
                y = np.array([r['label'] for r in rs])
                for label in ('all', 0, 1):
                    mask = np.ones(len(rs), bool) if label == 'all' else y == label
                    if not mask.any():
                        continue
                    p, yy = ps[mask], y[mask]
                    distribution.append(dict(split=split, model=model, label=label, **metrics.binary_metrics(yy, p),
                                             mean_p=float(p.mean()), std_p=float(p.std()),
                                             **{f'q{q}': float(np.percentile(p, q)) for q in (0, 10, 25, 50, 75, 90, 100)},
                                             over_05=int((p >= .5).sum()), over_08=int((p >= .8).sum())))
                for key in ('task_id', 'repository'):
                    for g in sorted({r[key] for r in rs}):
                        mask = np.array([r[key] == g for r in rs])
                        groups.append(dict(split=split, model=model, grouping=key, group=aliases.get(g, g),
                                           **metrics.binary_metrics(y[mask], ps[mask]), mean_p=float(ps[mask].mean()),
                                           states=len({r['state_id'] for r, keep in zip(rs, mask) if keep})))
                    decomposition = ranking(rs, ps, key)
                    assert abs(sum(r['credit_sum'] for r in decomposition) /
                               sum(r['comparisons'] for r in decomposition) - report['pooled']['auroc']) < 1e-12
                    ranks.extend(dict(split=split, model=model, grouping=key, **r) for r in decomposition)
                ranks.extend(dict(split=split, model=model, grouping='state_id', **r) for r in ranking(rs, ps, 'state_id'))
                for b in range(10):
                    mask = np.minimum((ps * 10).astype(int), 9) == b
                    if mask.any():
                        calibration.append(dict(split=split, model=model, bin=b, n=int(mask.sum()),
                                                mean_p=float(ps[mask].mean()), success_rate=float(y[mask].mean()),
                                                ece_contribution=float(mask.mean() * abs(ps[mask].mean() - y[mask].mean()))))
                # Task mean score is an explanatory aggregation, never a deployable baseline.
                mean_scores = np.array([ps[[x['task_id'] == r['task_id'] for x in rs]].mean() for r in rs])
                checks[f'{split}.{model}']['task_mean_score_auc_descriptive'] = metrics.binary_metrics(y, mean_scores)['auroc']
            by_id = {r['sample_id']: i for i, r in enumerate(rs)}
            for pair in pairs:
                a, b = by_id[pair['chosen']], by_id[pair['rejected']]
                assert rs[a]['label'] == 1 and rs[b]['label'] == 0
                assert rs[a]['state_id'] == rs[b]['state_id'] == pair['state_id']
                assert rs[a]['checkpoint_fingerprint'] == rs[b]['checkpoint_fingerprint']
                assert rs[a]['parent_run_id'] == rs[b]['parent_run_id']
                assert rs[a]['input']['context'] == rs[b]['input']['context']
                assert rs[a]['input']['budget_at_checkpoint'] == rs[b]['input']['budget_at_checkpoint']
                assert rs[a]['action_id'] != rs[b]['action_id']
                rec = dict(split=split, task=aliases[pair['task_id']], state_id=pair['state_id'],
                           chosen=pair['chosen'], rejected=pair['rejected'], parent=rs[a]['parent_run_id'],
                           chosen_action=json.dumps(rs[a]['input']['observed_continuation'], ensure_ascii=False),
                           rejected_action=json.dumps(rs[b]['input']['observed_continuation'], ensure_ascii=False))
                for m, ps in scores.items():
                    margin = float(ps[a] - ps[b])
                    rec.update({m+'_chosen': float(ps[a]), m+'_rejected': float(ps[b]), m+'_margin': margin,
                                m+'_result': 'correct' if margin > 0 else 'wrong' if margin < 0 else 'tie'})
                fa, fb = baselines.features(rs[a]), baselines.features(rs[b])
                rec['shallow_feature_deltas'] = json.dumps((np.array(fa)-fb).tolist())
                pair_records.append(rec)
        # Retokenize exact serialized input; validate stored token metadata for every row.
        for i, r in enumerate(rs):
            parts = [token.encode(s) for s in data.sections(r['input'])]
            enc = data.encode(r['input'], token, config)
            assert all(enc[k] == v for k, v in r['tokenization'].items()), r['sample_id']
            marker = len(token.encode('\n[...omitted by token budget...]\n'))
            a = min(len(parts[0]), config['anchor_tokens'])
            c = min(len(parts[2]), config['action_tokens'])
            limits = [config['anchor_tokens'], config['max_length']-a-c-len(parts[3]), config['action_tokens']]
            rec = dict(split=split, sample_id=r['sample_id'], task=aliases[r['task_id']], label=r['label'],
                       **r['tokenization'], original_over_8k=enc['original_tokens'] > 8192,
                       retained_fraction=enc['kept_tokens']/enc['original_tokens'])
            for j, name in enumerate(('anchor', 'history', 'action')):
                n, limit = len(parts[j]), limits[j]
                truncated = n > limit
                head = int((limit-marker)*(.75 if j == 0 else .2 if j == 1 else .5)) if truncated else n
                tail = limit-marker-head if truncated else 0
                rec.update({name+'_tokens': n, name+'_removed': n-limit+marker if truncated else 0,
                            name+'_kept_head': head, name+'_kept_tail': tail})
                assert head + tail + rec[name+'_removed'] == n
            lengths.append(rec)
            if split == 'test' and not any(x['task'] == rec['task'] for x in examples):
                example = dict(task=rec['task'], sample_id=r['sample_id'], sections=[])
                for j, name in enumerate(('anchor', 'history', 'action')):
                    h, t = rec[name+'_kept_head'], rec[name+'_kept_tail']
                    example['sections'].append(dict(section=name, original=len(parts[j]),
                        kept_head=h, kept_tail=t, removed=rec[name+'_removed'],
                        head_end=tok.decode(parts[j][max(0,h-60):h]),
                        tail_start=tok.decode(parts[j][-t:-t+60] if t > 60 else parts[j][-t:] if t else []),
                        omitted_start=tok.decode(parts[j][h:h+80]) if rec[name+'_removed'] else ''))
                examples.append(example)
            if split != 'train':
                s = dict(split=split, sample_id=r['sample_id'], task=aliases[r['task_id']], label=r['label'])
                for model, ps in scores.items():
                    p = float(ps[i])
                    s.update({model+'_p': p, model+'_brier': (p-r['label'])**2})
                samples.append(s)
        ls = [x for x in lengths if x['split'] == split]
        split_info[split]['lengths'] = dict(
            original_quantiles={str(q): float(np.percentile([x['original_tokens'] for x in ls], q)) for q in (0, 25, 50, 75, 90, 100)},
            over_8k=sum(x['original_over_8k'] for x in ls),
            actually_truncated=sum(x['original_tokens'] > x['kept_tokens'] for x in ls),
            **{name+'_truncated': sum(x[name+'_removed'] > 0 for x in ls) for name in ('anchor', 'history', 'action')})
        if split != 'train':
            for task in ['all'] + list(aliases.values()):
                ix = [i for i, x in enumerate(ls) if task == 'all' or x['task'] == task]
                if len(ix) < 2:
                    continue
                err = (scores['critic'] - np.array([r['label'] for r in rs]))**2
                for variable in ('original_tokens', 'retained_fraction', 'history_removed', 'anchor_removed', 'action_removed'):
                    associations.append(dict(split=split, task=task, variable=variable, n=len(ix),
                                             pearson_brier=correlation([ls[i][variable] for i in ix], err[ix])))
                for condition, mask in [('over8k', lambda x: x['original_over_8k']),
                                        ('under8k', lambda x: not x['original_over_8k']),
                                        ('truncated', lambda x: x['original_tokens'] > x['kept_tokens']),
                                        ('intact', lambda x: x['original_tokens'] == x['kept_tokens'])]:
                    selected = [i for i in ix if mask(ls[i])]
                    if selected:
                        for model, ps in scores.items():
                            groups.append(dict(split=split, model=model, grouping='length', group=task+':'+condition,
                                               **metrics.binary_metrics([rs[i]['label'] for i in selected], ps[selected]),
                                               mean_p=float(ps[selected].mean()), states=None))
    for name, recs in [('probability_distribution', distribution), ('group_metrics', groups), ('calibration', calibration),
                       ('ranking_decomposition', ranks), ('token_audit', lengths), ('sample_errors', samples),
                       ('strict_pairs', pair_records), ('length_associations', associations)]:
        write_csv(name, recs)
    summary = dict(verified=verified, checks=checks, splits=split_info, tasks=task_mapping,
                   test_pairs_parent_count=len({p['parent'] for p in pair_records if p['split'] == 'test'}))
    (OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    (OUT / 'truncation_examples.json').write_text(json.dumps(examples, ensure_ascii=False, indent=2)+'\n')
    text = '# 自动生成的统计附表\n\n'
    for title, recs, cols in [
        ('总体及按结局分布', distribution, ['split','model','label','n','mean_p','q0','q25','q50','q75','q100','brier','log_loss','ece_10']),
        ('任务与仓库', [g for g in groups if g['grouping'] != 'length'], ['split','model','group','n','positives','mean_p','brier','log_loss','auroc','average_precision','ece_10']),
        ('排序拆分', ranks, ['split','model','grouping','scope','comparisons','weight','auc','credit_sum']),
        ('校准分箱', calibration, ['split','model','bin','n','mean_p','success_rate','ece_contribution']),
        ('长度分层', [g for g in groups if g['grouping'] == 'length'], ['split','model','group','n','positives','mean_p','brier','log_loss']),
        ('严格同状态对照', [p for p in pair_records if p['split']=='test'], ['task','state_id','critic_chosen','critic_rejected','critic_margin','critic_result','visible_shallow_chosen','visible_shallow_rejected','visible_shallow_margin','visible_shallow_result'])]:
        text += '\n## '+title+'\n\n'+table(recs, cols)
    (OUT / 'TABLES.zh-CN.md').write_text(text)
    svg_plots(calibration, groups, ranks)
    print('Verified input hashes, prediction alignment, historical metrics, ranking decomposition, '
          'strict pair identity, and token metadata for all 855 rows.')
    print(f'Wrote diagnosis evidence to {OUT.relative_to(ROOT)}')


def svg_plots(calibration, groups, ranks):
    # Dependency-free vector plots; English labels avoid platform font dependence.
    colors = {'critic':'#b33e32','visible_shallow':'#187b8c','constant_prior':'#777777'}
    def save(name, content, title):
        (OUT / (name+'.svg')).write_text('<svg xmlns="http://www.w3.org/2000/svg" width="760" height="440" viewBox="0 0 760 440"><rect width="760" height="440" fill="white"/><g font-family="sans-serif" font-size="13"><text x="40" y="25" font-size="18">'+title+'</text>'+content+'</g></svg>')
    s = '<path d="M60 60 V360 H560 M60 360 L560 60" fill="none" stroke="#aaa"/>'
    for i in range(6):
        v = i/5
        s += f'<text x="{60+500*v}" y="380">{v:.1f}</text><text x="30" y="{365-300*v}">{v:.1f}</text>'
    s += '<text x="230" y="410">Mean predicted probability</text><text x="65" y="50">Observed success rate</text>'
    for k,(m,c) in enumerate(colors.items()):
        points = [r for r in calibration if r['split']=='test' and r['model']==m]
        s += f'<polyline points="'+ ' '.join(f'{60+500*r["mean_p"]},{360-300*r["success_rate"]}' for r in points)+f'" fill="none" stroke="{c}"/>'
        for r in points:
            s += f'<circle cx="{60+500*r["mean_p"]}" cy="{360-300*r["success_rate"]}" r="4" fill="{c}"><title>n={r["n"]}; bin={r["bin"]}</title></circle>'
        s += f'<text x="580" y="{80+k*25}" fill="{c}">{m}</text>'
    save('test-calibration',s,'Test calibration: fixed 10 equal-width bins')
    s = '<path d="M60 60 V360 H700" fill="none" stroke="#aaa"/>'
    taskrows = [r for r in groups if r['split']=='test' and r['grouping']=='task_id']
    for j,t in enumerate(sorted({r['group'] for r in taskrows})):
        rr = [r for r in taskrows if r['group']==t]
        x=100+j*100
        s += f'<text x="{x}" y="385">{t}</text>'
        rate=rr[0]['positives']/rr[0]['n']
        s += f'<path d="M{x-15} {360-300*rate} h60" stroke="black" stroke-width="3"/>'
        for k,r in enumerate(rr):
            s += f'<circle cx="{x+k*15}" cy="{360-300*r["mean_p"]}" r="5" fill="{colors[r["model"]]}"/>'
    s += '<text x="65" y="50">Probability / empirical task success rate</text><text x="65" y="420">Black: success rate; red: critic; teal: shallow; gray: prior</text>'
    save('test-task-probabilities',s,'Test task probability levels versus outcomes')


if __name__ == '__main__':
    main()
