"""RTMC Eq 7/8/9/11, with explicit first-visit and abstraction diagnostics.

No optimizer or model imports. Terminal-only rewards; default gamma=1 matches
the existing GiGPO experiment. This is retrospective MC, not causal Q labels.
"""
import ast
from collections import Counter, defaultdict
import hashlib
import math
import re
import shlex
from statistics import mean, pstdev

from actor.schema import digest
from analysis.trajectory_wash import command_facts

VERSION = 'tc-rtmc-offline-v1'
MODES = ('observable_strict', 'repository_control', 'abstract_pre', 'guarded_pre', 'abstract_effect')
FILE = re.compile(r'(?<![\w.])((?:[\w.*-]+/)*[\w.*-]+\.(?:py|go|tsx?|jsx?|rs|java|c|cpp|h|sh|json|ya?ml|toml|scss|css|md|txt|rst|cfg|ini))\b')


def path(value):
    for root in ('/testbed/', '/app/', './'):
        if value.startswith(root):
            value = value[len(root):]
    return value


def literal_edits(command):
    """Only literal old/new strings receive paper MD5(old+new)[:4]."""
    sources = []
    try:
        tokens = shlex.split(command)
        for i, token in enumerate(tokens[:-1]):
            if token == '-c' and i and 'python' in tokens[i-1]:
                sources.append(tokens[i+1])
    except ValueError:
        pass
    for match in re.finditer(r'<<[\x27\x22]?(\w+)[\x27\x22]?[^\n]*\n(.*?)\n\1(?:\n|$)', command, re.S):
        sources.append(match[2])
    edits = []
    for source in sources:
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'replace' and len(node.args) >= 2:
                a, b = node.args[:2]
                if isinstance(a, ast.Constant) and isinstance(b, ast.Constant) and isinstance(a.value, str) and isinstance(b.value, str):
                    edits.append({'short': hashlib.md5((a.value+b.value).encode()).hexdigest()[:4],
                                  'full': digest([a.value,b.value]), 'basis': 'literal_old_new'})
    return edits


def action_signature(command, returncode=None, *, invalid=False):
    """Scope-aware shell adaptation of paper Table 1 (not a shell interpreter).

    Unsupported/compound commands retain an opaque full-command hash instead of
    being merged on filenames. Current outcome is ONLY in the effect signature.
    """
    exact = digest(command)
    result = 'ok' if returncode == 0 else 'error' if returncode is not None else 'unknown'
    if invalid:
        return dict(category='invalid', target='@response', scope=exact, pre='invalid:'+exact,
                    effect='invalid:'+exact+':format_error', exact=exact, recognized=False,
                    operations=[('@opaque', 'invalid:'+exact)], outcome=result, edits=[])
    stripped = re.sub(r'^\s*cd\s+(?:/testbed|/app|\.)\s*&&\s*', '', command).strip()
    facts = command_facts(stripped)
    targets = sorted({path(p) for p in FILE.findall(stripped)})
    target = targets[0] if len(targets) == 1 else '@repository'
    edits = literal_edits(command)
    category, scope, recognized = 'opaque', exact, False
    # Whole command patterns rather than token-name presence in printed code.
    if facts['submit']:
        category, scope, recognized = 'finish', '', True
    elif re.match(r'^(?:pip\d*|python\d* -m pip|npm|yarn|pnpm)\s+(?:install|add)\b', stripped):
        category, scope, recognized = 'install', exact, True
    elif re.match(r'^(?:cp|mv|rm|mkdir|touch)\s', stripped) and not re.search(r'&&|;|\n', stripped):
        category, scope, recognized = 'fileop', exact, True
    elif edits or facts['destructive_paths']:
        category = 'modify'
        if len(targets) == 1 and edits:
            scope, recognized = 'replace:'+','.join(e['short'] for e in edits), True
        else:
            # Sed expressions / multi-target Python cannot prove actual old/new.
            scope = 'command:'+exact
    elif facts['edit']:
        category, scope = 'create', 'content:'+exact
    elif facts['test']:
        category, scope, recognized = 'test', exact, True
    elif re.match(r'^(?:python[\d.]*|/\S*/python[\d.]*)\s', stripped):
        category, scope, recognized = 'execute', exact, True
    elif re.match(r'^(?:cat|head|tail|nl|sed)\s', stripped) and len(targets) == 1:
        # The only functional-overlap pipe normalized here is nl | sed -n.
        pipe_view = bool(re.match(r'^nl\s', stripped) and re.search(r'\|\s*sed\s+-n', stripped))
        if not re.search(r'&&|;|\n|[<>]', stripped) and ('|' not in stripped or pipe_view):
            category, scope, recognized = 'view', 'full', True
            match = re.search(r'[\x27\x22](\d+),(\d+)p[\x27\x22]', stripped)
            if match:
                scope = 'partial['+str(int(match[1])//100)+'-'+str(int(match[2])//100)+']'
            elif re.match(r'^head\s', stripped):
                count = re.search(r'-n\s*(\d+)|-(\d+)\b', stripped)
                end = int(next(v for v in count.groups() if v)) if count else 10
                scope = f'partial[0-{end//100}]'
            elif re.match(r'^tail\s', stripped):
                scope = 'tail:'+exact  # No file length available: don't invent buckets.
            elif re.match(r'^sed\s', stripped) and '-n' not in stripped:
                recognized, scope = False, exact
    elif re.match(r'^(?:grep|rg|find|ls)\b', stripped) and not re.search(r'&&|;|\n|[<>]', stripped):
        category, scope, recognized = 'search', exact, True
    pre = f'{category}:{scope}@{target}'
    effect = pre+(':'+result if category in ('test','execute') else '')
    if not recognized:
        operations = [('@opaque', category+':'+exact+':'+result)]
    elif category == 'view':
        operations = [(target, 'Vf' if scope == 'full' else 'V:'+scope)]
    elif category == 'modify':
        operations = [(target, 'M:'+e['short']) for e in edits]
    elif category == 'search':
        operations = [(target, 'S:'+scope+':'+result)]  # Query scope retained (stricter than paper S).
    elif category in ('test','execute'):
        operations = [('@flags', category+':'+result)]
    else:
        operations = [('@flags', category+':'+scope+':'+result)]
    return dict(category=category, target=target, scope=scope, pre=pre, effect=effect,
                exact=exact, recognized=recognized, operations=operations, outcome=result, edits=edits)


class HistorySignature:
    def __init__(self):
        self.files = defaultdict(set)
        self.flags = Counter()
        self.events, self.recognized = 0, 0

    def text(self):
        return '|'.join(name+':'+','.join(sorted(ops)) for name, ops in sorted(self.files.items())) + '|FLAGS:' + str(sorted(self.flags.items()))

    def add(self, descriptor):
        self.events += 1
        self.recognized += descriptor['recognized']
        for target, operation in descriptor['operations']:
            if target == '@flags':
                self.flags[operation] += 1
            else:
                self.files[target].add(operation)


def mode_state(row, mode):
    if mode == 'observable_strict':
        return row['observable_state']
    if mode == 'repository_control':
        return row['repository_state']
    if mode == 'guarded_pre':
        return digest([row['abstract_state'], row['repository_state']])
    return row['abstract_state']


def estimate(rows, mode='abstract_pre', *, gamma=1., prior_count=2., normalize=False):
    """Two passes; Eq 11 smooths V only. No reward fabrication or Q prior fill.

    A cumulative SET abstraction can revisit a state; sample its FIRST state visit
    per episode, making N(s) a rollout count rather than repeated decisions. Later
    visits still get an estimate if that action has empirical first-visit support.
    """
    if mode not in MODES or not math.isfinite(gamma) or not 0 < gamma <= 1 or not math.isfinite(prior_count) or prior_count < 0:
        raise ValueError('Unknown mode, gamma outside (0,1], or invalid prior count')
    groups, first, seen = defaultdict(list), {}, set()
    episode_rewards, last_step = {}, defaultdict(int)
    for r in rows:
        if r['reward'] is not None:
            if (r['namespace'],r['episode']) in episode_rewards and episode_rewards[r['namespace'],r['episode']] != r['reward']:
                raise ValueError('Inconsistent terminal reward within episode')
            episode_rewards[(r['namespace'], r['episode'])] = r['reward']
        last_step[r['episode']] = max(last_step[r['episode']], r['step'])
    prior_values = defaultdict(list)
    for (ns, _), reward in episode_rewards.items():
        prior_values[ns].append(reward)
    priors = {ns: mean(v) for ns, v in prior_values.items()}
    action_key = 'action_effect' if mode == 'abstract_effect' else 'action_pre'
    for r in sorted(rows, key=lambda r: (r['episode'], r['step'])):
        key = (r['namespace'], mode_state(r, mode))
        visit = (r['episode'], key)
        eligible = r['reward'] is not None and visit not in seen
        first[r['id']] = eligible
        if eligible:
            seen.add(visit)
            groups[key].append((r, gamma**(last_step[r['episode']]-r['step'])*r['reward']))
    tables = {}
    for key, samples in groups.items():
        returns = [g for _, g in samples]
        branches = defaultdict(list)
        for r, g in samples:
            branches[r[action_key]].append(g)
        q = {a:mean(v) for a,v in branches.items()}
        v, n, prior = mean(returns), len(samples), priors[key[0]]
        vp = (n*v+prior_count*prior)/(n+prior_count)
        members = [r for r,_ in samples]
        observable = len({r['observable_state'] for r in members})
        repos = len({r['repository_state'] for r in members})
        comparison = len(branches)>1 and max(returns)>min(returns)
        distinction = comparison and max(q.values())-min(q.values()) > 1e-12
        pre_actions = len({r['action_pre'] for r in members})
        support = ('singleton' if n==1 else 'same_action_repeated' if len(branches)==1
                   else 'different_actions_same_return' if max(returns)==min(returns)
                   else 'different_actions_return_variation')
        tables[key] = dict(group_id=digest([mode,key]), namespace=key[0], state_id=key[1],
            samples=n, episodes=[r['episode'] for r in members],
            members=[r['id'] for r in members], task=members[0]['task'], batch=members[0]['batch'],
            q=q, action_counts={a:len(g) for a,g in branches.items()},
            V=v, V_prior=prior, V_smoothed=vp, return_min=min(returns), return_max=max(returns),
            support=support, different_action_and_return=comparison, action_means_differ=distinction,
            distinct_pre_actions=pre_actions, outcome_only_branching=len(branches)>1 and pre_actions==1,
            strict_observable_ids=observable, repository_ids=repos,
            observable_reference=members[0]['observable_state'] if observable==1 else None,
            context_ids=len({r['context_id'] for r in members}), budget_ids=len({r['budget_id'] for r in members}),
            root_seeds=sorted({r['root_seed'] for r in members}), steps=[r['step'] for r in members],
            modified_repository=any(r['modified_repository'] for r in members),
            all_modified_repository=all(r['modified_repository'] for r in members),
            after_step_zero=all(r['step']>0 for r in members),
            match_tier='recorded_observable_equal' if observable==1 else 'abstract_same_repository' if repos==1 else 'abstract_repository_mismatch',
            all_actions_parsed=all(r['action_parsed'] for r in members),
            full_state_certified=False)
    values = []
    for r in rows:
        key = (r['namespace'], mode_state(r,mode))
        table = tables.get(key)
        q = table['q'].get(r[action_key]) if table else None
        raw = q-table['V'] if q is not None and r['reward'] is not None else None
        smooth = q-table['V_smoothed'] if raw is not None else None
        values.append(dict(id=r['id'], mode=mode, group_id=table['group_id'] if table else None,
            first_visit=first.get(r['id'],False), Q=q, V=table['V'] if table else None,
            V_smoothed=table['V_smoothed'] if table else None,
            A_raw=raw, A_smoothed=smooth, prior_delta=smooth-raw if raw is not None else None,
            empirical_action_comparison=bool(table and table['different_action_and_return'] and table['action_means_differ'] and table['distinct_pre_actions']>1),
            strict_observable_comparison=bool(table and table['strict_observable_ids']==1 and r['observable_state']==table['observable_reference'] and table['different_action_and_return'] and table['action_means_differ'] and table['distinct_pre_actions']>1 and table['all_actions_parsed']),
            support=table['support'] if table else 'no_scored_state',
            estimate_limitation='unobserved_first_visit_action' if q is None else 'retrospective_on_same_rollouts_not_causal',
            full_state_certified=False))
    if normalize:
        for ns in priors:
            selected = [(r,v) for r,v in zip(rows,values) if r['namespace']==ns and v['A_smoothed'] is not None]
            scale = pstdev(v['A_smoothed'] for _,v in selected) if selected else 0
            for _,v in selected:
                v['A_normalized'] = v['A_smoothed']/scale if scale else 0.
    return values, list(tables.values())


def nonzero(value):
    return value is not None and abs(value)>1e-12


def comparison_summary(rows, values, groups):
    selected = list(zip(rows, values))
    def coverage(rs, key):
        yes = [(r,v) for r,v in rs if nonzero(v[key])]
        return dict(decisions=len(yes), episodes=len({r['episode'] for r,_ in yes}),
                    raw_tokens=sum(r['raw_tokens'] for r,_ in yes), valid_tokens=sum(r['valid_tokens'] for r,_ in yes))
    def subset(rs):
        comparisons = [(r,v) for r,v in rs if v['empirical_action_comparison'] and nonzero(v['A_raw'])]
        strict = [(r,v) for r,v in comparisons if v['strict_observable_comparison']]
        added = [(r,v) for r,v in comparisons if not nonzero(r['A_S'])]
        strict_added = [(r,v) for r,v in strict if not nonzero(r['A_S'])]
        def signal(xs):
            return dict(decisions=len(xs), episodes=len({r['episode'] for r,_ in xs}),
                        raw_tokens=sum(r['raw_tokens'] for r,_ in xs), valid_tokens=sum(r['valid_tokens'] for r,_ in xs))
        return dict(total_decisions=len(rs), estimated_decisions=sum(v['A_raw'] is not None for _,v in rs),
            unsupported_action_decisions=sum(v['A_raw'] is None for _,v in rs), total_raw_tokens=sum(r['raw_tokens'] for r,_ in rs),
            total_valid_tokens=sum(r['valid_tokens'] for r,_ in rs), raw=coverage(rs,'A_raw'),
            smoothed=coverage(rs,'A_smoothed'), prior_only=signal([(r,v) for r,v in rs if nonzero(v['A_smoothed']) and not nonzero(v['A_raw'])]),
            prior_sign_flips=sum(nonzero(v['A_raw']) and nonzero(v['A_smoothed']) and v['A_raw']*v['A_smoothed']<0 for _,v in rs),
            empirical_action_comparison=signal(comparisons), observable_strict_comparison=signal(strict),
            additional_vs_GiGPO=signal(added), additional_observable_strict_vs_GiGPO=signal(strict_added),
            smoothed_additional_vs_episode=signal([(r,v) for r,v in rs if nonzero(v['A_smoothed']) and not nonzero(r['A_E'])]),
            sign_disagreements_with_AS=sum(nonzero(v['A_raw']) and nonzero(r['A_S']) and v['A_raw']*r['A_S']<0 for r,v in rs),
            sign_disagreements_with_AE=sum(nonzero(v['A_raw']) and nonzero(r['A_E']) and v['A_raw']*r['A_E']<0 for r,v in rs),
            mean_abs_raw_minus_AS=mean(abs(v['A_raw']-r['A_S']) for r,v in rs if v['A_raw'] is not None) if any(v['A_raw'] is not None for _,v in rs) else None)
    return dict(groups=len(groups), singleton_groups=sum(g['samples']==1 for g in groups),
        matched_groups=sum(g['samples']>1 for g in groups), same_action_repeated_groups=sum(g['support']=='same_action_repeated' for g in groups),
        branch_and_return_groups=sum(g['different_action_and_return'] for g in groups),
        action_mean_difference_groups=sum(g['action_means_differ'] for g in groups),
        noninitial_branch_and_return_groups=sum(g['after_step_zero'] and g['different_action_and_return'] for g in groups),
        modified_repository_branch_and_return_groups=sum(g['all_modified_repository'] and g['different_action_and_return'] for g in groups),
        strict_noninitial_action_comparison_groups=sum(g['after_step_zero'] and g['strict_observable_ids']==1 and g['action_means_differ'] and g['distinct_pre_actions']>1 and g['all_actions_parsed'] for g in groups),
        outcome_only_branch_groups=sum(g['outcome_only_branching'] for g in groups),
        repeated_state_decisions=sum(not v['first_visit'] for v in values),
        all=subset(selected), after_step_zero=subset([(r,v) for r,v in selected if r['step']>0]),
        modified_repository=subset([(r,v) for r,v in selected if r['modified_repository']]))
