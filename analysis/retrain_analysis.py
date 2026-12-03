"""
Complete analysis of suite retraining (new protocol) + merge with new_archs/maze_heist:
- Table per game/config (stoch, det, gap, n)
- New global ranking (3-game suite average) vs old ranking (Section 3.7)
- Writes results/retrain_analysis.json
"""
import json
import os

import numpy as np

base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(*rel):
    with open(os.path.join(base, *rel), encoding='utf-8') as f:
        return json.load(f)


retr = load('results', 'retrain_results.json')
reev = load('results', 're_eval_results.json')
# Section 3.7 ranking of the old protocol; its raw logs were deleted, so the values
# live in results/legacy_records.json rather than in code.
old_global = load('results', 'legacy_records.json')['global_ranking_top10_3_7']

def aggregate(entries, prefix_filter=None):
    rows = {}
    for k, v in entries.items():
        if 'error' in v:
            continue
        if prefix_filter and not k.startswith(prefix_filter):
            continue
        gk = k.rsplit('_seed', 1)[0]
        rows.setdefault(gk, []).append(v)
    out = {}
    for gk, vs in rows.items():
        out[gk] = {
            'stoch': round(float(np.mean([v['stoch_unseen'] for v in vs])), 2),
            'std': round(float(np.std([v['stoch_unseen'] for v in vs])), 2),
            'det': round(float(np.mean([v['det_unseen'] for v in vs])), 2),
            'gap': round(float(np.mean([v['gen_gap'] for v in vs])), 2),
            'n': len(vs),
        }
    return out

games = ['bossfight', 'starpilot', 'dodgeball']
suite = {g: aggregate(retr, g) for g in games}

print('=' * 78)
print('SUITE RETRAIN — per game (new protocol: 30 eps stoch/det + gap)')
print('=' * 78)
for g in games:
    print(f'\n{g.upper()}')
    for gk in sorted(suite[g], key=lambda x: -suite[g][x]['stoch']):
        r = suite[g][gk]
        print(f"  {gk:32s} stoch={r['stoch']:5.2f}±{r['std']:.2f}  det={r['det']:5.2f}  gap={r['gap']:+.2f}  n={r['n']}")

# NEW global ranking: architecture = simple average across 3 games (same rule as Section 3.7)
def arch_of(gk):
    # bossfight_cnn_classic -> cnn_classic ; bossfight_wm_vae -> wm_vae
    return gk.split('_', 1)[1]

glob_new = {}
for a in sorted(set(arch_of(gk) for g in games for gk in suite[g])):
    vals = [suite[g][f'{g}_{a}']['stoch'] for g in games if f'{g}_{a}' in suite[g]]
    if len(vals) == 3:
        glob_new[a] = round(float(np.mean(vals)), 2)

print('\n' + '=' * 78)
print('NEW GLOBAL RANKING (suite retrain, 3 games average) vs OLD (Section 3.7)')
print('=' * 78)
print(f"{'architecture':20s} {'new':>6s} {'old':>7s} {'delta':>7s}")
for a in sorted(glob_new, key=lambda x: -glob_new[x]):
    old = old_global.get(a, None)
    print(f"  {a:18s} {glob_new[a]:6.2f} {old if old is not None else '—':>7} "
          f"{glob_new[a]-old:+.2f}" if old is not None else f"  {a:18s} {glob_new[a]:6.2f}       —       —")

# general merge: retrain + new_archs + maze_heist into a single dict (for scorecard)
merged = {}
merged.update(reev)
merged.update({k: v for k, v in retr.items() if 'error' not in v})
ok_total = len(merged)
print(f"\nMERGE: {ok_total} models evaluated under new protocol "
      f"({len([v for v in reev.values() if 'error' not in v])} re-eval + "
      f"{len([v for v in retr.values() if 'error' not in v])} retrain)")

# gen gap: memorization (high gap) vs generalization
print('\nGEN GAP — top 5 largest (relative memorization) and top 5 smallest')
allg = aggregate(merged)
by_gap = sorted(allg.items(), key=lambda kv: -kv[1]['gap'])
for gk, r in by_gap[:5]:
    print(f"  {gk:34s} gap={r['gap']:+.2f} stoch={r['stoch']:.2f}")
print('  ...')
for gk, r in by_gap[-5:]:
    print(f"  {gk:34s} gap={r['gap']:+.2f} stoch={r['stoch']:.2f}")

with open(os.path.join(base, 'results', 'retrain_analysis.json'), 'w', encoding='utf-8') as f:
    json.dump({'suite_by_game': suite, 'global_new': glob_new, 'global_old': old_global}, f, indent=2)
print('\nSaved: results/retrain_analysis.json')
