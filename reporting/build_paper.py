"""Generate a reproducible LaTeX technical preprint (`paper/main.tex`) directly from committed artifacts.

Table rows are built from committed JSON files. The CSV export uses the same rounded values. Supports `--check` for CI.

Usage:
    py -3.10 -m reporting.build_paper
    py -3.10 -m reporting.build_paper --check
"""
import argparse
import json
import os
import sys
from statistics import mean, stdev

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "paper", "main.tex")


def _load(*parts):
    with open(os.path.join(BASE, *parts), encoding="utf-8") as f:
        return json.load(f)


def _tex_escape(s):
    return str(s).replace("_", r"\_")


def build_tex():
    grid = _load("results", "suite_validity_nenv16_grid.json")["responsiveness"]
    mlp_s = _load("results", "suite_validity_nenv16_mlp_scaled.json")
    vae_f = _load("results", "vae_nan_fix.json")
    vit_f = _load("results", "vit_token_pipeline.json")
    sr_fl = _load("results", "symbolic_regression_floor_audit.json")
    extrap = _load("results", "response_extrapolation.json")
    mem_d = _load("jax_port", "artifacts", "memory_collapse_diagnosis.json")
    off_r = _load("results", "offline_rl_responsive.json")

    # Table 1: Response scorecard (sorted by responsive fraction, then TV mean)
    score_rows = []
    for arm, d in grid.items():
        score_rows.append((arm, d["cells_tv_over_0p1"], d["cells"], d["tv_mean"]))
    score_rows.sort(key=lambda r: (-r[1] / r[2], -r[3], r[0]))
    score_rows.extend([
        ("mlp_scaled$^{\\dagger}$", mlp_s["responsiveness"]["cells_tv_over_0p1"],
         mlp_s["responsiveness"]["cells"], mlp_s["responsiveness"]["tv_mean"]),
        ("vit_tokens$^{\\dagger}$", vit_f["grid_responsiveness"]["cells_tv_over_0p1"],
         vit_f["grid_responsiveness"]["cells"], vit_f["grid_responsiveness"]["tv_mean"]),
        ("vae_clamped$^{\\dagger}$", vae_f["responsiveness"]["cells_tv_over_0p1"],
         vae_f["responsiveness"]["cells"], vae_f["responsiveness"]["tv_mean"]),
    ])
    t1 = "\n".join(
        f"    \\texttt{{{_tex_escape(a)}}} & {r}/{n} & {tv:.4f} \\\\"
        for a, r, n, tv in score_rows
    )

    # Table 2: Out-of-support response scaling validation (§21.9 -> §21.11)
    t2_lines = []
    for g in ("bossfight", "dodgeball"):
        for arm in ("classic", "cbam"):
            e = extrap["arms"][g][arm]
            lo, hi = e["measured_tv_ci95"]
            flag = "yes" if e["prediction_inside_ci95"] else "no"
            t2_lines.append(
                f"    \\texttt{{{arm}}} & \\texttt{{{g}}} & {e['budget']//1000}k & "
                f"{e['prior_500k_tv_mean']:.4f} & {e['predicted_tv']:.4f} & "
                f"{e['measured_tv_mean']:.4f} [{lo:.3f}, {hi:.3f}] & "
                f"{e['error_measured_minus_predicted']:+.4f} & {flag} \\\\"
            )
    t2 = "\n".join(t2_lines)

    # Table 3: Recurrent probe & miner collapse diagnosis (§15.7.1)
    t3_lines = []
    for g, arm in [
        ("miner", "classic"), ("miner", "recurrent_lstm"),
        ("miner", "recurrent_lstm_adamw_only"), ("miner", "recurrent_lstm_ln_only"),
        ("miner", "regularized_recurrent_lstm"), ("miner", "recurrent_s5"),
        ("miner", "recurrent_s5_scaled"), ("dodgeball", "recurrent_s5"),
        ("dodgeball", "recurrent_s5_scaled"), ("dodgeball", "recurrent_lstm"),
    ]:
        row = mem_d["summary"][g][arm]
        low, high = row["eval_ci95"]
        tv16 = f"{row['tv16_random_mean']:.4f}" if "tv16_random_mean" in row else "---"
        t3_lines.append(
            f"    \\texttt{{{g}}} & \\texttt{{{_tex_escape(arm)}}} & "
            f"{row['eval_mean']:.2f} [{low:.2f}, {high:.2f}] & {row['tv0_mean']:.4f} & {tv16} \\\\"
        )
    t3 = "\n".join(t3_lines)

    # Table 4: Responsive Offline RL on Starpilot (§6.3)
    t4_lines = []
    for m in ("dt", "bc", "iql", "cql"):
        s = off_r["summary"][m]
        lo, hi = s["vs_random_stoch"]["ci95"]
        det_lo, det_hi = s["vs_random_det"]["ci95"]
        t4_lines.append(
            f"    \\texttt{{{m.upper()}}} & {s['stoch_mean']:.2f} & "
            f"{s['vs_random_stoch']['mean']:+.2f} [{lo:+.2f}, {hi:+.2f}] & "
            f"{s['det_mean']:.2f} & {s['vs_random_det']['mean']:+.2f} [{det_lo:+.2f}, {det_hi:+.2f}] & "
            f"{s['tv_mean']:.4f} & {s['responsive_seeds']}/3 \\\\"
        )
    t4 = "\n".join(t4_lines).replace("-0.00 [", "0.00 [")

    # Conditional variation over datasets. Episodes are nested observations.
    replication = _load("results", "independent_bc.json")
    rows = replication["rows"]
    seeds = [r["dataset"]["seed"] for r in rows]
    if seeds != list(range(142, 147)) or len({r["dataset"]["sha256"] for r in rows}) != 5:
        raise ValueError("Expected five distinct datasets, seeds 142 through 146")
    if any(len(r["returns"]) != 100 for r in rows):
        raise ValueError("Expected 100 episodes per dataset")
    scores = [mean(r["returns"]) for r in rows]
    baseline = _load("results", "random_floor_sb3.json")["starpilot|easy"]["42"]
    if len(baseline) != 100 or replication["eval_seed"] != 1042:
        raise ValueError("The baseline and learner must use 100 episodes at seed 1042")
    floor = mean(baseline)
    t5 = "\n".join(
        f"    {seed} & {row['dataset']['n_steps']:,} & {score:.3f} & "
        f"{score-floor:+.3f} & {row['response']['max_pairwise_tv']:.4f} \\\\"
        for seed, row, score in zip(seeds, rows, scores)
    )

    cov = sr_fl["coverage"]
    p1p = sr_fl["P1_pooled"]
    p1g = sr_fl["P1_per_game"]
    esum = extrap["summary"]

    return rf"""% Auto-generated by reporting/build_paper.py from committed repository artifacts.
% Do not hand-edit numbers; regenerate with `py -3.10 -m reporting.build_paper`.
\documentclass[11pt,a4paper]{{article}}
\usepackage[margin=2.2cm]{{geometry}}
\usepackage{{booktabs}}
\usepackage{{amsmath,amssymb}}
\usepackage[hidelinks]{{hyperref}}
\usepackage{{xcolor}}
\definecolor{{ink}}{{RGB}}{{14,66,84}}
\usepackage{{sectsty}}
\sectionfont{{\color{{ink}}\large}}
\setlength{{\parindent}}{{0pt}}
\setlength{{\parskip}}{{5pt}}
\renewcommand{{\arraystretch}}{{1.08}}
\usepackage{{microtype}}

\begin{{document}}
{{\color{{ink}}\small\bfseries PROCGEN \quad / \quad TECHNICAL REPORT \hfill v1.1.0 \quad December 14, 2026}}
\par\medskip
{{\color{{ink}}\LARGE\bfseries\raggedright Observation-Conditioning Collapse, Random-Policy Floors, and Architectural Identification in Low-Budget Procgen Reinforcement Learning\par}}
\medskip
Pedro Morato Lahoz \hfill \url{{https://github.com/PedroM2626/RL-Experiments-Lab}}

\section*{{Abstract}}
A policy can earn rewards with little observable response to the screen. In a low-budget
Procgen audit, 47 of 48 single-stream PPO runs showed weak conditioning. With 16 parallel
environments, response varied across architectures. We examine three ways to interpret
these differences. First, only {cov['rows_by_verdict']['above']} of {cov['total_rows']}
rows in a separate JAX analysis belong to groups classified above a uniform-random baseline.
Second, log-linear response fits extrapolated to four larger budgets with mean absolute
error {esum['mae_vs_prediction']:.4f}. Third, a recurrent initialization change increased
mean return on \texttt{{miner}}. A follow-up with five separately collected datasets
measures how behavioral cloning varies under one fixed teacher.

\section{{Study design and measures}}
Procgen generates levels procedurally. Our PyTorch experiments use Stable-Baselines3
PPO on RGB frames. The main comparison uses 16 environments, 256 steps per
environment per update, three games and five training seeds per arm. The nominal
100k budget is rounded to complete rollouts. Separate JAX/Flax experiments probe
recurrent networks and the sensitivity of regression analyses to task difficulty.
Section numbers prefixed with \S{{}} refer to the accompanying repository documentation.

For action distributions $p_i$ on the initial frames of five games (maze, heist,
bossfight, starpilot and dodgeball), we measure
\[
   T = \max_{{i<j}} \tfrac12 \sum_a |p_i(a)-p_j(a)|.
\]
We classify a policy as responsive when $T\geq 0.1$. The probe can detect variation
between games even when actions within a game are insensitive to the state.
For return comparisons we use undiscounted episode rewards and report the
evaluation mode. Seed-level comparisons subtract the corresponding uniform-random
mean before averaging. Intervals are nominal two-sided 95\% Student $t$ intervals
over seeds where indicated.

\section*{{Reading the evidence}}
Tables 1--3 cover visual response, extrapolation and recurrent ablations.
Tables 4--5 distinguish learner variation on one archived dataset from variation
across fresh collections. The final section describes threats to validity and
how to regenerate the tables from the archived data.

\clearpage
\section{{Observation-Conditioning Scorecard}}
Across 16 arms, three games and five seeds at 100k steps, we observed 239 of
240 planned runs. The fraction reaching the response threshold varied across visual front ends
(Table~\ref{{tab:scorecard}}). Opt-in diagnostic arms ($\dagger$) test input scaling
(\texttt{{mlp\_scaled}}), token-pipeline redesign (\texttt{{vit\_tokens}}), and bounded posterior
log-variance (\texttt{{vae\_clamped}}) as interventions. The VAE denominator excludes one failed run.

\begin{{table}}[h]
\centering
\caption{{Cross-game response scorecard under the responsive $16 \times 256$ recipe (100k steps).}}
\label{{tab:scorecard}}
\begin{{tabular}}{{lrr}}
\toprule
Architecture & Responsive cells & Cross-game TV mean \\
\midrule
{t1}
\bottomrule
\end{{tabular}}
\end{{table}}

\section{{Random-Policy Floor Audit of Symbolic Regression (\S21.10)}}
Auditing all {cov['total_rows']} JAX-port cells of \S21 against same-protocol uniform-random
baselines shows that {cov['rows_by_verdict']['above']} rows ({cov['groups_by_verdict']['above']}/{cov['total_groups']}
arm-groups) belong to above-random groups, {cov['rows_by_verdict']['at']} are inconclusive, and {cov['rows_by_verdict']['below']}
fall below it. On raw return, the pooled linear protocol coefficient on \texttt{{memory}} is
{p1p['all_825_raw']['linear_protocol_coefs']['memory']:+.4f}, but subtracting the random floor
flips it to {p1p['all_825_excess']['linear_protocol_coefs']['memory']:+.4f}
({p1p['above_only_excess']['linear_protocol_coefs']['memory']:+.4f} on above-random rows, CV
$R^2 = {p1p['above_only_excess']['linear_protocol']['r2']:.4f}$). Likewise, \texttt{{heist}}'s
apparent negative slope ({p1g['all_raw']['heist']['slope_per_decade']:+.4f}/decade, 0/120 rows
above random) flips to {p1g['all_excess']['heist']['slope_per_decade']:+.4f}/decade on excess
return, consistent with the \texttt{{easy}}$\to$\texttt{{hard}} drop in the random floor.
Classifying architecture families from return profiles built with $k$ seeds per configuration in two strata (\texttt{{starpilot/main}}, \texttt{{dodgeball/main}})
yields family identification accuracy ({sr_fl['P2_strata_split']['pooled_learned_j1']['k=1']['accuracy']:.4f}
at $k=1$, {sr_fl['P2_strata_split']['pooled_learned_j1']['k=4']['accuracy']:.4f} at $k=4$ vs.\
chance $0.1111$).

\clearpage
\section{{Out-of-Support Validation of the Response Scaling Law (\S21.9--\S21.11)}}
Section~21.9 fitted $\text{{TV}}(N) = a + b \log_{{10}} N$ over 100k--500k steps and extrapolated
the budget required to reach mean TV $0.5$. Testing {esum['cells_tested']} new runs (four conditions, five seeds each) at
1.0M (\texttt{{bossfight}}) and 1.25M (\texttt{{dodgeball}}) steps yields MAE
{esum['mae_vs_prediction']:.4f}, with {esum['monotone_above_500k_count']}/4 mean responses increasing
past 500k and {esum['within_ci95_count']}/4 predictions landing inside the measured
95\% CI (Table~\ref{{tab:extrap}}).

\begin{{table}}[h]
\centering
\caption{{Out-of-support validation of the \S21.9 log-linear response law (5 seeds per cell, $16\times 256$).}}
\label{{tab:extrap}}
\small\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{lllrrrrl}}
\toprule
Arm & Game & Budget & TV@500k & Pred.\ TV & Meas.\ TV [95\% CI] & Error & In CI \\
\midrule
{t2}
\bottomrule
\end{{tabular}}
\end{{table}}

\section{{Recurrent Response Probe and \texttt{{miner}} Collapse (\S15.7.1)}}
We trained each arm for 200k steps in memory mode and evaluated it on
100 unseen episodes per seed. Table~\ref{{tab:memory}} reports three-seed means
and nominal 95\% intervals for return.

\textbf{{Initialization.}} Two cascaded S5 layers initialized with
\texttt{{normal(0.01)}} and $D_{{\rm skip}}=0$ produced very small initial features
(maximum absolute value {mem_d['birth_signal_stats']['recurrent_s5']['feature_abs_max']:.1e}).
Switching to LeCun initialization and $D_{{\rm skip}}=1$ increased mean
\texttt{{miner}} return from {mem_d['summary']['miner']['recurrent_s5']['eval_mean']:.2f}
to {mem_d['summary']['miner']['recurrent_s5_scaled']['eval_mean']:.2f}. The
two changes were tested together.

\textbf{{Probe timing.}} After 16 random actions on \texttt{{dodgeball}}, mean
LSTM response crossed the threshold that it fell below at initialization.
This comparison changes both the observation and the hidden state.

\textbf{{Regularization.}} Applying LayerNorm to the hidden carry with Adam
reproduced the low mean return of the regularized LSTM on \texttt{{miner}}.
AdamW alone yielded a mean near the original LSTM. These estimates are
specific to this task and update budget.

\begin{{table}}[h]
\centering
\caption{{Return and response at reset and after 16 random actions. A dash indicates no warm-up probe.}}
\label{{tab:memory}}
\small\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{llrrr}}
\toprule
Game & Arm & Return [95\% CI] & \texttt{{tv0}} & \texttt{{tv16}} (random) \\
\midrule
{t3}
\bottomrule
\end{{tabular}}
\end{{table}}

\clearpage
\section{{Offline learning on one shared dataset (\S6.3)}}
We trained behavioral cloning (BC), implicit Q-learning (IQL), conservative Q-learning
(CQL) and a Decision Transformer (DT) on the same 100k transitions from
\texttt{{starpilot}} (70\% responsive $16\times 256$ PPO teacher at eval {off_r['teacher']['eval_100_stoch']:.2f}
and TV {off_r['teacher']['response']['max_pairwise_tv']:.4f}, 30\% uniform random, dataset mean
{off_r['dataset']['mean_episode_return']:.2f}). Eleven of twelve offline runs reached TV $\ge 0.1$ and
BC, IQL and CQL have positive lower interval bounds in stochastic evaluation
(Table~\ref{{tab:offline}}). All four deterministic difference intervals include zero.
These data establish neither equivalence to random play nor a ranking of the methods.

\begin{{table}}[h]
\centering
\caption{{Offline RL on \texttt{{starpilot}} (3 seeds, 100 unseen episodes, paired against random floor).}}
\label{{tab:offline}}
\small\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{lrlrlrr}}
\toprule
Method & Stoch & Stoch $-$ random [95\% CI] & Det & Det $-$ random [95\% CI] & TV & Resp. \\
\midrule
{t4}
\bottomrule
\end{{tabular}}
\end{{table}}

The archived collector seeded NumPy and Torch but omitted the action-space seed.
Its evaluation also reset a vectorized environment after automatic resets.
The recorded results remain available for analysis. Their exact replay and
episode-by-episode alignment with the baseline cannot be guaranteed.

\section{{Behavioral cloning across independent collections}}
We trained one PPO teacher for {replication['teacher']['actual_steps']:,} environment steps
(seed 42). Each collection used a separate environment and random stream with
the same 70/30 teacher--uniform mixture and the same pool of 200 training levels.
We fixed BC initialization and minibatch sampling (seed 42), trained for 3,000 updates
per dataset and evaluated each policy stochastically for 100 episodes with seed 1042.
The action space was seeded explicitly and the evaluator used automatic resets.

\begin{{table}}[h]
\centering
\caption{{Separately collected Starpilot datasets. Differences use one fixed random mean of {floor:.3f}.}}
\label{{tab:independent}}
\begin{{tabular}}{{rrrrr}}
\toprule
Collection seed & Transitions & BC return & BC $-$ random & Cross-game TV \\
\midrule
{t5}
\bottomrule
\end{{tabular}}
\end{{table}}

Mean BC return was {mean(scores):.3f} (sample SD {stdev(scores):.3f}, range
{min(scores):.3f}--{max(scores):.3f}). The unit of replication is a dataset.
The five means share a teacher, evaluation seed and random comparator.
Treating all 500 episodes as independent replicates would overstate precision.

\clearpage
\section{{Limitations and threats to validity}}
\textbf{{Measurement.}} An initial-frame response can reflect background changes or game
identity. The maximum over pairs depends on the selected games and the threshold.
For CQL the probe uses a softmax over action values. Recurrent responses depend
on warm-up duration and the policy used during warm-up. A low score alone cannot
establish that observations are ignored throughout an episode.

\textbf{{Statistical uncertainty.}} Most comparisons use three to five seeds. The reported
intervals are unadjusted for multiple comparisons. Several hypotheses were developed
after inspecting earlier runs. The four extrapolations cover two games and two
architectures, and measured-mean intervals omit uncertainty in the fitted curve.
Agreement with those intervals provides limited evidence about future tasks.

\textbf{{Protocol and selection.}} Tables combine studies with distinct budgets,
training stacks and level distributions. The floor audit assigns group verdicts
to rows, so the rows are correlated. A failed VAE run reduces coverage.
Online teacher performance and offline dataset returns use different policies and
sampling schemes. Changing both game and data collection between offline studies
precludes attributing their differences to the teacher alone.

\textbf{{External validity.}} The five new collections test one game, one teacher and
one learner configuration. They can share levels and trajectories. They estimate
variation with collection seed, excluding variation across teacher
training runs, learner initializations and test seeds. The fixed baseline is itself
estimated. No equivalence margin or confirmatory significance test was specified.

\section{{Reproducibility}}
From the release root, run \texttt{{python -m reporting.reproduce}} with Python 3.10.
This reconstructs the five CSV tables and verifies the manuscript against archived
JSON. The release includes per-episode BC returns and transition hashes. Full
transition buffers and teacher weights are regenerated by
\texttt{{python -m experiments.independent\_bc}}. GPU libraries and hardware
can affect training trajectories. See \texttt{{docs/publication.md}} for the environment,
artifact map and commands.

\section*{{References}}
K. Cobbe, C. Hesse, J. Hilton and J. Schulman (2020).
Leveraging Procedural Generation to Benchmark Reinforcement Learning. ICML.

R. Agarwal, M. Schwarzer, P. S. Castro, A. Courville and M. G. Bellemare (2021).
Deep Reinforcement Learning at the Edge of the Statistical Precipice. NeurIPS.

\end{{document}}
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    tex = build_tex()
    if args.check:
        with open(args.out, encoding="utf-8") as f:
            committed = f.read()
        if committed != tex:
            print(f"ERROR: {args.out} is out of date; run `py -3.10 -m reporting.build_paper`")
            sys.exit(1)
        print(f"OK: {args.out} matches committed artifacts")
        return

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(tex)
    print(f"Wrote {args.out} ({len(tex)} bytes)")


if __name__ == "__main__":
    main()
