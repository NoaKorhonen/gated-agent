"""Phase 2 report: markdown + CSV/JSON + static PNG charts in reports/phase2/.

Chart style: one y-axis, thin marks, recessive grid, direct labels instead of legends where
lines end far apart, categorical colours in a fixed order (blue, orange, aqua), text in
text colours (never series colours).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

DISCLAIMER = "> Paper portfolio only. Not investment advice. All numbers are after costs."


def _style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, length=0)


def _pct(x: float) -> str:
    return f"{x:+.1%}"


def chart_equity(eq: pd.DataFrame, path: Path) -> None:
    idx = eq / eq.iloc[0] * 100
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=150)
    labels = {"spy": ("SPY buy & hold", ORANGE), "equal_weight": ("Equal-weight buy & hold", AQUA),
              "strategy": ("Strategy", BLUE)}
    for col, (name, color) in labels.items():
        ax.plot(idx.index, idx[col], color=color, linewidth=2)
        ax.annotate(f"{name}  {idx[col].iloc[-1] - 100:+.1f}%", (idx.index[-1], idx[col].iloc[-1]),
                    xytext=(6, 0), textcoords="offset points", va="center", color=TEXT, fontsize=9)
    ax.set_title("Dev period 2012-2023: growth of 100 (after costs)", loc="left", color=TEXT, fontsize=11)
    _style(ax)
    fig.tight_layout()
    fig.subplots_adjust(right=0.75)
    fig.savefig(path)
    plt.close(fig)


def chart_final(eq: pd.DataFrame, path: Path) -> None:
    """Locked period: benchmarks in colour, the rules in blue, candidates as thin blue lines."""
    idx = eq / eq.iloc[0] * 100
    idx.index = pd.to_datetime(idx.index)
    main = {"SPY": ("SPY buy & hold", ORANGE), "equal weight": ("Equal-weight buy & hold", AQUA),
            "current rules": ("Current rules", BLUE)}
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=150)
    for col in idx:
        name, color = main.get(col, (col, BLUE))
        thin = col not in main
        ax.plot(idx.index, idx[col], color=color, linewidth=1 if thin else 2, alpha=0.5 if thin else 1)
    gap, y = (idx.max().max() - idx.min().min()) * 0.05, None
    for col in idx.iloc[-1].sort_values().index:  # push labels apart, lowest first
        y = idx[col].iloc[-1] if y is None else max(idx[col].iloc[-1], y + gap)
        ax.annotate(f"{main.get(col, (col,))[0]}  {idx[col].iloc[-1] - 100:+.1f}%", (idx.index[-1], y),
                    xytext=(6, 0), textcoords="offset points", va="center", color=TEXT, fontsize=9)
    ax.set_title(f"Locked period {idx.index[0]:%Y-%m} to {idx.index[-1]:%Y-%m}: growth of 100 (after costs)",
                 loc="left", color=TEXT, fontsize=11)
    _style(ax)
    fig.tight_layout()
    fig.subplots_adjust(right=0.73)
    fig.savefig(path)
    plt.close(fig)


def chart_random(rand: pd.DataFrame, strategy_return: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4), dpi=150)
    ax.hist(rand["total_return"] * 100, bins=40, color=BLUE, edgecolor="white", linewidth=1)
    ax.axvline(strategy_return * 100, color=TEXT, linewidth=2)
    ax.annotate(f"Strategy {strategy_return:+.1%}", (strategy_return * 100, ax.get_ylim()[1] * 0.92),
                xytext=(6, 0), textcoords="offset points", color=TEXT, fontsize=9)
    ax.set_xlabel("Total return of a random-timing run, % (same trades, random days)", color=TEXT2)
    ax.set_ylabel("Runs", color=TEXT2)
    ax.set_title(f"{len(rand)} random-timing runs vs. the strategy (dev period)", loc="left", color=TEXT, fontsize=11)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_windows(w: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=150)
    x = range(len(w))
    bw = 0.27
    series = [("strategy", "Strategy", BLUE), ("spy", "SPY buy & hold", ORANGE),
              ("random_median", "Random timing (median)", AQUA)]
    for k, (col, name, color) in enumerate(series):
        if col in w:
            ax.bar([i + (k - 1) * bw for i in x], w[col] * 100, width=bw, color=color, label=name,
                   edgecolor="white", linewidth=1)
    ax.axhline(0, color=TEXT2, linewidth=1)
    ax.set_xticks(list(x), w["window"])
    ax.set_ylabel("Return in the test year, %", color=TEXT2)
    ax.set_title("Walk-forward test years (each run isolated, after costs)", loc="left", color=TEXT, fontsize=11)
    ax.legend(frameon=False, ncols=3, loc="upper left", bbox_to_anchor=(0, -0.08), labelcolor=TEXT)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_report(result: dict, out_dir: Path, meta: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    full, w = result["full"], result["windows"]
    s, spy, ew, rnd = full["strategy"], full["spy_buy_hold"], full["equal_weight_buy_hold"], full["random_timing"]

    (out_dir / "summary.json").write_text(json.dumps({"meta": meta, **full}, indent=2) + "\n", encoding="utf-8",
                                          newline="\n")
    w.to_csv(out_dir / "windows.csv", index=False, lineterminator="\n", float_format="%.6f")
    chart_equity(result["equity"], out_dir / "equity.png")
    chart_random(result["random_full"], s["total_return"], out_dir / "random_timing.png")
    chart_windows(w, out_dir / "windows.png")

    beats_spy = (w["strategy"] > w["spy"]).sum()
    sig_windows = (w["p_value"] < 0.05).sum() if "p_value" in w else 0
    verdict = [
        f"- Beats SPY buy & hold over the dev period: **{'yes' if s['total_return'] > spy['total_return'] else 'no'}** "
        f"({_pct(s['total_return'])} vs {_pct(spy['total_return'])}).",
        f"- Beats equal-weight buy & hold: **{'yes' if s['total_return'] > ew['total_return'] else 'no'}** "
        f"({_pct(ew['total_return'])}).",
        f"- Beats random timing of the same trades: **{'yes' if rnd['p_value'] < 0.05 else 'no'}** "
        f"(share of {rnd['n_runs']} random runs at least as good: {rnd['p_value']:.1%}; significant if < 5 %).",
        f"- Walk-forward: beats SPY in {beats_spy} of {len(w)} test years; beats random timing "
        f"(p < 5 %) in {sig_windows} of {len(w)}.",
    ]

    def row(name, m, extra=""):
        return (f"| {name} | {_pct(m['total_return'])} | {_pct(m['cagr'])} | {_pct(m['max_drawdown'])} | "
                f"{m['sharpe']:.2f} | {extra} |")

    wt = ["| test year | strategy | SPY | equal weight | random median | p-value vs random | round trips | exposure |",
          "|---|---|---|---|---|---|---|---|"]
    for r in w.itertuples():
        pv = f"{r.p_value:.1%}" if hasattr(r, "p_value") and pd.notna(r.p_value) else "n/a"
        rm = _pct(r.random_median) if hasattr(r, "random_median") and pd.notna(r.random_median) else "n/a"
        wt.append(f"| {r.window} | {_pct(r.strategy)} | {_pct(r.spy)} | {_pct(r.equal_weight)} | {rm} | {pv} | "
                  f"{r.round_trips} | {r.exposure:.0%} |")

    assets = " · ".join(f"{t} {_pct(v)}" for t, v in full["per_asset_buy_hold"].items())
    md = f"""# Phase 2 report: rules vs. benchmarks (dev period)

{DISCLAIMER}

Period: {s['start']} – {s['end']} (dev only; the locked final-test period was not loaded).
Rules: `config/rules.yaml` (baseline). Data sha256: `{meta['data_sha256'][:16]}…`.
Costs: 0.10 % commission + 0.05 % slippage per fill. Random runs: {rnd['n_runs']} (seeded).

## Verdict

{chr(10).join(verdict)}

## Whole dev period

| | total return | CAGR | max drawdown | Sharpe | notes |
|---|---|---|---|---|---|
{row('Strategy', s, f"{s['n_round_trips']} round trips, avg exposure {s['avg_exposure']:.0%}")}
{row('SPY buy & hold', spy)}
{row('Equal-weight buy & hold (8 ETFs)', ew)}

Random timing (same trades on random days): median {_pct(rnd['random_median'])},
5–95 % range {_pct(rnd['random_p05'])} … {_pct(rnd['random_p95'])}.

Costs: commission ${full['costs']['commission']:,.0f} on ${full['costs']['traded_value']:,.0f} traded;
slippage ≈ ${full['costs']['traded_value'] * 0.0005:,.0f} on top (inside fill prices).

Buy & hold per instrument: {assets}

![equity](equity.png)

![random timing](random_timing.png)

## Walk-forward test years

Each year is run on its own: fresh 100,000, indicators warmed up on the previous two years,
trading only inside the test year.

{chr(10).join(wt)}

![windows](windows.png)

## How to read this

- **SPY / equal weight** answer "was it worth trading at all instead of holding?".
- **Random timing** answers "is the *timing* skilful?": it keeps the strategy's instruments,
  number of trades and holding times, so being mostly in cash or picking ETFs is not credited.
- **Exposure** is the average share of the portfolio invested. With a 10 % cap per position and
  few signals the strategy is mostly in cash, so it cannot keep up with buy & hold in a rising
  market even with good timing.
"""
    path = out_dir / "report.md"
    path.write_text(md, encoding="utf-8", newline="\n")
    return path


def write_experiment_report(summary: dict, cfg: dict, out_dir: Path) -> Path:
    """Phase 4: the variant table, mean ± sample SD over independent repeats."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")

    def ms(v, key, fmt):
        m, s = v["mean"].get(key), v["sd"].get(key)
        if m is None:
            return "n/a"
        return fmt(m) + ("" if s is None else f" ± {fmt(s)}")

    pct0 = lambda x: f"{x:.0%}"  # noqa: E731
    pp = lambda x: f"{x * 100:+.2f} pp"  # noqa: E731
    rows = ["| variant | model | harness | repeats | valid answer | valid on 1st try | passes research gate | "
            "passes validation gate | accepted (all 4 gates) | mean research-year gain | model time / repeat | "
            "cost / repeat |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, v in summary["variants"].items():
        rows.append(
            f"| {name} | {v['llm_settings'].get('model', v['llm'])} | {'yes' if v['harness'] else 'no'} | "
            f"{len(v['repeats'])} | {ms(v, 'valid_share', pct0)} | {ms(v, 'valid_first_try_share', pct0)} | "
            f"{ms(v, 'research_pass_share', pct0)} | {ms(v, 'validation_pass_share', pct0)} | "
            f"{ms(v, 'accepted_share', pct0)} | {ms(v, 'mean_research_gain', pp)} | "
            f"{ms(v, 'llm_seconds', lambda x: f'{x:.0f} s')} | {ms(v, 'cost_usd', lambda x: f'${x:.2f}')} |")
    note = f"> **Correction:** {cfg['note']}\n\n" if cfg.get("note") else ""
    fallbacks = sum(r.get("fallback_used", 0) for v in summary["variants"].values() for r in v["repeats"])
    set_aside = summary.get("set_aside_trials", 0)
    total = summary["total_trials"] + summary.get("research_trials", 0) + set_aside
    ideas = ["| variant | accepted proposals | distinct ideas | repeats with an acceptance | the ideas |",
             "|---|---|---|---|---|"]
    for name, v in summary["variants"].items():
        found = v.get("accepted_ideas", [])
        text = "; ".join(f"`{', '.join(f'{p} = {x}' for p, x in i['changes'].items())}` ({i['count']}x)"
                         for i in found)
        ideas.append(f"| {name} | {v.get('accepted_total', 0)} | {len(found)} | "
                     f"{v.get('accepted_repeats', 0)} | {text or '-'} |")
    md = f"""# Phase 4 report: with and without the harness

{DISCLAIMER}

Experiment `{cfg['id']}`: {cfg['repeats']} independent repeats per variant, each one research round
with the full trial budget from the same base rules and an empty history. Values are
**mean ± sample SD over repeats**. Shares are per trial.

{note}{chr(10).join(rows)}

## Accepted proposals, duplicates removed

{chr(10).join(ideas)}

## Notes

- **Total trials so far: {total}** ({summary['total_trials']} in this experiment, {summary.get('research_trials', 0)}
  in `research` runs, {set_aside} in stopped runs that are not compared here). Every one is in a hash-chained log; the more trials, the more likely
  a lucky survivor, which is why the locked period exists.
- "Passes validation gate" = the proposal also beat the current rules on the validation years
  it never saw. "Survives the locked period" is measured once, by `final_eval`, for accepted
  proposals only.
- Mean research-year gain: average change in yearly return vs. current rules, over valid proposals.
- Cost: tokens × list price; output tokens include hidden thinking. Local model cost is $0 (electricity not counted).
- Cloud answers served by a fallback model: {fallbacks}.
"""
    path = out_dir / "report.md"
    path.write_text(md, encoding="utf-8", newline="\n")
    return path
