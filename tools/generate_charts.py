"""Generate dual-theme dark/light portfolio charts directly from committed ``results/*.json``.

This module is strictly a developer/documentation utility and is never imported by ``copilot/``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_ROOT = Path(__file__).resolve().parent.parent
_RESULTS = _ROOT / "results"
_ASSETS = _ROOT / "assets"

THEMES = {
    "dark": {
        "bg": "#0D1117",
        "panel": "#161B22",
        "border": "#30363D",
        "text": "#E6EDF3",
        "muted": "#8B949E",
        "grid": "#21262D",
        "accent": "#38BDF8",
        "accent_alt": "#2DD4BF",
        "warn": "#F59E0B",
        "danger": "#F87171",
        "baseline": "#6E7681",
        "neutral": "#484F58",
    },
    "light": {
        "bg": "#FFFFFF",
        "panel": "#F6F8FA",
        "border": "#D0D7DE",
        "text": "#1F2328",
        "muted": "#59636E",
        "grid": "#EAEEF2",
        "accent": "#0969DA",
        "accent_alt": "#0D9488",
        "warn": "#B45309",
        "danger": "#CF222E",
        "baseline": "#8C959F",
        "neutral": "#AFB8C1",
    },
}


def _load(name: str) -> dict:
    return json.loads((_RESULTS / name).read_text(encoding="utf-8"))


def _style_axes(ax, theme: dict[str, str], *, grid_axis: str = "x") -> None:
    ax.set_facecolor(theme["panel"])
    ax.tick_params(colors=theme["text"], labelsize=10)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color(theme["border"])
    ax.grid(True, axis=grid_axis, color=theme["grid"], linewidth=0.8, linestyle="--", alpha=0.85)
    ax.set_axisbelow(True)


def render_hero_ablation(mode: str) -> Path:
    theme = THEMES[mode]
    official = _load("official_evaluation.json")
    baseline = _load("baseline_by_scenario.json")
    ablation = _load("ablation_ci.json")

    fig = plt.figure(figsize=(12.8, 6.8), dpi=100, facecolor=theme["bg"])
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.35], wspace=0.34, left=0.07, right=0.96, top=0.82, bottom=0.14)
    ax_left = fig.add_subplot(gs[0])
    ax_right = fig.add_subplot(gs[1])

    fig.suptitle(
        "Shopping Copilot — Official Score & Paired-Bootstrap Ablations (200 Public Sessions)",
        color=theme["text"],
        fontsize=15,
        fontweight="bold",
        y=0.95,
    )
    fig.text(
        0.5,
        0.89,
        (
            f"TechnicalScore {official['recommended_technical_score']:.3f} vs "
            f"{baseline['technical_score']:.3f} weak-BM25 baseline "
            f"({official['recommended_technical_score'] / baseline['technical_score']:.2f}x) · "
            "95% CI [0.9547, 0.9711] · 0 LLM tokens"
        ),
        ha="center",
        color=theme["muted"],
        fontsize=10.5,
    )

    # Left panel: Baseline vs Shopping Copilot
    _style_axes(ax_left, theme, grid_axis="y")
    labels = ["Hit@10", "MRR", "Efficiency", "Technical\nScore"]
    base_vals = [
        baseline["hit_rate_at_10"],
        baseline["mrr"],
        baseline["efficiency"],
        baseline["technical_score"],
    ]
    agent_vals = [
        official["hit_rate_at_10"],
        official["mrr"],
        official["efficiency"],
        official["recommended_technical_score"],
    ]
    xs = list(range(len(labels)))
    width = 0.36
    bars_b = ax_left.bar(
        [x - width / 2 for x in xs],
        base_vals,
        width=width,
        color=theme["baseline"],
        label="Starter Baseline",
    )
    bars_a = ax_left.bar(
        [x + width / 2 for x in xs],
        agent_vals,
        width=width,
        color=theme["accent"],
        label="Shopping Copilot",
    )
    ax_left.set_xticks(xs)
    ax_left.set_xticklabels(labels, color=theme["text"], fontsize=10)
    ax_left.set_ylim(0, 1.24)
    ax_left.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_left.set_ylabel("Score", color=theme["text"], fontsize=10.5)
    ax_left.set_title("Unmodified Official Evaluator", color=theme["text"], fontsize=12, pad=10)
    ax_left.legend(
        loc="upper center",
        ncol=2,
        frameon=True,
        facecolor=theme["bg"],
        edgecolor=theme["border"],
        labelcolor=theme["text"],
        fontsize=9.2,
    )
    for bar, val in zip(bars_b, base_vals, strict=True):
        ax_left.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.02,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            color=theme["muted"],
            fontsize=8.5,
        )
    for bar, val in zip(bars_a, agent_vals, strict=True):
        ax_left.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.02,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            color=theme["text"],
            fontsize=8.5,
            fontweight="bold",
        )

    # Right panel: Paired-bootstrap ablation forest plot
    _style_axes(ax_right, theme, grid_axis="x")
    items = sorted(ablation["ablations"].items(), key=lambda kv: kv[1]["delta"])
    y_pos = list(range(len(items)))
    ax_right.axvline(0.0, color=theme["muted"], linewidth=1.1, linestyle="-")

    for y, (_name, row) in zip(y_pos, items, strict=True):
        delta = row["delta"]
        low = row["ci95_low"]
        high = row["ci95_high"]
        sig = bool(row["significant"])
        color = theme["danger"] if sig else theme["neutral"]
        ax_right.plot([low, high], [y, y], color=color, linewidth=2.2)
        ax_right.scatter([delta], [y], color=color, s=42, zorder=3)
        if not sig:
            label_x = max(high, 0.0) + 0.012
            ha = "left"
        elif delta < -0.20:
            label_x = high + 0.010
            ha = "left"
        else:
            label_x = low - 0.010
            ha = "right"
        ax_right.text(
            label_x,
            y,
            f"{delta:+.4f}" if sig else f"{delta:+.4f} (ns)",
            va="center",
            ha=ha,
            color=theme["text"] if sig else theme["muted"],
            fontsize=8.5,
        )

    ax_right.set_yticks(y_pos)
    ax_right.set_yticklabels([k for k, _ in items], color=theme["text"], fontsize=9.5)
    ax_right.invert_yaxis()
    ax_right.set_xlim(-0.48, 0.13)
    ax_right.set_xlabel("Delta TechnicalScore (95% Paired Bootstrap CI)", color=theme["text"], fontsize=10.5)
    ax_right.set_title("One-Mechanism-Removed Ablation (20k Resamples)", color=theme["text"], fontsize=12, pad=10)

    fig.text(
        0.5,
        0.03,
        "Source: results/official_evaluation.json, results/baseline_by_scenario.json, results/ablation_ci.json (ns = 95% CI spans zero)",
        ha="center",
        color=theme["muted"],
        fontsize=8.5,
    )

    out = _ASSETS / f"ablation-{mode}.png"
    fig.savefig(out, dpi=100, facecolor=theme["bg"])
    plt.close(fig)
    return out


def render_dense_sweep(mode: str) -> Path:
    theme = THEMES[mode]
    series = [
        ("128D LSA (SVD)", _load("sweep_dense_lsa.json"), theme["warn"], "o"),
        ("384D MiniLM-L6-v2", _load("sweep_dense_mini.json"), theme["accent"], "s"),
        ("768D BGE-base-en-v1.5", _load("sweep_dense_bge.json"), theme["accent_alt"], "^"),
    ]
    weights = [0.15, 0.3, 0.6, 1.0, 1.8, 3.0]
    ref_score = series[0][1]["offline (default)"]["technical_score"]

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=100, facecolor=theme["bg"])
    fig.subplots_adjust(left=0.10, right=0.96, top=0.80, bottom=0.16)
    _style_axes(ax, theme, grid_axis="y")
    ax.grid(True, axis="x", color=theme["grid"], linewidth=0.8, linestyle="--", alpha=0.6)

    ax.axhline(
        ref_score,
        color=theme["text"],
        linestyle="--",
        linewidth=1.4,
        label=f"Lexical-Only Default ({ref_score:.4f})",
    )

    for label, data, color, marker in series:
        scores = [data[f"dense w={w}"]["technical_score"] for w in weights]
        ax.plot(weights, scores, marker=marker, linewidth=2.2, markersize=7, color=color, label=label)
        ax.text(
            weights[-1] + 0.05,
            scores[-1],
            f"{scores[-1]:.4f}",
            va="center",
            ha="left",
            color=color,
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xlim(0.0, 3.35)
    ax.set_ylim(0.920, 0.969)
    ax.set_xlabel("Dense Cosine Blend Weight (w_dense)", color=theme["text"], fontsize=10.5)
    ax.set_ylabel("Official TechnicalScore", color=theme["text"], fontsize=10.5)
    fig.suptitle(
        "Dense Retrieval Weight Sweep Across Three Encoder Tiers",
        color=theme["text"],
        fontsize=14,
        fontweight="bold",
        y=0.94,
    )
    fig.text(
        0.5,
        0.865,
        "Better encoders shrink the regression without crossing the lexical baseline — locating the ceiling in exact attribute constraints",
        ha="center",
        color=theme["muted"],
        fontsize=9.8,
    )
    ax.legend(
        loc="lower left",
        frameon=True,
        facecolor=theme["bg"],
        edgecolor=theme["border"],
        labelcolor=theme["text"],
        fontsize=9.5,
    )
    fig.text(
        0.5,
        0.03,
        "Source: results/sweep_dense_lsa.json, results/sweep_dense_mini.json, results/sweep_dense_bge.json",
        ha="center",
        color=theme["muted"],
        fontsize=8.5,
    )

    out = _ASSETS / f"dense-sweep-{mode}.png"
    fig.savefig(out, dpi=100, facecolor=theme["bg"])
    plt.close(fig)
    return out


def render_clarification_policy(mode: str) -> Path:
    theme = THEMES[mode]
    yield_data = _load("yield_prior.json")["measured"]
    strategies = _load("clarification_strategies.json")

    fig = plt.figure(figsize=(10.5, 5.2), dpi=100, facecolor=theme["bg"])
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.34, left=0.11, right=0.96, top=0.78, bottom=0.16)
    ax_l = fig.add_subplot(gs[0])
    ax_r = fig.add_subplot(gs[1])

    fig.suptitle(
        "Clarification Policy — Catalog Answer Probability & Strategy Comparison",
        color=theme["text"],
        fontsize=14,
        fontweight="bold",
        y=0.94,
    )
    fig.text(
        0.5,
        0.865,
        "Expected Value = P(answered) x E[yield] x Pool Split; pure info-gain trails open/hybrid by missing P(answered)",
        ha="center",
        color=theme["muted"],
        fontsize=9.8,
    )

    # Left: P(answered) across 50,000 products
    _style_axes(ax_l, theme, grid_axis="x")
    attrs = sorted(yield_data.items(), key=lambda kv: kv[1], reverse=True)
    y_idx = list(range(len(attrs)))
    names = [k for k, _ in attrs]
    probs = [v for _, v in attrs]
    colors = [theme["warn"] if k == "size" else theme["accent"] for k in names]
    bars = ax_l.barh(y_idx, probs, color=colors, height=0.6)
    ax_l.set_yticks(y_idx)
    ax_l.set_yticklabels(names, color=theme["text"], fontsize=10)
    ax_l.invert_yaxis()
    ax_l.set_xlim(0, 1.16)
    ax_l.set_xlabel("P(target discloses attribute)", color=theme["text"], fontsize=10)
    ax_l.set_title("50,000-Item Catalog Yield Prior", color=theme["text"], fontsize=11.5, pad=8)
    for bar, val, name in zip(bars, probs, names, strict=True):
        suffix = "  (trap)" if name == "size" else ""
        ax_l.text(
            val + 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}{suffix}",
            va="center",
            ha="left",
            color=theme["warn"] if name == "size" else theme["text"],
            fontsize=9,
            fontweight="bold" if name == "size" else "normal",
        )

    # Right: Strategy TechnicalScore
    _style_axes(ax_r, theme, grid_axis="y")
    strat_keys = ["strategy: none", "strategy: infogain", "strategy: open", "strategy: hybrid"]
    strat_labels = ["none", "infogain", "open", "hybrid\n(shipped)"]
    strat_vals = [strategies[k]["technical_score"] for k in strat_keys]
    strat_colors = [theme["baseline"], theme["warn"], theme["accent_alt"], theme["accent"]]
    xs = list(range(len(strat_keys)))
    sbars = ax_r.bar(xs, strat_vals, width=0.52, color=strat_colors)
    ax_r.set_xticks(xs)
    ax_r.set_xticklabels(strat_labels, color=theme["text"], fontsize=9.5)
    ax_r.set_ylim(0, 1.12)
    ax_r.set_ylabel("TechnicalScore", color=theme["text"], fontsize=10)
    ax_r.set_title("Strategy Impact (200 Public Sessions)", color=theme["text"], fontsize=11.5, pad=8)
    for bar, val in zip(sbars, strat_vals, strict=True):
        ax_r.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.02,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            color=theme["text"],
            fontsize=9,
            fontweight="bold",
        )

    fig.text(
        0.5,
        0.03,
        "Source: results/yield_prior.json (50,000 catalog items) and results/clarification_strategies.json",
        ha="center",
        color=theme["muted"],
        fontsize=8.5,
    )

    out = _ASSETS / f"clarification-{mode}.png"
    fig.savefig(out, dpi=100, facecolor=theme["bg"])
    plt.close(fig)
    return out


def main() -> None:
    _ASSETS.mkdir(parents=True, exist_ok=True)
    generated = []
    for mode in ("dark", "light"):
        generated.append(render_hero_ablation(mode))
        generated.append(render_dense_sweep(mode))
        generated.append(render_clarification_policy(mode))
    for path in generated:
        print(f"wrote {path.relative_to(_ROOT)} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
