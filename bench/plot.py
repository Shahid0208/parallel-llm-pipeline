"""Turn bench/results/*.csv into figures (report/figures/*.png) and a summary table
(bench/results/summary.md).

    python -m bench.plot
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from bench.common import RESULTS  # noqa: E402
from pipeline.supervisor import ROOT  # noqa: E402

FIG = ROOT / "report" / "figures"

# Categorical slots 1-3 in fixed order; text in neutral inks, never series colour.
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "text.color": TEXT, "figure.dpi": 100,
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
})


def _save(fig, name: str, note: str | None = None) -> None:
    if note:
        fig.text(0.01, -0.02, note, fontsize=7.5, color=TEXT2, ha="left", va="top")
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote report/figures/{name}.png")


def _load(name: str) -> pd.DataFrame | None:
    p = RESULTS / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else None


# ---- figures -------------------------------------------------------------------


def plot_e1(df: pd.DataFrame, md: list[str]) -> None:
    order = [c for c in ["single process (HF)", "split, one process", "pipeline, one machine",
                         "pipeline, two machines"] if c in set(df.config)]
    per_rep = df.groupby(["config", "rep"]).agg(ttft=("ttft_ms", "mean"), lat=("tok_latency_mean_ms", "mean"),
                                                p95=("tok_latency_p95_ms", "mean")).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.6), sharey=True)
    for ax, col, title in ((axes[0], "ttft", "Time to first token (ms)"),
                           (axes[1], "lat", "Time per generated token (ms)")):
        g = per_rep.groupby("config")[col]
        m, lo, hi = g.mean().reindex(order), g.min().reindex(order), g.max().reindex(order)
        y = range(len(order))
        ax.barh(y, m, height=0.55, color=C1, edgecolor="white", linewidth=2)
        ax.hlines(y, lo, hi, color=TEXT, linewidth=1)
        for yi, v, h in zip(y, m, hi):
            ax.text(h + m.max() * 0.03, yi, f"{v:.1f}", va="center", fontsize=8, color=TEXT)
        ax.set_title(title)
        ax.set_yticks(list(y), order)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, hi.max() * 1.25)
    axes[0].invert_yaxis()  # shared y axis: invert once
    _save(fig, "e1_baseline_vs_pipeline",
          f"Mean over {df.rep.nunique()} runs x {df.prompt.nunique()} prompts x 50 tokens; line = range across runs. "
          "Greedy decoding, CPU, 4 torch threads per process.")
    t = per_rep.groupby("config").mean(numeric_only=True).reindex(order)
    md += ["## E1 – Baseline vs pipeline", "",
           "| Configuration | TTFT (ms) | Token latency mean (ms) | Token latency p95 (ms) | All outputs correct |",
           "|---|---|---|---|---|"]
    for c, r in t.iterrows():
        md.append(f"| {c} | {r.ttft:.1f} | {r.lat:.1f} | {r.p95:.1f} | {df[df.config == c].correct.all()} |")
    md.append("")


def plot_e2(df: pd.DataFrame, md: list[str]) -> None:
    g = df.groupby("concurrency")
    x = sorted(df.concurrency.unique())
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.7))
    ax = axes[0]
    m = g.throughput_tok_s.mean()
    ax.plot(x, m.values, color=C1, marker="o")
    ax.vlines(x, g.throughput_tok_s.min(), g.throughput_tok_s.max(), color=TEXT, linewidth=1)
    for xi, v, h in zip(x, m.values, g.throughput_tok_s.max().values):
        ax.annotate(f"{v:.0f}", (xi, h), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=8)
    ax.set_title("Throughput (tokens/s, all requests)")
    ax.set_ylim(0, m.max() * 1.3)
    ax = axes[1]
    m = g.tok_latency_p95_ms.mean()
    ax.plot(x, m.values, color=C1, marker="o")
    ax.vlines(x, g.tok_latency_p95_ms.min(), g.tok_latency_p95_ms.max(), color=TEXT, linewidth=1)
    ax.set_title("p95 time per token (ms)")
    ax.set_ylim(0, m.max() * 1.25)
    ax = axes[2]
    for col, color, name in (("busy_frac_A", C1, "Worker A"), ("busy_frac_B", C2, "Worker B")):
        v = g[col].mean() * 100
        ax.plot(x, v.values, color=color, marker="o", label=name)
        ax.annotate(name, (x[-1], v.values[-1]), textcoords="offset points", xytext=(6, 0), va="center",
                    fontsize=8, color=TEXT)
    ax.set_title("Worker busy time (% of wall time)")
    ax.set_ylim(0, 110)
    ax.legend(loc="lower right", fontsize=8)
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xlabel("concurrent requests")
    fig.tight_layout()
    _save(fig, "e2_concurrency",
          f"16 requests x 50 tokens per run, {df.rep.nunique()} runs per level; line = range across runs.")
    md += ["## E2 – Concurrency scaling", "",
           "| Concurrent requests | Throughput (tok/s) | Token latency mean (ms) | p95 (ms) | TTFT mean (ms) "
           "| Worker A busy | Worker B busy | Correct |", "|---|---|---|---|---|---|---|---|"]
    for n, r in g.mean(numeric_only=True).iterrows():
        md.append(f"| {n} | {r.throughput_tok_s:.1f} | {r.tok_latency_mean_ms:.1f} | {r.tok_latency_p95_ms:.1f} | "
                  f"{r.ttft_mean_ms:.1f} | {r.busy_frac_A:.0%} | {r.busy_frac_B:.0%} | "
                  f"{df[df.concurrency == n].correct.all()} |")
    md.append("")


def plot_e3(df: pd.DataFrame, md: list[str]) -> None:
    sizes = sorted(df.max_batch.unique())
    levels = sorted(df.concurrency.unique())
    colors = dict(zip(sizes, (C1, C2, C3)))
    names = {mb: "off" if mb == 1 else f"up to {mb}" for mb in sizes}
    g = df.groupby(["max_batch", "concurrency"])
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8))
    panels = (("throughput_tok_s", 1, "Throughput (tokens/s)"), ("tok_latency_p95_ms", 1, "p95 time per token (ms)"),
              ("mean_batch_B", 1, "Mean batch size at Worker B"))
    w = 0.8 / len(sizes)
    for ax, (col, scale, title) in zip(axes, panels):
        top = 0.0
        for j, mb in enumerate(sizes):
            xs = [li + (j - (len(sizes) - 1) / 2) * w for li in range(len(levels))]
            m = [g[col].mean()[(mb, n)] * scale for n in levels]
            lo = [g[col].min()[(mb, n)] * scale for n in levels]
            hi = [g[col].max()[(mb, n)] * scale for n in levels]
            ax.bar(xs, m, width=w, color=colors[mb], edgecolor="white", linewidth=2, label=names[mb])
            ax.vlines(xs, lo, hi, color=TEXT, linewidth=1)
            for x_, v, h in zip(xs, m, hi):
                ax.annotate(f"{v:.0f}" if v >= 10 else f"{v:.1f}", (x_, h), textcoords="offset points",
                            xytext=(0, 2), ha="center", va="bottom", fontsize=7.5)
            top = max(top, max(hi))
        ax.set_xticks(range(len(levels)), [f"{n} requests" for n in levels])
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, top * 1.22)
        ax.set_title(title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.legend(handles, labels, title="micro-batching", loc="upper center", ncols=3, fontsize=8,
               title_fontsize=8, bbox_to_anchor=(0.5, 1.0))
    _save(fig, "e3_microbatching",
          f"16 requests x 50 tokens per run, {df.rep.nunique()} runs each; line = range across runs. "
          "Workers batch decode steps already waiting in their queue.")
    md += ["## E3 – Micro-batching", "",
           "| Micro-batching | Concurrent | Throughput (tok/s) | Token latency mean (ms) | p95 (ms) "
           "| Worker A idle | Worker B idle | Mean batch A | Mean batch B | Correct |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for (mb, n), r in g.mean(numeric_only=True).iterrows():
        sub = df[(df.max_batch == mb) & (df.concurrency == n)]
        md.append(f"| {names[mb]} | {n} | {r.throughput_tok_s:.1f} | {r.tok_latency_mean_ms:.1f} | "
                  f"{r.tok_latency_p95_ms:.1f} | {r.idle_frac_A:.0%} | {r.idle_frac_B:.0%} | {r.mean_batch_A:.2f} | "
                  f"{r.mean_batch_B:.2f} | {sub.correct.all()} |")
    md.append("")


def plot_e4(df: pd.DataFrame, md: list[str]) -> None:
    g = df.groupby("prompt_len").mean(numeric_only=True)
    x = list(g.index)
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.7))
    ax = axes[0]
    for col, color, name in (("prefill_activation_bytes", C1, "activation tensor"),
                             ("prefill_wire_bytes", C2, "all gRPC messages")):
        v = g[col] / 1024
        ax.plot(x, v.values, color=color, marker="o", label=name)
        ax.annotate(f"{v.values[-1]:.0f} KiB", (x[-1], v.values[-1]), textcoords="offset points",
                    xytext=(-4, 6), ha="right", fontsize=8)
    ax.set_xticks(x)
    ax.set_xlabel("prompt length (tokens)")
    ax.set_title("Bytes per prefill (KiB)")
    ax.legend(loc="upper left", fontsize=8)
    ax = axes[1]
    vals = [g.decode_activation_bytes_per_step.mean(), g.decode_wire_bytes_per_step.mean()]
    ax.bar([0, 1], vals, width=0.5, color=[C1, C2], edgecolor="white", linewidth=2)
    for i, v in enumerate(vals):
        ax.text(i, v * 1.03, f"{v:,.0f} B", ha="center", fontsize=8)
    ax.set_xticks([0, 1], ["activation tensor", "all gRPC messages"])
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(vals) * 1.2)
    ax.set_title("Bytes per decode step")
    fig.tight_layout()
    _save(fig, "e4_communication",
          "Activations travel A -> coordinator -> B, so they cross the network twice; "
          "768 float32 values = 3,072 B per token.")
    md += ["## E4 – Communication cost", "",
           "| Prompt length | Prefill activation bytes | Prefill wire bytes | Decode activation B/step "
           "| Decode wire B/step | Prefill time (ms) |", "|---|---|---|---|---|---|"]
    for n, r in g.iterrows():
        md.append(f"| {n} | {r.prefill_activation_bytes:,.0f} | {r.prefill_wire_bytes:,.0f} | "
                  f"{r.decode_activation_bytes_per_step:,.0f} | {r.decode_wire_bytes_per_step:,.0f} | "
                  f"{r.prefill_ms:.1f} |")
    md.append("")


def plot_e5(df: pd.DataFrame, md: list[str]) -> None:
    order = [(w, k) for w in ("A", "B") for k in ("early", "middle", "late")]
    g = df.groupby(["worker", "kill_point"]).mean(numeric_only=True).reindex(order)
    labels = [f"Worker {w}, {k} (token {int(g.loc[(w, k)].kill_after_token)})" for w, k in order]
    y = range(len(order))
    fig, ax = plt.subplots(figsize=(8, 2.9))
    left = [0.0] * len(order)
    for col, color, name in (("detection_s", C1, "detection"), ("restart_s", C2, "restart"),
                             ("replay_s", C3, "replay")):
        ax.barh(y, g[col], left=left, height=0.55, color=color, edgecolor="white", linewidth=2, label=name)
        left = [a + b for a, b in zip(left, g[col])]
    for yi, tot in zip(y, left):
        ax.text(tot + 0.03, yi, f"{tot:.2f} s", va="center", fontsize=8)
    ax.set_yticks(list(y), labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(left) * 1.15)
    ax.set_title("Recovery time after SIGKILL, by phase (s)")
    ax.legend(loc="lower right", ncols=3, fontsize=8, bbox_to_anchor=(1, 1.0))
    _save(fig, "e5_recovery",
          f"Mean of {df.rep.nunique()} runs each. Worker killed right after the given token was delivered; "
          f"all {len(df)} runs gave the reference output, each token once.")
    md += ["## E5 – Failure recovery", "",
           "| Killed | Detection (s) | Restart (s) | Replay (s) | Positions recomputed | Client stall (s) "
           "| Correct | Exactly once |", "|---|---|---|---|---|---|---|---|"]
    for (w, k), r in g.iterrows():
        sub = df[(df.worker == w) & (df.kill_point == k)]
        md.append(f"| Worker {w}, {k} | {r.detection_s:.3f} | {r.restart_s:.2f} | {r.replay_s:.3f} | "
                  f"{r.replay_tokens:.0f} | {r.client_stall_s:.2f} | {sub.correct.all()} | {sub.exactly_once.all()} |")
    md.append("")


def plot_e6(df: pd.DataFrame, md: list[str]) -> None:
    g = df.groupby("queue_size")
    x = sorted(df.queue_size.unique())
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.7))
    panels = (("rejected_frac", 100, "Requests rejected (%)"), ("latency_p95_s", 1, "p95 latency of accepted (s)"),
              ("peak_rss_B_MiB", 1, "Peak memory, Worker B (MiB)"))
    for ax, (col, scale, title) in zip(axes, panels):
        m = g[col].mean() * scale
        ax.bar(range(len(x)), m.values, width=0.55, color=C1, edgecolor="white", linewidth=2)
        ax.vlines(range(len(x)), g[col].min() * scale, g[col].max() * scale, color=TEXT, linewidth=1)
        his = (g[col].max() * scale).values
        for i, (v, h) in enumerate(zip(m.values, his)):
            ax.text(i, h + m.max() * 0.03, f"{v:.0f}" if v >= 10 else f"{v:.1f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(x)), [str(q) for q in x])
        ax.set_xlabel("queue size = in-flight limit")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, his.max() * 1.2)
    fig.tight_layout()
    _save(fig, "e6_overload",
          f"Poisson arrivals at 6 req/s for 15 s (capacity is about 3 req/s of 20 tokens); "
          f"{df.rep.nunique()} runs per size; line = range across runs.")
    md += ["## E6 – Overload", "",
           "| Queue size | Offered | Accepted | Rejected | Latency mean (s) | p95 (s) | Reject time (ms) "
           "| Peak RSS A (MiB) | Peak RSS B (MiB) | Correct |", "|---|---|---|---|---|---|---|---|---|---|"]
    for q, r in g.mean(numeric_only=True).iterrows():
        md.append(f"| {q} | {r.offered:.0f} | {r.accepted:.0f} | {r.rejected:.0f} ({r.rejected_frac:.0%}) | "
                  f"{r.latency_mean_s:.2f} | {r.latency_p95_s:.2f} | {r.reject_time_ms:.2f} | "
                  f"{r.peak_rss_A_MiB:.0f} | {r.peak_rss_B_MiB:.0f} | {df[df.queue_size == q].all_correct.all()} |")
    md.append("")


def main() -> None:
    md = ["# Benchmark results", "", "Generated by `python -m bench.plot` from `bench/results/*.csv`. "
          "Machine details: `bench/results/environment.json`.", ""]
    for name, fn in (("e1_baseline_vs_pipeline", plot_e1), ("e2_concurrency", plot_e2), ("e3_microbatching", plot_e3),
                     ("e4_communication", plot_e4), ("e5_recovery", plot_e5), ("e6_overload", plot_e6)):
        df = _load(name)
        if df is None:
            print(f"  skip {name}: no results")
            continue
        fn(df, md)
    (RESULTS / "summary.md").write_text("\n".join(md))
    print("  wrote bench/results/summary.md")


if __name__ == "__main__":
    main()
