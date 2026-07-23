#!/usr/bin/env python3
"""Generate publication-ready figures and Markdown/CSV tables for the blog.

Full cluster JSONs in docs/data/cluster-results take precedence. If none are
present, the script deliberately falls back to the historical local results so
layout and prose can be drafted while Slurm jobs are running.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
CLUSTER_RESULTS = DOCS / "data" / "cluster-results"
LOCAL_RESULTS = ROOT / "benchmark" / "results"
FIGURES = DOCS / "figures"
TABLES = DOCS / "tables"

DISPLAY = {
    "claude-fable-5": "Claude Fable 5",
    "claude-haiku-4-5": "Claude Haiku 4.5",
    "claude-opus-4-8": "Claude Opus 4.8",
    "claude-sonnet-4-6": "Claude Sonnet 4.6",
    "claude-sonnet-5": "Claude Sonnet 5",
    "openai/gpt-5.6-luna": "GPT-5.6 Luna",
    "openai/gpt-5.6-sol": "GPT-5.6 Sol",
    "openai/gpt-5.6-terra": "GPT-5.6 Terra",
    "google/gemini-3.1-pro-preview": "Gemini 3.1 Pro",
    "google/gemini-3.5-flash": "Gemini 3.5 Flash",
    "qwen/qwen3.6-35b-a3b": "Qwen 3.6 35B-A3B",
    "z-ai/glm-5.2": "GLM-5.2",
    "nvidia/nemotron-3-ultra-550b-a55b": "Nemotron 3 Ultra",
}
EFFORT_COLORS = {"high": "#276FBF", "low": "#E07A3F", "default": "#6B7280"}
HANDWRITTEN_BASELINE = 2.831
PUBLICATION_EXCLUDED_RUNS = {"example-torch-hh", "example-torch-hh-inplace"}


def load_jsons(directory: Path) -> list[dict]:
    rows = []
    for path in sorted(directory.glob("*.json")):
        try:
            d = json.loads(path.read_text())
            d["_path"] = str(path.relative_to(ROOT))
            rows.append(d)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"skip {path}: {exc}")
    return rows


def choose_results() -> tuple[list[dict], str]:
    cluster = [
        d for d in load_jsons(CLUSTER_RESULTS)
        if (d.get("cluster") or {}).get("mode") == "full"
    ]
    if cluster:
        nodes = sorted({(d.get("cluster") or {}).get("host", "?") for d in cluster})
        return cluster, f"full Slurm results on {', '.join(nodes)}"
    return load_jsons(LOCAL_RESULTS), "historical local results (cluster rerun pending)"


def effort(d: dict) -> str:
    return (d.get("agent") or {}).get("reasoning_effort") or "default"


def model(d: dict) -> str:
    a = d.get("agent") or {}
    raw = a.get("model")
    if raw:
        return DISPLAY.get(raw, raw)
    run = d.get("run", "")
    controls = {
        "example-householder": "NumPy Householder control",
        "example-torch-hh": "Torch Householder control",
        "example-torch-hh-inplace": "Torch in-place control",
        "example-scipy-wrapper": "SciPy wrapper control",
        "example-wrong-gaussian": "Wrong Gaussian control",
    }
    return controls.get(run, run)


def label(d: dict) -> str:
    e = effort(d)
    return f"{model(d)} · {e}" if (d.get("agent") or {}).get("model") else model(d)


def score(d: dict) -> float | None:
    return d.get("score_geomean_speedup") if d.get("correct") else None


def fmt_num(x, digits=2, missing="—") -> str:
    return missing if x is None else f"{x:.{digits}f}"


def fmt_int(x, missing="—") -> str:
    return missing if x is None else f"{int(x):,}"


def fmt_cost(x) -> str:
    return "—" if x is None else f"${x:.3f}"


def setup_style() -> None:
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 14,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "x",
        "grid.color": "#D7DCE2",
        "grid.linewidth": 0.7,
        "grid.alpha": 0.75,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })


def save(fig, stem: str) -> None:
    for ext in ("svg", "png", "pdf"):
        path = FIGURES / f"{stem}.{ext}"
        fig.savefig(path, dpi=220, pad_inches=0.12)
        if ext == "svg":
            # Matplotlib wraps path data with trailing spaces; normalize the
            # generated artifact so repository whitespace checks stay clean.
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


def plot_leaderboard(rows: list[dict], source: str) -> None:
    valid = [d for d in rows if score(d) is not None and (d.get("agent") or {}).get("model")]
    valid.sort(key=lambda d: score(d), reverse=True)
    valid = valid[:18]
    valid.reverse()

    fig, ax = plt.subplots(figsize=(9.0, max(5.4, 0.38 * len(valid) + 1.5)))
    ys = range(len(valid))
    vals = [score(d) for d in valid]
    colors = [EFFORT_COLORS.get(effort(d), EFFORT_COLORS["default"]) for d in valid]
    # A lollipop chart is honest on a log axis: unlike a bar, it has an
    # explicit 1x baseline rather than an implied zero that cannot be shown.
    for y, v, color in zip(ys, vals, colors):
        ax.hlines(y, 1.0, v, color=color, linewidth=3.2, alpha=0.9)
        ax.scatter(v, y, color=color, s=48, edgecolor="white", linewidth=0.7, zorder=3)
    ax.set_yticks(list(ys), [label(d) for d in valid])
    ax.set_xscale("log")
    ax.set_xlim(0.9, max(vals) * 1.35)
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}×"))
    ax.axvline(HANDWRITTEN_BASELINE, color="#16856B", linewidth=1.4,
               linestyle="--", alpha=0.9, zorder=1)
    ax.set_xlabel("geometric-mean throughput speedup vs. SciPy (log scale)")
    ax.set_title("Agents recover days of optimization in ten minutes — and one goes further",
                 loc="left", pad=28)
    ax.text(0, 1.01, source, transform=ax.transAxes, color="#667085", fontsize=9, va="bottom")
    for y, v in zip(ys, vals):
        ax.text(v * 1.025, y, f"{v:.2f}×", va="center", fontsize=9, color="#28323C")
    shown_efforts = [k for k in ("high", "low", "default") if any(effort(d) == k for d in valid)]
    handles = [mpl.lines.Line2D([], [], color=EFFORT_COLORS[k], marker="o", linewidth=2.5,
                               label=f"{k} effort") for k in shown_efforts]
    handles.append(mpl.lines.Line2D([], [], color="#16856B", linestyle="--", linewidth=1.4,
                                   label=f"my handwritten baseline · {HANDWRITTEN_BASELINE:.2f}×"))
    ax.legend(handles=handles, frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, "leaderboard-speedup")


def best_by_run(rows: list[dict], run: str) -> dict | None:
    found = [d for d in rows if d.get("run") == run and d.get("perf")]
    return found[-1] if found else None


def best_model(rows: list[dict], raw_model: str, wanted_effort: str) -> dict | None:
    found = [d for d in rows if (d.get("agent") or {}).get("model") == raw_model
             and effort(d) == wanted_effort and d.get("perf") and d.get("correct")]
    return max(found, key=lambda d: score(d) or 0) if found else None


def plot_scaling(rows: list[dict], source: str) -> None:
    series = [
        (best_model(rows, "claude-fable-5", "high"), "Fable 5 · high", "#7B2CBF", "o"),
        (best_model(rows, "openai/gpt-5.6-sol", "high"), "GPT-5.6 Sol · high", "#276FBF", "s"),
        (best_model(rows, "claude-fable-5", "low"), "Fable 5 · low", "#E07A3F", "^"),
        (best_by_run(rows, "example-householder"), "hand-written NumPy control", "#16856B", "D"),
    ]
    series = [s for s in series if s[0] is not None]
    fig, ax = plt.subplots(figsize=(8.5, 5.3))
    for d, name, color, marker in series:
        perf = [r for r in d["perf"] if r.get("speedup")]
        ax.plot([r["dim"] for r in perf], [r["speedup"] for r in perf],
                label=name, color=color, marker=marker, markersize=4.5, linewidth=2.0)
    ax.axhline(1, color="#59636E", linewidth=1, linestyle="--")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    dims = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
    ax.set_xticks(dims, [str(d) for d in dims])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}×"))
    ax.set_xlabel("dimension")
    ax.set_ylabel("throughput speedup vs. SciPy (log scale)")
    ax.set_title("Removing the quadratic rotation pays off as dimension grows", loc="left", pad=28)
    ax.text(0, 1.01, source, transform=ax.transAxes, color="#667085", fontsize=9, va="bottom")
    ax.legend(frameon=False, ncol=2, loc="upper left")
    fig.tight_layout()
    save(fig, "speedup-by-dimension")


def plot_cost(rows: list[dict], source: str) -> None:
    points = []
    for d in rows:
        a = d.get("agent") or {}
        if score(d) is not None and isinstance(a.get("total_cost_usd"), (int, float)):
            points.append(d)
    fig, ax = plt.subplots(figsize=(8.4, 5.5))
    for e in ("high", "low", "default"):
        subset = [d for d in points if effort(d) == e]
        if not subset:
            continue
        ax.scatter([d["agent"]["total_cost_usd"] for d in subset], [score(d) for d in subset],
                   s=[34 + min((d["agent"].get("wall_seconds") or 0) / 12, 50) for d in subset],
                   alpha=0.86, color=EFFORT_COLORS[e], edgecolor="white", linewidth=0.7,
                   label=f"{e} effort")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x:g}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}×"))
    ax.set_xlabel("agent API cost (USD, log scale)")
    ax.set_ylabel("valid throughput speedup (log scale)")
    ax.set_title("More inference spend did not reliably buy a faster solution", loc="left", pad=28)
    ax.text(0, 1.01, source + " · marker area ∝ agent wall time", transform=ax.transAxes,
            color="#667085", fontsize=9, va="bottom")
    # Label Pareto-interesting points and the performance outlier.
    to_label = sorted(points, key=lambda d: score(d), reverse=True)[:4]
    cheapest = min(points, key=lambda d: d["agent"]["total_cost_usd"]) if points else None
    if cheapest and cheapest not in to_label:
        to_label.append(cheapest)
    for d in to_label:
        x, y = d["agent"]["total_cost_usd"], score(d)
        ax.annotate(label(d), (x, y), xytext=(6, 5), textcoords="offset points", fontsize=8)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, "cost-vs-speedup")


def write_csv(path: Path, header: list[str], data: list[list[object]]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(data)


def markdown_table(header: list[str], data: list[list[object]], aligns: list[str] | None = None) -> str:
    aligns = aligns or ["left"] * len(header)
    markers = {"left": ":---", "right": "---:", "center": ":---:"}
    lines = ["| " + " | ".join(header) + " |",
             "| " + " | ".join(markers[a] for a in aligns) + " |"]
    lines.extend("| " + " | ".join(str(x) for x in row) + " |" for row in data)
    return "\n".join(lines) + "\n"


def write_tables(rows: list[dict], source: str) -> None:
    agents = [d for d in rows if (d.get("agent") or {}).get("model")]
    agents.sort(key=lambda d: score(d) if score(d) is not None else -1, reverse=True)
    table_rows = []
    csv_rows = []
    for rank, d in enumerate(agents, 1):
        a = d["agent"]
        status = "pass" if d.get("correct") else "FAIL"
        table_rows.append([
            rank, model(d), effort(d), status,
            fmt_num(score(d)), fmt_cost(a.get("total_cost_usd")),
            fmt_int(a.get("output_tokens")), fmt_num(a.get("wall_seconds"), 0),
        ])
        csv_rows.append([rank, model(d), effort(d), status, score(d),
                         a.get("total_cost_usd"), a.get("output_tokens"), a.get("wall_seconds")])
    header = ["Rank", "Model", "Effort", "Valid", "Speedup", "Cost", "Output tokens", "Agent s"]
    (TABLES / "leaderboard.md").write_text(
        f"_Data source: {source}._\n\n" + markdown_table(
            header, table_rows,
            ["right", "left", "center", "center", "right", "right", "right", "right"]))
    write_csv(TABLES / "leaderboard.csv", header, csv_rows)

    control_order = [
        "example-scipy-wrapper", "example-householder", "example-wrong-gaussian",
    ]
    controls = {d.get("run"): d for d in rows if d.get("run") in control_order}
    control_rows = []
    control_csv = []
    for run in control_order:
        d = controls.get(run)
        if d is None:
            continue
        perf = d.get("perf") or []
        largest = max(perf, key=lambda r: r.get("dim", -1)) if perf else {}
        status = "pass" if d.get("correct") else "FAIL"
        control_rows.append([
            model(d), status, fmt_num(score(d)), fmt_num(largest.get("speedup")),
        ])
        control_csv.append([
            model(d), status, score(d), largest.get("speedup"),
        ])
    control_header = ["Control", "Valid", "Overall speedup", "Speedup at largest dimension"]
    (TABLES / "baseline-comparison.md").write_text(
        f"_Data source: {source}._\n\n" + markdown_table(
            control_header, control_rows, ["left", "center", "right", "right"]))
    write_csv(TABLES / "baseline-comparison.csv", control_header, control_csv)

    grouped: dict[str, dict[str, dict]] = {}
    for d in agents:
        raw = d["agent"].get("model")
        if effort(d) in ("high", "low"):
            grouped.setdefault(raw, {})[effort(d)] = d
    paired = []
    paired_csv = []
    for raw, pair in grouped.items():
        if "high" not in pair or "low" not in pair:
            continue
        hi, lo = pair["high"], pair["low"]
        hs, ls = score(hi), score(lo)
        delta = hs / ls if hs and ls else None
        paired.append([DISPLAY.get(raw, raw), fmt_num(hs), fmt_num(ls), fmt_num(delta),
                       fmt_cost(hi["agent"].get("total_cost_usd")),
                       fmt_cost(lo["agent"].get("total_cost_usd"))])
        paired_csv.append([DISPLAY.get(raw, raw), hs, ls, delta,
                           hi["agent"].get("total_cost_usd"), lo["agent"].get("total_cost_usd")])
    paired.sort(key=lambda r: float(r[3]) if r[3] != "—" else -1, reverse=True)
    pair_header = ["Model", "High speedup", "Low speedup", "High / low", "High cost", "Low cost"]
    (TABLES / "effort-comparison.md").write_text(
        f"_Data source: {source}._\n\n" + markdown_table(
            pair_header, paired, ["left", "right", "right", "right", "right", "right"]))
    write_csv(TABLES / "effort-comparison.csv", pair_header, paired_csv)

    selected = [
        best_model(rows, "claude-fable-5", "high"),
        best_model(rows, "openai/gpt-5.6-sol", "high"),
        best_model(rows, "claude-fable-5", "low"),
        best_by_run(rows, "example-householder"),
    ]
    selected = [d for d in selected if d is not None]
    dims = sorted({r["dim"] for d in selected for r in d.get("perf", [])})
    dim_header = ["Dimension"] + [label(d) for d in selected]
    dim_rows = []
    dim_csv = []
    for dim in dims:
        values = []
        raw_values = []
        for d in selected:
            found = next((r.get("speedup") for r in d["perf"] if r["dim"] == dim), None)
            values.append(fmt_num(found))
            raw_values.append(found)
        dim_rows.append([dim] + values)
        dim_csv.append([dim] + raw_values)
    (TABLES / "per-dimension-speedup.md").write_text(
        f"_Data source: {source}._\n\n" + markdown_table(
            dim_header, dim_rows, ["right"] * len(dim_header)))
    write_csv(TABLES / "per-dimension-speedup.csv", dim_header, dim_csv)


def write_metadata(rows: list[dict], source: str) -> None:
    metadata = {
        "source": source,
        "n_results": len(rows),
        "n_agent_results": sum(bool((d.get("agent") or {}).get("model")) for d in rows),
        "n_correct": sum(d.get("correct") is True for d in rows),
        "nodes": sorted({(d.get("cluster") or {}).get("host") for d in rows if d.get("cluster")}),
        "task_scope": ["rvs"],
        "publication_excluded_runs": sorted(PUBLICATION_EXCLUDED_RUNS),
        "input_files": [d["_path"] for d in rows],
    }
    (DOCS / "data" / "figure-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    (DOCS / "data").mkdir(parents=True, exist_ok=True)
    setup_style()
    rows, source = choose_results()
    if not rows:
        raise SystemExit("no result JSONs found")
    plot_leaderboard(rows, source)
    plot_scaling(rows, source)
    plot_cost(rows, source)
    write_tables(rows, source)
    write_metadata(rows, source)
    print(f"generated figures/tables from {len(rows)} results: {source}")


if __name__ == "__main__":
    main()
