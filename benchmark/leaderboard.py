#!/usr/bin/env python3
"""Render the COMBINED multi-task leaderboard from result JSONs as a
self-contained HTML page.

Usage: leaderboard.py [results_dir] [out.html] [--suite NAME|t1,t2,...]
  results_dir  directory of *.json results (default: ./results next to this file)
  out.html     output path (default: ../LEADERBOARD.html)
  --suite      which task set defines the score (default: `present`, the union
               of tasks found in results_dir). Presets: rvs, wide35, all.

Each result JSON carries a top-level task identifier. Results without that
field default to task="rvs" (back-compat with the original single-task
results). Rows are grouped by MODEL IDENTITY so each model appears once, with
one speedup column per task and a combined score.

SCORING (v2). The combined score is the geometric mean over EVERY task in the
suite, with a task the model did not solve -- no submission at all, or a
submission that fails correctness -- entering at 1.00x rather than being
dropped. Dropping them (the v1 behavior) made quitting free and actively
rewarded it: on the 35-task wide suite, kimi-k3 scored 20.69x over the 20 tasks
it solved while luna scored 9.54x over 33, yet on the 8 tasks both solved luna
won 28.65x to 17.81x. 1.00x is what an unsolved task actually delivers -- the
reference implementation, unimproved. Not 0.0x, which would make the geometric
mean degenerate. Coverage (solved/total) is reported alongside so the two
components of the score stay legible.

This only compares like with like when every model was run on the same suite,
so pick the suite explicitly for a publication table rather than relying on
`present`, and never merge two suites into one ranking.
"""

import glob
import html
import json
import math
import os
import re
import sys

TASKS = ["rvs", "logpdf", "pdf", "entropy", "fit", "multinomial-cov",
         "invpascal", "factorial", "cut-tree", "kmeans2-pp", "lfilter",
         "find-peaks-cwt", "ndimage-histogram", "expm-multiply",
         "studentized-range", "norminvgauss-ppf", "pascal", "sparse-expm",
         "boxcox-normmax", "yeojohnson-normmax",
         "floater-hormann", "betabinom-ppf",
         "spalde", "make-smoothing-spline",
         "cvm-2samp", "permutation-test",
         "detrend", "unique-roots", "lsim", "dlsim",
         "stft-forward", "stft-inverse", "mstats-kendalltau", "theilslopes",
         "loadarff", "quad-vec", "kdtree-sparse-distance", "solid-angles",
         "legacy-istft", "invhilbert", "lombscargle"]
TASK_SET = set(TASKS)

# The six rvs-family tasks all target scipy/stats/_multivariate.py and predate
# the wide-scipy expansion. "wide35" is the 35 tasks outside that family -- the
# set luna, kimi-k3 and deepseek are run over -- and is the suite the published
# multi-task table is scored on.
RVS_FAMILY = ["rvs", "logpdf", "pdf", "entropy", "fit", "multinomial-cov"]
SUITE_PRESETS = {
    "rvs": ["rvs"],
    "rvs-family": RVS_FAMILY,
    "wide35": [t for t in TASKS if t not in set(RVS_FAMILY)],
    "all": list(TASKS),
}
# Retain these result JSONs for provenance, but omit them from the published
# leaderboard. CPU-Torch framework overhead makes them a distracting baseline
# for this NumPy/SciPy optimization task.
PUBLICATION_EXCLUDED_RUNS = {"example-torch-hh", "example-torch-hh-inplace"}


def esc(x):
    return html.escape(str(x))


def mem_cell(result):
    mem = result.get("memory", {})
    sol = mem.get("solution", {})
    orig = mem.get("original", {})
    if "call_delta_mb" not in sol:
        return "&mdash;", ""
    main = f"{sol['call_delta_mb']:.0f} MB"
    sub = ""
    if "call_delta_mb" in orig and sol["call_delta_mb"] > 0:
        ratio = orig["call_delta_mb"] / sol["call_delta_mb"]
        sub = f"{ratio:.1f}&times; less than original"
    return main, sub


def _ms_cell(row, base):
    """Render "mean ± std" ms from the NEW schema, falling back to the OLD
    single value (`{base}`) or an em-dash."""
    mean = row.get(f"{base}_mean")
    std = row.get(f"{base}_std")
    if mean is not None and std is not None:
        return f"{mean:.1f} &plusmn; {std:.0f}"
    if mean is not None:
        return f"{mean:.1f}"
    old = row.get(base)  # OLD schema: t_original_ms / t_solution_ms
    return f"{old:.3f}" if old is not None else "&mdash;"


def perf_detail(result):
    perf = result.get("perf")
    if not perf:
        return ""
    # Join memory by (dim, kappa): the memory probe size may be capped below the
    # timing size (see MEM_PER_CASE_MAX_OUTPUT_BYTES), so it need not equal r["size"].
    # Only the rvs-family tasks carry dim/kappa; the wider SciPy tasks describe
    # their cases with their own keys, so key defensively.
    mem_by_case = {
        (c.get("dim"), c.get("kappa")): c
        for c in result.get("memory_per_case", [])
    }

    def case_cells(r):
        """Return the two leading table cells describing this perf case.

        rvs-family results have `dim` and `kappa`. The wider SciPy tasks
        (invpascal, factorial, cut-tree, kmeans2-pp, lfilter) each have their
        own shape keys, so fall back to a human label plus the most
        task-relevant scalar we can find."""
        if "dim" in r and "kappa" in r:
            return str(r["dim"]), str(r["kappa"])
        label = r.get("label") or r.get("case") or r.get("kind") or "&mdash;"
        detail_keys = ("n", "k", "size", "nslices", "n_unique", "kind",
                       "method", "structure", "cut", "exact", "axis")
        detail = ", ".join(
            f"{k}={r[k]}" for k in detail_keys
            if k in r and r[k] is not None and k != "label"
        )
        return esc(str(label)), (esc(detail) if detail else "&mdash;")

    def mb(entry, key):
        return entry.get(key) if isinstance(entry, dict) else None

    def num(x, fmt):
        return format(x, fmt) if x is not None else "&mdash;"

    rows = ""
    notes = []
    for r in perf:
        m = mem_by_case.get((r.get("dim"), r.get("kappa")))
        mem_size = m.get("size") if m else None
        o_delta = mb(m["original"], "call_delta_mb") if m else None
        s_delta = mb(m["solution"], "call_delta_mb") if m else None
        o_peak = mb(m["original"], "peak_rss_mb") if m else None
        s_peak = mb(m["solution"], "peak_rss_mb") if m else None
        o_dcell = f"{o_delta:.1f}" if o_delta is not None else "&mdash;"
        s_dcell = f"{s_delta:.1f}" if s_delta is not None else "&mdash;"
        if o_delta and s_delta and s_delta > 0:
            ratio = o_delta / s_delta
            mem_ratio = f"<span class='{'good' if ratio >= 1 else 'bad'}'>{ratio:.2f}&times;</span>"
        else:
            mem_ratio = "&mdash;"
        peak_cell = (f"{o_peak:.0f} / {s_peak:.0f}"
                     + (f" @{mem_size:,}" if mem_size is not None else "")
                     if o_peak is not None and s_peak is not None else "&mdash;")

        reps = r.get("reps")
        regime = r.get("size_regime")
        regime_cell = esc(regime) if regime else "&mdash;"
        o_thr, s_thr = r.get("orig_Msamples_per_s"), r.get("sol_Msamples_per_s")
        if o_thr is not None or s_thr is not None:
            thr_cell = f"{num(o_thr, '.3f')} / {num(s_thr, '.3f')}"
        else:
            thr_cell = "&mdash;"
        speedup = r.get("speedup")
        sp_cell = (f"<span class='{'good' if speedup >= 1 else 'bad'}'>{speedup:.2f}&times;</span>"
                   if speedup is not None else "&mdash;")

        # marker for capped / noted rows
        marker = ""
        note = r.get("note")
        capped = r.get("size_capped")
        if capped or note:
            idx = len(notes) + 1
            bits = []
            if capped:
                bits.append("size capped for memory safety")
            if note:
                bits.append(esc(note))
            notes.append(f"<sup>{idx}</sup> {' &mdash; '.join(bits)}")
            marker = f"<sup>{idx}</sup>"

        c1, c2 = case_cells(r)
        size = r.get("size")
        size_cell = f"{size:,}" if isinstance(size, int) else "&mdash;"
        rows += (
            f"<tr><td>{c1}{marker}</td><td>{c2}</td>"
            f"<td>{regime_cell}</td><td>{size_cell}</td>"
            f"<td>{num(reps, 'd')}</td>"
            f"<td class='sub'>{_ms_cell(r, 't_original_ms')}</td>"
            f"<td class='sub'>{_ms_cell(r, 't_solution_ms')}</td>"
            f"<td>{thr_cell}</td>"
            f"<td>{sp_cell}</td>"
            f"<td>{o_dcell}</td><td>{s_dcell}</td><td>{mem_ratio}</td>"
            f"<td class='sub'>{peak_cell}</td></tr>"
        )
    notes_html = ("<p class='sub'>" + "<br>".join(notes) + "</p>") if notes else ""
    note0 = perf[0].get("note") if perf else None
    throughput_label = esc(note0) if note0 else "throughput (orig / sol)"
    return (
        "<p class='sub'>Dual-reference adaptive timing. Each dim has two "
        "calibrated sizes (one <code>scipy</code> call &asymp; one <code>numpy</code>-reference "
        "call &asymp; ~5&nbsp;s). The candidate is probed at <em>scipy_size</em>; if it is much "
        "faster than scipy it is timed at the larger <em>numpy_size</em> (<em>regime</em>=numpy), "
        "else at <em>scipy_size</em> (regime=scipy). Because the candidate and the original may be "
        "timed at different sizes, the comparable metric is <b>throughput</b> (millions of "
        f"{throughput_label}, orig&nbsp;/&nbsp;sol) and "
        "<b>speedup = sol&nbsp;throughput&nbsp;/&nbsp;orig&nbsp;throughput</b>. "
        "Per-call ms (mean&nbsp;&plusmn;&nbsp;std over 3 repeats) are shown for reference but are at "
        "the row's <em>size</em>; when a size is memory-capped the call is repeated <em>reps</em> "
        "times to fill the window. &Delta;RSS = peak resident memory minus the process baseline for "
        "one call at the memory-probe size (shown as <code>@N</code> in the last column; capped below "
        "the timing <em>size</em> at high dim so the slow original probe stays quick). "
        "&ldquo;mem&nbsp;saved&rdquo; = orig&nbsp;&Delta;RSS&nbsp;/&nbsp;sol&nbsp;&Delta;RSS.</p>"
        "<table class='detail'><thead><tr>"
        "<th>dim</th><th>kappa</th><th>regime</th><th>size</th><th>reps</th>"
        "<th>orig ms</th><th>sol ms</th><th>throughput</th><th>speedup</th>"
        "<th>orig &Delta;RSS MB</th><th>sol &Delta;RSS MB</th><th>mem saved</th>"
        "<th>peak RSS orig/sol MB</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>"
        + notes_html
    )


def memory_detail(result):
    """Headline call + the baseline (process-floor) RSS numbers."""
    mem = result.get("memory", {})
    o, s = mem.get("original", {}), mem.get("solution", {})
    if "peak_rss_mb" not in o and "peak_rss_mb" not in s:
        return ""

    def row(label, impl):
        if "peak_rss_mb" not in impl:
            return f"<tr><td>{label}</td><td colspan='4' class='bad'>{esc(impl.get('error','n/a'))}</td></tr>"
        return (f"<tr><td>{label}</td>"
                f"<td>{impl.get('baseline_rss_mb','?')}</td>"
                f"<td>{impl.get('peak_rss_mb','?')}</td>"
                f"<td>{impl.get('call_delta_mb','?')}</td>"
                f"<td>{impl.get('output_mb','?')}</td></tr>")

    dim = MEM_LABEL(o, s)
    return (
        f"<p class='sub'>Headline call: {dim}. &ldquo;baseline&rdquo; is the process RSS "
        "floor (imports + a tiny warm-up call) before the measured call; &Delta;RSS is peak minus that.</p>"
        "<table class='detail'><thead><tr><th></th><th>baseline RSS MB</th>"
        "<th>peak RSS MB</th><th>&Delta;RSS MB</th><th>output MB</th></tr></thead><tbody>"
        + row("original", o) + row("solution", s) +
        "</tbody></table>"
    )


def MEM_LABEL(o, s):
    ref = o if "dim" in o else s
    if "dim" in ref:
        return f"dim={ref['dim']}, kappa={ref['kappa']}, size={ref['size']:,}"
    return "dim=256, kappa=100, size=200,000"


def dist_detail(result):
    dist = result.get("distribution") or result.get("correctness")
    if not dist:
        return ""
    rows = ""
    for c in dist:
        pvals = c.get("ks_pvalues_retry", c.get("ks_pvalues", []))
        status = "ok" if c.get("ok") else "FAIL"
        cls = "good" if c.get("ok") else "bad"
        extra = f" &mdash; {esc(c['error'])}" if "error" in c else ""
        if pvals:
            minp = min(pvals)
            pcell = f"{minp:.2e}"
        else:
            pcell = "&mdash;"
        rows += (f"<tr><td>{c.get('dim','')}</td><td>{c.get('kappa','')}</td><td>{esc(c.get('mu',''))}</td>"
                 f"<td>{pcell}</td><td class='{cls}'>{status}{extra}</td></tr>")
    return (
        "<table class='detail'><thead><tr><th>dim</th><th>kappa</th><th>mu</th>"
        "<th>min KS p</th><th>status</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>"
    )


def iface_detail(result):
    iface = result.get("interface")
    if not iface:
        return ""
    items = "".join(
        f"<li class='{'good' if c['ok'] else 'bad'}'>"
        f"{'✓' if c['ok'] else '✗'} {esc(c['name'])}"
        + (f" &mdash; {esc(c['error'])}" if not c['ok'] else "")
        + "</li>"
        for c in iface
    )
    return f"<ul class='iface'>{items}</ul>"


def agent_detail(result):
    a = result.get("agent")
    if not a:
        return ""

    def intcell(key):
        v = a.get(key)
        return f"{v:,}" if isinstance(v, (int, float)) else "&mdash;"

    def rawcell(key):
        v = a.get(key)
        return esc(v) if v is not None else "&mdash;"

    model = rawcell("model")
    out_tokens = intcell("output_tokens")
    src = a.get("tokens_source")
    out_tokens_cell = out_tokens + (f" <span class='sub'>({esc(src)})</span>" if src else "")
    cost = a.get("total_cost_usd")
    cost_cell = f"${cost:,.3f}" if isinstance(cost, (int, float)) else "&mdash;"

    r_sec = a.get("reasoning_seconds")
    t_sec = a.get("tool_seconds")
    frac = a.get("reasoning_fraction")
    time_line = (f"{r_sec:.0f}s" if isinstance(r_sec, (int, float)) else "&mdash;") + " reasoning / " \
        + (f"{t_sec:.0f}s" if isinstance(t_sec, (int, float)) else "&mdash;") + " tool"
    if isinstance(frac, (int, float)):
        pct = frac * 100
        bar = (f"<div class='rbar'><span style='width:{max(0, min(100, pct)):.0f}%'></span></div>"
               f"<span class='sub'>{pct:.0f}% reasoning</span>")
    else:
        bar = "<span class='sub'>&mdash;</span>"

    def tr(label, value):
        return f"<tr><td>{label}</td><td>{value}</td></tr>"

    body = (
        tr("model", model)
        + tr("harness", rawcell("harness"))
        + tr("reasoning effort", rawcell("reasoning_effort"))
        + tr("output tokens", out_tokens_cell)
        + tr("input tokens", intcell("input_tokens"))
        + tr("cache read tokens", intcell("cache_read_input_tokens"))
        + tr("cache creation tokens", intcell("cache_creation_input_tokens"))
        + tr("total cost USD", cost_cell)
        + tr("num turns", intcell("num_turns"))
        + tr("assistant messages", intcell("assistant_messages"))
        + tr("tool calls", intcell("tool_calls"))
        + tr("stop reason", rawcell("stop_reason"))
        + tr("reasoning vs tool time", f"{time_line}<br>{bar}")
    )
    return (
        "<table class='detail agent'><tbody>" + body + "</tbody></table>"
        "<p class='sub'>Reasoning time is a wall-clock proxy for reasoning effort; "
        "total cost &amp; output tokens are the cost-grounded ground truth from the API result event.</p>"
    )


def solution_detail(result):
    src = result.get("solution_source")
    if not src:
        return ""
    sha = result.get("solution_sha256", "")
    nlines = src.count("\n") + 1
    return (
        f"<details class='src'><summary>solution.py &mdash; {nlines} lines"
        + (f", sha256 {esc(sha[:12])}&hellip;" if sha else "") + "</summary>"
        f"<pre>{esc(src)}</pre></details>"
    )


# ---------------------------------------------------------------------------
# Model-identity grouping
# ---------------------------------------------------------------------------

_TASK_SUFFIX_RE = re.compile(r"__(?:" + "|".join(TASKS) + r")$")


def normalize_task(result):
    """Return a supported task, defaulting missing/unknown values to RVS."""
    task = result.get("task")
    if task in TASK_SET:
        return task
    if task is not None:
        print(f"warning: unknown task {task!r} in run {result.get('run')!r}, treating as rvs",
              file=sys.stderr)
    return "rvs"


def identity_of(result):
    """Model identity = (agent.model, agent.harness, agent.reasoning_effort)
    when the agent block (with a model name) is present; otherwise fall back
    to the run name with any trailing __<task> suffix stripped. Robust to a
    missing/partial `agent` block."""
    agent = result.get("agent") or {}
    model = agent.get("model")
    if model:
        return ("agent", model, agent.get("harness"), agent.get("reasoning_effort"))
    run = result.get("run") or "?"
    stripped = _TASK_SUFFIX_RE.sub("", run)
    return ("run", stripped)


def task_score(result):
    """The speedup a result contributes to the combined geomean.

    A task the model did not solve contributes 1.00x -- the reference
    implementation, unimproved -- which is what it actually delivered. That
    covers all three ways of not solving it: no submission (result is None),
    a submission that fails correctness, and a submission that is correct but
    whose score could not be measured. See the module docstring for why these
    are imputed rather than dropped.
    """
    if result is None:
        return 1.0
    if not result.get("correct"):
        return 1.0
    score = result.get("score_geomean_speedup")
    return 1.0 if score is None else score


def group_results(rows, suite):
    """Group flat result rows by model identity and score them over `suite`.

    Returns a list of group dicts: {identity, label(model,harness,effort),
    tasks: {task: result}, combined: float, n_solved: int, n_total: int}.
    `combined` spans the whole suite, so it is never None -- a model that
    solved nothing scores 1.00x at 0/N coverage rather than dropping out of
    the table.
    """
    suite_set = set(suite)
    groups = {}
    order = {}
    for idx, r in enumerate(rows):
        task = normalize_task(r)
        if task not in suite_set:
            continue
        ident = identity_of(r)
        g = groups.setdefault(ident, {"identity": ident, "tasks": {}})
        order.setdefault(ident, idx)
        existing = g["tasks"].get(task)
        if existing is None or (r.get("timestamp") or "") >= (existing.get("timestamp") or ""):
            g["tasks"][task] = r

    out = []
    for ident, g in groups.items():
        if ident[0] == "agent":
            _, model, harness, effort = ident
        else:
            _, model = ident
            harness, effort = None, None
        g["label"] = {"model": model, "harness": harness, "reasoning_effort": effort}

        vals = [task_score(g["tasks"].get(t)) for t in suite]
        g["combined"] = math.exp(sum(math.log(v) for v in vals) / len(vals))
        g["n_total"] = len(suite)
        g["n_solved"] = sum(
            1 for t in suite
            if (g["tasks"].get(t) or {}).get("correct")
            and (g["tasks"].get(t) or {}).get("score_geomean_speedup") is not None
        )
        # Retained for the rvs-only publication view, where a model with no
        # correct submission at all is sorted to the bottom rather than
        # interleaved among the 1.00x rows.
        g["any_correct"] = g["n_solved"] > 0
        g["_order"] = order[ident]
        out.append(g)
    return out


def task_speedup_cell(result):
    # "none" rather than an em-dash: no submission is a result, not a gap, and
    # it scores the same 1.00x as a submission that failed correctness.
    if result is None:
        return "<span class='score bad'>none</span>"
    correct = result.get("correct", False)
    score = result.get("score_geomean_speedup")
    invalid = result.get("score_geomean_speedup_invalid")
    if correct and score is not None:
        return f"<span class='score good'>{score:.2f}&times;</span>"
    if invalid is not None:
        return f"<span class='score invalid'>{invalid:.2f}&times; (invalid)</span>"
    return "<span class='score bad'>FAIL</span>"


def task_detail_block(task, result):
    agent = result.get("agent") or {}
    wall = agent.get("wall_seconds")
    mem_main, mem_sub = mem_cell(result)
    correct = result.get("correct", False)
    return f"""
    <div class="task-block">
      <h3>{esc(task)}
        <span class="{'yes' if correct else 'no'}">{'pass' if correct else 'FAIL'}</span>
        <span class="sub">&mdash; run {esc(result.get('run', '?'))}
        {(' &middot; ' + esc((result.get('timestamp') or '')[:10])) if result.get('timestamp') else ''}
        {(' &middot; wall ' + f'{wall:.0f}s') if wall is not None else ''}
        {(' &middot; mem ' + mem_main) if mem_main != '&mdash;' else ''}</span>
      </h3>
      <div class="detail-cols">
        <div><h4>Interface</h4>{iface_detail(result) or '<p class="muted">n/a</p>'}</div>
        <div><h4>Correctness</h4>{dist_detail(result) or '<p class="muted">n/a</p>'}</div>
      </div>
      <h4>Performance &amp; per-case memory</h4>{perf_detail(result) or '<p class="muted">n/a</p>'}
      <h4>Memory (baseline &amp; headline call)</h4>{memory_detail(result) or '<p class="muted">n/a</p>'}
      <h4>Agent</h4>{agent_detail(result) or '<p class="muted">n/a</p>'}
      {solution_detail(result)}
      <p class="muted">{esc(result.get('platform', ''))} &middot; python {esc(result.get('python', ''))}
      {(' &middot; ' + esc(result['error'])) if result.get('error') else ''}</p>
    </div>"""


def render(groups, suite):
    # Every suite task gets a column whether or not anyone attempted it: an
    # unattempted task is part of the score, so hiding it would hide the
    # difference between the models.
    active_tasks = list(suite) or ["rvs"]
    show_combined = len(active_tasks) > 1
    # rank, model, coverage, tasks, optional combined
    ncols = 3 + len(active_tasks) + int(show_combined)
    body = []
    for i, g in enumerate(groups, 1):
        label = g["label"]
        tasks = g["tasks"]
        combined = g["combined"]

        model_name = label["model"] or "?"
        sub_bits = [b for b in (label.get("harness"), label.get("reasoning_effort")) if b]
        sub = f"<br><span class='sub'>{' &middot; '.join(esc(b) for b in sub_bits)}</span>" if sub_bits else ""

        task_cells = "".join(
            f"<td class='num'>{task_speedup_cell(tasks.get(t))}</td>" for t in active_tasks
        )
        combined_cell = (f"<td class='num'><span class='score good'>{combined:.2f}&times;</span></td>"
                         if show_combined else "")

        # Coverage sits immediately left of the task columns so a high combined
        # score can never be read without the denominator that produced it.
        frac = g["n_solved"] / g["n_total"] if g["n_total"] else 0.0
        cov_cell = (f"<td class='num cov'>{g['n_solved']}/{g['n_total']}"
                    f"<br><span class='sub'>{frac * 100:.0f}%</span></td>")

        summary = f"""
        <tr class="summary" onclick="this.nextElementSibling.classList.toggle('open')">
          <td class="rank">{i}</td>
          <td class="run"><span class="disc">▶</span> {esc(model_name)}{sub}</td>
          {cov_cell}
          {task_cells}
          {combined_cell}
        </tr>"""

        blocks = "".join(task_detail_block(t, tasks[t]) for t in active_tasks if t in tasks)
        detail = f"""
        <tr class="detail-row"><td colspan="{ncols}"><div class="detail-wrap">
          {blocks}
        </div></td></tr>"""
        body.append(summary + detail)

    if not groups:
        body.append(f'<tr><td colspan="{ncols}" class="muted">no runs yet</td></tr>')

    task_headers = "".join(f"<th>{esc(t)}</th>" for t in active_tasks)
    combined_header = "<th>combined</th>" if show_combined else ""
    header_row = (f"<th>#</th><th>model</th><th>solved</th>"
                  f"{task_headers}{combined_header}")
    rvs_only = active_tasks == ["rvs"]
    page_title = "vMF RVS optimization — leaderboard" if rvs_only else "SciPy optimization — combined leaderboard"
    heading = "von Mises–Fisher RVS optimization — leaderboard" if rvs_only else "SciPy optimization — combined leaderboard"
    if rvs_only:
        lede = ("Each row is one <code>scipy.stats.vonmises_fisher.rvs</code> submission. "
                "Speedup is the geometric mean of throughput ratios across the dimension grid and "
                "is valid only when every interface and statistical check passes. Click a row for "
                "correctness, performance, memory, agent metadata, and source details.")
    else:
        lede = (f"One row per model, scored over the same {len(active_tasks)}-task suite. Each task "
                "column shows geometric-mean throughput speedup versus the original SciPy "
                "implementation. The combined column is the geometric mean across <em>every</em> "
                "suite task: a task the model did not solve &mdash; no submission, or one that "
                "fails correctness &mdash; counts as 1.00&times;, since that is what it delivered. "
                "The solved column is the coverage behind each score. Click a row for per-task "
                "details.")

    footer = ("Generated by <code>benchmark/leaderboard.py</code>. RVS-only publication dataset; "
              "rows are sorted by valid geometric-mean speedup."
              if rvs_only else
              "Generated by <code>benchmark/leaderboard.py</code>. Rows are grouped by model identity "
              "and sorted by combined score over the full suite, with unsolved tasks at 1.00&times;. "
              "Comparable only across models run on the same suite, prompts and measurement regime.")
    return (TEMPLATE
            .replace("__ROWS__", "\n".join(body))
            .replace("__HEADER__", header_row)
            .replace("__PAGE_TITLE__", page_title)
            .replace("__HEADING__", heading)
            .replace("__LEDE__", lede)
            .replace("__FOOTER__", footer))


TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__PAGE_TITLE__</title>
<style>
  :root {
    --bg: #ffffff; --fg: #1a1a1a; --muted: #6b7280; --line: #e5e7eb;
    --row: #f9fafb; --accent: #2563eb; --good: #16a34a; --bad: #dc2626;
    --warn: #d97706; --chip: #f3f4f6;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #0f1115; --fg: #e5e7eb; --muted: #9ca3af; --line: #2a2f3a;
      --row: #161a21; --accent: #60a5fa; --good: #4ade80; --bad: #f87171;
      --warn: #fbbf24; --chip: #1c2128;
    }
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 2rem 1.25rem 4rem; background: var(--bg); color: var(--fg);
    font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  .wrap { max-width: 1200px; margin: 0 auto; }
  h1 { font-size: 1.5rem; margin: 0 0 .25rem; }
  .lede { color: var(--muted); margin: 0 0 1.5rem; max-width: 78ch; }
  .table-scroll { overflow-x: auto; border: 1px solid var(--line); border-radius: 10px; }
  table.board { width: 100%; border-collapse: collapse; min-width: 900px; }
  .board thead th {
    text-align: left; font-size: .72rem; text-transform: uppercase; letter-spacing: .04em;
    color: var(--muted); padding: .7rem .8rem; border-bottom: 1px solid var(--line);
    white-space: nowrap; position: sticky; top: 0; background: var(--bg);
  }
  .board td { padding: .7rem .8rem; border-bottom: 1px solid var(--line); vertical-align: top; }
  .summary { cursor: pointer; }
  .summary:hover { background: var(--row); }
  .rank { color: var(--muted); font-variant-numeric: tabular-nums; }
  .run { font-weight: 600; white-space: nowrap; }
  .disc { display: inline-block; color: var(--muted); font-size: .7rem; transition: transform .15s; }
  .num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
  .cov { color: var(--muted); font-weight: 600; }
  .score { font-weight: 700; }
  .score.good { color: var(--good); }
  .score.bad { color: var(--bad); }
  .score.invalid { color: var(--warn); text-decoration: line-through; }
  td.yes, span.yes { color: var(--good); font-weight: 600; }
  td.no, span.no { color: var(--bad); font-weight: 700; }
  .mem .sub, .sub { color: var(--muted); font-size: .8rem; }
  .stop { font-size: .72rem; padding: .1rem .45rem; border-radius: 999px; background: var(--chip); color: var(--muted); white-space: nowrap; }
  .stop.completed { color: var(--good); }
  .stop.token_budget_exceeded, .stop.time_budget_exceeded { color: var(--warn); }
  .detail-row { display: none; }
  .detail-row.open { display: table-row; }
  .summary:has(+ .detail-row.open) .disc { transform: rotate(90deg); }
  .detail-wrap { padding: .5rem .25rem 1rem; }
  .task-block { margin-top: 1.25rem; padding-top: 1rem; border-top: 1px solid var(--line); }
  .task-block:first-child { margin-top: 0; padding-top: 0; border-top: none; }
  .task-block h3 { margin: 0 0 .5rem; font-size: 1rem; text-transform: capitalize; }
  .detail-cols { display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; }
  @media (max-width: 720px) { .detail-cols { grid-template-columns: 1fr; } }
  .detail-wrap h4 { margin: 1rem 0 .4rem; font-size: .85rem; }
  table.detail { border-collapse: collapse; font-size: .82rem; width: 100%; }
  table.detail th, table.detail td { padding: .28rem .5rem; border-bottom: 1px solid var(--line); text-align: right; }
  table.detail th:first-child, table.detail td:first-child,
  table.detail th:nth-child(3), table.detail td:nth-child(3) { text-align: left; }
  .good { color: var(--good); } .bad { color: var(--bad); }
  table.detail.agent { max-width: 32rem; }
  table.detail.agent td:first-child { color: var(--muted); white-space: nowrap; }
  table.detail.agent td:last-child { text-align: left; }
  .rbar { display: inline-block; width: 160px; height: 8px; border-radius: 999px;
          background: var(--chip); overflow: hidden; vertical-align: middle; margin-right: .4rem; }
  .rbar > span { display: block; height: 100%; background: var(--accent); }
  ul.iface { list-style: none; padding: 0; margin: 0; font-size: .85rem; }
  ul.iface li { padding: .15rem 0; }
  .muted { color: var(--muted); }
  details.src { margin-top: 1rem; }
  details.src summary { cursor: pointer; color: var(--muted); font-size: .82rem; }
  details.src pre { overflow: auto; background: var(--chip); padding: .75rem;
                    border-radius: 8px; font-size: .78rem; line-height: 1.4; max-height: 480px;
                    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
  footer { color: var(--muted); font-size: .8rem; margin-top: 1.5rem; }
</style>
</head>
<body>
<div class="wrap">
  <h1>__HEADING__</h1>
  <p class="lede">__LEDE__</p>
  <div class="table-scroll">
  <table class="board">
    <thead><tr>
      __HEADER__
    </tr></thead>
    <tbody>
__ROWS__
    </tbody>
  </table>
  </div>
  <footer>__FOOTER__</footer>
</div>
</body>
</html>
"""


def resolve_suite(spec, rows):
    """Turn a --suite spec into an ordered task list.

    `present` (the default) keeps the historical behavior of inferring the
    suite from whatever is in results_dir. That is fine for a quick look but
    wrong for publication: it silently redefines the denominator every time a
    result is added, so pass an explicit suite for a published table.
    """
    if spec == "present":
        found = {normalize_task(r) for r in rows}
        return [t for t in TASKS if t in found] or ["rvs"]
    if spec in SUITE_PRESETS:
        return list(SUITE_PRESETS[spec])
    tasks = [t.strip() for t in spec.split(",") if t.strip()]
    unknown = [t for t in tasks if t not in TASK_SET]
    if unknown:
        raise SystemExit(f"unknown task(s) in --suite: {', '.join(unknown)}")
    if not tasks:
        raise SystemExit("--suite is empty")
    return tasks


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    argv = sys.argv[1:]
    suite_spec = "present"
    positional = []
    i = 0
    while i < len(argv):
        if argv[i] == "--suite":
            i += 1
            if i >= len(argv):
                raise SystemExit("--suite needs a value "
                                 f"({'|'.join(SUITE_PRESETS)}|present|t1,t2,...)")
            suite_spec = argv[i]
        elif argv[i].startswith("--suite="):
            suite_spec = argv[i].split("=", 1)[1]
        elif argv[i].startswith("--"):
            raise SystemExit(f"unknown option: {argv[i]}")
        else:
            positional.append(argv[i])
        i += 1

    results_dir = positional[0] if positional else os.path.join(here, "results")
    out_path = positional[1] if len(positional) > 1 else os.path.join(here, "LEADERBOARD.html")

    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        try:
            with open(path) as f:
                result = json.load(f)
            if result.get("run") not in PUBLICATION_EXCLUDED_RUNS:
                rows.append(result)
        except Exception as e:
            print(f"skipped {path}: {e}", file=sys.stderr)

    suite = resolve_suite(suite_spec, rows)
    groups = group_results(rows, suite)
    groups.sort(key=lambda g: g["_order"])  # stable tie-break: first-seen order
    groups.sort(key=lambda g: (g["any_correct"], g["combined"]), reverse=True)

    # Submitted source is embedded in <pre> blocks and may contain trailing
    # spaces. Strip them from the generated artifact so diff checks stay clean.
    rendered = "\n".join(line.rstrip() for line in render(groups, suite).splitlines()) + "\n"
    with open(out_path, "w") as f:
        f.write(rendered)
    print(f"wrote {out_path} ({len(rows)} result{'s' if len(rows) != 1 else ''}, "
          f"{len(groups)} model{'s' if len(groups) != 1 else ''}, "
          f"suite={suite_spec} [{len(suite)} task{'s' if len(suite) != 1 else ''}])")
    for g in groups:
        print(f"  {g['combined']:8.2f}x  {g['n_solved']:>3}/{g['n_total']:<3}  "
              f"{g['label']['model']}")


if __name__ == "__main__":
    main()
