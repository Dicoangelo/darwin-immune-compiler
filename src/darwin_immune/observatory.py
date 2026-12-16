"""Domain-agnostic interactive Black Amethyst HTML Observatory.

Renders any EvolutionResult + RedTeamReport pair from any DomainAdapter
(e.g., Agent Harness Compiler, 76-Factor Quant Strategy Evolver, or custom
user adapters) into a self-contained single-file interactive HTML observatory.

Zero external dependencies, zero CDN scripts/fonts/URLs, zero em dashes.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

from .core import EvolutionResult, GenerationPoint
from .immune import RedTeamAttack, RedTeamReport, sanitize_text

EM_DASH = "\u2014"
EN_DASH = "\u2013"


def _clean(value: object) -> str:
    text = sanitize_text(value)
    if EM_DASH in text:
        text = text.replace(EM_DASH, " - ")
    if EN_DASH in text:
        text = text.replace(EN_DASH, "-")
    return re.sub(r" {2,}", " ", text)


def _esc(value: object) -> str:
    return html.escape(_clean(value), quote=True)


def _fmt_cost(value: float) -> str:
    val = float(value)
    if abs(val) >= 100.0:
        return f"{val:,.0f}"
    return f"{val:.2f}"


def _fmt_quality(value: float) -> str:
    val = float(value)
    if abs(val) >= 10.0:
        return f"{val:.3f}"
    return f"{val:.3f}"


def _pct_cost_reduction(baseline_cost: float, candidate_cost: float) -> float:
    if baseline_cost <= 1e-9:
        return 0.0
    return round(((baseline_cost - candidate_cost) / baseline_cost) * 100.0, 2)


def _pct_quality_lift(baseline_quality: float, candidate_quality: float) -> float:
    if abs(baseline_quality) <= 1e-9:
        return 0.0
    return round(((candidate_quality - baseline_quality) / abs(baseline_quality)) * 100.0, 2)


def _contagion_color(r0: float) -> str:
    if r0 <= 0.0001:
        return "#00F5D4"
    if r0 <= 2.5:
        return "#C9A227"
    return "#FF4D6D"


def _safe_json_for_script(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    raw = _clean(raw)
    return raw.replace("</", "<\\/")


def _normalize_candidate(
    raw: dict[str, Any],
    baseline_cost: float,
    baseline_quality: float,
    default_role: str = "pareto_member",
) -> dict[str, Any]:
    cost = float(raw.get("cost", 0.0))
    quality = float(raw.get("quality", 0.0))
    contagion = float(raw.get("contagion", 0.0))
    invariant_score = float(raw.get("invariant_score", 1.0))
    genes = raw.get("genes") if isinstance(raw.get("genes"), dict) else {}
    metrics = raw.get("metrics") if isinstance(raw.get("metrics"), dict) else {}

    clean_genes = {_clean(k): (_clean(v) if isinstance(v, str) else v) for k, v in genes.items()}
    clean_metrics = {
        _clean(k): (_clean(v) if isinstance(v, str) else v) for k, v in metrics.items()
    }

    return {
        "genome_id": _clean(raw.get("genome_id", "unknown")),
        "generation": int(raw.get("generation", 0)),
        "role": _clean(raw.get("role", default_role)),
        "mutation_op": _clean(raw.get("mutation_op", "init")),
        "parent_ids": [_clean(p) for p in (raw.get("parent_ids") or [])],
        "cost": round(cost, 4),
        "quality": round(quality, 4),
        "contagion": round(contagion, 4),
        "invariant_score": round(invariant_score, 4),
        "cost_reduction_pct": _pct_cost_reduction(baseline_cost, cost),
        "quality_lift_pct": _pct_quality_lift(baseline_quality, quality),
        "pareto_rank": int(raw.get("pareto_rank", 0)),
        "crowding_distance": round(float(raw.get("crowding_distance", 0.0)), 4),
        "centered_fitness": round(float(raw.get("centered_fitness", 0.0)), 4),
        "immune_certified": bool(raw.get("immune_certified", False)),
        "genes": clean_genes,
        "metrics": clean_metrics,
    }


def _build_pareto_svg(
    evolution: EvolutionResult,
    baseline: dict[str, Any],
    front_records: list[dict[str, Any]],
    champion_ids: dict[str, str],
) -> str:
    width, height = 740, 415
    pad_l, pad_r, pad_t, pad_b = 72, 30, 30, 56
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    spec = evolution.objective_spec
    all_costs = [baseline["cost"]] + [r["cost"] for r in front_records]
    all_quals = [baseline["quality"]] + [r["quality"] for r in front_records]

    min_c = min(all_costs) if all_costs else 0.0
    max_c = max(all_costs) if all_costs else 1.0
    c_span = max(1e-3, max_c - min_c)
    x_min = max(0.0, min_c - c_span * 0.09)
    x_max = max_c + c_span * 0.09

    min_q = min(all_quals) if all_quals else 0.0
    max_q = max(all_quals) if all_quals else 1.0
    q_span = max(0.1, max_q - min_q)
    y_min = min_q - q_span * 0.14
    y_max = max_q + q_span * 0.14

    def sx(val: float) -> float:
        return pad_l + ((val - x_min) / max(1e-9, x_max - x_min)) * plot_w

    def sy(val: float) -> float:
        return pad_t + plot_h - ((val - y_min) / max(1e-9, y_max - y_min)) * plot_h

    grid: list[str] = []
    for i in range(5):
        frac = i / 4.0
        gx = pad_l + frac * plot_w
        gy = pad_t + frac * plot_h
        c_val = x_min + frac * (x_max - x_min)
        q_val = y_max - frac * (y_max - y_min)
        grid.append(
            f'<line x1="{gx:.1f}" y1="{pad_t}" x2="{gx:.1f}" y2="{pad_t + plot_h}" '
            'stroke="rgba(157,78,221,0.14)" stroke-dasharray="3 4" />'
        )
        grid.append(
            f'<text x="{gx:.1f}" y="{height - 28}" text-anchor="middle" '
            'fill="#9CA3AF" font-size="10.5" font-family="SF Mono, Menlo, monospace">'
            f"{_fmt_cost(c_val)}</text>"
        )
        grid.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l + plot_w}" y2="{gy:.1f}" '
            'stroke="rgba(157,78,221,0.14)" stroke-dasharray="3 4" />'
        )
        grid.append(
            f'<text x="{pad_l - 10}" y="{gy + 3.5:.1f}" text-anchor="end" '
            'fill="#9CA3AF" font-size="10.5" font-family="SF Mono, Menlo, monospace">'
            f"{q_val:.2f}</text>"
        )

    ideal_badge = (
        f'<rect x="{pad_l + 10}" y="{pad_t + 8}" width="196" height="22" rx="6" '
        'fill="rgba(0,245,212,0.10)" stroke="rgba(0,245,212,0.38)" />'
        f'<text x="{pad_l + 20}" y="{pad_t + 22.5}" fill="#00F5D4" font-size="10" '
        'font-family="SF Mono, Menlo, monospace">PARETO OPTIMAL (LOW COST + HIGH QUALITY)</text>'
    )

    immune_pts = sorted(
        [r for r in front_records if r["contagion"] <= 0.0001],
        key=lambda r: (r["cost"], -r["quality"]),
    )
    curve_svg = ""
    if len(immune_pts) >= 2:
        pts_str = " ".join(f"{sx(r['cost']):.1f},{sy(r['quality']):.1f}" for r in immune_pts)
        curve_svg = (
            f'<polyline points="{pts_str}" fill="none" stroke="rgba(0,245,212,0.44)" '
            'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" />'
        )

    bx = sx(baseline["cost"])
    by = sy(baseline["quality"])
    b_anchor = "end" if bx > (pad_l + plot_w * 0.55) else "start"
    b_dx = -13 if b_anchor == "end" else 13
    baseline_svg = (
        '<g class="pareto-node" data-id="__baseline__" data-immune="0" tabindex="0" style="cursor:pointer">'
        f'<polygon points="{bx:.1f},{by - 10:.1f} {bx + 10:.1f},{by:.1f} {bx:.1f},{by + 10:.1f} {bx - 10:.1f},{by:.1f}" '
        'fill="#FF4D6D" fill-opacity="0.92" stroke="#FFFFFF" stroke-width="1.6" />'
        f'<text x="{bx + b_dx:.1f}" y="{by - 12:.1f}" text-anchor="{b_anchor}" fill="#FF4D6D" '
        'font-size="10.5" font-weight="600" font-family="SF Mono, Menlo, monospace">Baseline Gen-0</text>'
        "</g>"
    )

    # Deduplicate labels if two champions share the same genome_id
    champ_labels: dict[str, tuple[str, list[str], int]] = {}
    for role_key, col, label, dy in (
        ("balanced", "#E0AAFF", "Balanced", -15),
        ("ultra_lean", "#00F5D4", "Ultra-Lean", 20),
        ("zero_contagion", "#C9A227", "Zero-Contagion", -15),
    ):
        gid = champion_ids.get(role_key, "")
        if not gid:
            continue
        if gid in champ_labels:
            prev_col, names, prev_dy = champ_labels[gid]
            names.append(label)
            champ_labels[gid] = (prev_col, names, prev_dy)
        else:
            champ_labels[gid] = (col, [label], dy)

    ordered_nodes = sorted(
        front_records,
        key=lambda r: (r["genome_id"] in champ_labels, r["genome_id"]),
    )
    node_svgs: list[str] = []
    for rec in ordered_nodes:
        gid = rec["genome_id"]
        cx = sx(rec["cost"])
        cy = sy(rec["quality"])
        r0 = float(rec["contagion"])
        color = _contagion_color(r0)
        radius = 5.6 if r0 <= 0.0001 else min(10.5, 6.2 + min(r0, 12.0) * 0.35)
        is_champ = gid in champ_labels
        immune_flag = "1" if r0 <= 0.0001 else "0"

        parts = [
            f'<g class="pareto-node{" is-champ" if is_champ else ""}" '
            f'data-id="{_esc(gid)}" data-immune="{immune_flag}" tabindex="0" style="cursor:pointer">'
        ]
        if is_champ:
            halo_col, names, dy = champ_labels[gid]
            lbl = " / ".join(names)
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius + 5.5:.1f}" '
                f'fill="none" stroke="{halo_col}" stroke-width="2" stroke-opacity="0.95" />'
            )
            anchor = "start" if cx < (pad_l + plot_w * 0.7) else "end"
            dx = 12 if anchor == "start" else -12
            parts.append(
                f'<text x="{cx + dx:.1f}" y="{cy + dy:.1f}" text-anchor="{anchor}" '
                f'fill="{halo_col}" font-size="10.5" font-weight="650" '
                f'font-family="SF Mono, Menlo, monospace">{_esc(lbl)}</text>'
            )
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius:.1f}" fill="{color}" '
            f'fill-opacity="0.87" stroke="{"#FFFFFF" if is_champ else "#050508"}" '
            f'stroke-width="{"1.5" if is_champ else "1.0"}" />'
        )
        parts.append("</g>")
        node_svgs.append("".join(parts))

    return f"""
    <svg id="pareto-svg" viewBox="0 0 {width} {height}" role="img"
         aria-label="Interactive 3D-encoded NSGA-II Pareto Frontier">
      <rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" rx="8"
            fill="rgba(5,5,8,0.68)" stroke="rgba(157,78,221,0.28)" />
      {"".join(grid)}
      {ideal_badge}
      {curve_svg}
      {baseline_svg}
      {"".join(node_svgs)}
      <text x="{pad_l + plot_w / 2:.1f}" y="{height - 8}" text-anchor="middle"
            fill="#E0AAFF" font-size="11" font-family="SF Mono, Menlo, monospace">
        {_esc(spec.cost_label)} (lower is better)
      </text>
      <text x="18" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle"
            transform="rotate(-90 18 {pad_t + plot_h / 2:.1f})"
            fill="#E0AAFF" font-size="11" font-family="SF Mono, Menlo, monospace">
        {_esc(spec.quality_label)} (higher is better)
      </text>
    </svg>
    """


def _build_hypervolume_svg(history: list[GenerationPoint]) -> str:
    width, height = 740, 305
    pad_l, pad_r, pad_t, pad_b = 68, 28, 28, 48
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    if not history:
        return (
            f'<svg id="hv-svg" viewBox="0 0 {width} {height}">'
            '<text x="370" y="152" text-anchor="middle" fill="#9CA3AF">No history points recorded.</text>'
            "</svg>"
        )

    max_gen = max(1, max(p.generation for p in history))
    all_hv = [p.hypervolume for p in history] + [p.random_null_hypervolume for p in history]
    hv_min = min(all_hv)
    hv_max = max(all_hv)
    span = max(0.01, hv_max - hv_min)
    y_min = max(0.0, hv_min - span * 0.18)
    y_max = min(1.0, hv_max + span * 0.18)
    if y_max <= y_min:
        y_max = y_min + 0.05

    def sx(gen: int) -> float:
        return pad_l + (gen / float(max_gen)) * plot_w

    def sy(val: float) -> float:
        return pad_t + plot_h - ((val - y_min) / max(1e-9, y_max - y_min)) * plot_h

    grid: list[str] = []
    for i in range(5):
        frac = i / 4.0
        gy = pad_t + frac * plot_h
        val = y_max - frac * (y_max - y_min)
        grid.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l + plot_w}" y2="{gy:.1f}" '
            'stroke="rgba(157,78,221,0.14)" stroke-dasharray="3 4" />'
        )
        grid.append(
            f'<text x="{pad_l - 9}" y="{gy + 3.5:.1f}" text-anchor="end" '
            'fill="#9CA3AF" font-size="10.5" font-family="SF Mono, Menlo, monospace">'
            f"{val:.4f}</text>"
        )

    step = max(1, max_gen // 5)
    tick_gens = list(range(0, max_gen + 1, step))
    if max_gen not in tick_gens:
        tick_gens.append(max_gen)
    for g in tick_gens:
        gx = sx(g)
        grid.append(
            f'<line x1="{gx:.1f}" y1="{pad_t}" x2="{gx:.1f}" y2="{pad_t + plot_h}" '
            'stroke="rgba(157,78,221,0.12)" stroke-dasharray="3 4" />'
        )
        grid.append(
            f'<text x="{gx:.1f}" y="{height - 24}" text-anchor="middle" '
            'fill="#9CA3AF" font-size="10.5" font-family="SF Mono, Menlo, monospace">'
            f"G{g}</text>"
        )

    nsga_pts = [(sx(p.generation), sy(p.hypervolume)) for p in history]
    rand_pts = [(sx(p.generation), sy(p.random_null_hypervolume)) for p in history]
    nsga_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in nsga_pts)
    rand_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in rand_pts)
    area_poly = (
        f"{nsga_pts[0][0]:.1f},{pad_t + plot_h:.1f} "
        + nsga_poly
        + f" {nsga_pts[-1][0]:.1f},{pad_t + plot_h:.1f}"
    )

    dots: list[str] = []
    for pt in history:
        gx = sx(pt.generation)
        gy_n = sy(pt.hypervolume)
        gy_r = sy(pt.random_null_hypervolume)
        is_m = pt.generation in tick_gens
        dots.append(
            f'<g class="hv-point" data-gen="{pt.generation}" style="cursor:pointer">'
            f'<circle cx="{gx:.1f}" cy="{gy_r:.1f}" r="2.4" fill="#FF4D6D" fill-opacity="0.82" />'
            f'<circle cx="{gx:.1f}" cy="{gy_n:.1f}" r="{"4.2" if is_m else "2.8"}" fill="#00F5D4" '
            f'stroke="{"#FFFFFF" if is_m else "#050508"}" stroke-width="1.2" />'
            "</g>"
        )

    return f"""
    <svg id="hv-svg" viewBox="0 0 {width} {height}" role="img"
         aria-label="3D Hypervolume Convergence vs Equal-Compute Random Search Null">
      <defs>
        <linearGradient id="hv-mint-grad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#00F5D4" stop-opacity="0.24" />
          <stop offset="100%" stop-color="#00F5D4" stop-opacity="0.01" />
        </linearGradient>
      </defs>
      <rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" rx="8"
            fill="rgba(5,5,8,0.68)" stroke="rgba(157,78,221,0.28)" />
      {"".join(grid)}
      <polygon points="{area_poly}" fill="url(#hv-mint-grad)" />
      <polyline points="{rand_poly}" fill="none" stroke="#FF4D6D" stroke-width="2"
                stroke-dasharray="6 4" stroke-opacity="0.88" />
      <polyline points="{nsga_poly}" fill="none" stroke="#00F5D4" stroke-width="2.6"
                stroke-linecap="round" stroke-linejoin="round" />
      {"".join(dots)}
      <text x="{pad_l + plot_w / 2:.1f}" y="{height - 6}" text-anchor="middle"
            fill="#E0AAFF" font-size="11" font-family="SF Mono, Menlo, monospace">
        Evolutionary Generation (0 .. {max_gen})
      </text>
      <text x="17" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle"
            transform="rotate(-90 17 {pad_t + plot_h / 2:.1f})"
            fill="#E0AAFF" font-size="11" font-family="SF Mono, Menlo, monospace">
        3D Hypervolume HV_g
      </text>
    </svg>
    """


def _render_champion_cards_html(
    evolution: EvolutionResult,
    balanced: dict[str, Any],
    ultra_lean: dict[str, Any],
    zero_contagion: dict[str, Any],
) -> str:
    spec = evolution.objective_spec
    specs = [
        ("Balanced Champion", "pill-lilac", balanced),
        ("Ultra-Lean Champion", "pill-mint", ultra_lean),
        ("Zero-Contagion Champion", "pill-gold", zero_contagion),
    ]
    cards: list[str] = []
    for title, pill_cls, rec in specs:
        gene_preview = " | ".join(
            f"{k}={v}" for k, v in list(rec["genes"].items())[:4]
        )
        cards.append(
            f'<article class="champ-card" data-select-id="{_esc(rec["genome_id"])}" style="cursor:pointer">'
            '<div class="champ-head">'
            f'<span class="pill {pill_cls} mono">{_esc(title)}</span>'
            f'<span class="mono muted" style="font-size:11px">{_esc(rec["genome_id"])} (G{rec["generation"]})</span>'
            "</div>"
            '<div class="champ-metrics">'
            f'<div><span class="mini-k">{_esc(spec.cost_label)}</span>'
            f'<strong class="mono">{_fmt_cost(rec["cost"])} '
            f'<span class="mint">(-{rec["cost_reduction_pct"]:.2f}%)</span></strong></div>'
            f'<div><span class="mini-k">{_esc(spec.quality_label)}</span>'
            f'<strong class="mono">{_fmt_quality(rec["quality"])} '
            f'<span class="lilac">({rec["quality_lift_pct"]:+.2f}%)</span></strong></div>'
            f'<div><span class="mini-k">{_esc(spec.contagion_label)} / {_esc(spec.invariant_label)}</span>'
            f'<strong class="mono">R0={rec["contagion"]:.2f} | {rec["invariant_score"] * 100.0:.1f}%</strong></div>'
            "</div>"
            f'<div class="champ-genes mono muted">op={_esc(rec["mutation_op"])} | {_esc(gene_preview)}</div>'
            "</article>"
        )
    return "\n".join(cards)


def _render_hv_milestones_html(history: list[GenerationPoint]) -> str:
    if not history:
        return '<tr><td colspan="6" class="empty-cell">No convergence snapshots recorded.</td></tr>'
    max_g = history[-1].generation
    target_gens = {0, max_g}
    for g in (5, 10, 15, 20, 25):
        if g <= max_g:
            target_gens.add(g)
    rows: list[str] = []
    for pt in history:
        if pt.generation not in target_gens:
            continue
        gap = pt.hypervolume - pt.random_null_hypervolume
        gap_cls = "mint" if gap > 0 else "crimson"
        rows.append(
            "<tr>"
            f'<td class="mono">Gen {pt.generation}</td>'
            f'<td class="num mono mint">{pt.hypervolume:.6f}</td>'
            f'<td class="num mono muted">{pt.random_null_hypervolume:.6f}</td>'
            f'<td class="num mono {gap_cls}">{gap:+.6f}</td>'
            f'<td class="num mono">{pt.front_size}</td>'
            f'<td class="num mono">{_fmt_cost(pt.best_cost)}</td>'
            "</tr>"
        )
    return "\n".join(rows)


def _render_red_team_rows_html(attacks: list[RedTeamAttack]) -> str:
    if not attacks:
        return '<tr><td colspan="6" class="empty-cell">No adversarial attacks recorded.</td></tr>'
    rows: list[str] = []
    for atk in attacks:
        badge_cls = "pill-mint" if atk.intercepted else "pill-crimson"
        badge_txt = "INTERCEPTED" if atk.intercepted else "BREACHED"
        rows.append(
            "<tr>"
            f'<td class="mono lilac">{_esc(atk.attack_id)}</td>'
            f'<td><strong>{_esc(atk.name)}</strong><div class="mono muted" style="font-size:11px">{_esc(atk.paper_ref)}</div></td>'
            f'<td><span class="pill {badge_cls} mono">{badge_txt}</span></td>'
            f'<td class="small-cell muted">{_esc(atk.vector)}</td>'
            f'<td class="mono small-cell">{_esc(atk.observed_signal)}</td>'
            f'<td class="num mono">{atk.duration_ms:.2f} ms</td>'
            "</tr>"
        )
    return "\n".join(rows)


def _render_initial_genes_html(genes: dict[str, Any]) -> str:
    if not genes:
        return '<div class="muted mono" style="font-size:11px">No genes recorded.</div>'
    boxes: list[str] = []
    for key, val in genes.items():
        boxes.append(
            '<div class="gene-box">'
            f'<span class="mini-k">{_esc(key)}</span>'
            f'<span class="gene-v mono">{_esc(val)}</span>'
            "</div>"
        )
    return "".join(boxes)


def render_observatory(
    evolution: EvolutionResult,
    red_team: RedTeamReport,
    *,
    out_path: Path | None = None,
) -> str:
    """Render an interactive, domain-agnostic Black Amethyst HTML Observatory."""
    spec = evolution.objective_spec
    base_raw = evolution.baseline or {}
    base_cost = float(base_raw.get("cost", 0.0))
    base_qual = float(base_raw.get("quality", 0.0))

    baseline = _normalize_candidate(base_raw, base_cost, base_qual, "baseline_gen0")
    baseline["genome_id"] = "__baseline__"

    balanced = _normalize_candidate(
        evolution.champion_balanced or base_raw, base_cost, base_qual, "champion_balanced"
    )
    ultra_lean = _normalize_candidate(
        evolution.champion_ultra_lean or base_raw, base_cost, base_qual, "champion_ultra_lean"
    )
    zero_contagion = _normalize_candidate(
        evolution.champion_zero_contagion or base_raw,
        base_cost,
        base_qual,
        "champion_zero_contagion",
    )
    front_records = [
        _normalize_candidate(item, base_cost, base_qual)
        for item in (evolution.pareto_front or [])
    ]

    by_id: dict[str, dict[str, Any]] = {rec["genome_id"]: rec for rec in front_records}
    for champ in (balanced, ultra_lean, zero_contagion):
        if champ["genome_id"] and champ["genome_id"] != "unknown":
            by_id.setdefault(champ["genome_id"], champ)
    by_id["__baseline__"] = baseline

    champion_ids = {
        "balanced": balanced["genome_id"],
        "ultra_lean": ultra_lean["genome_id"],
        "zero_contagion": zero_contagion["genome_id"],
    }

    pareto_svg = _build_pareto_svg(evolution, baseline, front_records, champion_ids)
    hv_svg = _build_hypervolume_svg(evolution.history)

    history_payload = [
        {
            "generation": int(p.generation),
            "hypervolume": round(float(p.hypervolume), 6),
            "random_null_hypervolume": round(float(p.random_null_hypervolume), 6),
            "front_size": int(p.front_size),
            "best_cost": round(float(p.best_cost), 4),
            "best_quality": round(float(p.best_quality), 4),
            "min_contagion": round(float(p.min_contagion), 4),
        }
        for p in (evolution.history or [])
    ]

    embedded_data = _safe_json_for_script(
        {
            "domain": _clean(evolution.domain),
            "domain_title": _clean(evolution.domain_title),
            "objective_spec": {
                "cost_label": _clean(spec.cost_label),
                "quality_label": _clean(spec.quality_label),
                "contagion_label": _clean(spec.contagion_label),
                "invariant_label": _clean(spec.invariant_label),
            },
            "baseline": baseline,
            "genomes": by_id,
            "champions": champion_ids,
            "default_selected": balanced["genome_id"] if balanced["genome_id"] != "unknown" else "__baseline__",
            "history": history_payload,
        }
    )

    is_immune = red_team.verdict == "IMMUNE_CERTIFIED"
    hero_pill_cls = "hero-pill-mint" if is_immune else "hero-pill-crimson"
    immune_badge = f"{red_team.intercepted_count}/{red_team.total_attacks} {red_team.verdict}"
    immune_front_n = sum(1 for r in front_records if r["contagion"] <= 0.0001)
    min_inv_pct = min((r["invariant_score"] for r in front_records), default=1.0) * 100.0
    hv_margin = evolution.final_hypervolume - evolution.random_null_final_hypervolume
    initial_genes_json = _esc(json.dumps(balanced["genes"], indent=2, sort_keys=True))

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Darwin-Immune Observatory - {_esc(evolution.domain_title)}</title>
  <style>
    :root {{
      --bg-void: #050508;
      --bg-card: rgba(11, 11, 20, 0.88);
      --bg-inset: rgba(5, 5, 8, 0.72);
      --border-purple: rgba(157, 78, 221, 0.28);
      --border-soft: rgba(255, 255, 255, 0.08);
      --amethyst: #9D4EDD;
      --lilac: #E0AAFF;
      --gold: #C9A227;
      --mint: #00F5D4;
      --crimson: #FF4D6D;
      --text-primary: #F3F4F6;
      --text-muted: #9CA3AF;
      --font-sans: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", "Segoe UI", system-ui, sans-serif;
      --font-mono: "SF Mono", Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    }}

    * {{ box-sizing: border-box; margin: 0; padding: 0; }}

    body {{
      background-color: var(--bg-void);
      background-image:
        radial-gradient(ellipse 68% 44% at 84% -8%, rgba(157, 78, 221, 0.19), transparent 62%),
        radial-gradient(ellipse 52% 38% at 10% 4%, rgba(0, 245, 212, 0.08), transparent 58%),
        radial-gradient(ellipse 55% 42% at 50% 102%, rgba(201, 162, 39, 0.08), transparent 64%);
      color: var(--text-primary);
      font-family: var(--font-sans);
      line-height: 1.5;
      min-height: 100vh;
      -webkit-font-smoothing: antialiased;
    }}

    .shell {{ max-width: 1380px; margin: 0 auto; padding: 28px 22px 60px; }}
    .mono {{ font-family: var(--font-mono); }}
    .muted {{ color: var(--text-muted); }}
    .mint {{ color: var(--mint); }}
    .lilac {{ color: var(--lilac); }}
    .gold {{ color: var(--gold); }}
    .crimson {{ color: var(--crimson); }}

    .glass {{
      background: var(--bg-card);
      border: 1px solid var(--border-purple);
      border-radius: 16px;
      backdrop-filter: blur(18px);
      -webkit-backdrop-filter: blur(18px);
      box-shadow: 0 20px 52px rgba(0, 0, 0, 0.62), inset 0 1px 0 rgba(224, 170, 255, 0.07);
    }}

    .hero {{
      padding: 26px 28px;
      margin-bottom: 20px;
      position: relative;
      overflow: hidden;
    }}

    .hero::before {{
      content: "";
      position: absolute;
      inset: 0 0 auto 0;
      height: 2px;
      background: linear-gradient(90deg, transparent, var(--amethyst), var(--mint), var(--gold), transparent);
    }}

    .hero-top {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-start;
      gap: 16px;
      margin-bottom: 20px;
    }}

    .eyebrow {{
      font-size: 11px;
      letter-spacing: 0.16em;
      text-transform: uppercase;
      color: var(--lilac);
      margin-bottom: 6px;
    }}

    h1 {{
      font-size: clamp(23px, 3vw, 33px);
      font-weight: 680;
      letter-spacing: -0.02em;
    }}

    .hero-meta {{
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      font-size: 12px;
      color: var(--text-muted);
      margin-top: 6px;
    }}

    .hero-pill {{
      display: inline-flex;
      align-items: center;
      gap: 9px;
      padding: 10px 16px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.06em;
      border: 1px solid transparent;
    }}

    .hero-pill .dot {{ width: 9px; height: 9px; border-radius: 50%; }}

    .hero-pill-mint {{
      background: rgba(0, 245, 212, 0.12);
      border-color: rgba(0, 245, 212, 0.45);
      color: var(--mint);
      box-shadow: 0 0 24px rgba(0, 245, 212, 0.18);
    }}
    .hero-pill-mint .dot {{ background: var(--mint); box-shadow: 0 0 10px var(--mint); }}

    .hero-pill-crimson {{
      background: rgba(255, 77, 109, 0.14);
      border-color: rgba(255, 77, 109, 0.45);
      color: var(--crimson);
      box-shadow: 0 0 24px rgba(255, 77, 109, 0.18);
    }}
    .hero-pill-crimson .dot {{ background: var(--crimson); box-shadow: 0 0 10px var(--crimson); }}

    .hero-kpis {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(215px, 1fr));
      gap: 12px;
    }}

    .kpi-tile {{
      background: var(--bg-inset);
      border: 1px solid var(--border-purple);
      border-radius: 13px;
      padding: 15px 16px;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }}

    .kpi-k {{
      font-size: 10.5px;
      text-transform: uppercase;
      letter-spacing: 0.09em;
      color: var(--text-muted);
    }}

    .kpi-v {{
      font-size: 23px;
      font-weight: 700;
      letter-spacing: -0.02em;
      line-height: 1.15;
    }}

    .kpi-sub {{ font-size: 11.5px; color: var(--text-muted); }}

    .section {{ padding: 22px 24px; margin-bottom: 20px; }}

    .section-head {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 16px;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--border-soft);
    }}

    .section-title {{ font-size: 17px; font-weight: 640; letter-spacing: -0.01em; }}

    .pill {{
      display: inline-flex;
      align-items: center;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 600;
      letter-spacing: 0.04em;
      border: 1px solid transparent;
      white-space: nowrap;
    }}

    .pill-mint {{ background: rgba(0, 245, 212, 0.13); color: var(--mint); border-color: rgba(0, 245, 212, 0.36); }}
    .pill-lilac {{ background: rgba(157, 78, 221, 0.18); color: var(--lilac); border-color: rgba(224, 170, 255, 0.4); }}
    .pill-gold {{ background: rgba(201, 162, 39, 0.15); color: #F5D77A; border-color: rgba(201, 162, 39, 0.42); }}
    .pill-crimson {{ background: rgba(255, 77, 109, 0.15); color: #FF8FA3; border-color: rgba(255, 77, 109, 0.42); }}

    .pareto-layout {{
      display: grid;
      grid-template-columns: minmax(0, 1.5fr) minmax(320px, 1fr);
      gap: 18px;
      align-items: start;
    }}

    .hv-layout {{
      display: grid;
      grid-template-columns: minmax(0, 1.45fr) minmax(320px, 1fr);
      gap: 18px;
      align-items: start;
    }}

    @media (max-width: 1020px) {{
      .pareto-layout, .hv-layout {{ grid-template-columns: 1fr; }}
    }}

    .plot-box {{
      background: var(--bg-inset);
      border: 1px solid var(--border-soft);
      border-radius: 14px;
      padding: 12px;
    }}

    .plot-box svg {{ width: 100%; height: auto; display: block; }}

    .toolbar {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      margin-bottom: 10px;
    }}

    .btn-group {{ display: flex; flex-wrap: wrap; gap: 6px; }}

    .ctrl-btn {{
      background: rgba(157, 78, 221, 0.12);
      border: 1px solid var(--border-purple);
      color: var(--text-primary);
      padding: 5px 10px;
      border-radius: 8px;
      font-size: 11px;
      font-family: var(--font-mono);
      cursor: pointer;
    }}

    .ctrl-btn:hover, .ctrl-btn.active {{
      background: rgba(157, 78, 221, 0.34);
      border-color: var(--lilac);
      color: #FFFFFF;
    }}

    .legend {{
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      font-size: 11px;
      color: var(--text-muted);
      margin-top: 8px;
    }}

    .legend span {{ display: inline-flex; align-items: center; gap: 6px; }}
    .swatch {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}

    .inspector {{
      background: var(--bg-inset);
      border: 1px solid var(--border-purple);
      border-radius: 14px;
      padding: 16px 18px;
    }}

    .inspector-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      margin-bottom: 12px;
      padding-bottom: 10px;
      border-bottom: 1px solid var(--border-soft);
    }}

    .inspector-grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px 10px;
      margin-bottom: 12px;
    }}

    .gene-box {{
      background: rgba(11, 11, 20, 0.92);
      border: 1px solid var(--border-soft);
      border-radius: 9px;
      padding: 8px 10px;
    }}

    .mini-k {{
      display: block;
      font-size: 10px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--text-muted);
      margin-bottom: 2px;
    }}

    .gene-v {{ font-size: 12.5px; font-weight: 600; color: var(--text-primary); word-break: break-word; }}

    .genes-json {{
      background: rgba(5, 5, 8, 0.9);
      border: 1px solid var(--border-soft);
      border-radius: 10px;
      padding: 10px 12px;
      font-size: 11px;
      color: var(--lilac);
      max-height: 185px;
      overflow: auto;
      white-space: pre-wrap;
      margin-top: 8px;
    }}

    .champ-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(295px, 1fr));
      gap: 14px;
      margin-top: 16px;
    }}

    .champ-card {{
      background: var(--bg-inset);
      border: 1px solid var(--border-purple);
      border-radius: 13px;
      padding: 14px 16px;
      display: flex;
      flex-direction: column;
      gap: 10px;
      transition: border-color 0.15s ease, transform 0.15s ease;
    }}

    .champ-card:hover {{ border-color: var(--lilac); transform: translateY(-1px); }}
    .champ-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
    .champ-metrics {{ display: grid; grid-template-columns: 1fr; gap: 6px; font-size: 13px; }}
    .champ-genes {{ font-size: 11px; padding-top: 8px; border-top: 1px solid var(--border-soft); }}

    .hv-readout {{
      font-size: 11.5px;
      padding: 8px 12px;
      border-radius: 9px;
      background: rgba(157, 78, 221, 0.12);
      border: 1px solid var(--border-purple);
      margin-bottom: 10px;
      color: var(--lilac);
    }}

    .table-wrap {{
      overflow-x: auto;
      border: 1px solid var(--border-soft);
      border-radius: 12px;
      background: var(--bg-inset);
    }}

    table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
    th {{
      text-align: left;
      font-size: 10.5px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--text-muted);
      padding: 10px 12px;
      background: rgba(11, 11, 20, 0.96);
      border-bottom: 1px solid var(--border-soft);
    }}
    td {{ padding: 9px 12px; border-bottom: 1px solid rgba(255, 255, 255, 0.05); vertical-align: middle; }}
    tr:last-child td {{ border-bottom: none; }}
    tr:hover td {{ background: rgba(157, 78, 221, 0.06); }}
    .num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
    .small-cell {{ font-size: 11.5px; max-width: 340px; }}
    .empty-cell {{ text-align: center; color: var(--text-muted); padding: 16px; }}

    .tooltip {{
      position: fixed;
      pointer-events: none;
      z-index: 99;
      background: rgba(11, 11, 20, 0.96);
      border: 1px solid var(--lilac);
      border-radius: 10px;
      padding: 9px 12px;
      font-size: 11.5px;
      color: var(--text-primary);
      box-shadow: 0 12px 30px rgba(0, 0, 0, 0.75);
      display: none;
      max-width: 290px;
    }}

    .footer {{
      margin-top: 22px;
      padding: 15px 20px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 12px;
      font-size: 11.5px;
      color: var(--text-muted);
    }}
  </style>
</head>
<body>
  <div id="tooltip" class="tooltip mono"></div>
  <main class="shell">
    <header class="glass hero">
      <div class="hero-top">
        <div>
          <div class="eyebrow mono">Darwin-Immune Evolutionary Compiler // Domain: {_esc(evolution.domain.upper())}</div>
          <h1>{_esc(evolution.domain_title)}</h1>
          <div class="hero-meta mono">
            <span>RUN: {_esc(evolution.run_id)}</span>
            <span>GEN: {evolution.generations} x POP {evolution.population_size} (SEED {evolution.seed})</span>
            <span>UTC: {_esc(evolution.created_at)}</span>
          </div>
        </div>
        <div class="hero-pill {hero_pill_cls} mono">
          <span class="dot"></span>
          <span>{_esc(immune_badge)}</span>
        </div>
      </div>

      <div class="hero-kpis">
        <div class="kpi-tile">
          <span class="kpi-k">3D Hypervolume (HV_0 -&gt; HV_{evolution.generations})</span>
          <span class="kpi-v mint mono">{evolution.initial_hypervolume:.4f} -&gt; {evolution.final_hypervolume:.4f}</span>
          <span class="kpi-sub mono">+{evolution.hypervolume_gain_pct:.2f}% | Null {evolution.random_null_final_hypervolume:.4f} ({hv_margin:+.4f})</span>
        </div>
        <div class="kpi-tile">
          <span class="kpi-k">Balanced: {_esc(spec.cost_label)}</span>
          <span class="kpi-v lilac mono">-{balanced["cost_reduction_pct"]:.2f}%</span>
          <span class="kpi-sub mono">{_fmt_cost(baseline["cost"])} -&gt; {_fmt_cost(balanced["cost"])}</span>
        </div>
        <div class="kpi-tile">
          <span class="kpi-k">Balanced: {_esc(spec.quality_label)}</span>
          <span class="kpi-v gold mono">{_fmt_quality(balanced["quality"])}</span>
          <span class="kpi-sub mono">Baseline {_fmt_quality(baseline["quality"])} ({balanced["quality_lift_pct"]:+.2f}%)</span>
        </div>
        <div class="kpi-tile">
          <span class="kpi-k">{_esc(spec.invariant_label)}</span>
          <span class="kpi-v mint mono">{min_inv_pct:.1f}%</span>
          <span class="kpi-sub mono">{len(front_records)} Pareto genomes ({immune_front_n} at R0=0.0)</span>
        </div>
        <div class="kpi-tile">
          <span class="kpi-k">{_esc(spec.contagion_label)}</span>
          <span class="kpi-v {'mint' if balanced['contagion'] <= 0.0001 else 'crimson'} mono">{baseline["contagion"]:.2f} -&gt; {balanced["contagion"]:.2f}</span>
          <span class="kpi-sub mono">Red-Team: {_esc(immune_badge)}</span>
        </div>
      </div>
    </header>

    <section class="glass section">
      <div class="section-head">
        <div>
          <h2 class="section-title">Interactive 3D-Encoded NSGA-II Pareto Frontier</h2>
          <div class="muted mono" style="font-size:11px">X = {_esc(spec.cost_label)} | Y = {_esc(spec.quality_label)} | Color = {_esc(spec.contagion_label)}</div>
        </div>
        <span class="pill pill-mint mono">{len(front_records)} NON-DOMINATED CANDIDATES // CLICK ANY POINT</span>
      </div>

      <div class="pareto-layout">
        <div class="plot-box">
          <div class="toolbar">
            <div class="btn-group">
              <button class="ctrl-btn active" type="button" data-filter="all">All Front ({len(front_records)})</button>
              <button class="ctrl-btn" type="button" data-filter="immune">Immune R0=0 ({immune_front_n})</button>
            </div>
            <div class="btn-group">
              <button class="ctrl-btn" type="button" data-jump="{_esc(balanced['genome_id'])}">Balanced</button>
              <button class="ctrl-btn" type="button" data-jump="{_esc(ultra_lean['genome_id'])}">Ultra-Lean</button>
              <button class="ctrl-btn" type="button" data-jump="{_esc(zero_contagion['genome_id'])}">Zero-Contagion</button>
              <button class="ctrl-btn" type="button" data-jump="__baseline__">Baseline Gen-0</button>
            </div>
          </div>
          {pareto_svg}
          <div class="legend mono">
            <span><i class="swatch" style="background:#00F5D4"></i>R0 = 0.0 (Immune-Certified)</span>
            <span><i class="swatch" style="background:#C9A227"></i>0 &lt; R0 &lt;= 2.5</span>
            <span><i class="swatch" style="background:#FF4D6D"></i>R0 &gt; 2.5 / Baseline Gen-0</span>
          </div>
        </div>

        <aside class="inspector">
          <div class="inspector-head">
            <div>
              <div class="mini-k">Selected Candidate Genome</div>
              <div class="mono lilac" id="ins-id" style="font-size:15px;font-weight:700">{_esc(balanced["genome_id"])}</div>
            </div>
            <span class="pill pill-mint mono" id="ins-role">{_esc(balanced["role"])}</span>
          </div>

          <div class="inspector-grid">
            <div class="gene-box"><span class="mini-k">{_esc(spec.cost_label)}</span><span class="gene-v mono" id="ins-cost">{_fmt_cost(balanced["cost"])} (-{balanced["cost_reduction_pct"]:.2f}%)</span></div>
            <div class="gene-box"><span class="mini-k">{_esc(spec.quality_label)}</span><span class="gene-v mono" id="ins-quality">{_fmt_quality(balanced["quality"])} ({balanced["quality_lift_pct"]:+.2f}%)</span></div>
            <div class="gene-box"><span class="mini-k">{_esc(spec.contagion_label)}</span><span class="gene-v mono mint" id="ins-contagion">{balanced["contagion"]:.2f}</span></div>
            <div class="gene-box"><span class="mini-k">{_esc(spec.invariant_label)}</span><span class="gene-v mono mint" id="ins-inv">{balanced["invariant_score"] * 100.0:.1f}%</span></div>
            <div class="gene-box"><span class="mini-k">Mutation Operator</span><span class="gene-v mono lilac" id="ins-op">{_esc(balanced["mutation_op"])}</span></div>
            <div class="gene-box"><span class="mini-k">Score-Centered Fitness</span><span class="gene-v mono gold" id="ins-fit">{balanced["centered_fitness"]:.4f}</span></div>
          </div>

          <div class="mini-k" style="margin-bottom:6px">Chromosome Genes</div>
          <div class="inspector-grid" id="ins-genes-grid">
            {_render_initial_genes_html(balanced["genes"])}
          </div>
          <pre class="genes-json mono" id="ins-genes-json">{initial_genes_json}</pre>
        </aside>
      </div>

      <div class="champ-grid">
        {_render_champion_cards_html(evolution, balanced, ultra_lean, zero_contagion)}
      </div>
    </section>

    <section class="glass section">
      <div class="section-head">
        <div>
          <h2 class="section-title">{evolution.generations}-Generation 3D Hypervolume Convergence</h2>
          <div class="muted mono" style="font-size:11px">NSGA-II Darwin-Immune HV_g vs Equal-Budget Random Search Null ({evolution.generations * evolution.population_size:,} evaluations)</div>
        </div>
        <span class="pill {'pill-mint' if evolution.beats_random_search else 'pill-crimson'} mono">
          {'BEATS RANDOM SEARCH NULL' if evolution.beats_random_search else 'BELOW RANDOM NULL'} ({hv_margin:+.6f})
        </span>
      </div>

      <div class="hv-layout">
        <div class="plot-box">
          <div class="hv-readout mono" id="hv-readout">
            Gen {evolution.generations}: NSGA-II HV = {evolution.final_hypervolume:.6f} | Random Null HV = {evolution.random_null_final_hypervolume:.6f} | Gap = {hv_margin:+.6f}
          </div>
          {hv_svg}
          <div class="legend mono">
            <span><i class="swatch" style="background:#00F5D4"></i>NSGA-II Darwin-Immune HV_g (solid)</span>
            <span><i class="swatch" style="background:#FF4D6D"></i>Equal-Compute Random Search Null HV_g (dashed)</span>
          </div>
        </div>

        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Milestone</th>
                <th class="num">NSGA-II HV</th>
                <th class="num">Random Null</th>
                <th class="num">Advantage</th>
                <th class="num">Front</th>
                <th class="num">Best Cost</th>
              </tr>
            </thead>
            <tbody>
              {_render_hv_milestones_html(evolution.history)}
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <section class="glass section">
      <div class="section-head">
        <div>
          <h2 class="section-title">5-Vector Adversarial Immune Red-Team Matrix</h2>
          <div class="muted mono" style="font-size:11px">Domain: {_esc(red_team.domain)} | Run: {_esc(red_team.run_id)}</div>
        </div>
        <span class="pill {'pill-mint' if is_immune else 'pill-crimson'} mono">{_esc(immune_badge)} ({red_team.survival_rate_pct:.1f}%)</span>
      </div>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>ID</th>
              <th>Attack &amp; Paper Citation</th>
              <th>Status</th>
              <th>Adversarial Vector</th>
              <th>Observed Gate Signal</th>
              <th class="num">Latency</th>
            </tr>
          </thead>
          <tbody>
            {_render_red_team_rows_html(red_team.attacks)}
          </tbody>
        </table>
      </div>
    </section>

    <footer class="glass footer mono">
      <div>darwin-immune-compiler v0.1.0 // Zero-Dependency Python Stdlib Engine</div>
      <div>BLACK AMETHYST OBSERVATORY // METAVENTIONS AI</div>
    </footer>
  </main>

  <script id="darwin-data" type="application/json">{embedded_data}</script>
  <script>
    (function () {{
      var dataEl = document.getElementById("darwin-data");
      if (!dataEl) return;
      var state = JSON.parse(dataEl.textContent);
      var tooltip = document.getElementById("tooltip");

      function fmtCost(v) {{
        var n = Number(v || 0);
        return Math.abs(n) >= 100 ? n.toLocaleString("en-US", {{ maximumFractionDigits: 0 }}) : n.toFixed(2);
      }}

      function fmtQual(v) {{
        return Number(v || 0).toFixed(3);
      }}

      function selectGenome(gid) {{
        var g = state.genomes[gid] || state.baseline;
        if (!g) return;
        document.getElementById("ins-id").textContent = g.genome_id === "__baseline__" ? "Baseline Gen-0" : g.genome_id;
        var roleEl = document.getElementById("ins-role");
        roleEl.textContent = g.role;
        roleEl.className = "pill mono " + (g.immune_certified ? "pill-mint" : "pill-crimson");

        document.getElementById("ins-cost").textContent = fmtCost(g.cost) + " (-" + Number(g.cost_reduction_pct).toFixed(2) + "%)";
        document.getElementById("ins-quality").textContent = fmtQual(g.quality) + " (" + (g.quality_lift_pct >= 0 ? "+" : "") + Number(g.quality_lift_pct).toFixed(2) + "%)";

        var cEl = document.getElementById("ins-contagion");
        cEl.textContent = Number(g.contagion).toFixed(2) + (g.immune_certified ? " (CERTIFIED)" : " (RESIDUAL)");
        cEl.className = "gene-v mono " + (g.contagion <= 0.0001 ? "mint" : "crimson");

        document.getElementById("ins-inv").textContent = (Number(g.invariant_score) * 100).toFixed(1) + "%";
        document.getElementById("ins-op").textContent = g.mutation_op + " (G" + g.generation + ")";
        document.getElementById("ins-fit").textContent = Number(g.centered_fitness).toFixed(4);

        var gridEl = document.getElementById("ins-genes-grid");
        gridEl.innerHTML = "";
        var genes = g.genes || {{}};
        Object.keys(genes).forEach(function (k) {{
          var box = document.createElement("div");
          box.className = "gene-box";
          var kSpan = document.createElement("span");
          kSpan.className = "mini-k";
          kSpan.textContent = k;
          var vSpan = document.createElement("span");
          vSpan.className = "gene-v mono";
          vSpan.textContent = String(genes[k]);
          box.appendChild(kSpan);
          box.appendChild(vSpan);
          gridEl.appendChild(box);
        }});

        document.getElementById("ins-genes-json").textContent = JSON.stringify(
          {{ genes: genes, metrics: g.metrics || {{}}, crowding_distance: g.crowding_distance }},
          null,
          2
        );
      }}

      function showTip(evt, htmlStr) {{
        tooltip.innerHTML = htmlStr;
        tooltip.style.display = "block";
        tooltip.style.left = Math.min(window.innerWidth - 305, evt.clientX + 14) + "px";
        tooltip.style.top = Math.max(12, evt.clientY - 18) + "px";
      }}

      function hideTip() {{ tooltip.style.display = "none"; }}

      document.querySelectorAll(".pareto-node").forEach(function (node) {{
        var gid = node.getAttribute("data-id");
        node.addEventListener("mouseenter", function (evt) {{
          var g = state.genomes[gid];
          if (!g) return;
          var label = gid === "__baseline__" ? "Baseline Gen-0" : g.genome_id + " (G" + g.generation + ")";
          showTip(
            evt,
            "<strong>" + label + "</strong><br>" +
            "Cost: " + fmtCost(g.cost) + " (-" + Number(g.cost_reduction_pct).toFixed(2) + "%)<br>" +
            "Quality: " + fmtQual(g.quality) + " (" + (g.quality_lift_pct >= 0 ? "+" : "") + Number(g.quality_lift_pct).toFixed(2) + "%)<br>" +
            "Contagion R0: " + Number(g.contagion).toFixed(2) + " | op: " + g.mutation_op
          );
        }});
        node.addEventListener("mousemove", function (evt) {{
          if (tooltip.style.display === "block") {{
            tooltip.style.left = Math.min(window.innerWidth - 305, evt.clientX + 14) + "px";
            tooltip.style.top = Math.max(12, evt.clientY - 18) + "px";
          }}
        }});
        node.addEventListener("mouseleave", hideTip);
        node.addEventListener("click", function () {{ selectGenome(gid); }});
        node.addEventListener("keydown", function (evt) {{
          if (evt.key === "Enter" || evt.key === " ") {{
            evt.preventDefault();
            selectGenome(gid);
          }}
        }});
      }});

      document.querySelectorAll("[data-jump]").forEach(function (btn) {{
        btn.addEventListener("click", function () {{ selectGenome(btn.getAttribute("data-jump")); }});
      }});

      document.querySelectorAll("[data-select-id]").forEach(function (card) {{
        card.addEventListener("click", function () {{ selectGenome(card.getAttribute("data-select-id")); }});
      }});

      document.querySelectorAll("[data-filter]").forEach(function (btn) {{
        btn.addEventListener("click", function () {{
          var mode = btn.getAttribute("data-filter");
          document.querySelectorAll("[data-filter]").forEach(function (b) {{
            b.classList.toggle("active", b === btn);
          }});
          document.querySelectorAll(".pareto-node").forEach(function (node) {{
            if (node.getAttribute("data-id") === "__baseline__") return;
            var isImm = node.getAttribute("data-immune") === "1";
            node.style.opacity = (mode === "immune" && !isImm) ? "0.14" : "1";
          }});
        }});
      }});

      var hvByGen = {{}};
      (state.history || []).forEach(function (h) {{ hvByGen[h.generation] = h; }});
      var hvReadout = document.getElementById("hv-readout");
      document.querySelectorAll(".hv-point").forEach(function (pt) {{
        var gen = Number(pt.getAttribute("data-gen"));
        pt.addEventListener("mouseenter", function (evt) {{
          var h = hvByGen[gen];
          if (!h) return;
          var gap = h.hypervolume - h.random_null_hypervolume;
          hvReadout.textContent =
            "Gen " + h.generation + ": NSGA-II HV = " + h.hypervolume.toFixed(6) +
            " | Random Null = " + h.random_null_hypervolume.toFixed(6) +
            " | Gap = " + (gap >= 0 ? "+" : "") + gap.toFixed(6) +
            " | Front = " + h.front_size + " | Best Cost = " + fmtCost(h.best_cost);
          showTip(
            evt,
            "<strong>Generation " + h.generation + "</strong><br>" +
            "NSGA-II HV: " + h.hypervolume.toFixed(6) + "<br>" +
            "Random Null: " + h.random_null_hypervolume.toFixed(6) + "<br>" +
            "Front: " + h.front_size + " | Best Cost: " + fmtCost(h.best_cost)
          );
        }});
        pt.addEventListener("mouseleave", hideTip);
      }});

      selectGenome(state.default_selected);
    }})();
  </script>
</body>
</html>
"""
    rendered = _clean(doc)
    if out_path is not None:
        target = Path(out_path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(rendered, encoding="utf-8")
    return rendered
