/* Reserving Investigator — deterministic portfolio dashboard.
 *
 * Listens for `portfolio:selected` ({row, expenseRatio}) and renders the
 * engine outputs returned by /api/dashboard.  Panels can hand a question to
 * the analyst through the `agent:ask` event.  Charts are plain SVG: one axis,
 * thin marks, a hover tooltip on every mark, legends for multi-series charts.
 */
(() => {
  'use strict';

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

  const COLORS = {
    s1: '#2a78d6', // categorical slot 1 (blue)
    s2: '#eb6834', // categorical slot 2 (orange)
    neg: '#e34948', // diverging pole: unfavourable
    pos: '#2a78d6', // diverging pole: favourable
    grid: '#e1e0d9',
    axis: '#c3c2b7',
    muted: '#898781',
    ink: '#0b0b0b',
    ink2: '#52514e',
  };
  const STATUS = {
    critical: { color: '#d03b3b', label: 'Critique', icon: '!' },
    warning: { color: '#b54708', label: 'Avertissement', short: 'À vérifier', icon: '△' },
    info: { color: '#52514e', label: 'Information', icon: 'i' },
    ok: { color: '#067647', label: 'Conforme', icon: '✓' },
  };
  const DIRECTION = {
    stable: 'stable',
    under_estimation: 'sous-estimation',
    over_estimation: 'surestimation',
  };
  const SIGN = {
    negative_for_all_methods: 'négatif quelle que soit la méthode',
    positive_for_all_methods: 'positif quelle que soit la méthode',
    depends_on_method: 'dépend de la méthode',
  };

  const nf = (digits) => new Intl.NumberFormat('fr-FR', { minimumFractionDigits: digits, maximumFractionDigits: digits });
  const isNum = (value) => value !== null && value !== undefined && Number.isFinite(Number(value));
  const fmt = {
    ratio: (v) => (isNum(v) ? nf(3).format(Number(v)) : '—'),
    pct: (v, d = 1) => (isNum(v) ? `${nf(d).format(Number(v) * 100)} %` : '—'),
    factor: (v) => (isNum(v) ? nf(3).format(Number(v)) : '—'),
    int: (v) => (isNum(v) ? nf(0).format(Number(v)) : '—'),
    // Amounts are in thousands of USD.
    money: (v) => {
      if (!isNum(v)) return '—';
      const usd = Number(v) * 1000;
      const abs = Math.abs(usd);
      const sign = usd < 0 ? '−' : '';
      if (abs >= 1e9) return `${sign}${nf(2).format(abs / 1e9)} Md$`;
      if (abs >= 1e6) return `${sign}${nf(1).format(abs / 1e6)} M$`;
      if (abs >= 1e3) return `${sign}${nf(0).format(abs / 1e3)} k$`;
      return `${sign}${nf(0).format(abs)} $`;
    },
  };

  function esc(value) {
    return String(value ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  const state = { key: null, data: null, loading: false, error: null, triangle: 'link_ratios', controller: null };

  /* ---------------------------------------------------------------- tooltip */
  const tip = document.createElement('div');
  tip.className = 'viz-tip';
  tip.setAttribute('role', 'tooltip');
  document.addEventListener('DOMContentLoaded', () => document.body.appendChild(tip));
  document.addEventListener('mousemove', (event) => {
    const target = event.target.closest?.('[data-tip]');
    if (!target || !target.closest('#dashboardCard')) {
      tip.classList.remove('is-visible');
      return;
    }
    tip.innerHTML = target.dataset.tip;
    tip.classList.add('is-visible');
    const pad = 14;
    const { innerWidth, innerHeight } = window;
    const rect = tip.getBoundingClientRect();
    let x = event.clientX + pad;
    let y = event.clientY + pad;
    if (x + rect.width > innerWidth - 8) x = event.clientX - rect.width - pad;
    if (y + rect.height > innerHeight - 8) y = event.clientY - rect.height - pad;
    tip.style.transform = `translate(${Math.max(4, x)}px, ${Math.max(4, y)}px)`;
  });

  const tipHtml = (title, rows) => `<strong>${esc(title)}</strong>${rows.map(([k, v]) => `<span><em>${esc(k)}</em>${esc(v)}</span>`).join('')}`;

  /* ----------------------------------------------------------------- scales */
  function niceDomain(values, includeZero = true) {
    const finite = values.filter(isNum).map(Number);
    let min = Math.min(...finite, includeZero ? 0 : Infinity);
    let max = Math.max(...finite, includeZero ? 0 : -Infinity);
    if (!Number.isFinite(min) || !Number.isFinite(max)) return [0, 1];
    if (min === max) { min -= 1; max += 1; }
    const span = max - min;
    const step = 10 ** Math.floor(Math.log10(span / 4));
    const nice = [1, 2, 2.5, 5, 10].map((m) => m * step).find((s) => span / s <= 5) || step * 10;
    return [Math.floor(min / nice) * nice, Math.ceil(max / nice) * nice, nice];
  }

  function ticks([min, max, step]) {
    const out = [];
    for (let v = min; v <= max + step / 1000; v += step) out.push(Number(v.toPrecision(12)));
    return out;
  }

  /* ----------------------------------------------------------------- charts */
  // Vertical bars, one series, optional reference line.
  function columnChart({ categories, values, color, reference, format, tips, label }) {
    const W = 560; const H = 230; const m = { t: 16, r: 12, b: 26, l: 46 };
    const domain = niceDomain([...values, reference?.value]);
    const [min, max] = domain;
    const y = (v) => m.t + (H - m.t - m.b) * (1 - (v - min) / (max - min));
    const band = (W - m.l - m.r) / categories.length;
    const bw = Math.min(28, band * 0.62);
    const grid = ticks(domain).map((t) => `<g><line x1="${m.l}" x2="${W - m.r}" y1="${y(t)}" y2="${y(t)}" stroke="${COLORS.grid}" stroke-width="1"/><text x="${m.l - 6}" y="${y(t) + 3.5}" text-anchor="end" class="viz-axis">${esc(format(t))}</text></g>`).join('');
    const bars = values.map((v, i) => {
      const cx = m.l + band * i + band / 2;
      const top = y(Math.max(v, 0)); const bottom = y(Math.min(v, 0));
      const h = Math.max(1, bottom - top);
      const r = Math.min(4, bw / 2, h);
      const path = v >= 0
        ? `M${cx - bw / 2},${bottom} V${top + r} Q${cx - bw / 2},${top} ${cx - bw / 2 + r},${top} H${cx + bw / 2 - r} Q${cx + bw / 2},${top} ${cx + bw / 2},${top + r} V${bottom} Z`
        : `M${cx - bw / 2},${top} V${bottom - r} Q${cx - bw / 2},${bottom} ${cx - bw / 2 + r},${bottom} H${cx + bw / 2 - r} Q${cx + bw / 2},${bottom} ${cx + bw / 2},${bottom - r} V${top} Z`;
      return `<g><path d="${path}" fill="${color}"/><rect x="${cx - band / 2}" y="${m.t}" width="${band}" height="${H - m.t - m.b}" fill="transparent" data-tip="${esc(tips[i])}"/><text x="${cx}" y="${H - 8}" text-anchor="middle" class="viz-axis">${esc(categories[i])}</text></g>`;
    }).join('');
    const ref = reference && isNum(reference.value)
      ? `<line x1="${m.l}" x2="${W - m.r}" y1="${y(reference.value)}" y2="${y(reference.value)}" stroke="${COLORS.ink}" stroke-width="1.5"/><text x="${W - m.r}" y="${y(reference.value) - 5}" text-anchor="end" class="viz-ref">${esc(reference.label)}</text>`
      : '';
    return `<svg class="viz" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(label)}">${grid}<line x1="${m.l}" x2="${W - m.r}" y1="${y(0)}" y2="${y(0)}" stroke="${COLORS.axis}"/>${bars}${ref}</svg>`;
  }

  // Grouped vertical bars for two series.
  function groupedChart({ categories, series, format, label }) {
    const W = 560; const H = 230; const m = { t: 16, r: 12, b: 26, l: 52 };
    const domain = niceDomain(series.flatMap((s) => s.values));
    const [min, max] = domain;
    const y = (v) => m.t + (H - m.t - m.b) * (1 - (v - min) / (max - min));
    const band = (W - m.l - m.r) / categories.length;
    const bw = Math.min(14, band * 0.34);
    const gap = 2;
    const grid = ticks(domain).map((t) => `<g><line x1="${m.l}" x2="${W - m.r}" y1="${y(t)}" y2="${y(t)}" stroke="${COLORS.grid}"/><text x="${m.l - 6}" y="${y(t) + 3.5}" text-anchor="end" class="viz-axis">${esc(format(t))}</text></g>`).join('');
    const groups = categories.map((cat, i) => {
      const left = m.l + band * i + band / 2 - (series.length * bw + (series.length - 1) * gap) / 2;
      const bars = series.map((s, j) => {
        const v = Number(s.values[i]) || 0;
        const x = left + j * (bw + gap);
        const top = y(Math.max(v, 0)); const h = Math.max(1, y(Math.min(v, 0)) - top);
        const r = Math.min(3, bw / 2, h);
        return `<path d="M${x},${top + h} V${top + r} Q${x},${top} ${x + r},${top} H${x + bw - r} Q${x + bw},${top} ${x + bw},${top + r} V${top + h} Z" fill="${s.color}"/>`;
      }).join('');
      const tipText = tipHtml(String(cat), series.map((s) => [s.name, format(s.values[i])]));
      return `<g>${bars}<rect x="${m.l + band * i}" y="${m.t}" width="${band}" height="${H - m.t - m.b}" fill="transparent" data-tip="${esc(tipText)}"/><text x="${m.l + band * i + band / 2}" y="${H - 8}" text-anchor="middle" class="viz-axis">${esc(cat)}</text></g>`;
    }).join('');
    const legend = `<div class="viz-legend">${series.map((s) => `<span><i style="background:${s.color}"></i>${esc(s.name)}</span>`).join('')}</div>`;
    return `${legend}<svg class="viz" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(label)}">${grid}${groups}</svg>`;
  }

  // Horizontal bars around zero (diverging: red unfavourable, blue favourable).
  function divergingBars({ items, format, label, band: bandInfo }) {
    const W = 560; const rowH = 30; const m = { t: 8, r: 16, b: 22, l: 178 };
    const H = m.t + m.b + rowH * items.length;
    const extra = bandInfo ? [bandInfo.low, bandInfo.high] : [];
    // Leave room beyond the longest bar for its value label.
    const values = items.map((i) => Number(i.value) || 0);
    const lo = Math.min(0, ...values); const hi = Math.max(0, ...values);
    const room = (hi - lo || 1) * 0.28;
    const domain = niceDomain([...values, ...extra, lo < 0 ? lo - room : 0, hi > 0 ? hi + room : 0]);
    const short = (text) => (text.length > 28 ? `${text.slice(0, 27)}…` : text);
    const [min, max] = domain;
    const x = (v) => m.l + (W - m.l - m.r) * ((v - min) / (max - min));
    const grid = ticks(domain).map((t) => `<g><line x1="${x(t)}" x2="${x(t)}" y1="${m.t}" y2="${H - m.b}" stroke="${COLORS.grid}"/><text x="${x(t)}" y="${H - 6}" text-anchor="middle" class="viz-axis">${esc(format(t))}</text></g>`).join('');
    const bandRect = bandInfo
      ? `<rect x="${x(bandInfo.low)}" y="${m.t}" width="${Math.max(1, x(bandInfo.high) - x(bandInfo.low))}" height="${H - m.t - m.b}" fill="${COLORS.s1}" opacity=".08" data-tip="${esc(bandInfo.tip)}"/>`
      : '';
    const rows = items.map((item, i) => {
      const yTop = m.t + rowH * i + 7; const h = rowH - 14;
      const v = Number(item.value) || 0;
      const x0 = x(Math.min(0, v)); const w = Math.max(1, Math.abs(x(v) - x(0)));
      const color = v < 0 ? COLORS.neg : COLORS.pos;
      const valueX = v < 0 ? x(v) - 6 : x(v) + 6;
      return `<g><text x="${m.l - 10}" y="${yTop + h / 2 + 4}" text-anchor="end" class="viz-label${item.emphasis ? ' is-strong' : ''}">${esc(short(item.label))}</text><rect x="${x0}" y="${yTop}" width="${w}" height="${h}" rx="3" fill="${color}"/><text x="${valueX}" y="${yTop + h / 2 + 4}" text-anchor="${v < 0 ? 'end' : 'start'}" class="viz-value">${esc(format(v))}</text><rect x="0" y="${m.t + rowH * i}" width="${W}" height="${rowH}" fill="transparent" data-tip="${esc(item.tip)}"/></g>`;
    }).join('');
    return `<svg class="viz" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(label)}">${grid}${bandRect}<line x1="${x(0)}" x2="${x(0)}" y1="${m.t}" y2="${H - m.b}" stroke="${COLORS.ink2}"/>${rows}</svg>`;
  }

  // Waterfall: start total, signed effects, end total.
  function waterfall({ steps, format, label }) {
    const W = 560; const H = 230; const m = { t: 18, r: 12, b: 34, l: 56 };
    let running = 0;
    const bars = steps.map((step) => {
      if (step.kind === 'total') { running = step.value; return { ...step, from: 0, to: step.value }; }
      const from = running; running += step.value; return { ...step, from, to: running };
    });
    const domain = niceDomain(bars.flatMap((b) => [b.from, b.to]));
    const [min, max] = domain;
    const y = (v) => m.t + (H - m.t - m.b) * (1 - (v - min) / (max - min));
    const band = (W - m.l - m.r) / bars.length; const bw = Math.min(56, band * 0.5);
    const grid = ticks(domain).map((t) => `<g><line x1="${m.l}" x2="${W - m.r}" y1="${y(t)}" y2="${y(t)}" stroke="${COLORS.grid}"/><text x="${m.l - 6}" y="${y(t) + 3.5}" text-anchor="end" class="viz-axis">${esc(format(t))}</text></g>`).join('');
    const marks = bars.map((b, i) => {
      const cx = m.l + band * i + band / 2;
      const top = y(Math.max(b.from, b.to)); const h = Math.max(1, Math.abs(y(b.from) - y(b.to)));
      const color = b.kind === 'total' ? COLORS.ink2 : b.value < 0 ? COLORS.neg : COLORS.pos;
      const connector = i < bars.length - 1 ? `<line x1="${cx + bw / 2}" x2="${cx + band - bw / 2}" y1="${y(b.to)}" y2="${y(b.to)}" stroke="${COLORS.axis}"/>` : '';
      return `<g><rect x="${cx - bw / 2}" y="${top}" width="${bw}" height="${h}" rx="3" fill="${color}"/>${connector}<text x="${cx}" y="${top - 5}" text-anchor="middle" class="viz-value">${esc(format(b.value))}</text><text x="${cx}" y="${H - 18}" text-anchor="middle" class="viz-axis">${esc(b.label)}</text><text x="${cx}" y="${H - 6}" text-anchor="middle" class="viz-axis viz-sub">${esc(b.sub || '')}</text><rect x="${cx - band / 2}" y="${m.t}" width="${band}" height="${H - m.t - m.b}" fill="transparent" data-tip="${esc(b.tip)}"/></g>`;
    }).join('');
    return `<svg class="viz" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(label)}">${grid}<line x1="${m.l}" x2="${W - m.r}" y1="${y(0)}" y2="${y(0)}" stroke="${COLORS.axis}"/>${marks}</svg>`;
  }

  /* ---------------------------------------------------------------- panels */
  const ask = (question, text = 'Demander à l’analyste') => `<button type="button" class="ask-link" data-ask="${esc(question)}">${esc(text)} →</button>`;

  function panel({ title, sub, body, question, wide = false, source }) {
    return `<section class="dash-panel${wide ? ' is-wide' : ''}">
      <header><div><h3>${esc(title)}</h3>${sub ? `<p>${sub}</p>` : ''}</div>${question ? ask(question) : ''}</header>
      ${body}
      ${source ? `<footer class="dash-source">${source}</footer>` : ''}
    </section>`;
  }

  function sourceBadge(meta) {
    if (!meta) return '';
    const cache = { memory: 'lu en mémoire', disk: 'lu sur disque', computed: 'calculé' }[meta.cache] || meta.cache;
    return `run <code>${esc(meta.run_id)}</code> · ${esc(cache)}`;
  }

  function tile(label, value, sub, tone = '') {
    return `<div class="dash-tile ${tone}"><span>${esc(label)}</span><strong>${value}</strong><small>${sub}</small></div>`;
  }

  function renderTiles(s) {
    const k = s.get_kpis || {};
    const m = s.method_sensitivity || {};
    const q = s.data_quality || {};
    const status = STATUS[q.status] || STATUS.ok;
    const mack = m.mack || {};
    return `<div class="dash-tiles">
      ${tile('Résultat technique', fmt.money(k.technical_result), `marge ${fmt.pct(k.technical_margin)} des primes`, k.technical_result < 0 ? 'is-neg' : 'is-pos')}
      ${tile('S/P ultime', fmt.pct(k.loss_ratio), `équilibre ${fmt.pct(k.breakeven_loss_ratio)}`, k.loss_ratio > k.breakeven_loss_ratio ? 'is-neg' : '')}
      ${tile('S/P payé · encouru', `${fmt.pct(k.paid_loss_ratio, 0)} · ${fmt.pct(k.incurred_loss_ratio, 0)}`, 'même dénominateur : primes acquises')}
      ${tile('Provisions', fmt.money(k.total_reserves), `dont IBNR ${fmt.money(k.ibnr)}`)}
      ${tile('Incertitude (Mack)', fmt.money(mack.total_se), `CV ${fmt.pct(mack.total_cv)}`)}
      ${tile('Qualité des données', `<i class="status-dot" style="background:${status.color}"></i>${esc(status.short || status.label)}`, `${fmt.int(q.n_critical)} critique · ${fmt.int(q.n_warning)} avert.`)}
    </div>`;
  }

  function renderLossRatio(s) {
    const trend = s.trend_analysis;
    if (!trend) return '';
    const rows = trend.rows;
    const be = trend.breakeven_loss_ratio;
    const tips = rows.map((r) => tipHtml(`Année ${r.origin_year}`, [
      ['S/P ultime', fmt.pct(r.loss_ratio)], ['Primes', fmt.money(r.premium)], ['Charge ultime', fmt.money(r.ultimate_losses)], ['Résultat', fmt.money(r.technical_result)],
    ]));
    const chart = columnChart({
      categories: rows.map((r) => r.origin_year), values: rows.map((r) => r.loss_ratio), color: COLORS.s1,
      reference: { value: be, label: `Équilibre ${fmt.pct(be, 0)}` }, format: (v) => fmt.pct(v, 0), tips, label: 'S/P ultime par année',
    });
    return panel({
      title: 'S/P ultime par année de survenance',
      sub: `${fmt.int(trend.years_above_breakeven)} année(s) sur ${fmt.int(trend.n_years)} au-dessus du S/P d’équilibre (1 − frais).`,
      body: chart, question: 'Pourquoi le résultat technique est-il négatif ?', source: sourceBadge(state.data.sources.trend_analysis),
    });
  }

  function renderPremiumVsLoss(s) {
    const trend = s.trend_analysis;
    if (!trend) return '';
    const rows = trend.rows;
    const chart = groupedChart({
      categories: rows.map((r) => r.origin_year),
      series: [
        { name: 'Primes acquises', color: COLORS.s1, values: rows.map((r) => r.premium) },
        { name: 'Charge ultime', color: COLORS.s2, values: rows.map((r) => r.ultimate_losses) },
      ],
      format: fmt.money, label: 'Primes et charge ultime par année',
    });
    const direction = trend.premium_trend === 'increasing' ? 'en hausse' : 'en baisse';
    return panel({
      title: 'Primes et charge ultime',
      sub: `Primes ${direction} de ${fmt.pct(trend.premium_change_first_to_last, 0)} entre ${trend.first_year} et ${trend.last_year}.`,
      body: chart, question: 'Les primes ont-elles baissé ou les sinistres ont-ils augmenté ?',
    });
  }

  function renderDecomposition(s) {
    const trend = s.trend_analysis;
    if (!trend) return '';
    const d = trend.decomposition_best_to_worst;
    const best = trend.rows.find((r) => r.origin_year === d.from_year);
    const worst = trend.rows.find((r) => r.origin_year === d.to_year);
    if (!best || !worst || d.from_year === d.to_year) return '';
    const chart = waterfall({
      steps: [
        { kind: 'total', label: `Résultat ${d.from_year}`, sub: 'meilleure année', value: best.technical_result, tip: tipHtml(`Résultat ${d.from_year}`, [['Montant', fmt.money(best.technical_result)]]) },
        { kind: 'delta', label: 'Effet primes', sub: 'volume', value: d.premium_effect, tip: tipHtml('Effet primes', [['(P1 − P0) × (1 − frais − S/P0)', fmt.money(d.premium_effect)]]) },
        { kind: 'delta', label: 'Effet sinistralité', sub: 'S/P', value: d.loss_ratio_effect, tip: tipHtml('Effet sinistralité', [['−P1 × (S/P1 − S/P0)', fmt.money(d.loss_ratio_effect)]]) },
        { kind: 'total', label: `Résultat ${d.to_year}`, sub: 'pire année', value: worst.technical_result, tip: tipHtml(`Résultat ${d.to_year}`, [['Montant', fmt.money(worst.technical_result)]]) },
      ],
      format: fmt.money, label: 'Décomposition de la variation du résultat',
    });
    const driver = d.dominant_effect === 'premium' ? 'l’effet primes' : 'l’effet sinistralité';
    return panel({
      title: 'Meilleure → pire année : d’où vient l’écart ?',
      sub: `Décomposition exacte ; ${driver} domine.`,
      body: chart, question: 'La dégradation vient-elle des primes ou de la sinistralité ?',
    });
  }

  function renderMethods(s) {
    const m = s.method_sensitivity;
    if (!m) return '';
    const reference = m.methods.find((row) => row.method === m.reference_method);
    const mack = m.mack || {};
    const bandInfo = reference && isNum(mack.total_se)
      ? { low: reference.technical_result - mack.total_se, high: reference.technical_result + mack.total_se, tip: tipHtml('±1 écart-type de Mack', [['Autour de', reference.label], ['Écart-type', fmt.money(mack.total_se)]]) }
      : null;
    const chart = divergingBars({
      items: m.methods.map((row) => ({
        label: row.label, value: row.technical_result, emphasis: row.method === m.reference_method,
        tip: tipHtml(row.label, [['Résultat technique', fmt.money(row.technical_result)], ['Charge ultime', fmt.money(row.ultimate_losses)], ['S/P', fmt.pct(row.loss_ratio)], ['IBNR', fmt.money(row.ibnr)]]),
      })),
      format: fmt.money, label: 'Résultat technique selon la méthode', band: bandInfo,
    });
    const ratio = isNum(m.result_to_mack_se) ? ` · |résultat| = ${nf(1).format(m.result_to_mack_se)} écarts-types` : '';
    return panel({
      title: 'Résultat technique selon la méthode',
      sub: `Signe : ${esc(SIGN[m.sign] || m.sign)}${ratio}. Bande bleue : ±1 écart-type de Mack autour de la référence.`,
      body: chart, question: 'Le déficit est-il robuste au choix de la méthode ?', source: sourceBadge(state.data.sources.method_sensitivity),
    });
  }

  function renderBacktest(s) {
    const b = s.run_backtest;
    if (!b) return '';
    const labels = Object.fromEntries((state.data.methods_registry || []).map((spec) => [spec.name, spec.label]));
    const rows = b.ranking.map((row) => `<tr${row.method === b.reference_method ? ' class="is-ref"' : ''}>
      <td>${row.rank}</td><td>${esc(labels[row.method] || row.method)}</td>
      <td class="num">${fmt.pct(row.mean_abs_relative_drift)}</td>
      <td class="num">${row.bias > 0 ? '+' : ''}${fmt.pct(row.bias)}</td>
      <td>${esc(DIRECTION[row.direction] || row.direction)}</td>
      <td class="num">${fmt.ratio(row.mean_ave_ratio)}</td></tr>`).join('');
    const body = `<table class="dash-table"><thead><tr><th>#</th><th>Méthode</th><th class="num">Dérive moy.</th><th class="num">Biais</th><th>Sens</th><th class="num">AvE</th></tr></thead><tbody>${rows}</tbody></table>
      <p class="dash-note">Coupures ${b.cutoffs.join(', ')} → ${b.valuation_year}. Dérive : variation de l’ultime entre la coupure et aujourd’hui (même méthode). AvE : payés observés / payés attendus à maturité égale.</p>`;
    return panel({ title: 'Backtest glissant des méthodes', sub: 'Classement par stabilité de l’ultime ; biais &gt; 0 = la méthode sous-estimait.', body, question: 'La méthode chain-ladder est-elle fiable sur ce portefeuille ?', source: sourceBadge(state.data.sources.run_backtest) });
  }

  function renderQuality(s) {
    const q = s.data_quality;
    if (!q) return '';
    const items = q.flags.length
      ? q.flags.map((flag) => {
        const st = STATUS[flag.severity] || STATUS.info;
        return `<li><span class="flag-badge" style="--c:${st.color}"><b>${st.icon}</b>${esc(st.label)}</span><div><strong>${esc(flag.code)}</strong> <small>(${fmt.int(flag.count)})</small><p>${esc(flag.message)}</p></div></li>`;
      }).join('')
      : `<li><span class="flag-badge" style="--c:${STATUS.ok.color}"><b>${STATUS.ok.icon}</b>${STATUS.ok.label}</span><div><p>Aucune anomalie : primes positives, montants cohérents, coefficients sans valeur aberrante.</p></div></li>`;
    return panel({ title: 'Contrôle des données', sub: 'À lire avant tout ratio : un S/P négatif est d’abord une question de données.', body: `<ul class="flag-list">${items}</ul>`, question: q.flags.length ? 'Y a-t-il des anomalies dans les données qui faussent le S/P ?' : null });
  }

  function renderDevelopment(s) {
    const d = s.development_analysis;
    if (!d) return '';
    const label = { late_development: 'Développement tardif défavorable', initial_level: 'Niveau élevé dès l’origine', both_initial_and_late: 'Niveau initial élevé et mali tardif', no_major_development_issue: 'Pas de dérive notable' }[d.diagnosis] || d.diagnosis;
    const body = `<dl class="dash-facts">
      <div><dt>Diagnostic</dt><dd>${esc(label)}</dd></div>
      <div><dt>Facteur tardif pondéré</dt><dd>${fmt.factor(d.weighted_late_factor)}</dd></div>
      <div><dt>S/P encouru initial → dernier</dt><dd>${fmt.pct(d.weighted_initial_loss_ratio)} → ${fmt.pct(d.weighted_latest_loss_ratio)}</dd></div>
      <div><dt>Années adverses</dt><dd>${fmt.int(d.n_adverse_years)} (${fmt.pct(d.adverse_premium_share, 0)} des primes)</dd></div>
    </dl>`;
    return panel({ title: 'Développement des encourus', sub: 'L’encouru a-t-il continué de monter après les premières évaluations ?', body, question: 'Le développement tardif des sinistres explique-t-il la perte ?' });
  }

  function heatColor(value, center, spread) {
    if (!isNum(value)) return 'transparent';
    const t = Math.max(-1, Math.min(1, (value - center) / spread));
    const alpha = Math.abs(t) * 0.55;
    return t >= 0 ? `rgba(227, 73, 72, ${alpha})` : `rgba(42, 120, 214, ${alpha})`;
  }

  function renderTriangle(s) {
    const t = s.triangles;
    if (!t) return '';
    const mode = state.triangle;
    const matrix = t[mode];
    const lags = mode === 'link_ratios' ? t.lags.slice(0, -1) : t.lags;
    const factors = Object.fromEntries(t.factors.map((f) => [f.lag_from, f.factor]));
    const header = lags.map((lag) => `<th class="num">${mode === 'link_ratios' ? `${lag}→${lag + 12}` : lag}</th>`).join('');
    const body = t.origins.map((origin, i) => `<tr><th>${origin}</th>${lags.map((lag, j) => {
      const v = matrix[i][j];
      if (!isNum(v)) return '<td class="num is-empty"></td>';
      if (mode === 'link_ratios') {
        const f = factors[lag];
        const dev = isNum(f) && f > 0 ? Math.log(v / f) : 0;
        const tipText = tipHtml(`${origin}, ${lag}→${lag + 12} mois`, [['Coefficient individuel', fmt.factor(v)], ['Facteur pondéré', fmt.factor(f)]]);
        return `<td class="num" style="background:${heatColor(dev, 0, Math.log(1.5))}" data-tip="${esc(tipText)}">${fmt.factor(v)}</td>`;
      }
      return `<td class="num" data-tip="${esc(tipHtml(`${origin}, ${lag} mois`, [[mode === 'paid' ? 'Payé cumulé' : 'Encouru cumulé', fmt.money(v)]]))}">${nf(0).format(v)}</td>`;
    }).join('')}</tr>`).join('');
    const foot = mode === 'link_ratios'
      ? `<tr class="is-foot"><th>Pondéré</th>${lags.map((lag) => `<td class="num">${fmt.factor(factors[lag])}</td>`).join('')}</tr>`
      : '';
    const toggle = [['link_ratios', 'Coefficients'], ['paid', 'Payés'], ['incurred', 'Encourus']]
      .map(([key, text]) => `<button type="button" class="seg${mode === key ? ' is-active' : ''}" data-triangle="${key}">${text}</button>`).join('');
    const legend = mode === 'link_ratios'
      ? '<div class="viz-legend"><span><i style="background:rgba(42,120,214,.5)"></i>sous le facteur pondéré</span><span><i style="background:rgba(227,73,72,.5)"></i>au-dessus</span><span>intensité : écart relatif (saturé à ×1,5)</span></div>'
      : '<div class="viz-legend"><span>Montants cumulés en k USD · triangle supérieur observé</span></div>';
    return panel({
      title: 'Triangle de développement', wide: true,
      sub: `<span class="seg-group">${toggle}</span>`,
      body: `${legend}<div class="triangle-scroll"><table class="dash-table triangle"><thead><tr><th>Survenance</th>${header}</tr></thead><tbody>${body}${foot}</tbody></table></div>`,
    });
  }

  function renderRegistry() {
    const items = (state.data.methods_registry || []).map((spec) => `<li><div><strong>${esc(spec.label)}</strong> <code>${esc(spec.name)}</code>${spec.builtin ? '' : ' <span class="pill pill-blue">ajoutée par l’équipe</span>'}</div><p>${esc(spec.description)}</p></li>`).join('');
    return panel({
      title: 'Méthodes du registre', wide: true,
      sub: 'Toute méthode déposée dans <code>src/engine/plugins/</code> apparaît ici, dans le backtest et dans les outils de l’agent.',
      body: `<ul class="registry-list">${items}</ul>`,
    });
  }

  function render() {
    const root = $('#dashboardBody');
    if (!root) return;
    if (state.loading && !state.data) {
      root.innerHTML = `<div class="dash-loading"><span class="spinner"></span>Calcul du run de provisionnement…</div>`;
      return;
    }
    if (state.error) {
      root.innerHTML = `<div class="error-card"><h3>Tableau de bord indisponible</h3><p>${esc(state.error)}</p></div>`;
      return;
    }
    if (!state.data) { root.innerHTML = ''; return; }
    const s = state.data.sections;
    const errors = Object.entries(state.data.errors || {});
    root.innerHTML = `
      ${renderTiles(s)}
      ${errors.length ? `<div class="llm-warning">${errors.map(([k, v]) => `${esc(k)} : ${esc(v)}`).join('<br>')}</div>` : ''}
      <div class="dash-grid">
        ${renderLossRatio(s)}
        ${renderPremiumVsLoss(s)}
        ${renderDecomposition(s)}
        ${renderMethods(s)}
        ${renderBacktest(s)}
        ${renderQuality(s)}
        ${renderDevelopment(s)}
        ${renderTriangle(s)}
        ${renderRegistry()}
      </div>`;
    const meta = s && state.data.sources.get_kpis;
    $('#dashboardMeta').innerHTML = meta
      ? `Frais ${fmt.pct(state.data.expense_ratio, 0)} · ${sourceBadge(meta)} · moteur <code>${esc(meta.engine)}</code>`
      : '';
  }

  async function load(row, expenseRatio) {
    if (!row) return;
    const key = `${row.insurer}|${row.lob}|${expenseRatio}`;
    if (key === state.key && (state.data || state.loading)) { render(); return; }
    state.key = key; state.loading = true; state.error = null;
    if (state.data && !`${state.data.portfolio.insurer}|${state.data.portfolio.lob}`.startsWith(`${row.insurer}|${row.lob}`)) state.data = null;
    render();
    state.controller?.abort();
    state.controller = new AbortController();
    try {
      const params = new URLSearchParams({ insurer: row.insurer, lob: row.lob, expense_ratio: String(expenseRatio) });
      const response = await fetch(`/api/dashboard?${params}`, { signal: state.controller.signal });
      if (!response.ok) throw new Error((await response.json().catch(() => ({}))).detail || `HTTP ${response.status}`);
      const data = await response.json();
      if (state.key !== key) return;
      state.data = data;
    } catch (error) {
      if (error.name === 'AbortError') return;
      state.error = error.message;
    } finally {
      if (state.key === key) state.loading = false;
    }
    render();
  }

  document.addEventListener('click', (event) => {
    const seg = event.target.closest('[data-triangle]');
    if (seg) { state.triangle = seg.dataset.triangle; render(); return; }
    const button = event.target.closest('[data-ask]');
    if (button && button.closest('#dashboardCard')) {
      document.dispatchEvent(new CustomEvent('agent:ask', { detail: { question: button.dataset.ask } }));
    }
  });
  document.addEventListener('portfolio:selected', (event) => load(event.detail.row, event.detail.expenseRatio));
  window.ReservingDashboard = { load, render };
})();
