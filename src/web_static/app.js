/* Reserving Investigator — web interface logic */
(() => {
  'use strict';

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

  const ICONS = {
    search: '<circle cx="11" cy="11" r="7"/><path d="m16.5 16.5 5 5"/>',
    play: '<path d="m8 5 11 7-11 7V5Z"/>',
    arrow: '<path d="M5 12h14M13 6l6 6-6 6"/>',
    arrowUpRight: '<path d="M7 17 17 7M8 7h9v9"/>',
    check: '<path d="m5 12 4 4L19 6"/>',
    x: '<path d="M6 6l12 12M18 6 6 18"/>',
    alert: '<path d="M12 3 2.7 20h18.6L12 3Z"/><path d="M12 9v5M12 17h.01"/>',
    info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/>',
    chart: '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>',
    database: '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v6c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/><path d="M4 11v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6"/>',
    shield: '<path d="M12 3 5 6v5c0 4.5 2.8 7.6 7 10 4.2-2.4 7-5.5 7-10V6l-7-3Z"/><path d="m9 12 2 2 4-4"/>',
    clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    spark: '<path d="m12 3 1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8L12 3Z"/><path d="M19 16l.8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8L19 16Z"/>',
    layers: '<path d="M12 3 3 8l9 5 9-5-9-5Z"/><path d="m3 12 9 5 9-5M3 16l9 5 9-5"/>',
    target: '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="4"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3"/>',
    code: '<path d="m8 8-5 4 5 4M16 8l5 4-5 4M14 5l-4 14"/>',
    refresh: '<path d="M4 4v6h6M20 20v-6h-6"/><path d="M5.5 15a7 7 0 0 0 11.7 2.5L20 14M4 10l2.8-3.5A7 7 0 0 1 18.5 9"/>',
    download: '<path d="M12 3v12M7 10l5 5 5-5M4 20h16"/>',
    copy: '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h3"/>',
    chevron: '<path d="m6 9 6 6 6-6"/>',
    book: '<path d="M4 4h6a2 2 0 0 1 2 2v14a2 2 0 0 0-2-2H4V4Z"/><path d="M20 4h-6a2 2 0 0 0-2 2v14a2 2 0 0 1 2-2h6V4Z"/>',
    beaker: '<path d="M9 3h6M10 3v6l-5 8.5A2 2 0 0 0 6.7 21h10.6a2 2 0 0 0 1.7-3.5L14 9V3"/><path d="M7.5 15h9"/>',
    terminal: '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="m7 9 3 3-3 3M13 15h4"/>',
    activity: '<path d="M3 12h4l2.5-7 5 14 2.5-7H21"/>',
    sliders: '<path d="M4 6h16M4 12h16M4 18h16"/><circle cx="9" cy="6" r="2"/><circle cx="15" cy="12" r="2"/><circle cx="7" cy="18" r="2"/>',
    filter: '<path d="M3 5h18l-7 8v6l-4 2v-8L3 5Z"/>',
    dot: '<circle cx="12" cy="12" r="3"/>',
    external: '<path d="M7 17 17 7M8 7h9v9"/>',
  };

  function icon(name, className = '') {
    const path = ICONS[name] || ICONS.dot;
    return `<svg class="${className}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${path}</svg>`;
  }

  const nf0 = new Intl.NumberFormat('fr-FR', { maximumFractionDigits: 0 });
  const nf1 = new Intl.NumberFormat('fr-FR', { minimumFractionDigits: 1, maximumFractionDigits: 1 });
  const nf2 = new Intl.NumberFormat('fr-FR', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const nf4 = new Intl.NumberFormat('fr-FR', { minimumFractionDigits: 4, maximumFractionDigits: 4 });

  const fmt = {
    int: (value) => (value === null || value === undefined || Number.isNaN(Number(value)) ? '—' : nf0.format(Number(value))),
    amount: (value, digits = 2) => {
      if (value === null || value === undefined || Number.isNaN(Number(value))) return '—';
      const number = Number(value);
      return new Intl.NumberFormat('fr-FR', {
        minimumFractionDigits: digits,
        maximumFractionDigits: digits,
      }).format(number);
    },
    ratio: (value) => (value === null || value === undefined || Number.isNaN(Number(value)) ? '—' : nf4.format(Number(value))),
    compact: (value) => {
      if (value === null || value === undefined || Number.isNaN(Number(value))) return '—';
      const number = Number(value);
      const abs = Math.abs(number);
      const sign = number < 0 ? '−' : '';
      if (abs >= 1e9) return `${sign}${nf2.format(abs / 1e9)} Md`;
      if (abs >= 1e6) return `${sign}${nf2.format(abs / 1e6)} M`;
      if (abs >= 1e3) return `${sign}${nf1.format(abs / 1e3)} k`;
      return `${sign}${nf0.format(abs)}`;
    },
    usdK: (value) => {
      if (value === null || value === undefined || Number.isNaN(Number(value))) return '—';
      const usd = Number(value) * 1000;
      const abs = Math.abs(usd);
      const sign = usd < 0 ? '−' : '';
      if (abs >= 1e9) return `${sign}${nf2.format(abs / 1e9)} Md$`;
      if (abs >= 1e6) return `${sign}${nf2.format(abs / 1e6)} M$`;
      if (abs >= 1e3) return `${sign}${nf1.format(abs / 1e3)} k$`;
      return `${sign}${nf0.format(abs)} $`;
    },
  };

  function escapeHtml(value) {
    return String(value ?? '').replace(/[&<>"']/g, (char) => ({
      '&': '&amp;',
      '<': '&lt;',
      '>': '&gt;',
      '"': '&quot;',
      "'": '&#39;',
    }[char]));
  }

  function compactJson(value) {
    try {
      return JSON.stringify(value);
    } catch {
      return String(value);
    }
  }

  function prettyJson(value) {
    try {
      return JSON.stringify(value, null, 2);
    } catch {
      return String(value);
    }
  }

  const LOB_FALLBACK = {
    comauto: 'Commercial auto',
    medmal: 'Medical malpractice',
    othliab: 'Other liability',
    ppauto: 'Private passenger auto',
    prodliab: 'Products liability',
    wkcomp: "Workers' compensation",
  };

  const CATEGORY_LABELS = {
    data_quality: 'Données',
    accident_year: 'Année de survenance',
    premium: 'Primes',
    loss_ratio: 'Sinistralité',
    development: 'Développement',
    method: 'Méthode',
    market: 'Marché',
    trend: 'Tendance',
    expense: 'Frais',
    backtest: 'Backtest',
    other: 'Autre',
  };

  const TOOL_LABELS = {
    get_kpis: 'Constat : KPI et S/P',
    data_quality: 'Contrôle des données',
    drill_down: 'Décomposition',
    trend_analysis: 'Primes vs sinistralité',
    compare_to_market: 'Comparaison marché',
    compare_periods: 'Comparaison de périodes',
    development_analysis: 'Analyse du développement',
    method_sensitivity: 'Sensibilité aux méthodes',
    run_backtest: 'Backtest des méthodes',
  };

  const MARKET_LABELS = {
    better: { label: 'Meilleur', cls: 'pill-green' },
    in_line: { label: 'En ligne', cls: 'pill-blue' },
    worse: { label: 'Moins bon', cls: 'pill-red' },
  };

  const state = {
    meta: null,
    catalog: [],
    catalogReady: false,
    catalogLoading: false,
    catalogGenerated: null,
    eval: null,
    selection: null,
    job: null,
    turns: [],
    evidence: [],
    pollTimer: null,
    metaTimer: null,
    activeTab: 'trace',
    view: 'investigation',
    filters: { search: '', lob: '', negative: true, minPremium: 0 },
    catalogView: { search: '', lob: '', negative: false },
    evalOpen: new Set(),
    lastTraceCount: -1,
    mode: 'dashboard',
  };

  const HYPOTHESIS_STATUS = {
    confirmee: { label: 'Confirmée', cls: 'is-confirmed' },
    ecartee: { label: 'Écartée', cls: 'is-rejected' },
    indeterminee: { label: 'Indéterminée', cls: 'is-open' },
  };

  const CACHE_LABELS = { memory: 'lu en mémoire', disk: 'lu sur disque', computed: 'calculé' };

  function currentExpenseRatio() {
    const value = Number($('#expenseRatio')?.value);
    return Number.isFinite(value) && value >= 0 && value <= 100 ? value / 100 : 0.25;
  }

  function announceSelection() {
    if (!state.selection) return;
    document.dispatchEvent(new CustomEvent('portfolio:selected', {
      detail: { row: state.selection, expenseRatio: currentExpenseRatio() },
    }));
  }

  function setMode(mode) {
    state.mode = mode === 'agent' ? 'agent' : 'dashboard';
    $$('.mode-btn').forEach((button) => {
      const active = button.dataset.mode === state.mode;
      button.classList.toggle('is-active', active);
      button.setAttribute('aria-selected', String(active));
    });
    const dashboard = $('#dashboardCard');
    if (dashboard) dashboard.hidden = !state.selection || state.mode !== 'dashboard';
    if (state.mode === 'dashboard') announceSelection();
    renderRun();
  }

  function renderHypotheses(final, turnIndex) {
    const items = final?.hypotheses || [];
    if (!items.length) return '';
    const order = { confirmee: 0, indeterminee: 1, ecartee: 2 };
    return `<div class="chat-hypotheses"><strong>Hypothèses examinées</strong><ul>${[...items]
      .sort((a, b) => (order[a.statut] ?? 3) - (order[b.statut] ?? 3))
      .map((item) => {
        const status = HYPOTHESIS_STATUS[item.statut] || { label: item.statut, cls: '' };
        const chips = (item.evidence_ids || []).map((id) => (
          `<button type="button" class="evidence-chip" data-chat-evidence="${escapeHtml(id)}" data-turn-index="${turnIndex}">${escapeHtml(id)}</button>`
        )).join('');
        return `<li class="${status.cls}"><span class="hyp-status">${escapeHtml(status.label)}</span><div><b>${escapeHtml(item.hypothese)}</b>${item.justification ? `<p>${escapeHtml(item.justification)}</p>` : ''}</div><div class="chat-citations">${chips}</div></li>`;
      }).join('')}</ul></div>`;
  }

  function toast(message, type = '') {
    const node = $('#toast');
    node.textContent = message;
    node.className = `toast is-visible${type === 'error' ? ' is-error' : ''}`;
    clearTimeout(toast.timer);
    toast.timer = setTimeout(() => {
      node.classList.remove('is-visible');
    }, 4200);
  }

  async function fetchJSON(url, options = {}) {
    const response = await fetch(url, {
      headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
      ...options,
    });
    if (!response.ok) {
      let detail = `Erreur HTTP ${response.status}`;
      try {
        const body = await response.json();
        detail = body.detail || detail;
      } catch {
        /* ignore */
      }
      throw new Error(detail);
    }
    return response.json();
  }

  function lobLabel(code) {
    const found = state.meta?.lobs?.find((lob) => lob.code === code);
    return found?.label || LOB_FALLBACK[code] || code;
  }

  function setName(row) {
    return row ? `${row.insurer} | ${row.lob}` : '';
  }

  function initials(name) {
    const words = String(name || '')
      .replace(/[^A-Za-zÀ-ÿ0-9 ]/g, ' ')
      .split(/\s+/)
      .filter(Boolean);
    return (words.slice(0, 2).map((word) => word[0]).join('') || '—').toUpperCase();
  }

  function resultClass(value) {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return 'na';
    return Number(value) < 0 ? 'neg' : 'pos';
  }

  function formatElapsed(seconds) {
    if (seconds === null || seconds === undefined) return '—';
    const value = Number(seconds);
    if (value < 60) return `${nf1.format(value)} s`;
    const minutes = Math.floor(value / 60);
    const rest = Math.round(value % 60);
    return `${minutes} min ${String(rest).padStart(2, '0')} s`;
  }

  function formatDate(value) {
    if (!value) return '—';
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return value;
    return new Intl.DateTimeFormat('fr-FR', { dateStyle: 'medium', timeStyle: 'short' }).format(date);
  }

  function elapsedFor(job) {
    if (!job) return 0;
    if (job.elapsed_seconds !== null && job.elapsed_seconds !== undefined) return Number(job.elapsed_seconds);
    if (job.started_at) {
      const started = new Date(job.started_at).getTime();
      if (!Number.isNaN(started)) return Math.max(0, (Date.now() - started) / 1000);
    }
    return 0;
  }

  /* ------------------------------------------------------------------ */
  /* Navigation                                                          */
  /* ------------------------------------------------------------------ */

  function setView(name, updateHash = true) {
    const valid = ['investigation', 'portfolios', 'evaluation', 'methode'];
    if (!valid.includes(name)) name = 'investigation';
    state.view = name;
    $$('.view').forEach((view) => {
      view.hidden = view.id !== `view-${name}`;
    });
    $$('.nav-link').forEach((link) => {
      link.classList.toggle('is-active', link.dataset.viewLink === name);
    });
    if (updateHash && viewFromHash() !== name) {
      window.location.hash = `#/${name}`;
    }
    if (name === 'portfolios') renderPortfolioTable();
    if (name === 'evaluation') renderEvaluation();
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  function viewFromHash() {
    const hash = (window.location.hash || '').replace(/^#\//, '').split('?')[0];
    return ['investigation', 'portfolios', 'evaluation', 'methode'].includes(hash) ? hash : 'investigation';
  }

  // Shareable links: #/investigation?p=Insurer|lob&mode=agent&q=question&run=1&client=heuristic
  function applyDeepLink() {
    const query = (window.location.hash || '').split('?')[1];
    if (!query) return;
    const params = new URLSearchParams(query);
    const target = params.get('p');
    if (!target) return;
    const [insurer, lob] = target.split('|');
    const row = findCatalogRow(insurer, lob);
    if (!row) {
      toast('Portefeuille du lien introuvable.', 'error');
      return;
    }
    selectPortfolio(row, { mode: params.get('mode') === 'agent' ? 'agent' : 'dashboard', view: false });
    const question = params.get('q');
    if (question) $('#chatQuestion').value = question;
    const client = params.get('client');
    if (client && $('#clientSelect')) $('#clientSelect').value = client;
    if (params.get('run') === '1' && question) runInvestigation();
  }

  /* ------------------------------------------------------------------ */
  /* Meta & catalog                                                      */
  /* ------------------------------------------------------------------ */

  function setApiStatus(online) {
    const node = $('#apiStatus');
    if (!node) return;
    node.classList.toggle('is-online', online);
    node.classList.toggle('is-offline', !online);
    node.querySelector('span:last-child').textContent = online ? 'API' : 'hors ligne';
  }

  async function loadMeta() {
    try {
      const meta = await fetchJSON('/api/meta');
      const first = !state.meta;
      state.meta = meta;
      setApiStatus(true);
      const negative = meta.n_negative;
      $('#heroNegative').textContent = negative === null || negative === undefined ? '—' : fmt.int(negative);
      $('#heroTotal').textContent = fmt.int(meta.n_portfolios);
      $('#heroLobs').textContent = fmt.int(meta.n_lobs);
      const pill = $('#catalogPill');
      if (meta.catalog_ready) {
        pill.textContent = 'catalogue prêt';
        pill.className = 'pill pill-green';
        $('#catalogNote').textContent = `${fmt.int(meta.n_portfolios)} portefeuilles · frais ${fmt.int((meta.catalog_expense_ratio || 0.25) * 100)} %`;
      } else if (meta.catalog_building) {
        const progress = meta.catalog_progress;
        pill.textContent = progress ? `${Math.round((progress.done / progress.total) * 100)} %` : 'calcul';
        pill.className = 'pill pill-amber';
        $('#catalogNote').textContent = 'Catalogue en cours de calcul…';
      } else {
        pill.textContent = 'catalogue';
        pill.className = 'pill pill-muted';
      }
      updateLobSelects();
      updateLlmAvailability();
      renderMethodRegistry();
      if (first) {
        renderQuickPicks();
        renderDemoRow();
      }
      if (meta.catalog_ready && !state.catalogReady) {
        loadCatalog();
      } else if (meta.catalog_ready && state.catalogReady) {
        renderQuickPicks();
        renderDemoRow();
      }
    } catch (error) {
      setApiStatus(false);
      if (!state.meta) toast(`API indisponible : ${error.message}`, 'error');
    }
  }

  function scheduleMetaPoll() {
    clearTimeout(state.metaTimer);
    state.metaTimer = setTimeout(async () => {
      await loadMeta();
      scheduleMetaPoll();
    }, 5000);
  }

  async function loadCatalog(force = false) {
    if (state.catalogLoading && !force) return;
    state.catalogLoading = true;
    try {
      const data = await fetchJSON('/api/portfolios?limit=2000&sort=loss');
      // A fallback catalog has no KPI. Do not replace a complete catalog with it.
      if (!data.catalog_ready && state.catalogReady && !force) return;
      state.catalog = data.items || [];
      state.catalogReady = Boolean(data.catalog_ready);
      state.catalogGenerated = data.generated_at;
      $('#negativeOnly').disabled = !state.catalogReady;
      $('#catalogNegative').disabled = !state.catalogReady;
      renderPortfolioList();
      renderPortfolioTable();
      renderQuickPicks();
      renderDemoRow();
      if (!state.catalogReady) {
        $('#listCount').textContent = 'Catalogue en préparation…';
      }
    } catch (error) {
      toast(`Catalogue indisponible : ${error.message}`, 'error');
    } finally {
      state.catalogLoading = false;
    }
  }

  function updateLobSelects() {
    const lobs = state.meta?.lobs || [];
    const options = lobs.length
      ? lobs
      : Object.keys(LOB_FALLBACK).map((code) => ({ code, label: LOB_FALLBACK[code], count: null }));
    for (const select of [$('#lobFilter'), $('#catalogLob')]) {
      if (!select) continue;
      const current = select.value;
      select.innerHTML = `<option value="">Toutes les branches</option>` + options.map((lob) => (
        `<option value="${escapeHtml(lob.code)}">${escapeHtml(lob.label)}${lob.count ? ` (${lob.count})` : ''}</option>`
      )).join('');
      select.value = current;
    }
  }

  function updateLlmAvailability() {
    const available = Boolean(state.meta?.llm?.available);
    const select = $('#clientSelect');
    if (select) {
      const option = select.querySelector('option[value="llm"]');
      if (option) {
        option.disabled = !available;
        option.textContent = available ? `LLM${state.meta?.llm?.model ? ` · ${state.meta.llm.model}` : ''}` : 'LLM · non configuré';
      }
      if (!available && select.value === 'llm') select.value = 'heuristic';
    }
    renderLlmWarning();
  }

  function renderLlmWarning() {
    const node = $('#llmWarning');
    if (!node) return;
    const available = Boolean(state.meta?.llm?.available);
    node.hidden = available;
    node.innerHTML = available
      ? ''
      : `${icon('alert')}<span>Aucune clé LLM détectée. Le client heuristique déterministe sera utilisé — reproductible, mais ce n'est pas un modèle de langage.</span>`;
  }

  /* ------------------------------------------------------------------ */
  /* Picker                                                              */
  /* ------------------------------------------------------------------ */

  function filteredCatalog() {
    const { search, lob, negative, minPremium } = state.filters;
    const query = search.trim().toLocaleLowerCase('fr');
    return state.catalog.filter((row) => {
      if (state.catalogReady && negative && !row.is_negative) return false;
      if (lob && row.lob !== lob) return false;
      if (minPremium && (row.total_premium || 0) < minPremium) return false;
      if (query && !`${row.insurer} ${row.lob} ${lobLabel(row.lob)}`.toLocaleLowerCase('fr').includes(query)) return false;
      return true;
    }).sort((a, b) => {
      const aNull = a.technical_result === null || a.technical_result === undefined;
      const bNull = b.technical_result === null || b.technical_result === undefined;
      if (aNull !== bNull) return aNull ? 1 : -1;
      if (aNull) return (b.total_premium || 0) - (a.total_premium || 0);
      return Number(a.technical_result) - Number(b.technical_result);
    });
  }

  function renderPortfolioList() {
    const list = $('#portfolioList');
    if (!list) return;
    if (state.catalogLoading && !state.catalog.length) {
      list.innerHTML = Array.from({ length: 7 }, () => '<div class="skeleton"></div>').join('');
      return;
    }
    const rows = filteredCatalog();
    const total = state.catalog.length;
    $('#listCount').textContent = state.catalogReady
      ? `${fmt.int(rows.length)} portefeuille${rows.length > 1 ? 's' : ''}`
      : `${fmt.int(total)} portefeuilles · KPI en calcul`;
    if (!rows.length) {
      list.innerHTML = `<div class="loading-row">${icon('search')} Aucun portefeuille ne correspond aux filtres.</div>`;
      return;
    }
    const selectedKey = state.selection ? setName(state.selection) : '';
    list.innerHTML = rows.map((row) => {
      const key = setName(row);
      const negative = resultClass(row.technical_result);
      const result = row.technical_result === null || row.technical_result === undefined
        ? '—'
        : fmt.usdK(row.technical_result);
      return `
        <button class="portfolio-item${key === selectedKey ? ' is-selected' : ''}" role="option"
                aria-selected="${key === selectedKey}" data-insurer="${escapeHtml(row.insurer)}" data-lob="${escapeHtml(row.lob)}">
          <span class="pi-main">
            <span class="pi-name">${escapeHtml(row.insurer)}</span>
            <span class="pi-sub"><span class="lob-badge">${escapeHtml(row.lob)}</span><span>${row.n_origins} ans</span></span>
          </span>
          <span class="pi-side">
            <span class="pi-result ${negative}">${result}</span>
            <span class="pi-premium">${fmt.usdK(row.total_premium)} prime</span>
          </span>
        </button>`;
    }).join('');
  }

  function findCatalogRow(insurer, lob) {
    return state.catalog.find((row) => row.insurer === insurer && row.lob === lob) || null;
  }

  function renderQuickPicks() {
    const container = $('#quickPicks');
    if (!container) return;
    const preferred = [
      ['State Farm Mut Grp', 'ppauto'],
      ['Physicians Recip Insurers', 'medmal'],
      ['Camico Mut Ins Co', 'othliab'],
    ];
    const rows = preferred.map(([insurer, lob]) => findCatalogRow(insurer, lob)).filter(Boolean);
    const picks = rows.length ? rows : filteredCatalog().slice(0, 3);
    container.innerHTML = picks.map((row) => (
      `<button class="quick-pick" data-quick="${escapeHtml(row.insurer)}|${escapeHtml(row.lob)}">${escapeHtml(row.insurer.split(' ')[0])} · ${escapeHtml(row.lob)}</button>`
    )).join('');
  }

  function renderDemoRow() {
    const container = $('#demoRow');
    if (!container) return;
    const picks = [
      ['State Farm Mut Grp', 'ppauto', 'Perte liée aux frais'],
      ['Physicians Recip Insurers', 'medmal', 'Sinistralité en hausse'],
      ['Otsego Mut Fire Ins Co', 'othliab', 'Mali de liquidation'],
      ['Baltica-Skandinavia Rein Co Of Amer', 'othliab', 'S/P négatif'],
    ];
    container.innerHTML = picks.map(([insurer, lob, label]) => {
      const row = findCatalogRow(insurer, lob);
      if (!row) return '';
      return `<button class="btn btn-secondary" data-quick="${escapeHtml(insurer)}|${escapeHtml(lob)}">${icon('play')} ${escapeHtml(label)}</button>`;
    }).join('');
  }

  function selectPortfolio(row, options = {}) {
    if (!row) return;
    if (state.job && ['queued', 'running'].includes(state.job.status)) {
      toast('Une investigation est déjà en cours. Attendez la fin ou lancez une nouvelle investigation.');
      return;
    }
    const samePortfolio = state.selection && setName(state.selection) === setName(row);
    state.selection = row;
    if (!samePortfolio) {
      state.job = null;
      state.turns = [];
      state.evidence = [];
      state.activeTab = 'trace';
    }
    stopPolling();
    $('#emptyState').hidden = true;
    $('#selectionCard').hidden = false;
    $('#modeSwitch').hidden = false;
    renderSelection();
    renderPortfolioList();
    setMode(options.mode || (samePortfolio && state.turns.length ? state.mode : 'dashboard'));
    if (options.view !== false && state.view !== 'investigation') setView('investigation');
    if (options.scroll) {
      $('#workspace').scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }

  function renderSelection() {
    const row = state.selection;
    if (!row) return;
    const negative = resultClass(row.technical_result);
    const resultText = row.technical_result === null || row.technical_result === undefined
      ? 'KPI indisponible'
      : `${fmt.amount(row.technical_result)} k USD`;
    const clientAvailable = Boolean(state.meta?.llm?.available);
    const llmLabel = ['Groq', 'SambaNova', 'OpenRouter'].includes(state.meta?.llm?.provider)
      ? state.meta.llm.provider
      : 'LLM compatible';
    const expenses = row.expenses !== null && row.expenses !== undefined ? fmt.amount(row.expenses) : '—';
    const ultimate = row.ultimate_losses !== null && row.ultimate_losses !== undefined ? fmt.amount(row.ultimate_losses) : '—';
    $('#selectionBody').innerHTML = `
      <div class="selection-inner">
        <div class="selection-head">
          <div class="selection-avatar">${escapeHtml(initials(row.insurer))}</div>
          <div class="selection-title">
            <h2>${escapeHtml(row.insurer)}</h2>
            <p class="selection-sub">${escapeHtml(lobLabel(row.lob))} · <span class="mono">${escapeHtml(row.lob)}</span> · ${row.first_origin}–${row.last_origin}</p>
          </div>
          <span class="result-chip ${negative}">${resultText}</span>
        </div>
        <div class="metric-grid">
          <div class="metric"><label>Primes acquises</label><strong>${fmt.amount(row.total_premium)}</strong><small>k USD</small></div>
          <div class="metric"><label>Ultimes estimés</label><strong>${ultimate}</strong><small>k USD</small></div>
          <div class="metric"><label>Loss ratio</label><strong>${fmt.ratio(row.loss_ratio)}</strong><small>ultimes / primes</small></div>
          <div class="metric"><label>Combined ratio</label><strong>${fmt.ratio(row.combined_ratio)}</strong><small>catalogue, frais 25 %</small></div>
        </div>
        <div class="selection-settings">
          <div class="field">
            <label for="expenseRatio">Taux de frais</label>
            <div class="input-suffix"><input id="expenseRatio" type="number" min="0" max="100" step="1" value="25"><span>%</span></div>
          </div>
          <div class="field">
            <label for="maxIterations">Itérations max</label>
            <input id="maxIterations" type="number" min="2" max="16" step="1" value="12">
          </div>
          <div class="field">
            <label for="clientSelect">Moteur d’analyse</label>
            <select id="clientSelect">
              <option value="heuristic" ${clientAvailable ? '' : 'selected'}>Règles locales</option>
              <option value="llm" ${clientAvailable ? 'selected' : 'disabled'}>${llmLabel}${state.meta?.llm?.model ? ` · ${state.meta.llm.model}` : ''}${clientAvailable ? '' : ' · non configuré'}</option>
            </select>
          </div>
        </div>
        <div class="llm-warning" id="llmWarning" ${clientAvailable ? 'hidden' : ''}></div>
      </div>`;
    renderLlmWarning();
  }

  /* ------------------------------------------------------------------ */
  /* Investigation job                                                   */
  /* ------------------------------------------------------------------ */

  async function runInvestigation() {
    if (!state.selection) return;
    if (state.job && ['queued', 'running'].includes(state.job.status)) return;
    const expense = Number($('#expenseRatio')?.value || 25) / 100;
    const iterations = Number($('#maxIterations')?.value || 8);
    const client = $('#clientSelect')?.value || 'heuristic';
    const question = $('#chatQuestion')?.value.trim() || '';
    if (!question) {
      toast('Écris une question avant de l’envoyer.');
      $('#chatQuestion')?.focus();
      return;
    }
    const history = state.turns
      .filter((turn) => turn.job?.status === 'done' && turn.job.final)
      .slice(-6)
      .map((turn) => ({
        question: turn.question,
        answer: String(turn.job.final.conclusion || '').replace(/\bEV-\d+\b/g, '').slice(0, 4000),
      }));
    state.job = {
      status: 'queued',
      portfolio: { insurer: state.selection.insurer, lob: state.selection.lob },
      client,
      question,
      config: { max_iterations: iterations, expense_ratio: expense },
      entries: [],
      evidence_ids: [],
      iterations: 0,
      progress: 0,
    };
    state.turns.push({ question, job: state.job, evidence: [] });
    state.evidence = [];
    state.activeTab = 'trace';
    renderRun({ pending: true });
    $('#runCard').scrollIntoView({ behavior: 'smooth', block: 'start' });
    try {
      const job = await fetchJSON('/api/jobs', {
        method: 'POST',
        body: JSON.stringify({
          insurer: state.selection.insurer,
          lob: state.selection.lob,
          client,
          expense_ratio: expense,
          max_iterations: iterations,
          timeout_seconds: client === 'llm' ? 420 : 120,
          question,
          history,
        }),
      });
      state.job = job;
      state.turns[state.turns.length - 1].job = job;
      state.lastTraceCount = -1;
      $('#chatQuestion').value = '';
      renderRun();
      pollJob(job.id);
    } catch (error) {
      state.job = {
        id: null,
        status: 'failed',
        error: error.message,
        portfolio: { insurer: state.selection.insurer, lob: state.selection.lob },
        client,
        question,
        entries: [],
        config: { max_iterations: iterations, expense_ratio: expense },
        iterations: 0,
        progress: 0,
        evidence_ids: [],
        started_at: new Date().toISOString(),
      };
      state.turns[state.turns.length - 1].job = state.job;
      renderRun();
      toast(error.message, 'error');
    }
  }

  function pollJob(jobId) {
    stopPolling();
    state.pollTimer = setTimeout(async () => {
      try {
        const job = await fetchJSON(`/api/jobs/${jobId}`);
        if (!state.job || state.job.id !== job.id) return;
        state.job = job;
        const turn = state.turns.find((item) => item.job?.id === job.id);
        if (turn) turn.job = job;
        renderRun();
        if (job.status === 'done' || job.status === 'failed') {
          if (job.status === 'done') {
            await loadEvidence(job.id);
            if (turn) turn.evidence = state.evidence;
          }
          renderRun();
          // Show the new answer from its first line, not from its end.
          const panel = $('#tab-trace');
          const latest = $$('.chat-turn', panel).pop();
          if (panel && latest) panel.scrollTop = latest.offsetTop - panel.offsetTop;
          return;
        }
        pollJob(jobId);
      } catch (error) {
        toast(`Suivi interrompu : ${error.message}`, 'error');
        pollJob(jobId);
      }
    }, 450);
  }

  function stopPolling() {
    clearTimeout(state.pollTimer);
    state.pollTimer = null;
  }

  async function loadEvidence(jobId) {
    try {
      const data = await fetchJSON(`/api/jobs/${jobId}/evidence`);
      state.evidence = data.items || [];
    } catch {
      state.evidence = [];
    }
  }

  function renderRun(options = {}) {
    const job = state.job;
    const card = $('#runCard');
    if (!card) return;
    if (!state.selection) {
      card.hidden = true;
      return;
    }
    card.hidden = state.mode !== 'agent';
    const running = Boolean(job && (job.status === 'running' || job.status === 'queued' || options.pending));
    const failed = Boolean(job && job.status === 'failed');
    const done = Boolean(job && job.status === 'done');
    const dot = $('#runStateDot');
    dot.className = `run-state-dot ${running ? 'is-running' : failed ? 'is-failed' : 'is-done'}`;
    $('#runKicker').textContent = job
      ? running ? 'Analyse en cours' : failed ? 'Analyse interrompue' : 'Réponse vérifiée'
      : `${lobLabel(state.selection.lob)} · ${state.selection.first_origin}–${state.selection.last_origin}`;
    $('#runTitle').textContent = 'Analyste de réserves';
    $('#runTimer').textContent = job ? formatElapsed(elapsedFor(job)) : '';
    const progress = done ? 1 : failed ? 1 : Math.max(options.pending ? 0.04 : 0.06, Number(job?.progress || 0));
    const progressBar = $('#runProgress');
    progressBar.parentElement.hidden = !job;
    progressBar.style.width = `${Math.round(progress * 100)}%`;
    progressBar.parentElement.classList.toggle('is-running', running);
    if (failed) progressBar.style.background = 'var(--danger)';
    else progressBar.style.background = '';

    const meta = $('#runMeta');
    meta.hidden = !job;
    if (job) {
      const evidenceCount = job.evidence_ids?.length || state.evidence.length || 0;
      const clientLabel = job.client === 'heuristic_fallback'
        ? 'Mode local · secours après indisponibilité LLM'
        : job.client === 'llm'
          ? `${state.meta?.llm?.provider || 'LLM'} · ${(job.model || state.meta?.llm?.model || '').split('/').pop()}${job.model_switches?.length ? ' (modèle de repli)' : ''}`
          : 'Règles locales';
      meta.innerHTML = `
        <span>${icon('activity')} <b>${running ? 'En cours' : failed ? 'Échec' : 'Terminé'}</b></span>
        <span>${icon('layers')} ${escapeHtml(clientLabel)}</span>
        <span>${icon('target')} Itération <b>${fmt.int(job.iterations || 0)} / ${fmt.int(job.config?.max_iterations || 8)}</b></span>
        <span>${icon('database')} ${fmt.int(evidenceCount)} source${evidenceCount > 1 ? 's' : ''}</span>
        <span>${icon('sliders')} Frais <b>${fmt.int((job.config?.expense_ratio ?? 0.25) * 100)} %</b></span>
        ${job.stop_reason ? `<span>${icon('check')} Arrêt <b>${escapeHtml(job.stop_reason)}</b></span>` : ''}`;
    } else {
      meta.innerHTML = '';
    }

    const exportButton = $('#exportBtn');
    if (job?.id && (done || failed)) {
      exportButton.hidden = false;
      exportButton.href = `/api/jobs/${job.id}/export`;
    } else {
      exportButton.hidden = true;
    }
    $('#newRunBtn').hidden = running || state.turns.length === 0;
    $('#chatSend').disabled = running;
    renderTabs();
    renderActivePanel();
  }

  function renderTabs() {
    $$('.tab').forEach((tab) => {
      tab.classList.toggle('is-active', tab.dataset.tab === state.activeTab);
    });
    $$('.tab-panel').forEach((panel) => {
      panel.classList.toggle('is-active', panel.id === `tab-${state.activeTab}`);
    });
  }

  function setActiveTab(name) {
    state.activeTab = name;
    renderTabs();
    if (name === 'preuves' && state.job?.id && !state.evidence.length) {
      loadEvidence(state.job.id).then(() => {
        if (state.activeTab === 'preuves') renderEvidence();
      });
    }
    renderActivePanel();
  }

  function renderActivePanel() {
    if (!state.job && state.activeTab !== 'trace') return;
    if (state.activeTab === 'trace') renderTrace();
    else if (state.activeTab === 'synthese') renderSynthesis();
    else if (state.activeTab === 'preuves') renderEvidence();
    else if (state.activeTab === 'json') renderJson();
  }

  function renderTrace() {
    const panel = $('#tab-trace');
    const shouldStickToBottom = panel.scrollHeight - panel.scrollTop - panel.clientHeight < 120;
    if (!state.turns.length) {
      panel.innerHTML = `
        <div class="chat-welcome">
          <p class="section-kicker">Analyse de portefeuille</p>
          <h3>Que souhaitez-vous examiner ?</h3>
          <p>L’analyste lit les résultats déjà calculés par le moteur, teste des hypothèses concurrentes et cite la preuve de chaque chiffre. Il ne refait pas le calcul.</p>
          <div class="chat-suggestions">
            <button type="button" data-suggestion="Pourquoi le résultat technique est-il négatif ?">Résultat technique négatif</button>
            <button type="button" data-suggestion="Le S/P est négatif : pourquoi ?">S/P négatif ou incohérent</button>
            <button type="button" data-suggestion="Les primes ont-elles baissé ou les sinistres ont-ils augmenté ?">Primes ou sinistralité ?</button>
            <button type="button" data-suggestion="La méthode chain-ladder est-elle fiable sur ce portefeuille ?">Fiabilité de la méthode</button>
            <button type="button" data-suggestion="Les provisions sont-elles suffisantes et avec quelle incertitude ?">Provisions et incertitude</button>
            <button type="button" data-suggestion="Comment ce portefeuille se situe-t-il par rapport au marché ?">Comparaison au marché</button>
          </div>
        </div>`;
      return;
    }
    panel.innerHTML = state.turns.map((turn, index) => {
      const job = turn.job || {};
      const running = job.status === 'running' || job.status === 'queued';
      const sources = turn.evidence || [];
      const toolEntries = (job.entries || []).filter((entry) => entry.kind === 'tool');
      const observations = (job.entries || []).filter((entry) => entry.kind === 'observation');
      const reasoning = (job.entries || []).filter((entry) => entry.kind === 'reasoning');
      const sourceCount = Math.max(sources.length, job.evidence_ids?.length || 0);
      let stepCounter = 0;
      const steps = [...new Set([...reasoning, ...toolEntries].map((entry) => entry.step))].sort((a, b) => a - b).map((stepNumber) => {
        const note = reasoning.find((entry) => entry.step === stepNumber);
        const calls = toolEntries.filter((entry) => entry.step === stepNumber);
        const cards = calls.map((entry) => {
          stepCounter += 1;
          const observation = observations.find((item) => item.step === entry.step && item.tool === entry.tool && item.evidence_id === entry.evidence_id);
          const source = sources.find((item) => item.evidence_id === entry.evidence_id);
          const evidenceButton = entry.evidence_id
            ? `<button type="button" class="evidence-chip" data-chat-evidence="${escapeHtml(entry.evidence_id)}" data-turn-index="${index}">${escapeHtml(entry.evidence_id)}</button>`
            : '';
          const cache = source?.source
            ? `<span class="cache-badge" title="Résultat du run ${escapeHtml(source.source.run_id)}">${escapeHtml(CACHE_LABELS[source.source.cache] || source.source.cache)}</span>`
            : '';
          const rawData = source
            ? `<details class="chat-raw-data"><summary>Consulter les données retournées</summary><pre class="json-block">${escapeHtml(prettyJson({ arguments: source.arguments, data: source.data, source: source.source, error: source.error }))}</pre></details>`
            : '';
          return `
            <article class="chat-step" id="chat-step-${index}-${stepCounter}">
              <div class="chat-step-head">
                <span class="chat-step-number">${fmt.int(stepCounter)}</span>
                <strong>${escapeHtml(TOOL_LABELS[entry.tool] || entry.tool || 'Vérification')}</strong>
                <span class="tool-status ${entry.ok !== false ? 'ok' : 'ko'}">${entry.ok !== false ? 'Effectuée' : 'À vérifier'}</span>
                ${cache}
                ${evidenceButton}
              </div>
              ${entry.content ? `<p class="chat-question">${escapeHtml(entry.content)}</p>` : ''}
              <p>${escapeHtml(entry.summary || observation?.content || 'Sortie enregistrée.')}</p>
              ${rawData}
            </article>`;
        }).join('');
        const noteHtml = note && !/^Les hypothèses pertinentes/.test(note.content || '')
          ? `<p class="chat-reasoning">${escapeHtml(note.content)}</p>`
          : '';
        return noteHtml + cards;
      }).join('');
      const detailsId = `chat-work-${index}`;
      const work = `
        <details class="chat-work" id="${detailsId}" ${running ? 'open' : ''}>
          <summary>Démarche vérifiable <span>${fmt.int(toolEntries.length)} étape${toolEntries.length > 1 ? 's' : ''} · ${fmt.int(sourceCount)} source${sourceCount > 1 ? 's' : ''}</span></summary>
          <div class="chat-steps">
            ${steps || `<p class="chat-no-steps">${running ? 'L’analyste prépare ses premières vérifications…' : 'Aucune sortie d’outil n’a été enregistrée.'}</p>`}
          </div>
        </details>`;
      const final = job.final;
      const causeList = (final?.causes || []).map((cause) => `
        <li>
          <span>${escapeHtml(CATEGORY_LABELS[cause.category] || cause.category || 'Constat')}</span>
          <div>${escapeHtml(cause.description || '')}</div>
          <div class="chat-citations">${(cause.evidence_ids || []).map((id) => (
            `<button type="button" class="evidence-chip" data-chat-evidence="${escapeHtml(id)}" data-turn-index="${index}">${escapeHtml(id)}</button>`
          )).join('')}</div>
        </li>`).join('');
      const limits = (final?.limites || []).map((limit) => `<li>${escapeHtml(limit)}</li>`).join('');
      const nextSteps = (final?.prochaines_etapes || []).map((item) => `<li>${escapeHtml(item)}</li>`).join('');
      const partial = final && final.explication_suffisante === false
        ? '<p class="chat-fallback-note">Explication partielle : les preuves disponibles ne suffisent pas à trancher la cause.</p>'
        : '';
      const verification = job.verification
        ? `<span class="chat-check">${Math.round(Number(job.verification.source_ratio || 0) * 100)} % des nombres vérifiés</span>`
        : '';
      const assistantContent = running
        ? `<div class="chat-progress-copy"><span class="spinner"></span>${escapeHtml(observations.slice(-1)[0]?.content || 'L’analyste consulte les données du portefeuille…')}</div>`
        : final
          ? `<p class="chat-answer">${escapeHtml(final.conclusion || '')}</p>
             ${job.client === 'heuristic_fallback' ? `<p class="chat-fallback-note">${escapeHtml(job.trace?.fallback_notice || 'Réponse produite en mode local après une indisponibilité du fournisseur LLM.')}</p>` : ''}
             ${partial}
             ${renderHypotheses(final, index)}
             ${!final.hypotheses?.length && causeList ? `<div class="chat-findings"><strong>Éléments retenus</strong><ul>${causeList}</ul></div>` : ''}
             ${nextSteps ? `<div class="chat-limits chat-next"><strong>Pour aller plus loin</strong><ul>${nextSteps}</ul></div>` : ''}
             ${limits ? `<div class="chat-limits"><strong>À garder en tête</strong><ul>${limits}</ul></div>` : ''}
             <div class="chat-answer-meta">${verification}<span>${fmt.int(sources.length)} source${sources.length > 1 ? 's' : ''} consultée${sources.length > 1 ? 's' : ''}</span></div>`
          : `<div class="chat-failure"><strong>Je n’ai pas pu conclure.</strong><p>${escapeHtml(job.error || 'Aucune conclusion vérifiée n’a été produite.')}</p>${job.entries?.length ? '<p>Les vérifications effectuées restent disponibles ci-dessous.</p>' : ''}</div>`;
      return `
        <article class="chat-turn">
          <div class="chat-user-message"><span>Vous</span><p>${escapeHtml(turn.question)}</p></div>
          <div class="chat-assistant-message">
            <div class="chat-speaker"><span class="analyst-mark">AR</span><strong>Analyste de réserves</strong>${running ? '<span class="chat-live">Analyse en cours</span>' : ''}</div>
            ${assistantContent}
            ${work}
          </div>
        </article>`;
    }).join('');
    if (shouldStickToBottom) panel.scrollTop = panel.scrollHeight;
  }

  function renderSynthesis() {
    const panel = $('#tab-synthese');
    const job = state.job;
    if (!job) {
      panel.innerHTML = '';
      return;
    }
    if (!job.final) {
      if (job.status === 'failed') {
        panel.innerHTML = `
          <div class="error-card">
            <h3>L'investigation n'a pas produit de conclusion</h3>
            <p>${escapeHtml(job.error || 'Erreur inconnue.')}</p>
            ${job.entries?.length ? '<p>La trace reste disponible dans l\'onglet Trace.</p>' : ''}
          </div>`;
      } else {
        panel.innerHTML = `
          <div class="empty-trace">
            ${icon('spark')}<div style="margin-top:8px">La conclusion apparaîtra ici dès que l'agent aura soumis ses preuves.</div>
            <div class="loading-row" style="justify-content:center"><span class="spinner"></span> Analyse en cours…</div>
          </div>`;
      }
      return;
    }
    const final = job.final;
    const verification = job.verification;
    const kpi = state.evidence.find((item) => item.tool === 'get_kpis' && item.ok !== false);
    const data = kpi?.data || {};
    const technical = data.technical_result ?? findFigureValue(final, /résultat technique/i);
    const premium = data.premium ?? findFigureValue(final, /prime/i);
    const lossRatio = data.loss_ratio ?? findFigureValue(final, /loss ratio/i);
    const combined = data.combined_ratio ?? findFigureValue(final, /combined/i);
    const isNegative = technical !== null && technical !== undefined && Number(technical) < 0;
    const evidenceCount = new Set((final.causes || []).flatMap((cause) => cause.evidence_ids || [])).size;
    const sourcePct = verification ? Math.round(Number(verification.source_ratio || 0) * 100) : null;
    const sourced = verification ? Boolean(verification.sourced) : null;
    const conclusions = [
      `<div class="verdict ${isNegative ? 'negative' : 'positive'}">
        <div class="verdict-main">
          <div class="verdict-label"><span class="dot"></span>${isNegative ? 'Résultat technique négatif' : 'Résultat technique positif'}</div>
          <div class="verdict-amount">${technical === null || technical === undefined ? '—' : fmt.amount(technical)}</div>
          <div class="verdict-unit">k USD · ${premium === null || premium === undefined ? 'primes non disponibles' : `${fmt.amount(premium)} k USD de primes acquises`}</div>
        </div>
        <div class="verdict-side">
          <div class="badge-row">
            <span class="badge green">${icon('check')} ${fmt.int(evidenceCount)} preuve${evidenceCount > 1 ? 's' : ''} citée${evidenceCount > 1 ? 's' : ''}</span>
            ${sourcePct !== null ? `<span class="badge ${sourced ? 'green' : 'amber'}">${icon(sourced ? 'shield' : 'alert')} ${sourcePct} % sourcé</span>` : ''}
            <span class="badge">${icon('target')} ${fmt.int(job.iterations)} itérations</span>
            <span class="badge">${icon('clock')} ${formatElapsed(elapsedFor(job))}</span>
          </div>
          <p class="verdict-note">Loss ratio ${fmt.ratio(lossRatio)} · combined ${fmt.ratio(combined)}. Les frais restent une hypothèse explicite.</p>
        </div>
      </div>`,
      `<div class="conclusion-section"><div class="section-head"><h3>Lecture de l'agent</h3><span>conclusion sourcée</span></div><p class="verdict-text">${escapeHtml(final.conclusion || '')}</p></div>`,
    ];

    const chart = accidentYearChart();
    const market = marketPositionCard();
    if (chart || market) {
      conclusions.push(`<div class="analysis-grid">${chart || ''}${market || ''}</div>`);
    }

    const causes = (final.causes || []).map((cause) => `
      <div class="cause">
        <span class="cause-icon">${icon(categoryIcon(cause.category))}</span>
        <div class="cause-body">
          <span class="cause-cat">${escapeHtml(CATEGORY_LABELS[cause.category] || cause.category || 'Cause')}</span>
          <div class="cause-text">${escapeHtml(cause.description || '')}</div>
        </div>
        <div class="cause-evidence">${(cause.evidence_ids || []).map((id) => `<button class="evidence-chip" data-evidence="${escapeHtml(id)}">${escapeHtml(id)}</button>`).join('')}</div>
      </div>`).join('');
    if (final.hypotheses?.length) {
      conclusions.push(`<div class="conclusion-section"><div class="section-head"><h3>Hypothèses examinées</h3><span>${final.hypotheses.length} pistes testées</span></div>${renderHypotheses(final, 0).replace('<strong>Hypothèses examinées</strong>', '')}</div>`);
    }
    conclusions.push(`<div class="conclusion-section"><div class="section-head"><h3>Causes identifiées</h3><span>${(final.causes || []).length} catégorie${(final.causes || []).length > 1 ? 's' : ''}</span></div><div class="cause-list">${causes || '<div class="limit-item">Aucune cause détaillée.</div>'}</div></div>`);

    const figures = (final.chiffres_cles || []).map((figure) => `
      <div class="figure">
        <div class="figure-label">${escapeHtml(figure.label || '')}</div>
        <div class="figure-value">${formatFigure(figure.value, figure.unit)}<span class="figure-unit">${escapeHtml(figure.unit || '')}</span></div>
        <div class="figure-evidence"><button class="evidence-chip" data-evidence="${escapeHtml(figure.evidence_id || '')}">${escapeHtml(figure.evidence_id || '—')}</button></div>
      </div>`).join('');
    if (figures) {
      conclusions.push(`<div class="conclusion-section"><div class="section-head"><h3>Chiffres clés</h3><span>valeurs citées par l'agent</span></div><div class="figures-grid">${figures}</div></div>`);
    }

    const limits = (final.limites || []).map((limit) => `<div class="limit-item">${icon('alert')}<span>${escapeHtml(limit)}</span></div>`).join('');
    if (limits) {
      conclusions.push(`<div class="conclusion-section"><div class="section-head"><h3>Limites</h3><span>explicites</span></div><div class="limits-list">${limits}</div></div>`);
    }

    if (verification) {
      const unsourced = verification.unsourced_numbers || [];
      const unsourcedLabel = unsourced
        .map((item) => (typeof item === 'string' ? item : item?.number))
        .filter(Boolean)
        .join(', ');
      conclusions.push(`
        <div class="conclusion-section">
          <div class="verifier ${sourced ? '' : 'is-bad'}" style="--pct:${sourcePct || 0}">
            <div class="verifier-ring"><span>${sourcePct ?? '—'}%</span></div>
            <div class="verifier-body">
              <strong>${sourced ? 'Vérification anti-hallucination réussie' : 'Nombres non sourcés détectés'}</strong>
              <p>${fmt.int(verification.sourced_numbers)} sur ${fmt.int(verification.total_numbers)} nombres retrouvés dans ${fmt.int(verification.cited_evidence_ids?.length || 0)} preuves citées. Tolérance d'arrondi : ${escapeHtml(verification.tolerance || '1 % relatif')}.</p>
              ${unsourcedLabel ? `<div class="unsourced">Non sourcés : ${escapeHtml(unsourcedLabel)}</div>` : ''}
            </div>
          </div>
        </div>`);
    }

    panel.innerHTML = conclusions.join('');
    $$('[data-evidence]', panel).forEach((button) => {
      button.addEventListener('click', () => {
        const evidenceId = button.dataset.evidence;
        setActiveTab('preuves');
        setTimeout(() => {
          const target = document.getElementById(`evidence-${evidenceId}`);
          if (target) {
            target.scrollIntoView({ behavior: 'smooth', block: 'center' });
            target.style.outline = '2px solid var(--mint)';
            setTimeout(() => { target.style.outline = ''; }, 1400);
          }
        }, 80);
      });
    });
  }

  function categoryIcon(category) {
    return {
      data_quality: 'alert',
      accident_year: 'chart',
      premium: 'database',
      loss_ratio: 'chart',
      development: 'activity',
      method: 'layers',
      market: 'target',
      trend: 'activity',
      expense: 'sliders',
      backtest: 'beaker',
      other: 'info',
    }[category] || 'info';
  }

  function findFigureValue(final, pattern) {
    const figure = (final.chiffres_cles || []).find((item) => pattern.test(item.label || ''));
    return figure ? figure.value : null;
  }

  function formatFigure(value, unit) {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return '—';
    if (/ratio/i.test(unit || '')) return fmt.ratio(value);
    if (/%/.test(unit || '')) return `${fmt.amount(Number(value) * 100, 1)} %`;
    return fmt.amount(value);
  }

  function accidentYearChart() {
    const evidence = state.evidence.find((item) => item.tool === 'drill_down'
      && item.ok !== false
      && item.arguments?.dimension === 'accident_year');
    const rows = evidence?.data?.rows || [];
    if (!rows.length) return '';
    const top = [...rows].sort((a, b) => Number(a.technical_result) - Number(b.technical_result)).slice(0, 6);
    const max = Math.max(...top.map((row) => Math.abs(Number(row.technical_result) || 0)), 1);
    const bars = top.map((row) => {
      const value = Number(row.technical_result) || 0;
      const width = Math.max(3, (Math.abs(value) / max) * 100);
      return `
        <div class="year-bar-row">
          <span class="year-label">${row.origin_year}</span>
          <span class="year-track"><span class="year-fill ${value < 0 ? 'neg' : 'pos'}" style="width:${width}%"></span></span>
          <span class="year-value ${value < 0 ? 'neg' : 'pos'}">${fmt.compact(value)}</span>
        </div>`;
    }).join('');
    return `
      <div class="analysis-card">
        <div class="section-head"><h3>Années qui portent la perte</h3><span>${escapeHtml(evidence.evidence_id)}</span></div>
        <div class="year-bars">${bars}</div>
        <p class="analysis-note">Contribution au résultat technique, en k USD.</p>
      </div>`;
  }

  function marketPositionCard() {
    const evidence = state.evidence.find((item) => item.tool === 'compare_to_market'
      && item.ok !== false
      && item.arguments?.metric === 'loss_ratio'
      && !item.arguments?.year);
    if (!evidence) return '';
    const data = evidence.data || {};
    const target = Number(data.target_value);
    const q1 = Number(data.market_q1);
    const median = Number(data.market_median);
    const q3 = Number(data.market_q3);
    if (![target, q1, median, q3].every(Number.isFinite)) return '';
    const span = Math.max(q3 - q1, 1e-6);
    const position = Math.max(0, Math.min(100, ((target - q1) / span) * 100));
    const medianPosition = Math.max(0, Math.min(100, ((median - q1) / span) * 100));
    const market = MARKET_LABELS[data.position] || { label: data.position || '—', cls: 'pill-muted' };
    return `
      <div class="analysis-card">
        <div class="section-head"><h3>Position marché</h3><span class="pill ${market.cls}">${escapeHtml(market.label)}</span></div>
        <div class="market-target">${fmt.ratio(target)}</div>
        <div class="market-label">loss ratio du portefeuille · médiane ${fmt.ratio(median)}</div>
        <div class="market-scale">
          <span class="market-zone"></span>
          <span class="market-median" style="left:${medianPosition}%"></span>
          <span class="market-marker" style="left:${position}%"></span>
        </div>
        <div class="market-bounds"><span>Q1 ${fmt.ratio(q1)}</span><span>Q3 ${fmt.ratio(q3)}</span></div>
        <p class="analysis-note">${fmt.int(data.n_peers)} pairs de la branche · ${escapeHtml(evidence.evidence_id)}</p>
      </div>`;
  }

  function renderEvidence() {
    const panel = $('#tab-preuves');
    if (!state.evidence.length) {
      panel.innerHTML = state.job?.status === 'running'
        ? `<div class="no-evidence"><span class="spinner" style="margin:0 auto 10px"></span>Les preuves arrivent au fil de l'investigation…</div>`
        : `<div class="no-evidence">Aucune preuve disponible.</div>`;
      return;
    }
    const evidence = [...state.evidence].sort((a, b) => String(a.evidence_id).localeCompare(String(b.evidence_id)));
    panel.innerHTML = `
      <div class="evidence-toolbar">
        <p>${fmt.int(evidence.length)} sorties d'outils conservées. Chaque chiffre de la conclusion doit s'y retrouver.</p>
        <button class="text-btn" id="expandEvidence">Tout déplier</button>
      </div>
      <div class="evidence-list">
        ${evidence.map((item) => `
          <article class="evidence-card" id="evidence-${escapeHtml(item.evidence_id)}">
            <div class="evidence-card-head">
              <span class="tool-name">${escapeHtml(item.tool)}</span>
              <span class="pill pill-muted">${escapeHtml(TOOL_LABELS[item.tool] || 'outil')}</span>
              <span class="tool-status ${item.ok !== false ? 'ok' : 'ko'}">${icon(item.ok !== false ? 'check' : 'x')}${item.ok !== false ? 'ok' : 'échec'}</span>
              <button class="evidence-chip" data-copy="${escapeHtml(item.evidence_id)}">${escapeHtml(item.evidence_id)}</button>
            </div>
            <div class="evidence-card-body">
              <p class="evidence-summary">${escapeHtml(item.summary || item.error || '')}</p>
              <details>
                <summary>Arguments et données brutes</summary>
                <pre class="json-block">${escapeHtml(prettyJson({ arguments: item.arguments, data: item.data, error: item.error }))}</pre>
              </details>
            </div>
          </article>`).join('')}
      </div>`;
    $('#expandEvidence')?.addEventListener('click', () => {
      const details = $$('details', panel);
      const allOpen = details.every((detail) => detail.open);
      details.forEach((detail) => { detail.open = !allOpen; });
      $('#expandEvidence').textContent = allOpen ? 'Tout déplier' : 'Tout replier';
    });
    $$('[data-copy]', panel).forEach((button) => {
      button.addEventListener('click', async () => {
        try {
          await navigator.clipboard.writeText(button.dataset.copy);
          toast(`${button.dataset.copy} copié.`);
        } catch {
          toast('Copie impossible dans ce navigateur.', 'error');
        }
      });
    });
  }

  function renderJson() {
    const panel = $('#tab-json');
    if (!state.job) {
      panel.innerHTML = '';
      return;
    }
    const payload = { job: state.job, evidence: state.evidence };
    panel.innerHTML = `
      <div class="evidence-toolbar">
        <p>Payload complet de l'investigation, preuves incluses.</p>
        <button class="text-btn" id="copyJson">Copier le JSON</button>
      </div>
      <pre class="json-block" style="max-height:520px;margin-top:0">${escapeHtml(prettyJson(payload))}</pre>`;
    $('#copyJson')?.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(prettyJson(payload));
        toast('JSON copié.');
      } catch {
        toast('Copie impossible dans ce navigateur.', 'error');
      }
    });
  }

  /* ------------------------------------------------------------------ */
  /* Portfolios page                                                     */
  /* ------------------------------------------------------------------ */

  function renderPortfolioTable() {
    const body = $('#portfolioTableBody');
    if (!body) return;
    if (!state.catalog.length) {
      body.innerHTML = `<tr><td colspan="8"><div class="loading-row"><span class="spinner"></span>Catalogue en cours de chargement…</div></td></tr>`;
      $('#catalogCount').textContent = '—';
      return;
    }
    const { search, lob, negative } = state.catalogView;
    const query = search.trim().toLocaleLowerCase('fr');
    const rows = state.catalog.filter((row) => {
      if (negative && !row.is_negative) return false;
      if (lob && row.lob !== lob) return false;
      if (query && !`${row.insurer} ${row.lob} ${lobLabel(row.lob)}`.toLocaleLowerCase('fr').includes(query)) return false;
      return true;
    }).sort((a, b) => {
      const aNull = a.technical_result === null || a.technical_result === undefined;
      const bNull = b.technical_result === null || b.technical_result === undefined;
      if (aNull !== bNull) return aNull ? 1 : -1;
      if (aNull) return (b.total_premium || 0) - (a.total_premium || 0);
      return Number(a.technical_result) - Number(b.technical_result);
    });
    $('#catalogCount').textContent = `${fmt.int(rows.length)} / ${fmt.int(state.catalog.length)}`;
    body.innerHTML = rows.map((row) => {
      const negativeClass = resultClass(row.technical_result);
      const result = row.technical_result === null || row.technical_result === undefined
        ? '—'
        : `${fmt.amount(row.technical_result)}`;
      return `
        <tr>
          <td class="insurer-cell">${escapeHtml(row.insurer)}</td>
          <td><span class="cell-badge">${escapeHtml(row.lob)}</span></td>
          <td class="num">${row.n_origins}</td>
          <td class="num">${fmt.amount(row.total_premium)}</td>
          <td class="num ${negativeClass}">${result}</td>
          <td class="num">${fmt.ratio(row.loss_ratio)}</td>
          <td class="num">${fmt.ratio(row.combined_ratio)}</td>
          <td class="row-action"><button class="mini-btn" data-analyze="${escapeHtml(row.insurer)}|${escapeHtml(row.lob)}">Analyser</button></td>
        </tr>`;
    }).join('') || `<tr><td colspan="8"><div class="loading-row">Aucun portefeuille ne correspond aux filtres.</div></td></tr>`;
    $('#portfolioTableFoot').innerHTML = `
      <span>${fmt.int(rows.length)} portefeuille${rows.length > 1 ? 's' : ''} affiché${rows.length > 1 ? 's' : ''}</span>
      <span>Résultat technique = primes − ultimes − frais (25 %)</span>`;
  }

  /* ------------------------------------------------------------------ */
  /* Evaluation page                                                     */
  /* ------------------------------------------------------------------ */

  async function loadEvaluation() {
    try {
      state.eval = await fetchJSON('/api/eval');
      renderEvaluation();
    } catch (error) {
      state.eval = { available: false, rows: [] };
      renderEvaluation();
      toast(`Évaluation indisponible : ${error.message}`, 'error');
    }
  }

  function renderEvaluation() {
    if (!state.eval) return;
    const data = state.eval;
    const summary = data.summary || {};
    const cards = $('#evalCards');
    if (cards) {
      if (!data.available) {
        cards.innerHTML = `<div class="eval-stat"><div class="eval-stat-label">Banc d'essai</div><div class="eval-stat-value">—</div><div class="eval-stat-sub">Aucun résultat disponible.</div></div>`;
      } else {
        const metrics = [
          { label: 'Conclusions correctes', value: `${summary.fully_correct ?? 0}/${summary.n_portfolios ?? 0}`, sub: 'et entièrement sourcées' },
          { label: 'Dimensions correctes', value: `${nf1.format(summary.mean_dimensions_correct ?? 0)}/3`, sub: 'année · développement · marché' },
          { label: 'Nombres sourcés', value: `${nf1.format((summary.mean_source_ratio ?? 0) * 100)} %`, sub: `${summary.unsourced_numbers ?? 0} nombre non sourcé` },
          { label: 'Itérations moyennes', value: nf1.format(summary.mean_iterations ?? 0), sub: `≈ ${formatElapsed(summary.mean_elapsed_seconds)} par portefeuille` },
        ];
        cards.innerHTML = metrics.map((metric) => `
          <div class="eval-stat">
            <div class="eval-stat-label">${escapeHtml(metric.label)}</div>
            <div class="eval-stat-value">${escapeHtml(metric.value)}</div>
            <div class="eval-stat-sub">${escapeHtml(metric.sub)}</div>
          </div>`).join('');
      }
    }
    const client = $('#evalClient');
    if (client) client.textContent = data.client || '—';
    const bannerTitle = $('#evalBannerTitle');
    if (bannerTitle) {
      bannerTitle.textContent = data.client === 'llm'
        ? 'Run de référence : modèle de langage via l’API configurée'
        : 'Run de référence : analyste déterministe (sans modèle de langage)';
    }
    if (cards && data.available && summary.n_scenarios) {
      cards.insertAdjacentHTML('beforeend', `
        <div class="eval-stat">
          <div class="eval-stat-label">Scénarios de questions</div>
          <div class="eval-stat-value">${escapeHtml(`${summary.scenarios_passed ?? 0}/${summary.n_scenarios}`)}</div>
          <div class="eval-stat-sub">routage, contrôles, verdicts</div>
        </div>`);
    }
    renderScenarios();
    const generated = $('#evalGenerated');
    if (generated) generated.textContent = data.generated_at ? `Généré le ${formatDate(data.generated_at)}` : '';
    renderEvalTable();
  }

  function renderEvalTable() {
    const body = $('#evalTableBody');
    if (!body) return;
    const data = state.eval;
    if (!data || !data.available || !data.rows?.length) {
      body.innerHTML = `<tr><td colspan="10"><div class="loading-row">Aucun résultat d'évaluation.</div></td></tr>`;
      return;
    }
    const rows = data.rows;
    body.innerHTML = rows.map((row, index) => {
      const open = state.evalOpen.has(index);
      const checks = row.checks || {};
      const market = MARKET_LABELS[row.market_position] || { label: row.market_position || '—', cls: 'pill-muted' };
      const late = row.late_development
        ? `<span class="mark no">${icon('x')}</span>`
        : `<span class="mark yes">${icon('check')}</span>`;
      const detail = open ? `
        <tr class="eval-detail">
          <td colspan="10">
            <div class="eval-detail-inner">
              <div>
                <h4>Conclusion de l'agent</h4>
                <p>${escapeHtml(row.final?.conclusion || '—')}</p>
                <div class="cause-list" style="margin-top:10px">
                  ${(row.final?.causes || []).map((cause) => `<div class="cause"><span class="cause-icon">${icon(categoryIcon(cause.category))}</span><div class="cause-body"><span class="cause-cat">${escapeHtml(CATEGORY_LABELS[cause.category] || cause.category || 'Cause')}</span><div class="cause-text">${escapeHtml(cause.description || '')}</div></div></div>`).join('')}
                </div>
              </div>
              <div>
                <h4>Contrôles mécaniques</h4>
                <div class="check-grid">
                  <span>${mark(checks.kpi_cited)} KPI cité</span>
                  <span>${mark(checks.top_year_cited)} année principale</span>
                  <span>${mark(checks.top_two_years_cited)} deux années</span>
                  <span>${mark(checks.development_direction_correct)} développement</span>
                  <span>${mark(checks.market_direction_correct)} marché</span>
                  <span>${mark(checks.verifier_sourced)} source</span>
                </div>
                <h4 style="margin-top:12px">Vérificateur</h4>
                <p>${Math.round((row.verification?.source_ratio || 0) * 100)} % des nombres sourcés · ${row.iterations} itérations · ${formatElapsed(row.elapsed_seconds)}</p>
              </div>
            </div>
          </td>
        </tr>` : '';
      return `
        <tr>
          <td class="insurer-cell">${escapeHtml(row.insurer)}</td>
          <td><span class="cell-badge">${escapeHtml(row.lob)}</span></td>
          <td class="num ${resultClass(row.technical_result)}">${fmt.amount(row.technical_result)}</td>
          <td class="num">${fmt.ratio(row.loss_ratio)}</td>
          <td class="num">${fmt.ratio(row.combined_ratio)}</td>
          <td>${late}</td>
          <td><span class="pill ${market.cls}">${escapeHtml(market.label)}</span></td>
          <td class="num">${row.top_year ?? '—'}</td>
          <td>${checks.dimensions_correct ?? 0}/${checks.dimensions_total ?? 3}</td>
          <td><button class="detail-toggle" data-eval-index="${index}" aria-expanded="${open}">${open ? '−' : '+'}</button></td>
        </tr>${detail}`;
    }).join('');
  }

  function renderScenarios() {
    const body = $('#scenarioTableBody');
    if (!body) return;
    const rows = state.eval?.scenarios || [];
    $('#scenarioCount').textContent = rows.length ? `${rows.filter((row) => row.passed).length}/${rows.length} réussis` : '';
    body.innerHTML = rows.length
      ? rows.map((row) => `
        <tr>
          <td><code>${escapeHtml(row.id)}</code></td>
          <td class="insurer-cell">${escapeHtml(row.insurer)} <span class="cell-badge">${escapeHtml(row.lob)}</span></td>
          <td>${escapeHtml(row.question)}</td>
          <td class="tools-cell">${(row.tools || []).map((tool) => `<span class="cell-badge">${escapeHtml(tool)}</span>`).join(' ')}</td>
          <td>${mark(row.checks?.routed)}</td>
          <td>${mark(row.checks?.verdicts)}</td>
          <td>${mark(row.checks?.sourced)}</td>
        </tr>`).join('')
      : `<tr><td colspan="7"><div class="loading-row">Aucun scénario évalué.</div></td></tr>`;
  }

  function renderMethodRegistry() {
    const list = $('#methodRegistry');
    const methods = state.meta?.methods || [];
    if (!list || !methods.length) return;
    list.innerHTML = methods.map((spec) => `<li><code>${escapeHtml(spec.name)}</code> ${escapeHtml(spec.label)}${spec.builtin ? '' : ' <span class="pill pill-blue">plugin</span>'}</li>`).join('');
  }

  function mark(value) {
    return value
      ? `<span class="mark yes">${icon('check')}</span>`
      : `<span class="mark no">${icon('x')}</span>`;
  }

  /* ------------------------------------------------------------------ */
  /* Events                                                              */
  /* ------------------------------------------------------------------ */

  function bindEvents() {
    document.addEventListener('click', (event) => {
      const suggestion = event.target.closest('[data-suggestion]');
      if (suggestion) {
        $('#chatQuestion').value = suggestion.dataset.suggestion;
        $('#chatQuestion').focus();
        return;
      }
      const chatEvidence = event.target.closest('[data-chat-evidence]');
      if (chatEvidence) {
        const details = document.getElementById(`chat-work-${chatEvidence.dataset.turnIndex}`);
        if (details) {
          details.open = true;
          details.scrollIntoView({ behavior: 'smooth', block: 'center' });
        }
        return;
      }
      const nav = event.target.closest('[data-view-link]');
      if (nav) {
        event.preventDefault();
        setView(nav.dataset.viewLink);
        return;
      }
      const quick = event.target.closest('[data-quick]');
      if (quick) {
        const [insurer, lob] = quick.dataset.quick.split('|');
        const row = findCatalogRow(insurer, lob);
        if (row) {
          selectPortfolio(row, { scroll: true });
        } else {
          toast('Portefeuille introuvable dans le catalogue.', 'error');
        }
        return;
      }
      const evidence = event.target.closest('[data-evidence]');
      if (evidence) {
        setActiveTab('preuves');
        setTimeout(() => {
          const target = document.getElementById(`evidence-${evidence.dataset.evidence}`);
          if (target) target.scrollIntoView({ behavior: 'smooth', block: 'center' });
        }, 80);
      }
    });

    $('#portfolioList')?.addEventListener('click', (event) => {
      const item = event.target.closest('.portfolio-item');
      if (!item) return;
      const row = findCatalogRow(item.dataset.insurer, item.dataset.lob);
      if (row) selectPortfolio(row, { scroll: false });
    });

    $('#portfolioSearch')?.addEventListener('input', (event) => {
      state.filters.search = event.target.value;
      renderPortfolioList();
    });
    $('#lobFilter')?.addEventListener('change', (event) => {
      state.filters.lob = event.target.value;
      renderPortfolioList();
    });
    $('#negativeOnly')?.addEventListener('change', (event) => {
      state.filters.negative = event.target.checked;
      renderPortfolioList();
    });
    $('#minPremium')?.addEventListener('input', (event) => {
      const value = Number(event.target.value);
      state.filters.minPremium = value;
      $('#minPremiumLabel').textContent = value ? fmt.usdK(value) : '0 $';
      renderPortfolioList();
    });
    $('#heroPick')?.addEventListener('click', () => {
      $('#workspace').scrollIntoView({ behavior: 'smooth', block: 'start' });
      $('#portfolioSearch')?.focus();
    });
    $('#openCatalog')?.addEventListener('click', () => setView('portfolios'));

    $('#catalogSearch')?.addEventListener('input', (event) => {
      state.catalogView.search = event.target.value;
      renderPortfolioTable();
    });
    $('#catalogLob')?.addEventListener('change', (event) => {
      state.catalogView.lob = event.target.value;
      renderPortfolioTable();
    });
    $('#catalogNegative')?.addEventListener('change', (event) => {
      state.catalogView.negative = event.target.checked;
      renderPortfolioTable();
    });
    $('#refreshCatalog')?.addEventListener('click', async () => {
      await loadMeta();
      await loadCatalog(true);
      toast('Catalogue rechargé.');
    });
    $('#portfolioTableBody')?.addEventListener('click', (event) => {
      const button = event.target.closest('[data-analyze]');
      if (!button) return;
      const [insurer, lob] = button.dataset.analyze.split('|');
      const row = findCatalogRow(insurer, lob);
      if (row) {
        selectPortfolio(row, { scroll: false });
        setView('investigation');
        setTimeout(() => $('#workspace').scrollIntoView({ behavior: 'smooth', block: 'start' }), 100);
      }
    });

    $('#evalTableBody')?.addEventListener('click', (event) => {
      const button = event.target.closest('[data-eval-index]');
      if (!button) return;
      const index = Number(button.dataset.evalIndex);
      if (state.evalOpen.has(index)) state.evalOpen.delete(index);
      else state.evalOpen.add(index);
      renderEvalTable();
    });

    $$('.tab').forEach((tab) => {
      tab.addEventListener('click', () => setActiveTab(tab.dataset.tab));
    });

    $('#chatForm')?.addEventListener('submit', (event) => {
      event.preventDefault();
      runInvestigation();
    });
    $('#chatQuestion')?.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' && !event.shiftKey) {
        event.preventDefault();
        $('#chatForm').requestSubmit();
      }
    });

    $('#newRunBtn')?.addEventListener('click', () => {
      if (state.job && ['queued', 'running'].includes(state.job.status)) return;
      state.job = null;
      state.turns = [];
      state.evidence = [];
      stopPolling();
      state.activeTab = 'trace';
      renderRun();
      $('#chatQuestion')?.focus();
    });

    $$('.mode-btn').forEach((button) => {
      button.addEventListener('click', () => setMode(button.dataset.mode));
    });

    // The expense ratio is an assumption: changing it re-reads (or computes
    // once) the matching stored run for the dashboard.
    let expenseTimer = null;
    document.addEventListener('input', (event) => {
      if (event.target?.id !== 'expenseRatio') return;
      clearTimeout(expenseTimer);
      expenseTimer = setTimeout(() => { if (state.mode === 'dashboard') announceSelection(); }, 400);
    });

    document.addEventListener('agent:ask', (event) => {
      if (!state.selection) return;
      setMode('agent');
      const field = $('#chatQuestion');
      if (field) {
        field.value = event.detail?.question || '';
        field.focus();
      }
      $('#runCard')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });

    window.addEventListener('hashchange', () => setView(viewFromHash(), false));
  }

  async function init() {
    bindEvents();
    setView(viewFromHash(), false);
    setApiStatus(false);
    await Promise.allSettled([loadMeta(), loadCatalog(), loadEvaluation()]);
    if (!state.catalog.length) await loadCatalog(true);
    applyDeepLink();
    scheduleMetaPoll();
  }

  document.addEventListener('DOMContentLoaded', init);
})();
