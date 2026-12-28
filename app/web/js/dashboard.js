/* TEJAS - Solar Intelligence command-center dashboard */
(function () {
  const D = window.TEJAS || {};
  const $ = (id) => document.getElementById(id);
  const fmtInt = new Intl.NumberFormat('en', { maximumFractionDigits: 0 });
  const classColor = { A: '#aaa79c', B: '#aaa79c', C: '#b28a4a', M: '#a8614b', X: '#10100f' };

  function getFlareDescription(cls) {
    if (!cls || cls === '—') return 'No Flare';
    const letter = cls.charAt(0).toUpperCase();
    switch (letter) {
      case 'A': return 'Very Weak Flare';
      case 'B': return 'Weak Flare';
      case 'C': return 'Moderate Flare';
      case 'M': return 'Strong Flare';
      case 'X': return 'Extreme Flare';
      default: return 'Solar Flare';
    }
  }

  function goesClassToFlux(cls) {
    if (!cls) return 1e-6;
    const letter = cls.charAt(0).toUpperCase();
    const num = parseFloat(cls.slice(1)) || 1.0;
    let base = 1e-8;
    if (letter === 'A') base = 1e-8;
    else if (letter === 'B') base = 1e-7;
    else if (letter === 'C') base = 1e-6;
    else if (letter === 'M') base = 1e-5;
    else if (letter === 'X') base = 1e-4;
    return base * num;
  }

  // Real Carrington solar rotation longitude from UTC epoch ms (synodic period 27.2753 d).
  function carringtonLongitude(ms) {
    if (!Number.isFinite(ms)) return '—';
    const jd = ms / 86400000 + 2440587.5;
    const frac = ((((jd - 2451545.0) / 27.2753) % 1) + 1) % 1;
    return `${(frac * 360).toFixed(1)}°`;
  }

  function provenanceLabel(conf) {
    if (conf === 'NOAA GOES LIVE') return 'NOAA SWPC · GOES 1–8Å (Live)';
    if (conf === 'DUAL-CONFIRMED') return 'Aditya-L1 · SoLEXS + HEL1OS (Dual-Confirmed)';
    if (conf === 'HARD-ONLY') return 'Aditya-L1 · HEL1OS (Hard X-ray)';
    return 'Aditya-L1 · SoLEXS (Soft X-ray)';
  }

  function formatSigned(val, digits = 3) {
    if (val == null || Number.isNaN(val)) return '—';
    return `${val >= 0 ? '+' : ''}${Number(val).toFixed(digits)}`;
  }

  const chartRegistry = new Map();

  const icon = {
    flare: '<svg viewBox="0 0 24 24"><path d="M12 3c3 3 5 5.4 5 9a5 5 0 0 1-10 0c0-2.4 1.6-4.2 3.2-5.7-.2 2.5.9 4 2.2 5.1.8-1.2 1.2-2.3 1-4.1"></path></svg>',
    link: '<svg viewBox="0 0 24 24"><path d="M10 13a5 5 0 0 0 7.1 0l2-2a5 5 0 0 0-7.1-7.1l-1.2 1.2"></path><path d="M14 11a5 5 0 0 0-7.1 0l-2 2a5 5 0 0 0 7.1 7.1l1.2-1.2"></path></svg>',
    clock: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"></circle><path d="M12 7v5l3 2"></path></svg>',
    target: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="8"></circle><circle cx="12" cy="12" r="3"></circle><path d="M12 2v4M12 18v4M2 12h4M18 12h4"></path></svg>',
    trend: '<svg viewBox="0 0 24 24"><path d="M4 17l5-6 4 3 7-9"></path><path d="M15 5h5v5"></path></svg>',
    shield: '<svg viewBox="0 0 24 24"><path d="M12 3l7 3v5c0 4.5-2.8 8.1-7 10-4.2-1.9-7-5.5-7-10V6l7-3z"></path><path d="M9 12l2 2 4-5"></path></svg>'
  };

  function safe(value, fallback = '—') {
    return value == null || Number.isNaN(value) ? fallback : value;
  }

  function pct(value, digits = 0) {
    return value == null || Number.isNaN(value) ? '—' : `${(value * 100).toFixed(digits)}%`;
  }

  function shortDate(iso) {
    if (!iso) return '—';
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return '—';
    return `${d.toISOString().slice(0, 10)} · ${d.toISOString().slice(11, 16)} UTC`;
  }

  function shortClock(iso) {
    if (!iso) return '--:--';
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return '--:--';
    return `${d.toISOString().slice(11, 16)} UTC`;
  }

  function positive(v) {
    return v && Number.isFinite(v) && v > 0 ? v : null;
  }

  // Primary data sources (leak-free ensemble is the headline forecast model).
  const meta = D.meta || {};
  const k = D.kpis || {};
  const fusion = D.fusion || {};
  const fc = D.forecast || {};
  const ens = D.ensemble || {};
  const valNorm = D.validation || {};
  const ftrack = ens.track || { t: [], p: [] };
  const fcurve = (ftrack.t || []).map((t, i) => [Date.parse(t), ftrack.p[i]]);
  const horizonMin = ens.horizon || fc.primaryHorizon || 30;

  // Dynamic calibrated operating thresholds from ensemble operating points.
  const ops = ens.operatingPoints || {};
  const recallThr = (ops.recall_max && ops.recall_max.threshold != null)
    ? ops.recall_max.threshold
    : (ens.recallThreshold != null ? ens.recallThreshold : 0.02);
  const lowFarThr = ens.lowFarThreshold != null
    ? ens.lowFarThreshold
    : ((ops.low_far_1_per_day && ops.low_far_1_per_day.threshold != null)
      ? ops.low_far_1_per_day.threshold
      : Math.max(recallThr * 3, 0.08));
  const highThr = Math.min(0.95, Math.max(lowFarThr * 2.5, lowFarThr + 0.05));
  const fcThreshold = lowFarThr;

  const wf = fc.walkForward || {};
  const flares = (D.flares || []).slice().sort((a, b) => Date.parse(a.t) - Date.parse(b.t));
  const latest = flares[flares.length - 1] || {};
  const headlineAuc = ens.auc != null
    ? ens.auc
    : (fc.skillCurve && fc.skillCurve.length ? fc.skillCurve[0].auc : null);
  const headlinePrAuc = ens.prAuc != null ? ens.prAuc : null;
  const headlineBss = ens.bss != null ? ens.bss : null;
  const medianLead = ens.leadMedian != null
    ? ens.leadMedian
    : (fc.leadMedian != null ? fc.leadMedian : null);
  const freshLead = ens.freshOnsetLeadMedian != null
    ? ens.freshOnsetLeadMedian
    : (fc.freshOnsetLeadMedian != null ? fc.freshOnsetLeadMedian : null);
  const neupertLead = fusion.neupertLeadMedianS != null ? fusion.neupertLeadMedianS / 60 : null;

  function updateSolarStatus(prob) {
    const pr = prob != null && Number.isFinite(prob) ? prob : 0;
    const prPct = pr >= 0.01 ? `${(pr * 100).toFixed(pr < 0.1 ? 1 : 0)}%` : '<1%';
    const forecastVal = $('forecastProbVal');
    if (forecastVal) forecastVal.textContent = prob != null ? prPct : '--%';

    const badge = $('riskLevelBadge');
    if (badge) {
      badge.className = 'status-badge';
      if (pr < recallThr) {
        badge.textContent = 'LOW';
        badge.classList.add('badge-green');
      } else if (pr < lowFarThr) {
        badge.textContent = 'ELEVATED';
        badge.classList.add('badge-yellow');
      } else if (pr < highThr) {
        badge.textContent = 'HIGH';
        badge.classList.add('badge-orange');
      } else {
        badge.textContent = 'CRITICAL';
        badge.classList.add('badge-red');
      }
    }

    const sysBadge = $('systemStatusBadge');
    if (sysBadge) {
      sysBadge.className = 'status-badge';
      if (pr >= highThr) {
        sysBadge.textContent = 'SYSTEM: ALERT';
        sysBadge.classList.add('badge-red');
      } else if (pr >= lowFarThr) {
        sysBadge.textContent = 'SYSTEM: WATCH';
        sysBadge.classList.add('badge-orange');
      } else {
        sysBadge.textContent = 'SYSTEM: NOMINAL';
        sysBadge.classList.add('badge-green');
      }
    }
  }

  // Meta and headline copy.
  if ($('dateRange')) $('dateRange').textContent = `${safe(meta.dateStart)} → ${safe(meta.dateEnd)} · ${safe(meta.nDays, 0)} days`;
  if ($('coverageText')) $('coverageText').textContent = `${safe(meta.nDays, 0)} observing days · ${fmtInt.format(k.nFlares || 0)} flares catalogued`;
  if ($('coverageMini')) $('coverageMini').textContent = `${safe(meta.dateStart)} — ${safe(meta.dateEnd)}`;
  if ($('footerMeta')) $('footerMeta').textContent = `SoLEXS · HEL1OS · GOES · ${safe(meta.nDays, 0)} days`;
  if ($('calR')) $('calR').textContent = D.calib && D.calib.r != null ? D.calib.r.toFixed(3) : '—';
  if ($('calAlignedN')) {
    const nCal = D.calib && D.calib.n ? fmtInt.format(D.calib.n) : '—';
    $('calAlignedN').textContent = `${nCal} flares matched`;
  }
  if ($('forecastHorizonLabel')) $('forecastHorizonLabel').textContent = `Forecast (${horizonMin}m)`;
  if ($('latestClass')) $('latestClass').textContent = latest.cls || '—';
  if ($('latestFlareDesc')) $('latestFlareDesc').textContent = getFlareDescription(latest.cls);
  if ($('outlookAuc')) $('outlookAuc').textContent = headlineAuc != null ? `${headlineAuc.toFixed(3)} AUC` : '— AUC';
  if ($('outlookLead')) $('outlookLead').textContent = medianLead != null ? `${medianLead.toFixed(1)} min` : '— min';
  if ($('statusText')) $('statusText').textContent = `${fmtInt.format(k.nFlares || 0)} validated detections`;
  if ($('feedCount')) $('feedCount').textContent = fmtInt.format(flares.length);

  // Set initial Carrington longitude and AR on the 3D view card from the latest flare.
  if (latest.t && $('solarRotationVal')) {
    $('solarRotationVal').textContent = carringtonLongitude(Date.parse(latest.t));
  }
  if ($('activeRegionVal')) {
    $('activeRegionVal').textContent = latest.ar || 'Unassigned';
  }

  const initialProb = fcurve.length ? fcurve[fcurve.length - 1][1] : null;
  updateSolarStatus(initialProb);

  // KPI cards (100% leak-free, honest metrics).
  const neupDetail = fusion.neupertFracPositive != null
    ? ` (${Math.round(fusion.neupertFracPositive * 100)}% HXR<SXR)`
    : '';
  const agreeLabel = k.agreementIsOos ? 'Class match (test)' : 'Class match';
  const kpis = [
    { value: fmtInt.format(k.nFlares || 0), label: 'Flares found', accent: '#10100f', soft: 'rgba(16,16,15,.055)', icon: icon.flare },
    { value: fmtInt.format(fusion.nDualConfirmed || 0), label: 'Confirmed (2 sensors)', accent: '#a8614b', soft: 'rgba(168,97,75,.12)', icon: icon.link, title: fusion.dualRateMutual != null ? `${(fusion.dualRateMutual * 100).toFixed(1)}% of ${fmtInt.format(fusion.nSoftCovered || 0)} flares covered by both sensors` : 'Confirmed in both soft and hard X-rays' },
    { value: neupertLead != null ? `${neupertLead.toFixed(1)}m` : '—', label: 'Hard-X-ray head start', accent: '#7f907b', soft: 'rgba(127,144,123,.13)', icon: icon.clock, title: fusion.neupertPValue != null ? `All ${fusion.neupertN} matched flares (median hard-to-soft lead${neupDetail})` : 'Typical time hard X-rays peak before soft X-rays' },
    { value: headlineAuc != null ? headlineAuc.toFixed(3) : '—', label: `${horizonMin}m forecast score`, accent: '#b28a4a', soft: 'rgba(178,138,74,.14)', icon: icon.trend, title: `Held-out test set${headlinePrAuc != null ? ` · PR-AUC ${headlinePrAuc.toFixed(3)}` : ''}${headlineBss != null ? ` · BSS ${formatSigned(headlineBss, 3)}` : ''}` },
    { value: pct(k.agreement, 1), label: agreeLabel, accent: '#626e59', soft: 'rgba(98,110,89,.13)', icon: icon.target },
    { value: k.xRecovered ? `${k.xRecovered[0]}/${k.xRecovered[1]}` : '—', label: 'X-flares caught', accent: '#10100f', soft: 'rgba(16,16,15,.06)', icon: icon.shield },
  ];
  $('kpiGrid').innerHTML = kpis.map(item => `
    <article class="kpi glass-surface reveal" style="--accent:${item.accent};--accent-soft:${item.soft}"${item.title ? ` title="${item.title}"` : ''}>
      <span class="kpi-icon">${item.icon}</span>
      <div class="v">${item.value}</div>
      <div class="l">${item.label}</div>
    </article>`).join('');

  // Out-of-sample per-class calibration summary pills.
  const calibSumEl = $('calibSummary');
  if (calibSumEl) {
    const pcr = valNorm.perClassRecall || null;
    if (pcr) {
      const pills = ['B', 'C', 'M', 'X']
        .filter(c => pcr[c] != null)
        .map(c => {
          const entry = pcr[c];
          const val = typeof entry === 'number'
            ? entry
            : (entry && entry.recall != null ? entry.recall
              : (Array.isArray(entry) && entry[1] ? entry[0] / entry[1] : null));
          return val != null
            ? `<span class="calib-pill"><b>${c}</b> ${pct(val, 1)}</span>`
            : '';
        }).join('');
      const tag = valNorm.agreementIsOos
        ? `OOS${valNorm.splitTime ? ` since ${valNorm.splitTime}` : ''}`
        : 'All aligned';
      calibSumEl.innerHTML = pills
        ? `<span class="calib-tag">${tag}:</span>${pills}`
        : '';
    } else if (valNorm.agreement != null) {
      const tag = valNorm.agreementIsOos ? 'OOS class agreement' : 'Class agreement';
      calibSumEl.innerHTML = `<span class="calib-tag">${tag}:</span><span class="calib-pill"><b>All</b> ${pct(valNorm.agreement, 1)}</span>`;
    }
  }

  // Forecast stats strip (plain-English summary).
  const fcStats = [
    [headlineAuc != null ? headlineAuc.toFixed(3) : '—', 'ROC-AUC', `Ranking score (${horizonMin}m)`],
    [headlinePrAuc != null ? headlinePrAuc.toFixed(3) : '—', 'PR-AUC', 'Rare flare precision'],
    [headlineBss != null ? formatSigned(headlineBss, 3) : (wf.ROC_AUC_mean != null ? wf.ROC_AUC_mean.toFixed(2) : '—'), headlineBss != null ? 'BSS' : 'CV AUC', headlineBss != null ? 'vs. simple average' : 'Across time'],
    [ens.eventRecall != null ? pct(ens.eventRecall) : (fc.eventRecall != null ? pct(fc.eventRecall) : '—'), 'M+ caught', freshLead != null ? `${freshLead.toFixed(1)}m fresh warning` : (medianLead != null ? `${medianLead.toFixed(1)}m warning` : 'Event recall')],
  ];
  $('fcStats').innerHTML = fcStats.map(([v, l, d]) => `<div class="valcell"><div class="v">${v}</div><div class="l">${l}</div><div class="valcell-desc">${d}</div></div>`).join('');

  // Navigation active state / Scroll tracking.
  const navItems = document.querySelectorAll('.nav-item');

  function navigateToSection(targetId) {
    const targetElement = document.querySelector(targetId);
    if (!targetElement) return;

    if (targetId === '#forecasting') {
      const fdContainer = $('forecastDropdown');
      const fdBtn = $('forecastDropdownBtn');
      if (fdContainer && fdBtn && !fdContainer.classList.contains('is-open')) {
        fdBtn.click();
      }
    }

    targetElement.scrollIntoView({ behavior: 'smooth' });

    if (history.pushState) {
      history.pushState(null, null, targetId);
    } else {
      window.location.hash = targetId;
    }

    resizeCharts(100);
    resizeCharts(300);
  }

  navItems.forEach(item => item.addEventListener('click', (e) => {
    e.preventDefault();
    navigateToSection(item.getAttribute('href'));
  }));

  document.querySelectorAll('a[href^="#"]').forEach(link => {
    if (link.classList.contains('nav-item')) return;
    link.addEventListener('click', (e) => {
      const href = link.getAttribute('href');
      if (['#overview', '#observations', '#forecasting', '#models'].includes(href)) {
        e.preventDefault();
        navigateToSection(href);
      }
    });
  });

  const observer = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        const id = entry.target.getAttribute('id');
        const activeNav = document.querySelector(`.nav-item[href="#${id}"]`);
        if (activeNav) {
          navItems.forEach(n => n.classList.remove('active'));
          activeNav.classList.add('active');
        }
      }
    });
  }, { root: null, rootMargin: '-20% 0px -60% 0px', threshold: 0 });

  ['overview', 'observations', 'forecasting', 'models', 'climate'].forEach(id => {
    const el = document.getElementById(id);
    if (el) observer.observe(el);
  });

  const revealObserver = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        entry.target.classList.add('active-reveal');
        revealObserver.unobserve(entry.target);
      }
    });
  }, { root: null, rootMargin: '0px 0px -8% 0px', threshold: 0.05 });

  document.querySelectorAll('.reveal').forEach(el => revealObserver.observe(el));

  const initialHash = window.location.hash;
  if (initialHash && ['#overview', '#observations', '#forecasting', '#models'].includes(initialHash)) {
    window.setTimeout(() => navigateToSection(initialHash), 400);
  }

  // ECharts theme helpers.
  const lightAxis = {
    axisLine: { lineStyle: { color: 'rgba(21,21,20,.22)' } },
    axisTick: { lineStyle: { color: 'rgba(21,21,20,.18)' } },
    axisLabel: { color: '#858781', fontSize: 10, fontWeight: 600 },
    splitLine: { lineStyle: { color: 'rgba(21,21,20,.075)' } }
  };
  const darkAxis = {
    axisLine: { lineStyle: { color: 'rgba(247,244,234,.20)' } },
    axisTick: { lineStyle: { color: 'rgba(247,244,234,.18)' } },
    axisLabel: { color: 'rgba(247,244,234,.50)', fontSize: 10, fontWeight: 600 },
    splitLine: { lineStyle: { color: 'rgba(247,244,234,.075)' } }
  };
  const lightTooltip = {
    backgroundColor: 'rgba(255,255,252,.92)', borderColor: 'rgba(21,21,20,.12)', borderWidth: 1,
    textStyle: { color: '#151514', fontSize: 12 }, extraCssText: 'box-shadow:0 18px 38px rgba(30,30,26,.14);border-radius:14px;backdrop-filter:blur(18px);'
  };
  const darkTooltip = {
    backgroundColor: 'rgba(247,244,234,.94)', borderColor: 'rgba(255,255,255,.16)', borderWidth: 1,
    textStyle: { color: '#151514', fontSize: 12 }, extraCssText: 'box-shadow:0 22px 42px rgba(0,0,0,.24);border-radius:14px;'
  };

  function registerChart(id, chart) {
    chartRegistry.set(id, chart);
    return chart;
  }

  function resizeCharts(delay = 0) {
    window.setTimeout(() => chartRegistry.forEach(chart => chart.resize()), delay);
  }

  // Primary X-ray timeline + ensemble risk chart.
  const light = D.light || { t: [], counts: [], hard: [], xrsb: [] };
  const hasHard = light.hard && light.hard.some(v => v != null && v > 0);
  const lightChart = registerChart('chartLight', echarts.init($('chartLight'), null, { renderer: 'canvas' }));
  lightChart.setOption({
    backgroundColor: 'transparent', animationDuration: 1100, animationEasing: 'cubicOut',
    color: ['#f7f4ea', '#c98265', '#a8b49c', '#b28a4a'],
    grid: { left: 54, right: 54, top: 42, bottom: 34 },
    legend: { top: 0, right: 0, itemWidth: 18, itemHeight: 8, textStyle: { color: 'rgba(247,244,234,.72)', fontSize: 11, fontWeight: 600 } },
    tooltip: { trigger: 'axis', ...darkTooltip },
    xAxis: { type: 'time', ...darkAxis },
    yAxis: [
      { type: 'log', name: 'counts/s', nameTextStyle: { color: 'rgba(247,244,234,.55)', fontSize: 10, fontWeight: 700 }, ...darkAxis },
      {
        type: 'log', name: 'GOES W/m²', position: 'right',
        nameTextStyle: { color: 'rgba(247,244,234,.55)', fontSize: 10, fontWeight: 700 },
        ...darkAxis,
        axisLabel: { ...darkAxis.axisLabel, formatter: (v) => (v > 0 ? v.toExponential(0) : '') },
        splitLine: { show: false }
      },
      { type: 'value', min: 0, max: 1, position: 'right', offset: 0, show: false }
    ],
    series: [
      {
        name: 'SoLEXS soft', type: 'line', showSymbol: false, sampling: 'lttb', smooth: .18,
        data: light.t.map((t, i) => [t, positive(light.counts[i])]),
        itemStyle: { color: '#f7f4ea' },
        lineStyle: { color: '#f7f4ea', width: 1.65 }, areaStyle: { color: 'rgba(247,244,234,.10)' },
        markLine: { silent: true, symbol: 'none', label: { show: false }, lineStyle: { color: 'rgba(247,244,234,.72)', width: 1.4 }, data: [] }
      },
      {
        name: 'HEL1OS hard', type: 'line', showSymbol: false, sampling: 'lttb', smooth: .12,
        data: hasHard ? light.t.map((t, i) => [t, positive(light.hard[i])]) : [],
        itemStyle: { color: '#c98265' },
        lineStyle: { color: '#c98265', width: 1.35 }, areaStyle: { color: 'rgba(201,130,101,.09)' }
      },
      {
        name: 'GOES 1–8Å', type: 'line', yAxisIndex: 1, showSymbol: false, sampling: 'lttb', smooth: .2,
        data: light.t.map((t, i) => [t, positive(light.xrsb[i])]),
        itemStyle: { color: '#a8b49c' },
        lineStyle: { color: '#a8b49c', width: 1.35 }
      },
      {
        name: 'Forecast risk', type: 'line', yAxisIndex: 2, showSymbol: false, sampling: 'lttb', smooth: .15,
        data: fcurve.map(([ms, p]) => [new Date(ms).toISOString(), p]),
        itemStyle: { color: '#b28a4a' },
        lineStyle: { color: '#b28a4a', width: 1.2, opacity: .9 }, areaStyle: { color: 'rgba(178,138,74,.10)' },
        markLine: fcThreshold != null ? {
          silent: true, symbol: 'none',
          lineStyle: { color: 'rgba(178,138,74,.55)', width: 1, type: 'dashed' },
          label: { formatter: `alert (${(fcThreshold * 100).toFixed(1)}%)`, color: 'rgba(178,138,74,.85)', fontSize: 9 },
          data: [{ yAxis: fcThreshold }]
        } : { data: [] }
      }
    ]
  });

  // Class distribution bar chart.
  const letters = ['A', 'B', 'C', 'M', 'X'];
  const distChart = registerChart('chartDist', echarts.init($('chartDist')));
  const distCardEl = distChart.getDom().closest('.chart-card');

  function renderDistChart(counts) {
    const total = letters.reduce((s, l) => s + (counts[l] || 0), 0);
    distChart.setOption({
      backgroundColor: 'transparent', animationDuration: 900, animationEasing: 'cubicOut',
      grid: { left: 48, right: 24, top: 40, bottom: 38 },
      tooltip: {
        trigger: 'axis', ...lightTooltip,
        formatter: function (params) {
          const p = params[0];
          const val = p.value;
          const pctVal = total > 0 ? ((val / total) * 100).toFixed(1) : '0.0';
          return `Class ${p.name} · ${fmtInt.format(val)} flares (${pctVal}%)`;
        }
      },
      xAxis: { type: 'category', data: letters, ...lightAxis },
      yAxis: { type: 'value', ...lightAxis },
      series: [{
        type: 'bar', barWidth: '50%', barMinHeight: 4,
        label: {
          show: true, position: 'top', fontSize: 10, fontWeight: 700, color: '#555',
          formatter: function (p) { return fmtInt.format(p.value); }
        },
        data: letters.map(l => ({
          value: counts[l] || 0,
          itemStyle: { color: classColor[l] || '#aaa79c', borderRadius: [12, 12, 0, 0] }
        }))
      }]
    });
  }

  const initialDistCounts = {};
  letters.forEach(l => { initialDistCounts[l] = (D.dist && D.dist[l]) || 0; });
  renderDistChart(initialDistCounts);

  function updateDistFromFlares(startMs, endMs) {
    const counts = { A: 0, B: 0, C: 0, M: 0, X: 0 };
    flares.forEach(fl => {
      const ms = Date.parse(fl.t);
      if (ms >= startMs && ms <= endMs) {
        const letter = fl.letter || (fl.cls ? fl.cls.charAt(0).toUpperCase() : null);
        if (letter && counts[letter] !== undefined) counts[letter]++;
      }
    });
    if (distCardEl) {
      distCardEl.classList.add('card-loading');
      setTimeout(() => distCardEl.classList.remove('card-loading'), 600);
    }
    renderDistChart(counts);
  }

  // SoLEXS -> GOES calibration scatter & fit line (supports linear and nonlinear knots/poly).
  const calibChart = registerChart('chartCalib', echarts.init($('chartCalib')));
  const scatter = D.scatter || [];
  const xs = scatter.map(p => p[0]).filter(v => v > 0);
  const line = [];
  if (xs.length && D.calib) {
    const xmin = Math.min(...xs), xmax = Math.max(...xs);
    const cal = D.calib;
    if (cal.knots_x && cal.knots_y && cal.knots_x.length >= 2) {
      for (let i = 0; i <= 48; i++) {
        const lx = Math.log10(xmin) + (Math.log10(xmax) - Math.log10(xmin)) * (i / 48);
        let ly = cal.knots_y[cal.knots_y.length - 1];
        if (lx <= cal.knots_x[0]) ly = cal.knots_y[0];
        else {
          for (let j = 0; j < cal.knots_x.length - 1; j++) {
            if (lx >= cal.knots_x[j] && lx <= cal.knots_x[j + 1]) {
              const t = (lx - cal.knots_x[j]) / Math.max(1e-9, cal.knots_x[j + 1] - cal.knots_x[j]);
              ly = cal.knots_y[j] + t * (cal.knots_y[j + 1] - cal.knots_y[j]);
              break;
            }
          }
        }
        line.push([Math.pow(10, lx), Math.pow(10, ly)]);
      }
    } else if (cal.poly_coeffs && cal.poly_coeffs.length) {
      for (let i = 0; i <= 48; i++) {
        const x = xmin * Math.pow(xmax / xmin, i / 48);
        const lx = Math.log10(x);
        const ly = cal.poly_coeffs.reduce((acc, c) => acc * lx + c, 0);
        line.push([x, Math.pow(10, ly)]);
      }
    } else if (cal.hinge_log10_counts != null && cal.high_slope != null && cal.slope != null && cal.intercept != null) {
      const h = cal.hinge_log10_counts;
      for (let i = 0; i <= 48; i++) {
        const x = xmin * Math.pow(xmax / xmin, i / 48);
        const lx = Math.log10(x);
        const ly = lx <= h
          ? cal.intercept + cal.slope * lx
          : (cal.intercept + cal.slope * h) + cal.high_slope * (lx - h);
        line.push([x, Math.pow(10, ly)]);
      }
    } else if (cal.slope != null && cal.intercept != null) {
      for (let i = 0; i <= 48; i++) {
        const x = xmin * Math.pow(xmax / xmin, i / 48);
        line.push([x, Math.pow(10, cal.intercept + cal.slope * Math.log10(x))]);
      }
    }
  }
  calibChart.setOption({
    backgroundColor: 'transparent', animationDuration: 950, animationEasing: 'cubicOut',
    color: [classColor['B'], classColor['C'], classColor['M'], classColor['X'], '#10100f'],
    grid: { left: 66, right: 24, top: 38, bottom: 52 }, tooltip: { trigger: 'item', ...lightTooltip },
    legend: {
      top: 4, right: 10, itemWidth: 10, itemHeight: 10,
      textStyle: { color: '#6b6d68', fontSize: 9.5, fontWeight: 600 },
      data: ['A/B class', 'C class', 'M class', 'X class']
    },
    xAxis: { type: 'log', name: 'SoLEXS counts/s (log)', nameLocation: 'middle', nameGap: 30, nameTextStyle: { color: '#6b6d68', fontSize: 9.5, fontWeight: 700 }, ...lightAxis },
    yAxis: {
      type: 'log', name: 'GOES flux W/m² (log)', nameLocation: 'middle', nameGap: 46,
      nameTextStyle: { color: '#6b6d68', fontSize: 9.5, fontWeight: 700 },
      ...lightAxis,
      axisLabel: { ...lightAxis.axisLabel, formatter: (v) => (v > 0 ? v.toExponential(0) : '') }
    },
    series: [
      { name: 'A/B class', type: 'scatter', symbolSize: 6, itemStyle: { color: classColor['B'], opacity: .75 }, data: scatter.filter(p => p[2] === 'A' || p[2] === 'B').map(p => [p[0], p[1]]) },
      { name: 'C class', type: 'scatter', symbolSize: 6, itemStyle: { color: classColor['C'], opacity: .75 }, data: scatter.filter(p => p[2] === 'C').map(p => [p[0], p[1]]) },
      { name: 'M class', type: 'scatter', symbolSize: 6, itemStyle: { color: classColor['M'], opacity: .75 }, data: scatter.filter(p => p[2] === 'M').map(p => [p[0], p[1]]) },
      { name: 'X class', type: 'scatter', symbolSize: 6, itemStyle: { color: classColor['X'], opacity: .82 }, data: scatter.filter(p => p[2] === 'X').map(p => [p[0], p[1]]) },
      { name: 'Fit curve', type: 'line', showSymbol: false, data: line, itemStyle: { color: '#10100f' }, lineStyle: { color: '#10100f', width: 2, type: 'dashed' } }
    ]
  });

  // Forecast skill by horizon chart.
  const forecastChart = registerChart('chartForecast', echarts.init($('chartForecast')));
  const sc = fc.skillCurve || [];
  forecastChart.setOption({
    backgroundColor: 'transparent', animationDuration: 1000, animationEasing: 'cubicOut',
    grid: { left: 48, right: 28, top: 40, bottom: 38 },
    tooltip: {
      trigger: 'axis', ...lightTooltip,
      formatter: function (params) {
        let tip = `<b>${params[0].name}</b><br/>`;
        params.forEach(p => {
          const dot = `<span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${p.color};margin-right:6px;"></span>`;
          tip += `${dot}${p.seriesName}: <b>${p.value != null ? (typeof p.value === 'number' ? p.value.toFixed(3) : p.value) : '—'}</b><br/>`;
        });
        return tip;
      }
    },
    legend: { top: 0, right: 0, itemWidth: 16, itemHeight: 8, textStyle: { color: '#767873', fontSize: 10, fontWeight: 650 } },
    xAxis: { type: 'category', data: sc.map(s => `${s.h}m`), ...lightAxis },
    yAxis: { type: 'value', min: 0, max: 1, ...lightAxis },
    series: [
      { name: 'AUC soft+hard', type: 'line', symbol: 'circle', symbolSize: 7, data: sc.map(s => s.auc), lineStyle: { color: '#10100f', width: 2.3 }, itemStyle: { color: '#10100f' }, areaStyle: { color: 'rgba(16,16,15,.055)' } },
      { name: 'AUC soft', type: 'line', symbol: 'circle', symbolSize: 5, data: sc.map(s => s.aucSoft), lineStyle: { color: '#7f907b', width: 1.8, type: 'dashed' }, itemStyle: { color: '#7f907b' } },
      { name: 'PR-AUC', type: 'line', symbol: 'circle', symbolSize: 6, data: sc.map(s => s.prAuc != null ? s.prAuc : s.precision), lineStyle: { color: '#a8614b', width: 1.9 }, itemStyle: { color: '#a8614b' } }
    ]
  });

  // Alert feed with true instrument provenance & real DONKI AR when matched.
  function feedItem(fl) {
    const letter = fl.letter || 'C';
    const desc = getFlareDescription(fl.cls);
    const duration = fl.durMin != null ? `${Number(fl.durMin).toFixed(1)} minutes` : '—';
    const dateFormatted = shortDate(fl.t);

    let impact = 'No Earth impact';
    if (letter === 'C') impact = 'Minimal Earth impact';
    else if (letter === 'M') impact = 'Moderate Earth impact';
    else if (letter === 'X') impact = 'Severe Earth impact';

    const isLiveFlare = fl.confidence === 'NOAA GOES LIVE';
    const sig = fl.sig != null ? fl.sig : 0;
    let snLabel = `${sig.toFixed(1)}σ`;
    if (sig >= 15) snLabel += ' (Extreme)';
    else if (sig >= 8) snLabel += ' (Very strong)';
    else if (sig >= 4) snLabel += ' (Strong)';
    else snLabel += ' (Moderate)';
    const metricLabel = isLiveFlare ? 'Peak flux' : 'Detection S/N';
    const metricValue = isLiveFlare
      ? (fl.flux != null ? `${Number(fl.flux).toExponential(2)} W/m²` : 'NOAA catalogue')
      : snLabel;

    const prov = provenanceLabel(fl.confidence);
    const arText = fl.ar ? ` · ${fl.ar}` : '';

    return `
      <div class="feed-card b-${letter}" data-flare-id="${fl.id || ''}">
        <div class="feed-card-header">
          <div class="feed-badge c-${letter}">${fl.cls || '—'}</div>
          <h4>${desc}${arText}</h4>
        </div>
        <div class="feed-card-grid">
          <div class="feed-grid-item">
            <span class="lbl">Peak (UTC)</span>
            <span class="val">${dateFormatted}</span>
          </div>
          <div class="feed-grid-item">
            <span class="lbl">Duration</span>
            <span class="val">${duration}</span>
          </div>
          <div class="feed-grid-item">
            <span class="lbl">Impact class</span>
            <span class="val impact-${letter}">${impact}</span>
          </div>
          <div class="feed-grid-item">
            <span class="lbl">${metricLabel}</span>
            <span class="val">${metricValue}</span>
          </div>
          <div class="feed-grid-item full-width">
            <span class="lbl">Provenance</span>
            <span class="val text-highlight">${prov}</span>
          </div>
        </div>
      </div>
    `;
  }

  const feedEl = $('feed');
  function seedFeed(list = flares.slice(-8).reverse()) {
    feedEl.innerHTML = list.map(feedItem).join('');
  }
  seedFeed();

  function announce(fl) {
    $('activeClass').textContent = fl.cls || 'Solar flare';
    $('activeClass').style.color = classColor[fl.letter] || '#10100f';
    $('activeLabel').textContent = `${fl.id || 'Event'}${fl.ar ? ` · ${fl.ar}` : ''} · ${shortDate(fl.t)}`;
    $('statusText').textContent = `NOWCAST · ${fl.cls || 'Flare'} detected`;

    $('latestClass').textContent = fl.cls || '—';
    if ($('latestFlareDesc')) $('latestFlareDesc').textContent = getFlareDescription(fl.cls);

    feedEl.insertAdjacentHTML('afterbegin', feedItem(fl));
    while (feedEl.children.length > 8) feedEl.lastChild.remove();
  }

  // --- Honest historical replay forecast audit --------------------------
  function forecastAt(ms) {
    if (!fcurve.length || ms < fcurve[0][0]) return null;
    let lo = 0, hi = fcurve.length - 1, ans = 0;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (fcurve[mid][0] <= ms) { ans = mid; lo = mid + 1; } else { hi = mid - 1; }
    }
    return fcurve[ans][1];
  }

  function nextFlareLead(ms) {
    for (const fl of flares) {
      if (fl.letter !== 'M' && fl.letter !== 'X') continue;
      const onsetMs = Date.parse(fl.start || fl.t);
      const d = (onsetMs - ms) / 60000;
      if (d >= 0 && d <= horizonMin) return { lead: Math.round(d), cls: fl.cls, letter: fl.letter };
    }
    return null;
  }

  function renderDriverPills(drivers) {
    if (!Array.isArray(drivers) || !drivers.length) return '';
    return `<div class="driver-pills">${drivers.slice(0, 3).map(d => {
      const imp = d.impact != null ? `${d.impact >= 0 ? '+' : ''}${Number(d.impact).toFixed(2)}` : '';
      return `<span class="driver-pill">${d.label || d.feature}${imp ? ` <strong>${imp}</strong>` : ''}</span>`;
    }).join('')}</div>`;
  }

  function driversNear(ms) {
    const map = ftrack.drivers;
    if (!map) return [];
    let best = null;
    let bestDiff = 25 * 60000;
    for (const [kTs, list] of Object.entries(map)) {
      const diff = Math.abs(Date.parse(kTs) - ms);
      if (diff < bestDiff) {
        bestDiff = diff;
        best = list;
      }
    }
    return best || [];
  }

  function announceForecast(prob, ms) {
    const nxt = nextFlareLead(ms);
    const riskPct = `${(prob * 100).toFixed(prob < 0.1 ? 1 : 0)}%`;
    const auditTxt = nxt
      ? `Replay audit: actual ${nxt.cls} onset +${nxt.lead}m later`
      : `Elevated pre-flare risk (no M+ onset within ${horizonMin}m horizon)`;
    const drvHtml = renderDriverPills(driversNear(ms));
    $('statusText').textContent = `FORECAST · ${riskPct} M+ risk`;

    feedEl.insertAdjacentHTML('afterbegin', `
      <div class="feed-card b-M" style="border-left: 3px solid #b28a4a">
        <div class="feed-card-header">
          <div class="feed-badge c-M">FCST</div>
          <h4>Calibrated Alert: ${riskPct} M+ Risk (${horizonMin}m)</h4>
        </div>
        <div class="feed-card-grid">
          <div class="feed-grid-item">
            <span class="lbl">Issued (UTC)</span>
            <span class="val">${shortDate(new Date(ms).toISOString())}</span>
          </div>
          <div class="feed-grid-item">
            <span class="lbl">Replay audit</span>
            <span class="val text-highlight">${auditTxt}</span>
          </div>
          <div class="feed-grid-item">
            <span class="lbl">Threshold</span>
            <span class="val">${(fcThreshold * 100).toFixed(1)}% (low-FAR)</span>
          </div>
          <div class="feed-grid-item">
            <span class="lbl">Ensemble skill</span>
            <span class="val">${headlineAuc != null ? `AUC ${headlineAuc.toFixed(3)}` : '—'}${headlineBss != null ? ` · BSS ${formatSigned(headlineBss, 2)}` : ''}</span>
          </div>
          ${drvHtml ? `<div class="feed-grid-item full-width">
            <span class="lbl">Top drivers</span>
            ${drvHtml}
          </div>` : ''}
          <div class="feed-grid-item full-width">
            <span class="lbl">Model</span>
            <span class="val text-highlight">Aditya-L1 · Calibrated Ensemble (Multimodal TCN + LGBM + LR)</span>
          </div>
        </div>
      </div>`);
    while (feedEl.children.length > 8) feedEl.lastChild.remove();
  }

  if (latest.id) {
    $('activeClass').textContent = latest.cls;
    $('activeClass').style.color = classColor[latest.letter] || '#10100f';
    $('activeLabel').textContent = `${latest.id}${latest.ar ? ` · ${latest.ar}` : ''} · ${shortDate(latest.t)}`;
  }

  // Model comparison leaderboard + dynamic leak-free narrative.
  (function renderModelComparison() {
    const mc = D.modelComparison;
    const lb = $('leaderboard');
    const noteEl = $('modelNoteText');
    const badgeEl = $('modelNoteBadge');
    const splitEl = $('modelSplitBadge');
    const nameMap = {
      logistic: 'Logistic regression',
      rf: 'Random forest',
      lgbm: 'LightGBM',
      tcn: 'Causal TCN',
      causal_tcn: 'Causal TCN',
      tcn_transfer: 'Causal TCN',
      ensemble: 'Ensemble (TCN + LGBM)',
      persistence: 'Persistence baseline',
      climatology: 'Climatology baseline',
    };

    if (splitEl && mc) {
      const h = mc.horizon || horizonMin;
      const nTxt = mc.nTest ? ` · n=${fmtInt.format(mc.nTest)}` : '';
      splitEl.textContent = `${mc.purged ? 'Purged' : 'Chronological'} split · ${h}m${nTxt}`;
    }

    if (mc && mc.ranking && mc.ranking.length && lb) {
      const header = `<div class="lb-head"><span>Model</span><span>ROC-AUC</span><span>PR-AUC</span><span>TSS</span><span>BSS / Brier</span></div>`;
      const rows = mc.ranking.map((r, idx) => {
        const isWin = r.model === mc.winner || (mc.winner == null && idx === 0);
        const skillCol = r.bss != null ? `BSS ${formatSigned(r.bss, 3)}` : (r.brier != null ? `B ${r.brier.toFixed(4)}` : '—');
        return `<div class="lb-row${isWin ? ' lb-win' : ''}" style="animation-delay:${idx * 55}ms">
          <span class="lb-name">${nameMap[r.model] || r.model}${isWin ? ' <em>★</em>' : ''}</span>
          <b>${r.auc != null ? r.auc.toFixed(3) : '—'}</b>
          <span>${r.prAuc != null ? r.prAuc.toFixed(3) : '—'}</span>
          <span>${r.tss != null ? r.tss.toFixed(3) : '—'}</span>
          <span class="lb-skill">${skillCol}</span>
        </div>`;
      }).join('');
      lb.innerHTML = header + rows;
    }

    if (noteEl) {
      if (mc && mc.ranking && mc.ranking.length && ens.auc != null) {
        const top = mc.ranking.find(r => r.model === mc.winner) || mc.ranking[0];
        const pers = mc.ranking.find(r => r.model === 'persistence');
        const persPr = pers && pers.prAuc != null ? ` vs ${pers.prAuc.toFixed(3)}` : '';
        noteEl.textContent = `${nameMap[top.model] || top.model} ranks highest overall (${top.auc.toFixed(3)} AUC). The TCN + LightGBM ensemble catches rare flares better (PR-AUC ${ens.prAuc != null ? ens.prAuc.toFixed(3) : '—'}${persPr}) with sharper probabilities (BSS ${ens.bss != null ? formatSigned(ens.bss, 3) : '—'}).`;
      } else {
        noteEl.textContent = 'Comparing models on the same held-out test window.';
      }
    }
    if (badgeEl && mc && mc.ranking && mc.ranking.length) {
      badgeEl.textContent = String(mc.ranking.length).padStart(2, '0');
    }
  })();

  // Multi-class ordinal probability bars (live during replay).
  const mclass = D.multiclass || {};
  const mcClasses = mclass.classes || {};
  const mctrack = mclass.track || {};
  const mcTimes = (mctrack.t || []).map(t => Date.parse(t));
  const mcColors = { C: '#b28a4a', M: '#a8614b', X: '#10100f' };
  const mcOrder = ['C', 'M', 'X'].filter(c => mcClasses[c]);
  if ($('mcHorizon')) $('mcHorizon').textContent = `${mclass.horizon || horizonMin} min`;
  if ($('mcNoteText') && mclass.monotonicityViolations != null) {
    $('mcNoteText').textContent = `Live chance of each flare size starting soon. Larger classes never exceed smaller ones (${mclass.monotonicityViolations} violations).`;
  }
  function renderMcBars(probs) {
    const el = $('mcBars'); if (!el) return;
    el.innerHTML = mcOrder.map(c => {
      const info = mcClasses[c];
      const p = probs && probs[c] != null ? probs[c] : 0;
      const skillBits = [
        info.auc != null ? `AUC ${info.auc.toFixed(3)}` : null,
        info.prAuc != null ? `PR ${info.prAuc.toFixed(3)}` : null,
        info.bss != null ? `BSS ${formatSigned(info.bss, 2)}` : null,
        info.lead != null ? `${info.lead}m lead` : null,
      ].filter(Boolean).join(' · ');
      return `<div class="mc-row">
        <div class="mc-label" style="color:${mcColors[c]}"><b>${c}+</b><small>${(info.label || '').split(' ')[0]}</small></div>
        <div class="mc-track"><div class="mc-fill" data-c="${c}" style="width:${(p * 100).toFixed(1)}%;background:${mcColors[c]}"></div></div>
        <div class="mc-val" data-c="${c}">${Math.round(p * 100)}%</div>
        <div class="mc-skill">${skillBits}</div>
      </div>`;
    }).join('');
  }
  renderMcBars(null);
  function mcAt(ms) {
    if (!mcTimes.length || ms < mcTimes[0]) return null;
    let lo = 0, hi = mcTimes.length - 1, ans = 0;
    while (lo <= hi) { const md = (lo + hi) >> 1; if (mcTimes[md] <= ms) { ans = md; lo = md + 1; } else hi = md - 1; }
    const out = {}; mcOrder.forEach(c => { const a = mctrack['p_' + c]; if (a) out[c] = a[ans]; });
    return out;
  }
  function updateMcBars(ms) {
    const p = mcAt(ms); if (!p) return;
    mcOrder.forEach(c => {
      const f = document.querySelector('.mc-fill[data-c="' + c + '"]');
      const v = document.querySelector('.mc-val[data-c="' + c + '"]');
      if (f && p[c] != null) f.style.width = (p[c] * 100).toFixed(1) + '%';
      if (v && p[c] != null) v.textContent = Math.round(p[c] * 100) + '%';
    });
  }

  // QPP panel — plain summary.
  const qpp = D.qpp || {};
  (function renderQpp() {
    const el = $('qppBody'); if (!el) return;
    const frac = qpp.fraction != null ? `${(qpp.fraction * 100).toFixed(2)}%` : '—';
    const med = qpp.medianPeriodS != null ? `${qpp.medianPeriodS.toFixed(1)} s` : '—';
    const vetoLine = qpp.nBgVetoed != null
      ? `${qpp.nBgVetoed} background artifacts filtered out.`
      : '';
    el.innerHTML = `<div class="qpp-big">${frac}</div>
      <div class="qpp-sub"><b>${fmtInt.format(qpp.nDetected || 0)}</b> of ${fmtInt.format(qpp.nAnalysed || 0)} flares pulse every <b>~${med}</b>.<br>
      <small>Checked against red noise. ${vetoLine}</small></div>`;
  })();

  // SHARP magnetogram supplement panel — multi-horizon ablation (30m vs 6h–24h).
  const sharp = D.sharp || null;
  (function renderSharp() {
    const el = $('sharpBody'); if (!el) return;
    if (!sharp) { el.innerHTML = '<div class="qpp-sub">Run <code>main.py sharp</code> to add magnetogram context.</div>'; return; }
    const v = sharp.validation || {};
    const pctAbove = v.fraction_above_quiet_median != null ? Math.round(v.fraction_above_quiet_median * 100) + '%' : '';
    let horizonHtml = '';
    if (sharp.horizons && sharp.horizons.length) {
      const fmtH = (h) => (typeof h === 'number' && h >= 60 && h % 60 === 0) ? `${h / 60}h` : `${h}m`;
      horizonHtml = `<div class="sharp-horizons">
        <div class="sh-head"><span>Horizon</span><span>X-ray</span><span>+SHARP</span><span>ΔAUC</span></div>
        ${sharp.horizons.map(row => `<div class="sh-row">
          <b>${fmtH(row.h)}</b>
          <span>${row.xrayAuc != null ? row.xrayAuc.toFixed(3) : '—'}</span>
          <span>${row.sharpAuc != null ? row.sharpAuc.toFixed(3) : '—'}</span>
          <span class="${row.benefitAuc > 0 ? 'sh-pos' : ''}">${formatSigned(row.benefitAuc, 3)}</span>
        </div>`).join('')}
      </div>`;
    } else {
      horizonHtml = `<small>30m ΔAUC ${formatSigned(sharp.benefitAuc, 3)} (X-rays dominate short horizons)</small>`;
    }
    el.innerHTML = `<div class="qpp-big">${v.elevation_ratio != null ? `${v.elevation_ratio}×` : '—'}</div>
      <div class="qpp-sub">stronger magnetic field 6h before major flares${pctAbove ? ` (${pctAbove} above quiet)` : ''}</div>
      ${horizonHtml}`;
  })();

  // Timeline replay.
  const t0 = light.t && light.t.length ? Date.parse(light.t[0]) : Date.now();
  const t1 = light.t && light.t.length ? Date.parse(light.t[light.t.length - 1]) : Date.now();
  const span = Math.max(1, t1 - t0);

  let t0_active = t0;
  let t1_active = t1;
  let span_active = span;

  const duration = 75;
  let playing = false;
  let cur = t1;
  let prev = cur;
  let lastCursor = 0;
  let fcArmed = true;
  const slider = $('timeline');
  const playBtn = $('playBtn');

  const originalLight = {
    t: [...light.t],
    tMs: light.t.map(Date.parse),
    counts: [...light.counts],
    hard: [...light.hard],
    xrsb: [...light.xrsb]
  };
  const originalFcurve = [...fcurve];

  function toLocalInputValue(d) {
    const pad = (n) => String(n).padStart(2, '0');
    return `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())}T${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`;
  }

  // Offline-safe date range picker (uses Flatpickr if loaded, otherwise native datetime-local).
  const filterStartInput = $('filterStart');
  const filterEndInput = $('filterEnd');
  const applyFilterBtn = $('applyFilterBtn');
  const resetFilterBtn = $('resetFilterBtn');

  let fpStart, fpEnd;
  if (filterStartInput && filterEndInput) {
    const initStart = new Date(t0);
    const initEnd = new Date(t1);
    if (typeof window.flatpickr === 'function') {
      const fpConfig = {
        enableTime: true,
        enableSeconds: false,
        dateFormat: 'F j, Y h:i K',
        minDate: initStart,
        maxDate: initEnd,
        time_24hr: false,
      };
      fpStart = window.flatpickr(filterStartInput, { ...fpConfig, defaultDate: initStart });
      fpEnd = window.flatpickr(filterEndInput, { ...fpConfig, defaultDate: initEnd });
    } else {
      const makeNative = (input, defaultDate) => {
        input.type = 'datetime-local';
        const api = {
          selectedDates: [defaultDate],
          setDate(val) {
            const d = new Date(val);
            if (!Number.isNaN(d.getTime())) {
              this.selectedDates = [d];
              input.value = toLocalInputValue(d);
            }
          }
        };
        input.addEventListener('change', () => {
          const parsed = Date.parse(input.value.includes('Z') ? input.value : `${input.value}Z`);
          if (!Number.isNaN(parsed)) api.selectedDates = [new Date(parsed)];
        });
        api.setDate(defaultDate);
        return api;
      };
      fpStart = makeNative(filterStartInput, initStart);
      fpEnd = makeNative(filterEndInput, initEnd);
    }
  }

  function getPickerMs(api, input) {
    if (api && api.selectedDates && api.selectedDates.length) {
      return api.selectedDates[0].getTime();
    }
    if (!input || !input.value) return NaN;
    const raw = input.value;
    return Date.parse(input.type === 'datetime-local' && !raw.endsWith('Z') ? `${raw}Z` : raw);
  }

  if (applyFilterBtn && resetFilterBtn) {
    applyFilterBtn.addEventListener('click', () => {
      const startMs = getPickerMs(fpStart, filterStartInput);
      const endMs = getPickerMs(fpEnd, filterEndInput);
      if (Number.isNaN(startMs) || Number.isNaN(endMs)) return;
      if (startMs >= endMs) {
        alert('Start date must be before the End date.');
        return;
      }

      t0_active = startMs;
      t1_active = endMs;
      span_active = Math.max(1, t1_active - t0_active);

      const filteredT = [], filteredCounts = [], filteredHard = [], filteredXrsb = [];
      for (let i = 0; i < originalLight.tMs.length; i++) {
        const tMs = originalLight.tMs[i];
        if (tMs >= startMs && tMs <= endMs) {
          filteredT.push(originalLight.t[i]);
          filteredCounts.push(originalLight.counts[i]);
          filteredHard.push(originalLight.hard[i]);
          filteredXrsb.push(originalLight.xrsb[i]);
        }
      }
      const filteredFcurve = originalFcurve.filter(([ms]) => ms >= startMs && ms <= endMs);

      lightChart.setOption({
        series: [
          { data: filteredT.map((t, i) => [t, positive(filteredCounts[i])]) },
          { data: hasHard ? filteredT.map((t, i) => [t, positive(filteredHard[i])]) : [] },
          { data: filteredT.map((t, i) => [t, positive(filteredXrsb[i])]) },
          { data: filteredFcurve.map(([ms, p]) => [new Date(ms).toISOString(), p]) }
        ]
      });

      playing = false;
      playBtn.querySelector('.play-symbol').textContent = '▶';
      playBtn.querySelector('.play-label').textContent = 'Replay campaign';
      if (window.setSolarReplayState) window.setSolarReplayState(false);
      jump(t0_active);
      updateDistFromFlares(startMs, endMs);
    });

    resetFilterBtn.addEventListener('click', () => {
      if (fpStart) fpStart.setDate(new Date(t0));
      if (fpEnd) fpEnd.setDate(new Date(t1));

      t0_active = t0;
      t1_active = t1;
      span_active = span;

      lightChart.setOption({
        series: [
          {
            data: originalLight.t.map((t, i) => [t, positive(originalLight.counts[i])]),
            markLine: {
              silent: true,
              symbol: 'none',
              label: { show: false },
              lineStyle: { color: 'rgba(247,244,234,.72)', width: 1.4 },
              data: [],
            }
          },
          { data: hasHard ? originalLight.t.map((t, i) => [t, positive(originalLight.hard[i])]) : [] },
          { data: originalLight.t.map((t, i) => [t, positive(originalLight.xrsb[i])]) },
          { data: originalFcurve.map(([ms, p]) => [new Date(ms).toISOString(), p]) }
        ]
      });

      playing = false;
      playBtn.querySelector('.play-symbol').textContent = '▶';
      playBtn.querySelector('.play-label').textContent = 'Replay campaign';
      if (window.setSolarReplayState) window.setSolarReplayState(false);
      jump(t1_active);
      renderDistChart(initialDistCounts);
    });
  }

  function setCampaignClock(ms) {
    const d = new Date(ms);
    $('clock').textContent = d.toISOString().slice(11, 16);
    $('tlDate').textContent = `${d.toISOString().slice(0, 10)} · ${d.toISOString().slice(11, 16)}`;
  }

  function cursor(ms, force) {
    if (!force && performance.now() - lastCursor < 180) return;
    lastCursor = performance.now();
    lightChart.setOption({ series: [{ markLine: { label: { show: false }, data: [{ xAxis: new Date(ms).toISOString() }] } }] });
  }

  function jump(ms) {
    cur = ms;
    prev = ms;
    setCampaignClock(ms);
    cursor(ms, true);
    updateMcBars(ms);
    updateSolarStatus(forecastAt(ms));
    slider.value = ((ms - t0_active) / span_active) * 1000;
  }

  let lastTickTime = null;
  function tick(timestamp) {
    if (!playing) { lastTickTime = null; return; }
    if (lastTickTime === null) {
      lastTickTime = timestamp || performance.now();
      requestAnimationFrame(tick);
      return;
    }
    const elapsedRealMs = (timestamp || performance.now()) - lastTickTime;
    lastTickTime = timestamp || performance.now();

    const dtMs = (span_active / (duration * 1000)) * elapsedRealMs;
    cur += dtMs;
    for (const fl of flares) {
      const ms = Date.parse(fl.t);
      if (ms > prev && ms <= cur) {
        announce(fl);
        if (window.triggerSolarFlare) {
          window.triggerSolarFlare(fl.cls, {
            startTime: shortClock(fl.start || fl.t),
            peakTime: shortClock(fl.t),
            duration: fl.durMin != null ? fl.durMin : null,
            solarRotation: carringtonLongitude(ms),
            activeRegion: fl.ar || 'Unassigned',
            lon: fl.lon,
            lat: fl.lat,
          });
        }
      }
    }
    if (fcThreshold != null) {
      const pr = forecastAt(cur);
      if (pr != null) {
        if (pr >= fcThreshold && fcArmed) { announceForecast(pr, cur); fcArmed = false; }
        else if (pr < fcThreshold) { fcArmed = true; }
      }
    }
    updateMcBars(cur);
    updateSolarStatus(forecastAt(cur));
    prev = cur;
    setCampaignClock(cur);
    cursor(cur);
    slider.value = ((cur - t0_active) / span_active) * 1000;
    if (cur >= t1_active) {
      playing = false;
      playBtn.querySelector('.play-symbol').textContent = '▶';
      playBtn.querySelector('.play-label').textContent = 'Replay campaign';
      $('statusText').textContent = 'Campaign replay complete';
      if (window.setSolarReplayState) window.setSolarReplayState(false);
      return;
    }
    requestAnimationFrame(tick);
  }

  setCampaignClock(t1);
  cursor(t1, true);
  slider.addEventListener('input', () => {
    playing = false;
    playBtn.querySelector('.play-symbol').textContent = '▶';
    playBtn.querySelector('.play-label').textContent = 'Replay campaign';
    if (window.setSolarReplayState) window.setSolarReplayState(false);
    jump(t0_active + (Number(slider.value) / 1000) * span_active);
  });
  playBtn.addEventListener('click', () => {
    playing = !playing;
    if (playing) {
      if (cur >= t1_active) {
        cur = t0_active;
        prev = cur;
        fcArmed = true;
        feedEl.innerHTML = '';
      }
      playBtn.querySelector('.play-symbol').textContent = 'Ⅱ';
      playBtn.querySelector('.play-label').textContent = 'Pause replay';
      if (window.setSolarReplayState) window.setSolarReplayState(true);
      $('statusText').textContent = 'Replaying campaign';
      lastTickTime = null;
      tick();
    } else {
      playBtn.querySelector('.play-symbol').textContent = '▶';
      playBtn.querySelector('.play-label').textContent = 'Replay campaign';
      if (window.setSolarReplayState) window.setSolarReplayState(false);
      $('statusText').textContent = 'Monitoring nominally';
    }
  });

  // Expandable chart cards with smooth FLIP transitions.
  const backdrop = $('chartBackdrop');
  let expandedCard = null;

  function closeExpanded() {
    if (!expandedCard) return;
    const card = expandedCard;
    const placeholder = card._placeholder;

    if (placeholder) {
      const targetRect = placeholder.getBoundingClientRect();
      const currentRect = card.getBoundingClientRect();
      const invertX = targetRect.left - currentRect.left;
      const invertY = targetRect.top - currentRect.top;
      const scaleX = targetRect.width / currentRect.width;
      const scaleY = targetRect.height / currentRect.height;

      card.style.transition = 'transform 0.46s cubic-bezier(0.16, 1, 0.3, 1), opacity 0.46s cubic-bezier(0.16, 1, 0.3, 1)';
      card.style.transform = `translate(${invertX}px, ${invertY}px) scale(${scaleX}, ${scaleY})`;

      const btn = card.querySelector('.expand-btn');
      if (btn) btn.setAttribute('aria-expanded', 'false');
      backdrop.classList.remove('visible');
      document.body.classList.remove('chart-open');

      const cleanup = () => {
        card.removeEventListener('transitionend', cleanup);
        if (card._placeholder !== placeholder) return;
        card.classList.remove('is-expanded');
        card.style.transform = '';
        card.style.transformOrigin = '';
        card.style.transition = '';
        if (placeholder.parentNode) placeholder.parentNode.removeChild(placeholder);
        delete card._placeholder;
        resizeCharts(40);
      };
      card.addEventListener('transitionend', cleanup);
      setTimeout(() => { if (card._placeholder === placeholder) cleanup(); }, 500);
    } else {
      card.classList.remove('is-expanded');
      card.style.transform = '';
      card.style.transformOrigin = '';
      card.style.transition = '';
      const btn = card.querySelector('.expand-btn');
      if (btn) btn.setAttribute('aria-expanded', 'false');
      backdrop.classList.remove('visible');
      document.body.classList.remove('chart-open');
      resizeCharts(40);
    }
    expandedCard = null;
  }

  function expandCard(button) {
    const card = button.closest('.chart-card');
    if (!card) return;
    if (expandedCard === card) { closeExpanded(); return; }

    if (expandedCard) {
      const prevCard = expandedCard;
      const ph = prevCard._placeholder;
      prevCard.classList.remove('is-expanded');
      prevCard.style.transform = '';
      prevCard.style.transformOrigin = '';
      prevCard.style.transition = '';
      if (ph && ph.parentNode) ph.parentNode.removeChild(ph);
      delete prevCard._placeholder;
    }

    expandedCard = card;
    const first = card.getBoundingClientRect();
    const placeholder = document.createElement('div');
    placeholder.id = 'chart-placeholder';
    placeholder.style.width = first.width + 'px';
    placeholder.style.height = first.height + 'px';
    placeholder.style.gridColumn = window.getComputedStyle(card).gridColumn;
    placeholder.style.gridRow = window.getComputedStyle(card).gridRow;
    placeholder.style.margin = window.getComputedStyle(card).margin;
    placeholder.style.visibility = 'hidden';
    card.parentNode.insertBefore(placeholder, card);
    card._placeholder = placeholder;

    card.classList.add('is-expanded');
    button.setAttribute('aria-expanded', 'true');
    backdrop.classList.add('visible');
    document.body.classList.add('chart-open');

    const last = card.getBoundingClientRect();
    const invertX = first.left - last.left;
    const invertY = first.top - last.top;
    const scaleX = first.width / last.width;
    const scaleY = first.height / last.height;

    card.style.transformOrigin = 'top left';
    card.style.transform = `translate(${invertX}px, ${invertY}px) scale(${scaleX}, ${scaleY})`;
    card.style.transition = 'none';
    card.offsetHeight;
    card.style.transition = 'transform 0.46s cubic-bezier(0.16, 1, 0.3, 1), opacity 0.46s cubic-bezier(0.16, 1, 0.3, 1)';
    card.style.transform = 'none';

    resizeCharts(0);
    resizeCharts(150);
    resizeCharts(460);
  }

  document.querySelectorAll('.expand-btn').forEach(btn => {
    btn.setAttribute('aria-expanded', 'false');
    btn.addEventListener('click', () => expandCard(btn));
  });
  backdrop.addEventListener('click', closeExpanded);
  window.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') closeExpanded();
  });
  window.addEventListener('resize', () => resizeCharts(40));

  const fdBtn = $('forecastDropdownBtn');
  const fdContainer = $('forecastDropdown');
  if (fdBtn && fdContainer) {
    fdContainer.style.display = 'none';
    fdContainer.style.maxHeight = '0';
    fdContainer.style.opacity = '0';

    fdBtn.addEventListener('click', () => {
      const isOpen = fdContainer.classList.contains('is-open');
      const labelEl = fdBtn.querySelector('.fd-label');
      const arrowEl = fdBtn.querySelector('.fd-arrow');
      if (isOpen) {
        fdContainer.style.maxHeight = '0';
        fdContainer.style.opacity = '0';
        fdContainer.classList.remove('is-open');
        if (labelEl) labelEl.textContent = 'Show more forecast tabs';
        if (arrowEl) arrowEl.style.transform = 'rotate(0deg)';
        fdContainer.addEventListener('transitionend', function hide() {
          if (!fdContainer.classList.contains('is-open')) fdContainer.style.display = 'none';
          fdContainer.removeEventListener('transitionend', hide);
        });
      } else {
        fdContainer.style.display = 'grid';
        requestAnimationFrame(() => {
          fdContainer.style.maxHeight = '1500px';
          fdContainer.style.opacity = '1';
        });
        fdContainer.classList.add('is-open');
        if (labelEl) labelEl.textContent = 'Hide forecast tabs';
        if (arrowEl) arrowEl.style.transform = 'rotate(180deg)';
      }
    });
  }
  // --- 10-YEAR & 50-YEAR SPACE CLIMATE OUTLOOK (Solar Cycles 25 -> 29) ---
  (function initClimateSection() {
    const cl = D.climate;
    const chartEl = $('chartClimate');
    if (!cl || !chartEl) return;

    const climateChart = registerChart('chartClimate', echarts.init(chartEl));
    const btn10 = $('climate10Btn');
    const btn50 = $('climate50Btn');
    const kpiRow = $('climateKpis');
    const cyclesRow = $('climateCycles');
    if ($('climateBoundaryNote') && cl.scientific_boundary) {
      $('climateBoundaryNote').textContent = cl.scientific_boundary;
    }

    function renderClimate(horizonYrs) {
      if (btn10) btn10.classList.toggle('active', horizonYrs === 10);
      if (btn50) btn50.classList.toggle('active', horizonYrs === 50);

      const fc = cl.forecast || {};
      const obs = cl.observed_recent || { t: [], ssn: [] };
      const sum = horizonYrs === 10 ? cl.summary_10yr : cl.summary_50yr;
      const nPts = Math.min((fc.t || []).length, horizonYrs * 4 + 1);

      const fT = (fc.t || []).slice(0, nPts);
      const p05 = (fc.ssn_p05 || []).slice(0, nPts);
      const p25 = (fc.ssn_p25 || []).slice(0, nPts);
      const p50 = (fc.ssn_p50 || []).slice(0, nPts);
      const p75 = (fc.ssn_p75 || []).slice(0, nPts);
      const p95 = (fc.ssn_p95 || []).slice(0, nPts);
      const m50 = (fc.mplus_yr_p50 || []).slice(0, nPts);

      if (kpiRow && sum) {
        kpiRow.innerHTML = `
          <div class="ckpi"><span>Expected M+ flares (${sum.start_year}–${sum.end_year})</span><b>~${fmtInt.format(sum.expected_mplus_median)}</b><small>90% CI: ${fmtInt.format(sum.expected_mplus_ci90[0])} – ${fmtInt.format(sum.expected_mplus_ci90[1])}</small></div>
          <div class="ckpi"><span>Expected X-class flares</span><b>~${fmtInt.format(sum.expected_xplus_median)}</b><small>90% CI: ${fmtInt.format(sum.expected_xplus_ci90[0])} – ${fmtInt.format(sum.expected_xplus_ci90[1])}</small></div>
          <div class="ckpi"><span>Peak projected sunspot no.</span><b>${sum.peak_ssn_median}</b><small>Anchored on NOAA Cycle 25</small></div>
          <div class="ckpi"><span>Monte Carlo ensemble</span><b>${cl.n_simulations || 500} sims</b><small>Hathaway + Gleissberg</small></div>
        `;
      }

      if (cyclesRow && cl.cycles) {
        const showCycles = horizonYrs === 10 ? cl.cycles.slice(0, 1) : cl.cycles;
        cyclesRow.innerHTML = showCycles.map(c => `
          <div class="cycle-pill">
            <b>Solar Cycle ${c.cycle}</b>
            <span>Peak ~${c.peak_year_median} <small>(${c.peak_year_ci90[0]}–${c.peak_year_ci90[1]})</small></span>
            <span>SSN ~${c.peak_ssn_median} · ~${c.peak_mplus_per_yr} M+/yr · ~${c.peak_xplus_per_yr} X+/yr</span>
          </div>`).join('');
      }

      // Build stacked band arrays for ECharts shaded confidence fans (90% & 50%)
      const allT = [...obs.t, ...fT];
      const obsPad = obs.t.length;
      const padNulls = (arr) => [...Array(obsPad).fill(null), ...arr];
      const band90Base = padNulls(p05);
      const band90Span = padNulls(p95.map((v, i) => Math.max(0, +(v - p05[i]).toFixed(1))));
      const band50Base = padNulls(p25);
      const band50Span = padNulls(p75.map((v, i) => Math.max(0, +(v - p25[i]).toFixed(1))));

      climateChart.setOption({
        backgroundColor: 'transparent',
        animationDuration: 700,
        color: ['#10100f', '#a8614b', '#b28a4a'],
        grid: { left: 54, right: 58, top: 38, bottom: 32 },
        tooltip: {
          trigger: 'axis',
          ...lightTooltip,
          formatter: (params) => {
            if (!params || !params.length) return '';
            const idx = params[0].dataIndex;
            const date = allT[idx] || '';
            if (idx < obsPad) {
              return `<b>${date.slice(0, 7)} (Observed)</b><br/>Smoothed SSN: <b>${obs.ssn[idx]}</b>`;
            }
            const fi = idx - obsPad;
            return `<b>${date.slice(0, 7)} (Forecast)</b><br/>`
              + `Median SSN: <b>${p50[fi]}</b> (90% CI ${p05[fi]}–${p95[fi]})<br/>`
              + `Expected M+ rate: <b>~${Math.round(m50[fi])}/yr</b>`;
          }
        },
        legend: {
          top: 0, right: 0, itemWidth: 16, itemHeight: 8,
          textStyle: { color: '#6b6d68', fontSize: 10, fontWeight: 600 },
          data: ['Observed SSN', 'Forecast SSN (median)', 'Expected M+ / yr']
        },
        xAxis: { type: 'category', data: allT.map(d => d.slice(0, 7)), ...lightAxis },
        yAxis: [
          { type: 'value', name: 'Sunspot No.', nameTextStyle: { color: '#6b6d68', fontSize: 10, fontWeight: 700 }, ...lightAxis },
          { type: 'value', name: 'M+ flares / yr', position: 'right', nameTextStyle: { color: '#b28a4a', fontSize: 10, fontWeight: 700 }, ...lightAxis, splitLine: { show: false } }
        ],
        series: [
          { name: '90% base', type: 'line', stack: 'b90', silent: true, symbol: 'none', lineStyle: { opacity: 0 }, data: band90Base },
          { name: '90% CI', type: 'line', stack: 'b90', silent: true, symbol: 'none', lineStyle: { opacity: 0 }, areaStyle: { color: 'rgba(168,97,75,0.12)' }, data: band90Span },
          { name: '50% base', type: 'line', stack: 'b50', silent: true, symbol: 'none', lineStyle: { opacity: 0 }, data: band50Base },
          { name: '50% CI', type: 'line', stack: 'b50', silent: true, symbol: 'none', lineStyle: { opacity: 0 }, areaStyle: { color: 'rgba(168,97,75,0.22)' }, data: band50Span },
          {
            name: 'Observed SSN', type: 'line', showSymbol: false, smooth: 0.25,
            itemStyle: { color: '#10100f' }, lineStyle: { color: '#10100f', width: 2.2 },
            data: [...obs.ssn, ...Array(fT.length).fill(null)]
          },
          {
            name: 'Forecast SSN (median)', type: 'line', showSymbol: false, smooth: 0.25,
            itemStyle: { color: '#a8614b' }, lineStyle: { color: '#a8614b', width: 2.2, type: 'dashed' },
            data: padNulls(p50)
          },
          {
            name: 'Expected M+ / yr', type: 'line', yAxisIndex: 1, showSymbol: false, smooth: 0.25,
            itemStyle: { color: '#b28a4a' }, lineStyle: { color: '#b28a4a', width: 1.8 },
            data: padNulls(m50)
          }
        ]
      }, true);
    }

    renderClimate(10);
    if (btn10) btn10.addEventListener('click', () => renderClimate(10));
    if (btn50) btn50.addEventListener('click', () => renderClimate(50));
  })();

  // --- TWO-HORIZON TRACK SWITCHER (30m X-ray | 6h +SHARP | 12h +SHARP) ---
  (function initHorizonTrackSwitch() {
    const hzBtns = [
      { el: $('hzTrack30m'), hz: '30m' },
      { el: $('hzTrack6h'), hz: '6h' },
      { el: $('hzTrack12h'), hz: '12h' },
    ];
    if (!hzBtns.some(b => b.el)) return;
    function setHorizonTrack(hz) {
      hzBtns.forEach(b => { if (b.el) b.el.classList.toggle('active', b.hz === hz); });
      const shTracks = (D.sharp && D.sharp.tracks) || null;
      const shThrs = (D.sharp && D.sharp.thresholds) || {};
      let name = 'Forecast risk';
      let data = originalFcurve.map(([ms, p]) => [new Date(ms).toISOString(), p]);
      let thr = fcThreshold;
      let color = '#b28a4a';
      let area = 'rgba(178,138,74,.10)';
      if (hz === '6h' && shTracks && shTracks.p6h) {
        name = '6h X-ray+SHARP';
        data = shTracks.t.map((t, i) => [t, shTracks.p6h[i]]).filter(([, v]) => v != null);
        thr = shThrs.t6h != null ? shThrs.t6h : null;
        color = '#7f907b';
        area = 'rgba(127,144,123,.12)';
      } else if (hz === '12h' && shTracks && shTracks.p12h) {
        name = '12h X-ray+SHARP';
        data = shTracks.t.map((t, i) => [t, shTracks.p12h[i]]).filter(([, v]) => v != null);
        thr = shThrs.t12h != null ? shThrs.t12h : null;
        color = '#a8614b';
        area = 'rgba(168,97,75,.12)';
      }
      lightChart.setOption({
        series: [
          {}, {}, {},
          {
            name,
            data,
            itemStyle: { color },
            lineStyle: { color, width: 1.35, opacity: 0.92 },
            areaStyle: { color: area },
            markLine: thr != null ? {
              silent: true, symbol: 'none',
              lineStyle: { color, width: 1, type: 'dashed', opacity: 0.7 },
              label: { formatter: `${hz} alert (${(thr * 100).toFixed(1)}%)`, color, fontSize: 9 },
              data: [{ yAxis: thr }]
            } : { data: [] }
          }
        ]
      });
    }
    hzBtns.forEach(b => {
      if (b.el) b.el.addEventListener('click', () => setHorizonTrack(b.hz));
    });
  })();

  // --- REAL-TIME LIVE SPACE WEATHER MODE (/api/live -> NOAA SWPC + TEJAS ML) ---
  (function initLiveMode() {
    const btnArch = $('modeArchiveBtn');
    const btnLive = $('modeLiveBtn');
    const lightCard = document.querySelector('[data-chart-card="chartLight"]');
    const lightCardKicker = $('lightCardKicker');
    const lightCardTitle = $('lightCardTitle');
    const lightLiveBadge = $('lightLiveBadge');
    const feedCard = document.querySelector('[data-feed-card]');
    const feedCardKicker = $('feedCardKicker');
    const feedCardTitle = $('feedCardTitle');
    const feedLiveBadge = $('feedLiveBadge');
    const liveStreamStatus = $('liveStreamStatus');
    const liveRefreshText = $('liveRefreshText');
    const liveRefreshBtn = $('liveRefreshBtn');
    if (!btnArch || !btnLive) return;

    let activeLiveFlareId = null;
    function highlightLiveFlare(fl) {
      if (!fl) return;
      activeLiveFlareId = fl.id || null;
      if ($('activeClass')) {
        $('activeClass').textContent = fl.cls || '—';
        $('activeClass').style.color = classColor[fl.letter] || '#10100f';
      }
      if ($('activeLabel')) {
        $('activeLabel').textContent = `Live NOAA · ${fl.id || 'Event'} · ${shortDate(fl.t)}`;
      }
      if (feedEl) {
        feedEl.querySelectorAll('.feed-card.is-live-active').forEach(el => el.classList.remove('is-live-active'));
        if (fl.id) {
          const target = feedEl.querySelector(`.feed-card[data-flare-id="${fl.id}"]`);
          if (target) target.classList.add('is-live-active');
        }
      }
    }

    const LIVE_POLL_S = 60;
    const LIVE_SWEEP_MS = 45000;
    let liveTimer = null;
    let liveCountdownTimer = null;
    let liveSweepRaf = null;
    let liveSweepLastFrame = null;
    let liveSweepLastDraw = 0;
    let liveSweepStartMs = 0;
    let liveSweepEndMs = 0;
    let liveSweepCurMs = 0;
    let liveSweepPrevMs = 0;
    let liveSweepFlares = [];
    let liveSweepTopAr = null;
    let liveSecondsLeft = LIVE_POLL_S;
    let lastLiveFlareKey = null;
    let inLiveMode = false;

    function stopLiveSweep() {
      if (liveSweepRaf !== null) {
        cancelAnimationFrame(liveSweepRaf);
        liveSweepRaf = null;
      }
      liveSweepLastFrame = null;
    }

    function drawLivePointer(ms) {
      const lbl = new Date(ms).toISOString().slice(5, 16).replace('T', ' ') + ' UTC';
      lightChart.setOption({
        series: [{
          markLine: {
            silent: true,
            symbol: ['none', 'circle'],
            symbolSize: [0, 6],
            animation: false,
            lineStyle: { color: '#4ade80', width: 1.8, type: 'solid', opacity: 0.9 },
            itemStyle: { color: '#4ade80' },
            label: {
              show: true,
              position: 'end',
              formatter: lbl,
              color: '#0d1410',
              backgroundColor: '#4ade80',
              padding: [2, 6],
              borderRadius: 4,
              fontSize: 9.5,
              fontWeight: 700,
              distance: 6,
            },
            data: [{ xAxis: new Date(ms).toISOString() }],
          }
        }]
      });
    }

    function liveSweepTick(now) {
      if (!inLiveMode || liveSweepEndMs <= liveSweepStartMs) {
        liveSweepRaf = null;
        return;
      }
      if (liveSweepLastFrame === null) {
        liveSweepLastFrame = now;
        drawLivePointer(liveSweepCurMs);
        liveSweepRaf = requestAnimationFrame(liveSweepTick);
        return;
      }
      const elapsed = Math.min(250, now - liveSweepLastFrame);
      liveSweepLastFrame = now;
      const spanMs = liveSweepEndMs - liveSweepStartMs;
      const nextMs = liveSweepCurMs + (spanMs / LIVE_SWEEP_MS) * elapsed;

      if (nextMs > liveSweepEndMs) {
        liveSweepPrevMs = liveSweepStartMs;
        liveSweepCurMs = liveSweepStartMs;
      } else {
        liveSweepPrevMs = liveSweepCurMs;
        liveSweepCurMs = nextMs;
      }

      // Sync 3D Sun & Recent flare activity as the moving pointer crosses each live flare peak
      if (liveSweepFlares.length) {
        for (const fl of liveSweepFlares) {
          const fms = fl._ms;
          if (fms > liveSweepPrevMs && fms <= liveSweepCurMs) {
            highlightLiveFlare(fl);
            if (window.triggerSolarFlare) {
              const arLabel = liveSweepTopAr ? `${liveSweepTopAr.ar} (${liveSweepTopAr.magClass})` : 'No numbered AR';
              window.triggerSolarFlare(fl.cls, {
                startTime: shortClock(fl.start || fl.t),
                peakTime: shortClock(fl.t),
                duration: fl.durMin != null ? fl.durMin : null,
                solarRotation: carringtonLongitude(fms),
                activeRegion: arLabel,
                lon: liveSweepTopAr ? liveSweepTopAr.lon : undefined,
                lat: liveSweepTopAr ? liveSweepTopAr.lat : undefined,
              });
            }
            break;
          }
        }
      }

      if (now - liveSweepLastDraw >= 120) {
        liveSweepLastDraw = now;
        drawLivePointer(liveSweepCurMs);
      }
      liveSweepRaf = requestAnimationFrame(liveSweepTick);
    }

    function startLiveSweep(tArr, flaresArr, topAr) {
      if (!tArr || tArr.length < 2) return;
      const sMs = Date.parse(tArr[0]);
      const eMs = Date.parse(tArr[tArr.length - 1]);
      if (!Number.isFinite(sMs) || !Number.isFinite(eMs) || eMs <= sMs) return;

      const wasRunning = liveSweepRaf !== null;
      liveSweepStartMs = sMs;
      liveSweepEndMs = eMs;
      liveSweepTopAr = topAr || null;
      liveSweepFlares = (flaresArr || [])
        .map(f => ({ ...f, _ms: Date.parse(f.t) }))
        .filter(f => Number.isFinite(f._ms) && f._ms >= sMs && f._ms <= eMs);

      if (!wasRunning || liveSweepCurMs < sMs || liveSweepCurMs > eMs) {
        liveSweepPrevMs = sMs;
        liveSweepCurMs = sMs;
        liveSweepLastFrame = null;
        liveSweepLastDraw = 0;
        drawLivePointer(liveSweepCurMs);
        liveSweepRaf = requestAnimationFrame(liveSweepTick);
      }
    }

    function setLightCardLive(isLive, updatedUtc, showBadge = isLive) {
      if (lightCard) lightCard.classList.toggle('is-live', isLive);
      if (lightLiveBadge) lightLiveBadge.hidden = !(isLive && showBadge);
      if (lightCardTitle) {
        lightCardTitle.textContent = isLive ? 'Live X-ray activity timeline' : 'X-ray activity timeline';
      }
      if (lightCardKicker) {
        lightCardKicker.textContent = isLive
          ? `Live NOAA SWPC telemetry${updatedUtc ? ` · updated ${updatedUtc} UTC` : ''}`
          : 'Combined observations';
      }
      if (feedCard) feedCard.classList.toggle('is-live', isLive);
      if (feedLiveBadge) feedLiveBadge.hidden = !(isLive && showBadge);
      if (feedCardTitle) {
        feedCardTitle.textContent = isLive ? 'Live flare activity' : 'Recent flare activity';
      }
      if (feedCardKicker) {
        feedCardKicker.textContent = isLive
          ? `Live NOAA SWPC 7-day stream${updatedUtc ? ` · updated ${updatedUtc} UTC` : ''}`
          : 'Event stream';
      }
    }

    function startLiveCountdown() {
      clearInterval(liveCountdownTimer);
      liveSecondsLeft = LIVE_POLL_S;
      if (liveRefreshText) liveRefreshText.textContent = `Auto-updates in ${liveSecondsLeft}s`;
      liveCountdownTimer = setInterval(() => {
        if (!inLiveMode) return;
        liveSecondsLeft = liveSecondsLeft > 1 ? liveSecondsLeft - 1 : LIVE_POLL_S;
        if (liveRefreshText) liveRefreshText.textContent = `Auto-updates in ${liveSecondsLeft}s`;
      }, 1000);
    }

    async function loadLiveTelemetry() {
      if ($('statusText')) $('statusText').textContent = 'Fetching live NOAA SWPC…';
      if (liveStreamStatus && !lightCard?.querySelector('.live-stream-bar')?.dataset.loaded) {
        liveStreamStatus.textContent = 'Connecting to live NOAA GOES feed…';
      }
      try {
        const res = await fetch('/api/live', { cache: 'no-store' });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const live = await res.json();
        if (live.error) throw new Error(live.error);
        if (!inLiveMode) return;

        const updatedUtc = live.latestTime ? live.latestTime.slice(11, 16) : '';
        const fluxStr = live.currentFlux != null ? Number(live.currentFlux).toExponential(2) : '';

        // Update hero status card with LIVE Sun telemetry & LIVE TEJAS probability
        if ($('latestClass')) $('latestClass').textContent = live.currentClass || '—';
        if ($('latestFlareDesc')) $('latestFlareDesc').textContent = `Live GOES · ${getFlareDescription(live.currentClass)}`;
        updateSolarStatus(live.probM30m);
        if ($('statusText')) $('statusText').textContent = `LIVE NOAA · ${live.currentClass} · ${live.activeRegions.length} ARs`;
        if ($('dateRange')) $('dateRange').textContent = `LIVE 72h · updated ${updatedUtc} UTC`;
        if ($('clock')) $('clock').textContent = updatedUtc;
        setLightCardLive(true, updatedUtc, true);
        if (liveStreamStatus) {
          liveStreamStatus.textContent = `Streaming live NOAA GOES 72h · ${live.currentClass || '—'}${fluxStr ? ` (${fluxStr} W/m²)` : ''}`;
        }
        const barEl = $('liveStreamBar');
        if (barEl) barEl.dataset.loaded = '1';
        startLiveCountdown();

        // Update X-ray timeline with live 3-day GOES + live TEJAS probability track
        const lt = live.light || { t: [], counts: [], xrsb: [] };
        lightChart.setOption({
          series: [
            { data: lt.t.map((t, i) => [t, positive(lt.counts[i])]) },
            { data: [] },
            { data: lt.t.map((t, i) => [t, positive(lt.xrsb[i])]) },
            { data: (live.forecastTrack || []).map(([t, p]) => [t, p]) }
          ]
        });

        // Sync 3D Sun model continuously with live X-ray activity & NOAA Active Regions
        const topAr = (live.activeRegions && live.activeRegions.length) ? live.activeRegions[0] : null;
        startLiveSweep(lt.t, live.flares, topAr);
        const arLabel = topAr ? `${topAr.ar} (${topAr.magClass})` : 'No numbered AR';
        const rotLabel = live.latestTime ? carringtonLongitude(Date.parse(live.latestTime)) : '—';
        const lf = (live.flares && live.flares.length) ? live.flares[0] : null;
        if (window.setSolarLiveState) {
          window.setSolarLiveState({
            currentClass: live.currentClass,
            currentFlux: live.currentFlux,
            solarRotation: rotLabel,
            activeRegion: arLabel,
            latestFlare: lf ? {
              cls: lf.cls,
              startTime: shortClock(lf.start || lf.t),
              peakTime: shortClock(lf.t),
              duration: lf.durMin != null ? lf.durMin : null,
            } : null,
          });
        } else if ($('activeRegionVal')) {
          $('activeRegionVal').textContent = arLabel;
        }

        // Trigger a 3D solar flare arc/wave automatically on live entry and whenever a newer flare arrives
        if (lf && window.triggerSolarFlare) {
          const flareKey = `${lf.t}|${lf.cls}`;
          if (flareKey !== lastLiveFlareKey) {
            lastLiveFlareKey = flareKey;
            window.triggerSolarFlare(lf.cls, {
              startTime: shortClock(lf.start || lf.t),
              peakTime: shortClock(lf.t),
              duration: lf.durMin != null ? lf.durMin : null,
              solarRotation: rotLabel,
              activeRegion: arLabel,
              lon: topAr ? topAr.lon : undefined,
              lat: topAr ? topAr.lat : undefined,
            });
          }
        }

        // Populate event stream with live 7-day NOAA flares + live TEJAS attribution card
        if (lf) {
          $('feedCount').textContent = String(live.flares.length);
          seedFeed(live.flares);
          const highlighted = (activeLiveFlareId && live.flares.find(f => f.id === activeLiveFlareId)) || lf;
          highlightLiveFlare(highlighted);
        }
        if (live.probM30m != null) {
          const livePct = live.probM30m >= 0.01 ? `${(live.probM30m * 100).toFixed(1)}%` : `${(live.probM30m * 100).toFixed(2)}%`;
          const drvHtml = renderDriverPills(live.topDrivers);
          feedEl.insertAdjacentHTML('afterbegin', `
            <div class="feed-card b-M" style="border-left: 3px solid #22c55e">
              <div class="feed-card-header">
                <div class="feed-badge c-M">LIVE</div>
                <h4>Live Risk: ${livePct} (30m M+ Onset)</h4>
              </div>
              <div class="feed-card-grid">
                <div class="feed-grid-item">
                  <span class="lbl">Updated (UTC)</span>
                  <span class="val">${shortDate(live.latestTime)}</span>
                </div>
                <div class="feed-grid-item">
                  <span class="lbl">Current GOES</span>
                  <span class="val text-highlight">${live.currentClass || '—'}</span>
                </div>
                ${drvHtml ? `<div class="feed-grid-item full-width">
                  <span class="lbl">Top drivers</span>
                  ${drvHtml}
                </div>` : ''}
                <div class="feed-grid-item full-width">
                  <span class="lbl">Model</span>
                  <span class="val text-highlight">NOAA SWPC Live · TEJAS Platt-Calibrated L2-Logistic</span>
                </div>
              </div>
            </div>`);
        }
      } catch (err) {
        if (!inLiveMode) return;
        setLightCardLive(true, '', false);
        if (liveStreamStatus) liveStreamStatus.textContent = `Live feed unavailable (${err.message}) — retrying…`;
        if ($('statusText')) $('statusText').textContent = `Live feed unavailable (${err.message})`;
        startLiveCountdown();
      }
    }

    function restoreArchive() {
      inLiveMode = false;
      lastLiveFlareKey = null;
      activeLiveFlareId = null;
      stopLiveSweep();
      clearInterval(liveTimer);
      clearInterval(liveCountdownTimer);
      liveTimer = null;
      liveCountdownTimer = null;
      const barEl = $('liveStreamBar');
      if (barEl) delete barEl.dataset.loaded;
      btnArch.classList.add('active');
      btnLive.classList.remove('active');
      setLightCardLive(false);
      if (window.setSolarLiveState) window.setSolarLiveState(null);
      if (latest.t && $('solarRotationVal')) {
        $('solarRotationVal').textContent = carringtonLongitude(Date.parse(latest.t));
      }
      if ($('activeRegionVal')) {
        $('activeRegionVal').textContent = latest.ar || 'Unassigned';
      }
      if ($('dateRange')) $('dateRange').textContent = `${safe(meta.dateStart)} → ${safe(meta.dateEnd)} · ${safe(meta.nDays, 0)} days`;
      if ($('statusText')) $('statusText').textContent = `${fmtInt.format(k.nFlares || 0)} validated detections`;
      if ($('latestClass')) $('latestClass').textContent = latest.cls || '—';
      if ($('latestFlareDesc')) $('latestFlareDesc').textContent = getFlareDescription(latest.cls);
      updateSolarStatus(initialProb);
      lightChart.setOption({
        series: [
          {
            data: originalLight.t.map((t, i) => [t, positive(originalLight.counts[i])]),
            markLine: {
              silent: true,
              symbol: 'none',
              label: { show: false },
              lineStyle: { color: 'rgba(247,244,234,.72)', width: 1.4 },
              data: [],
            }
          },
          { data: hasHard ? originalLight.t.map((t, i) => [t, positive(originalLight.hard[i])]) : [] },
          { data: originalLight.t.map((t, i) => [t, positive(originalLight.xrsb[i])]) },
          { data: originalFcurve.map(([ms, p]) => [new Date(ms).toISOString(), p]) }
        ]
      });
      $('feedCount').textContent = fmtInt.format(flares.length);
      if ($('activeClass')) {
        $('activeClass').textContent = latest.cls || 'All clear';
        $('activeClass').style.color = classColor[latest.letter] || '#10100f';
      }
      if ($('activeLabel')) $('activeLabel').textContent = 'Latest validated detections';
      seedFeed();
    }

    if (liveRefreshBtn) {
      liveRefreshBtn.addEventListener('click', () => {
        if (!inLiveMode) return;
        loadLiveTelemetry();
        clearInterval(liveTimer);
        liveTimer = setInterval(loadLiveTelemetry, LIVE_POLL_S * 1000);
      });
    }

    btnArch.addEventListener('click', restoreArchive);
    btnLive.addEventListener('click', () => {
      inLiveMode = true;
      lastLiveFlareKey = null;
      btnLive.classList.add('active');
      btnArch.classList.remove('active');
      playing = false;
      setLightCardLive(true, '', false);
      loadLiveTelemetry();
      clearInterval(liveTimer);
      liveTimer = setInterval(loadLiveTelemetry, LIVE_POLL_S * 1000);
    });
  })();
})();
