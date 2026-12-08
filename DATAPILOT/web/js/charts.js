// ECharts option builders. Colours come from CSS variables so charts follow the light/dark theme.
const live = new Set();
export function css(v) { return getComputedStyle(document.documentElement).getPropertyValue(v).trim(); }
export function pal() {
  const light = document.documentElement.dataset.theme === "light";
  return light ? ["#5a49ee", "#0f9d8f", "#e0821b", "#d6336c", "#1f78c8", "#5f9e1a", "#8a45d6", "#c2410c"]
               : ["#8a7bff", "#2dd4bf", "#f5b84b", "#ff6b9a", "#5cb8ff", "#a3e635", "#c084fc", "#fb923c"];
}
const base = () => ({
  textStyle: { fontFamily: "Manrope, system-ui, sans-serif", color: css("--text2") },
  animationDuration: 600, animationEasing: "cubicOut",
  grid: { left: 12, right: 18, top: 36, bottom: 8, containLabel: true },
  tooltip: { backgroundColor: css("--surface3"), borderColor: css("--line2"), textStyle: { color: css("--text"), fontSize: 12.5 }, extraCssText: "border-radius:10px;box-shadow:0 12px 30px -10px #000;padding:9px 12px" },
});
const ax = (name, o = {}) => ({
  name, nameLocation: "middle", nameGap: o.gap ?? 34, nameTextStyle: { color: css("--mut"), fontWeight: 600, fontSize: 12 },
  axisLine: { lineStyle: { color: css("--line2") } }, axisTick: { show: false },
  axisLabel: { color: css("--mut"), fontSize: 11.5 }, splitLine: { lineStyle: { color: css("--line") } }, ...o,
});
const nf = (v) => typeof v !== "number" ? v : Math.abs(v) >= 1000 ? v.toLocaleString(undefined, { maximumFractionDigits: 0 }) : +v.toFixed(3);

export function mount(el, option) {
  let c = echarts.getInstanceByDom(el);
  if (c) c.dispose();
  c = echarts.init(el, null, { renderer: "canvas" });
  c.setOption(option);
  live.add(c);
  if (!el._ro) { el._ro = new ResizeObserver(() => { try { c.resize(); } catch {} }); el._ro.observe(el); }
  return c;
}
export function disposeAll() { live.forEach(c => { try { c.dispose(); } catch {} }); live.clear(); }

export function build(d) {
  const P = pal(), B = base();
  switch (d.type) {
    case "histogram": {
      const mids = d.counts.map((_, i) => (d.edges[i] + d.edges[i + 1]) / 2);
      const w = d.edges[1] - d.edges[0];
      const series = [{ type: "bar", name: "Count", data: d.counts.map((c, i) => [mids[i], c]), barWidth: "94%", itemStyle: { color: P[0], opacity: .85, borderRadius: [4, 4, 0, 0] }, emphasis: { itemStyle: { opacity: 1 } },
        markLine: { symbol: "none", silent: true, label: { color: css("--text2"), fontSize: 11 }, lineStyle: { type: "dashed", color: P[2] }, data: [{ xAxis: d.stats.mean, name: "mean", label: { formatter: "mean" } }, { xAxis: d.stats.median, name: "median", lineStyle: { color: P[1], type: "dashed" }, label: { formatter: "median", position: "insideEndBottom" } }] } }];
      if (d.kde) series.push({ type: "line", name: "Density (KDE)", data: d.kde, smooth: true, symbol: "none", lineStyle: { width: 2.5, color: P[1] }, z: 5 });
      return { ...B, tooltip: { ...B.tooltip, trigger: "axis", valueFormatter: nf }, legend: { top: 0, right: 0, textStyle: { color: css("--mut") }, icon: "roundRect" },
        xAxis: ax(d.column, { type: "value", scale: true, min: d.edges[0] - w * .1, max: d.edges[d.edges.length - 1] + w * .1, splitLine: { show: false } }), yAxis: ax("Frequency", { type: "value", gap: 44 }), series };
    }
    case "box": {
      const g = d.groups; const names = g.map(x => x.name);
      const out = []; g.forEach((x, i) => x.outliers.forEach(v => out.push([i, v])));
      return { ...B, tooltip: { ...B.tooltip, trigger: "item" },
        xAxis: ax("", { type: "category", data: names, splitLine: { show: false }, axisLabel: { color: css("--text2"), interval: 0, hideOverlap: true } }), yAxis: ax(d.column, { type: "value", scale: true, gap: 50 }),
        series: [{ type: "boxplot", data: g.map(x => [x.min, x.q1, x.median, x.q3, x.max]), itemStyle: { color: P[0] + "33", borderColor: P[0], borderWidth: 2 }, boxWidth: [10, 56],
          tooltip: { formatter: p => { const x = g[p.dataIndex]; return `<b>${x.name}</b><br/>n = ${x.n}<br/>max ${nf(x.max)}<br/>Q3 ${nf(x.q3)}<br/>median <b>${nf(x.median)}</b><br/>Q1 ${nf(x.q1)}<br/>min ${nf(x.min)}`; } } },
          { type: "scatter", data: out, symbolSize: 7, itemStyle: { color: P[3], opacity: .8 }, tooltip: { formatter: p => `outlier: ${nf(p.value[1])}` } }] };
    }
    case "bar": {
      const rev = [...d.categories].reverse(), cs = [...d.counts].reverse(), ps = [...d.pct].reverse();
      return { ...B, grid: { ...B.grid, left: 8 }, tooltip: { ...B.tooltip, trigger: "axis", axisPointer: { type: "shadow" }, formatter: p => `<b>${p[0].name}</b><br/>${p[0].value.toLocaleString()} rows · ${ps[p[0].dataIndex]}%` },
        xAxis: ax("Rows", { type: "value", gap: 28 }), yAxis: ax("", { type: "category", data: rev, axisLabel: { color: css("--text2"), width: 150, overflow: "truncate" }, splitLine: { show: false } }),
        series: [{ type: "bar", data: cs, barMaxWidth: 26, itemStyle: { borderRadius: [0, 6, 6, 0], color: new echarts.graphic.LinearGradient(0, 0, 1, 0, [{ offset: 0, color: P[0] + "88" }, { offset: 1, color: P[0] }]) }, label: { show: true, position: "right", color: css("--mut"), fontSize: 11.5, formatter: p => `${ps[p.dataIndex]}%` } }] };
    }
    case "scatter": {
      const s = d.series.map((x, i) => ({ type: "scatter", name: x.name, data: x.data, symbolSize: 8, itemStyle: { color: P[i % P.length], opacity: .62 }, emphasis: { itemStyle: { opacity: 1, borderColor: "#fff", borderWidth: 1 } } }));
      if (d.trend) s.push({ type: "line", name: "Trend", data: d.trend, symbol: "none", lineStyle: { color: css("--text2"), type: "dashed", width: 2 }, z: 6, silent: true });
      return { ...B, tooltip: { ...B.tooltip, trigger: "item", formatter: p => p.seriesName === "Trend" ? "Linear trend" : `${p.marker}${d.hue ? p.seriesName + "<br/>" : ""}${d.x}: <b>${nf(p.value[0])}</b><br/>${d.y}: <b>${nf(p.value[1])}</b>` },
        legend: d.series.length > 1 || d.trend ? { top: 0, type: "scroll", textStyle: { color: css("--mut") } } : undefined,
        xAxis: ax(d.x, { type: "value", scale: true, splitLine: { show: false } }), yAxis: ax(d.y, { type: "value", scale: true, gap: 52 }),
        dataZoom: [{ type: "inside", xAxisIndex: 0 }, { type: "inside", yAxisIndex: 0 }], series: s };
    }
    case "heatmap": return heat(d.labels, d.matrix, B);
    case "compare": {
      return { ...B, tooltip: { ...B.tooltip, trigger: "axis" }, legend: { top: 0, right: 0, textStyle: { color: css("--mut") }, icon: "roundRect" },
        xAxis: ax("Standardised value (z-score)", { type: "category", data: d.grid.map(v => +v.toFixed(2)), boundaryGap: false, axisLabel: { color: css("--mut"), interval: 14 }, splitLine: { show: false } }), yAxis: ax("Density", { type: "value", gap: 40 }),
        series: [d.c1, d.c2].map((n, i) => ({ type: "line", name: n, smooth: true, symbol: "none", data: i ? d.d2 : d.d1, lineStyle: { width: 2.5, color: P[i] }, areaStyle: { color: P[i], opacity: .16 } })) };
    }
    case "missing": {
      const n = d.columns.length; const cols = [...d.columns].reverse(), pc = [...d.pct].reverse(), ct = [...d.counts].reverse();
      return { ...B, grid: { ...B.grid, left: 8 }, tooltip: { ...B.tooltip, trigger: "axis", axisPointer: { type: "shadow" }, formatter: p => `<b>${p[0].name}</b><br/>${ct[p[0].dataIndex].toLocaleString()} missing · ${pc[p[0].dataIndex]}%` },
        xAxis: ax("% missing", { type: "value", max: v => Math.max(5, Math.ceil(v.max / 5) * 5), gap: 28 }), yAxis: ax("", { type: "category", data: cols, axisLabel: { color: css("--text2") }, splitLine: { show: false } }),
        series: [{ type: "bar", data: pc.map(v => ({ value: v, itemStyle: { color: v > 20 ? P[3] : v > 0 ? P[2] : P[1] } })), barMaxWidth: 20, itemStyle: { borderRadius: [0, 5, 5, 0] }, label: { show: true, position: "right", color: css("--mut"), formatter: p => p.value ? p.value + "%" : "complete" } }] };
    }
  }
  throw new Error("Unknown chart type " + d.type);
}

export function heat(labels, matrix, B = base(), opts = {}) {
  const data = []; matrix.forEach((r, y) => r.forEach((v, x) => data.push([x, y, v == null ? null : +v.toFixed(3)])));
  const light = document.documentElement.dataset.theme === "light";
  const mid = light ? "#f4f5fa" : "#171d2e";
  return { ...B, grid: { left: 8, right: 70, top: 10, bottom: 8, containLabel: true },
    tooltip: { ...B.tooltip, formatter: p => `${labels[p.value[1]]} × ${labels[p.value[0]]}<br/><b>${p.value[2]}</b>` },
    xAxis: { type: "category", data: labels, splitArea: { show: false }, axisLabel: { color: css("--text2"), rotate: labels.length > 6 ? 35 : 0, interval: 0 }, axisLine: { show: false }, axisTick: { show: false } },
    yAxis: { type: "category", data: labels, inverse: true, axisLabel: { color: css("--text2"), interval: 0 }, axisLine: { show: false }, axisTick: { show: false } },
    visualMap: { min: -1, max: 1, calculable: false, orient: "vertical", right: 4, top: "center", itemHeight: 160, textStyle: { color: css("--mut") }, inRange: { color: ["#3b82f6", mid, "#f43f5e"] } },
    series: [{ type: "heatmap", data, itemStyle: { borderColor: css("--surface"), borderWidth: 2, borderRadius: 4 }, label: { show: labels.length <= 12, color: css("--text"), fontSize: 11.5, fontFamily: "Plex Mono" }, emphasis: { itemStyle: { borderColor: css("--text"), borderWidth: 1 } } }] };
}

export function simpleBar(cats, vals, { horizontal = true, name = "", color, fmtv = nf } = {}) {
  const P = pal(), B = base(); const rc = horizontal ? [...cats].reverse() : cats, rv = horizontal ? [...vals].reverse() : vals;
  const val = ax(name, { type: "value", gap: 30, splitLine: { lineStyle: { color: css("--line") } } }), cat = ax("", { type: "category", data: rc, splitLine: { show: false }, axisLabel: { color: css("--text2"), interval: 0, width: 130, overflow: "truncate" } });
  return { ...B, grid: { ...B.grid, left: 8, right: 48 }, tooltip: { ...B.tooltip, trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: fmtv },
    xAxis: horizontal ? val : cat, yAxis: horizontal ? cat : val,
    series: [{ type: "bar", data: rv, barMaxWidth: 24, itemStyle: { color: color || P[0], borderRadius: horizontal ? [0, 6, 6, 0] : [6, 6, 0, 0] }, label: { show: true, position: horizontal ? "right" : "top", color: css("--mut"), fontSize: 11.5, formatter: p => fmtv(p.value) } }] };
}

export function donut(items) {
  const P = pal(), B = base();
  return { ...B, grid: undefined, tooltip: { ...B.tooltip, trigger: "item" }, legend: { bottom: 0, textStyle: { color: css("--mut") }, icon: "circle", itemWidth: 8 },
    series: [{ type: "pie", radius: ["52%", "72%"], center: ["50%", "40%"], padAngle: 3, itemStyle: { borderRadius: 7 }, label: { show: false }, data: items.filter(i => i.value > 0).map((i, k) => ({ ...i, itemStyle: { color: i.color || P[k % P.length] } })) }] };
}
export const colors = { numeric: () => pal()[4], categorical: () => pal()[0], datetime: () => pal()[2], boolean: () => pal()[1] };
