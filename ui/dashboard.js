// 结果区的四张图。蓝色只代表"这套房子"，其余数据一律用灰色。
const SVG = 'http://www.w3.org/2000/svg';
const DURATION = 260;
const views = new WeakMap();

const el = (tag, attrs = {}, text) => {
  const node = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
};
const div = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
};
const scale = (d0, d1, r0, r1) => v => r0 + (v - d0) / (d1 - d0) * (r1 - r0);
const wan = (v, data) => v >= data.max ? `${data.max} 万以上` : v <= data.min ? `${data.min} 万以下` : `${Math.round(v)} 万`;
const signed = v => `${v >= 0 ? '+' : '−'}${Math.abs(Math.round(v))}`;

// 数值逐帧过渡；长度不同的数组和真实房屋散点直接切换
function mix(a, b, t, key) {
  if (key === 'homes') return b;
  if (typeof a === 'number' && typeof b === 'number') return a + (b - a) * t;
  if (Array.isArray(a) && Array.isArray(b)) return a.length === b.length ? b.map((v, i) => mix(a[i], v, t)) : b;
  if (a && b && typeof a === 'object' && typeof b === 'object' && !Array.isArray(b))
    return Object.fromEntries(Object.entries(b).map(([k, v]) => [k, mix(a[k], v, t, k)]));
  return b;
}

function build(root) {
  root.replaceChildren();
  const panel = cls => root.appendChild(div('section', `panel ${cls}`));
  const price = panel('price');
  const parts = { summary: div('div', 'summary'), number: div('div', 'number'), facts: div('dl', 'facts'), toggle: div('button', 'toggle') };
  parts.toggle.type = 'button';
  price.append(parts.summary, parts.number, parts.facts, parts.toggle);
  for (const [key, cls] of [['market', 'market'], ['breakdown', 'breakdown'], ['whatIf', 'what-if'], ['areaCurve', 'area']]) {
    const box = panel(cls);
    const plot = div('div', 'plot');
    parts[key] = { title: div('h3'), note: div('p', 'note'), svg: el('svg', { role: 'img' }) };
    plot.append(parts[key].svg);
    box.append(parts[key].title, parts[key].note, plot);
  }
  parts.tip = root.appendChild(div('div', 'tip'));
  parts.bar = root.appendChild(div('div', 'bar'));
  return parts;
}

function tooltip(root, tip, node, value, label) {
  const show = event => {
    tip.replaceChildren(div('b', '', value), document.createTextNode(label));
    const box = root.getBoundingClientRect();
    const mark = node.getBoundingClientRect();
    const x = (event.clientX || mark.left + mark.width / 2) - box.left;
    const y = (event.clientY || mark.top) - box.top;
    tip.classList.add('on');
    tip.style.left = `${Math.max(0, Math.min(x + 14, box.width - tip.offsetWidth - 4))}px`;
    tip.style.top = `${y - tip.offsetHeight - 12 < 0 ? y + 18 : y - tip.offsetHeight - 12}px`;
  };
  node.addEventListener('pointermove', show);
  node.addEventListener('pointerleave', () => tip.classList.remove('on'));
}

// 估价下方的明细，点按钮在"估价明细"和"误差说明"之间原地切换
function drawPrice(parts, data, showAccuracy) {
  const { price, low, high, at_max, at_min } = data.result;
  const number = at_max ? data.max : at_min ? data.min : Math.round(price);
  const unit = at_max ? '万元以上' : at_min ? '万元以下' : '万元';
  parts.summary.textContent = data.summary;
  parts.number.replaceChildren(document.createTextNode(number), div('small', '', unit));
  const outside = low >= data.max || high <= data.min;
  const range = outside ? `${data.min}～${data.max} 万，更${at_max ? '高' : '低'}的无法细分`
    : low <= data.min ? `不超过 ${Math.round(high)} 万`
    : high >= data.max ? `不低于 ${Math.round(low)} 万`
    : `${Math.round(low)}～${Math.round(high)} 万`;
  const facts = [[outside ? '数据范围' : '90% 可能', range]];
  if (!at_max && !at_min) facts.push(['单价', `${Math.round(price * 1e4 / data.area).toLocaleString('en-US')} 元/㎡`]);
  facts.push(['面积', `${+data.area.toFixed(1)} ㎡，套内 ${Math.round(data.interior)} ㎡`]);
  parts.facts.replaceChildren(...(showAccuracy ? data.accuracy : facts).flatMap(([k, v]) => [div('dt', '', k), div('dd', '', v)]));
  parts.toggle.textContent = showAccuracy ? '返回估价明细' : '这个估价有多准？';
  parts.toggle.setAttribute('aria-pressed', String(showAccuracy));
  parts.bar.replaceChildren(div('span', '', data.summary), div('b', '', `${number} ${unit}`));
}

function drawMarket(svg, data, w, h, hint) {
  const { bins, below, above } = data.market;
  const slot = w / (bins.length + 3);
  const base = h - 24, top = 26;
  const x = scale(data.min, data.max, slot * 1.5, slot * (bins.length + 1.5));
  const y = scale(0, Math.max(...bins, below, above, 1), base, top);
  const { price, low, high, at_max, at_min } = data.result;
  const column = (left, count, inRange, label) => {
    const height = Math.max(base - y(count), count > 0 ? 1.5 : 0);
    svg.append(el('path', { d: roundTop(left + 1, base - height, slot - 2, height), fill: inRange ? 'var(--own-tint)' : 'var(--mark)' }));
    const hit = el('rect', { x: left, y: top, width: slot, height: base - top, class: 'hit' });
    hint(hit, `${Math.round(count).toLocaleString('en-US')} 套`, label);
    svg.append(hit);
  };
  column(0, below, low <= data.min, `总价不高于 ${data.min} 万`);
  bins.forEach((count, i) => {
    const from = data.min + i * data.binWidth, middle = from + data.binWidth / 2;
    column(x(from), count, middle >= low && middle <= high, `总价 ${from}～${from + data.binWidth} 万`);
  });
  column(slot * (bins.length + 2), above, high >= data.max, `总价不低于 ${data.max} 万`);
  svg.append(el('path', { d: `M0 ${base + .5}H${w}`, stroke: 'var(--line)' }));
  svg.append(el('text', { x: slot / 2, y: h - 6, 'text-anchor': 'middle' }, `≤${data.min}`));
  svg.append(el('text', { x: w - slot / 2, y: h - 6, 'text-anchor': 'middle' }, `≥${data.max}`));
  for (let v = data.min + 100; v < data.max; v += 100)
    svg.append(el('text', { x: x(v), y: h - 6, 'text-anchor': 'middle' }, `${v} 万`));

  const at = at_max ? w - slot / 2 : at_min ? slot / 2 : x(price);
  const anchor = at < 50 ? 'start' : at > w - 50 ? 'end' : 'middle';
  svg.append(el('path', { d: `M${at} ${top - 6}V${base}`, stroke: 'var(--own)', 'stroke-width': 2 }));
  svg.append(el('text', { x: at, y: 13, class: 'own', 'text-anchor': anchor }, '这套房子'));
}

const roundTop = (x, y, w, h) => {
  const r = Math.min(3, w / 2, h);
  return `M${x} ${y + h}V${y + r}Q${x} ${y} ${x + r} ${y}H${x + w - r}Q${x + w} ${y} ${x + w} ${y + r}V${y + h}Z`;
};

function drawBreakdown(svg, data, w, h, hint) {
  const { typical, final, steps } = data.breakdown;
  const values = [typical, ...steps.map(s => s.to)];
  const lo = Math.min(...values), hi = Math.max(...values);
  const names = 62, row = h / (steps.length + 2), bar = Math.min(10, row * .45);
  const x = scale(lo, hi, names + 34, w - 44);
  const middle = i => row * (i + .5);
  const total = (i, value, label, own) => {
    svg.append(el('text', { x: 0, y: middle(i) + 4, class: own ? 'own' : 'strong' }, label));
    svg.append(el('circle', { cx: x(value), cy: middle(i), r: 5, fill: own ? 'var(--own)' : 'var(--faint)' }));
    const right = x(value) < w - 90;
    svg.append(el('text', { x: x(value) + (right ? 11 : -11), y: middle(i) + 4, class: own ? 'own' : 'strong',
      'text-anchor': right ? 'start' : 'end' }, own ? wan(value, data) : `${Math.round(value)} 万`));
  };
  total(0, typical, '典型房屋', false);
  steps.forEach((s, i) => {
    const y = middle(i + 1), up = s.to >= s.from;
    const left = Math.min(x(s.from), x(s.to)), width = Math.max(Math.abs(x(s.to) - x(s.from)), 1.5);
    svg.append(el('path', { d: `M${x(s.from)} ${middle(i)}V${y}`, stroke: 'var(--mark)' }));
    svg.append(el('rect', { x: left, y: y - bar / 2, width, height: bar, rx: Math.min(2, width / 2), fill: up ? 'var(--up)' : 'var(--down)' }));
    svg.append(el('text', { x: 0, y: y + 4, class: 'strong' }, s.name));
    svg.append(el('text', { x: up ? left + width + 6 : left - 6, y: y + 4, 'text-anchor': up ? 'start' : 'end' },
      Math.abs(s.to - s.from) < .5 ? '0' : signed(s.to - s.from)));
    const hit = el('rect', { x: 0, y: y - row / 2, width: w, height: row, class: 'hit' });
    hint(hit, `${signed(s.to - s.from)} 万（${signed(s.ratio * 100)}%）`, `${s.name}：${Math.round(s.from)} 万 → ${Math.round(s.to)} 万`);
    svg.append(hit);
  });
  svg.append(el('path', { d: `M${x(final)} ${middle(steps.length)}V${middle(steps.length + 1)}`, stroke: 'var(--mark)' }));
  total(steps.length + 1, final, '这套房子', true);
}

function drawWhatIf(svg, data, w, h, hint) {
  const { rows } = data.whatIf;
  const names = 48, head = 24, row = (h - head) / rows.length;
  const x = scale(data.min, data.max, names + 50, w - 52);
  const own = x(data.result.price);
  svg.append(el('path', { d: `M${own} ${head - 4}V${h}`, stroke: 'var(--own)', 'stroke-width': 1.5, opacity: .55 }));
  const anchor = own > w - 90 ? 'end' : 'middle';
  svg.append(el('text', { x: own, y: 13, class: 'own', 'text-anchor': anchor }, `现在 ${wan(data.result.price, data)}`));
  rows.forEach((r, i) => {
    const y = head + row * (i + .5);
    svg.append(el('text', { x: 0, y: y + 4, class: 'strong' }, r.name));
    svg.append(el('path', { d: `M${x(r.low)} ${y}H${x(r.high)}`, stroke: 'var(--mark)', 'stroke-width': r.options.length ? 2 : 6, 'stroke-linecap': 'round' }));
    svg.append(el('text', { x: x(r.low) - 10, y: y + 4, class: 'end halo', 'text-anchor': 'end' }, r.lowName));
    if (r.highName !== r.lowName) svg.append(el('text', { x: x(r.high) + 10, y: y + 4, class: 'end halo' }, r.highName));
    const line = el('rect', { x: 0, y: y - row / 2, width: w, height: row, class: 'hit' });
    hint(line, `${wan(r.low, data)} ～ ${wan(r.high, data)}`, `${r.name}：从${r.lowName}到${r.highName}`);
    svg.append(line);
    r.options.filter(o => !o.current).forEach(o => {
      const dot = el('circle', { cx: x(o.price), cy: y, r: 4, fill: 'var(--faint)', stroke: '#fff', 'stroke-width': 1.5 });
      const hit = el('circle', { cx: x(o.price), cy: y, r: Math.min(11, row / 2), class: 'hit' });
      hint(hit, wan(o.price, data), `${r.name}换成${o.name}`);
      svg.append(dot, hit);
    });
    svg.append(el('circle', { cx: own, cy: y, r: 5, fill: 'var(--own)', stroke: '#fff', 'stroke-width': 1.5, 'pointer-events': 'none' }));
  });
}

function drawAreaCurve(svg, data, w, h, hint) {
  const { curve, homes } = data.areaCurve;
  const x = scale(60, 200, 36, w - 10), y = scale(data.min, data.max, h - 26, 12);
  for (let v = data.min; v <= data.max; v += 100) {
    svg.append(el('path', { d: `M36 ${Math.round(y(v)) + .5}H${w}`, stroke: 'var(--line)' }));
    svg.append(el('text', { x: 0, y: y(v) + 4 }, v === data.max ? `≥${v}` : v === data.min ? `≤${v}` : v));
  }
  for (const a of [60, 100, 150, 200])
    svg.append(el('text', { x: x(a), y: h - 6, 'text-anchor': a === 200 ? 'end' : 'middle' }, `${a} ㎡`));
  const line = key => curve.map(p => `${x(p.area).toFixed(1)} ${y(p[key]).toFixed(1)}`);
  svg.append(el('path', { d: `M${line('high').join('L')}L${line('low').reverse().join('L')}Z`, fill: 'var(--own)', opacity: .09 }));
  homes.forEach(p => svg.append(el('circle', { cx: x(p.area), cy: y(p.price), r: 3.2, fill: 'var(--faint)', opacity: .75 })));
  svg.append(el('path', { d: `M${line('price').join('L')}`, fill: 'none', stroke: 'var(--own)', 'stroke-width': 2, 'stroke-linejoin': 'round' }));
  const cx = x(data.area), cy = y(data.result.price);
  svg.append(el('circle', { cx, cy, r: 6, fill: 'var(--own)', stroke: '#fff', 'stroke-width': 2 }));
  const left = cx > 88;
  svg.append(el('text', { x: cx + (left ? -11 : 11), y: Math.max(cy - 9, 12), class: 'own halo', 'text-anchor': left ? 'end' : 'start' }, '这套房子'));

  // 指针不必对准小圆点，自动取最近的一套
  const ring = svg.appendChild(el('circle', { r: 6, fill: 'none', stroke: 'var(--ink)', 'stroke-width': 1.5, visibility: 'hidden' }));
  const hit = el('rect', { x: 36, y: 0, width: Math.max(w - 36, 0), height: h - 26, fill: 'transparent' });
  hint(hit, '', '', event => {
    const box = svg.getBoundingClientRect(), px = event.clientX - box.left, py = event.clientY - box.top;
    let best = null, distance = 30;
    for (const p of homes) {
      const d = Math.hypot(x(p.area) - px, y(p.price) - py);
      if (d < distance) [best, distance] = [p, d];
    }
    ring.setAttribute('visibility', best ? 'visible' : 'hidden');
    if (!best) return null;
    ring.setAttribute('cx', x(best.area));
    ring.setAttribute('cy', y(best.price));
    return [`${wan(best.price, data)} · ${Math.round(best.area)} ㎡`, best.text];
  }, () => ring.setAttribute('visibility', 'hidden'));
  svg.append(hit);
}

const CHARTS = { market: drawMarket, breakdown: drawBreakdown, whatIf: drawWhatIf, areaCurve: drawAreaCurve };

function render(view, data) {
  const { root, parts } = view;
  parts.tip.classList.remove('on');
  drawPrice(parts, data, view.showAccuracy);
  const hint = (node, value, label, lookup, leave) => {
    if (!lookup) return tooltip(root, parts.tip, node, value, label);
    node.addEventListener('pointermove', event => {
      const found = lookup(event);
      if (!found) return parts.tip.classList.remove('on');
      const box = root.getBoundingClientRect();
      parts.tip.replaceChildren(div('b', '', found[0]), document.createTextNode(found[1]));
      parts.tip.classList.add('on');
      const px = event.clientX - box.left, py = event.clientY - box.top;
      parts.tip.style.left = `${Math.max(0, Math.min(px + 14, box.width - parts.tip.offsetWidth - 4))}px`;
      parts.tip.style.top = `${py - parts.tip.offsetHeight - 12}px`;
    });
    node.addEventListener('pointerleave', () => { parts.tip.classList.remove('on'); leave(); });
  };
  for (const [key, draw] of Object.entries(CHARTS)) {
    const { title, note, svg } = parts[key];
    title.textContent = data[key].title;
    note.textContent = data[key].note;
    svg.setAttribute('aria-label', `${data[key].title}。${data[key].note}`);
    const { width, height } = svg.parentNode.getBoundingClientRect();
    svg.replaceChildren();
    if (width > 0 && height > 0) draw(svg, data, width, height, hint);
  }
}

export default function ({ data, parentElement }) {
  const root = parentElement.querySelector('.dash');
  let view = views.get(root);
  if (!view) {
    view = { root, parts: build(root), shown: null, frame: 0, showAccuracy: false };
    views.set(root, view);
    view.parts.toggle.addEventListener('click', () => {
      view.showAccuracy = !view.showAccuracy;
      drawPrice(view.parts, view.shown, view.showAccuracy);
    });
    view.resize = new ResizeObserver(() => view.shown && !view.frame && render(view, view.shown));
    view.resize.observe(root);
  }
  cancelAnimationFrame(view.frame);
  view.frame = 0;
  const from = view.shown;
  if (!from || matchMedia('(prefers-reduced-motion: reduce)').matches) {
    view.shown = data;
    render(view, data);
  } else {
    const start = performance.now();
    const step = now => {
      const t = Math.min((now - start) / DURATION, 1);
      view.shown = t < 1 ? mix(from, data, 1 - (1 - t) ** 3) : data;
      render(view, view.shown);
      view.frame = t < 1 ? requestAnimationFrame(step) : 0;
    };
    view.frame = requestAnimationFrame(step);
  }
  return () => { cancelAnimationFrame(view.frame); view.resize.disconnect(); views.delete(root); };
}
