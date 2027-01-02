// Small SVG charts. Every chart redraws itself when its width changes.
const NS = "http://www.w3.org/2000/svg";

export function svg(name, attributes = {}, ...children) {
  const node = document.createElementNS(NS, name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  node.append(...children);
  return node;
}

export function html(name, attributes = {}, ...children) {
  const node = document.createElement(name);
  for (const [key, value] of Object.entries(attributes)) {
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (value === true) node.setAttribute(key, "");
    else if (value !== false && value != null) node.setAttribute(key, value);
  }
  node.append(...children.flat().filter((child) => child != null && child !== false));
  return node;
}

// Red and green are hard to tell apart for some people, so the right fencer also gets
// dashed lines and square markers.
export const LOOKS = {
  left: { colour: "var(--left)", dash: "", name: "Left fencer" },
  right: { colour: "var(--right)", dash: "7 4", name: "Right fencer" },
  scorer: { colour: "var(--accent)", dash: "", name: "Fencer who scored" },
  opponent: { colour: "var(--muted)", dash: "7 4", name: "Opponent" },
  gap: { colour: "var(--ink)", dash: "", name: "Distance" },
};

export function lineKey(look) {
  const line = svg("line", { x1: 0, x2: 22, y1: 6, y2: 6, "stroke-width": 2.5 });
  line.style.stroke = look.colour;
  line.setAttribute("stroke-dasharray", look.dash);
  return svg("svg", { viewBox: "0 0 22 12", "aria-hidden": "true" }, line);
}

export function marker(side, x, y, filled, size = 5) {
  const shape = side === "left"
    ? svg("circle", { cx: x, cy: y, r: size })
    : svg("rect", { x: x - size + 0.5, y: y - size + 0.5, width: 2 * size - 1, height: 2 * size - 1 });
  shape.style.fill = filled ? LOOKS[side].colour : "var(--surface)";
  shape.style.stroke = LOOKS[side].colour;
  shape.setAttribute("stroke-width", 2);
  return shape;
}

function redrawOnResize(holder, draw) {
  let width = 0;
  new ResizeObserver(() => {
    const now = Math.round(holder.clientWidth);
    if (now && now !== width) draw((width = now));
  }).observe(holder);
}

function niceStep(top) {
  return [0.25, 0.5, 1, 2, 5].find((step) => top / step <= 4.5) ?? 10;
}

const show = (value) => (value == null ? "not measured" : value.toFixed(2));

// Lines over the two seconds before a touch. Gaps are left where nothing was measured.
// Returns { node, point(seconds) }, where point() moves the vertical line.
export function lineChart({ title, times, series, top, starts = [], onPoint }) {
  const reading = html("div", { class: "reading" });
  const holder = html("div");
  const node = html("div", { class: "chart" }, html("h3", {}, title), reading, holder);
  const height = 150, edge = { left: 34, right: 10, top: 8, bottom: 24 };
  let hairline, across, at = null;

  function read() {
    reading.replaceChildren();
    const i = at == null ? -1 : nearest(at);
    for (const { look, values } of series) {
      const label = series.length > 1 ? look.name : "";
      reading.append(html("span", { class: "key" }, series.length > 1 && lineKey(look),
        i >= 0 && html("b", {}, show(values[i])), label));
    }
    if (i >= 0) reading.append(html("span", {}, `${Math.abs(times[i]).toFixed(2)} s before`));
  }
  function nearest(seconds) {
    let best = 0;
    times.forEach((time, i) => {
      if (Math.abs(time - seconds) < Math.abs(times[best] - seconds)) best = i;
    });
    return best;
  }
  function point(seconds) {
    at = seconds;
    read();
    if (!hairline) return;
    hairline.style.display = seconds == null ? "none" : "";
    if (seconds != null) {
      const x = across(Math.max(-2, Math.min(0, seconds)));
      hairline.setAttribute("x1", x);
      hairline.setAttribute("x2", x);
    }
  }
  redrawOnResize(holder, (width) => {
    across = (time) => edge.left + ((time + 2) / 2) * (width - edge.left - edge.right);
    const up = (value) => height - edge.bottom - (value / top) * (height - edge.top - edge.bottom);
    const picture = svg("svg", { viewBox: `0 0 ${width} ${height}`, height, role: "img", "aria-label": title });
    const step = niceStep(top);
    for (let value = 0; value <= top; value += step) {
      picture.append(svg("line", { class: "grid", x1: edge.left, x2: width - edge.right, y1: up(value), y2: up(value) }));
      const label = svg("text", { x: edge.left - 6, y: up(value) + 4, "text-anchor": "end" });
      label.textContent = value;
      picture.append(label);
    }
    for (const time of [-2, -1.5, -1, -0.5, 0]) {
      const anchor = time === 0 ? "end" : time === -2 ? "start" : "middle";
      const label = svg("text", { x: across(time), y: height - 6, "text-anchor": anchor });
      label.textContent = time === 0 ? "touch" : `${time} s`.replace("-", "−");
      picture.append(label);
    }
    for (const { look, time } of starts) {
      const line = svg("line", { x1: across(time), x2: across(time), y1: edge.top, y2: height - edge.bottom, "stroke-width": 1.25, "stroke-dasharray": look.dash && "3 3", opacity: 0.75 });
      line.style.stroke = look.colour;
      picture.append(line);
    }
    for (const { look, values } of series) {
      let path = "", drawing = false;
      values.forEach((value, i) => {
        if (value == null) return void (drawing = false);
        path += `${drawing ? "L" : "M"}${across(times[i]).toFixed(1)} ${up(Math.min(value, top)).toFixed(1)}`;
        drawing = true;
      });
      const line = svg("path", { d: path, fill: "none", "stroke-width": 2, "stroke-linejoin": "round", "stroke-dasharray": look.dash });
      line.style.stroke = look.colour;
      picture.append(line);
    }
    hairline = svg("line", { y1: edge.top, y2: height - edge.bottom, "stroke-width": 1.25 });
    hairline.style.stroke = "var(--ink)";
    picture.append(hairline);
    const pointed = (event) => {
      const x = event.clientX - picture.getBoundingClientRect().left;
      const time = ((x - edge.left) / (width - edge.left - edge.right)) * 2 - 2;
      onPoint(Math.max(-2, Math.min(0, time)));
    };
    picture.addEventListener("pointermove", pointed);
    picture.addEventListener("pointerdown", pointed);
    holder.replaceChildren(picture);
    point(at);
  });
  read();
  return { node, point };
}

// Both fencers' values for every touch, in order. A filled marker scored.
export function touchChart({ title, rows, onChoose }) {
  const reading = html("div", { class: "reading" }, "Point at a touch to read it. Click to open it.");
  const holder = html("div");
  const height = 190, edge = { left: 34, right: 10, top: 10, bottom: 24 };
  const top = Math.max(0.5, ...rows.flatMap((row) => [row.left ?? 0, row.right ?? 0])) * 1.08;
  redrawOnResize(holder, (width) => {
    const slot = (width - edge.left - edge.right) / rows.length;
    const up = (value) => height - edge.bottom - (value / top) * (height - edge.top - edge.bottom);
    const picture = svg("svg", { viewBox: `0 0 ${width} ${height}`, height, role: "group", "aria-label": title });
    for (let value = 0, step = niceStep(top); value <= top; value += step) {
      picture.append(svg("line", { class: "grid", x1: edge.left, x2: width - edge.right, y1: up(value), y2: up(value) }));
      const label = svg("text", { x: edge.left - 6, y: up(value) + 4, "text-anchor": "end" });
      label.textContent = value;
      picture.append(label);
    }
    const every = Math.ceil(20 / slot);
    rows.forEach((row, i) => {
      const x = edge.left + slot * (i + 0.5);
      const group = svg("g", { class: "dot", tabindex: 0, role: "button", "aria-label": `Touch ${row.touch}: left ${show(row.left)}, right ${show(row.right)}` });
      group.append(svg("rect", { x: x - slot / 2, y: 0, width: slot, height, fill: "transparent" }));
      if (row.left != null && row.right != null) {
        group.append(svg("line", { class: "grid", x1: x, x2: x, y1: up(row.left), y2: up(row.right), "stroke-width": 2 }));
      }
      for (const side of ["left", "right"]) {
        if (row[side] != null) group.append(marker(side, x, up(row[side]), row.scorer === side || row.scorer === "both", Math.min(5, slot / 2.6)));
      }
      if (i % every === 0) {
        const label = svg("text", { x, y: height - 6, "text-anchor": "middle" });
        label.textContent = row.touch;
        group.append(label);
      }
      const say = () => reading.replaceChildren(html("span", {}, `Touch ${row.touch}`),
        html("span", {}, "Left ", html("b", {}, show(row.left))), html("span", {}, "Right ", html("b", {}, show(row.right))));
      group.addEventListener("pointerenter", say);
      group.addEventListener("focus", say);
      group.addEventListener("click", () => onChoose(row.touch));
      group.addEventListener("keydown", (event) => { if (event.key === "Enter") onChoose(row.touch); });
      picture.append(group);
    });
    holder.replaceChildren(picture);
  });
  return html("div", { class: "chart" }, html("h3", {}, title), reading, holder);
}

export function measureName(measure) {
  const name = measure.replace("mean speed", "average speed").replace("peak forward speed", "fastest forward").replace("peak acceleration", "acceleration");
  return name[0].toUpperCase() + name.slice(1);
}

// How often the fencer who was ahead scored, with the range that chance allows.
export function shareChart(rows) {
  const holder = html("div");
  const line = 34, head = 26;
  redrawOnResize(holder, (width) => {
    const names = Math.min(190, width * 0.42), counts = 62;
    const across = (share) => names + share * (width - names - counts);
    const height = head + rows.length * line + 22;
    const picture = svg("svg", { viewBox: `0 0 ${width} ${height}`, height, role: "img", "aria-label": "How often the fencer who was ahead on each measure scored" });
    const text = (x, y, words, options = {}) => {
      const node = svg("text", { x, y, ...options });
      node.textContent = words;
      picture.append(node);
    };
    for (const share of [0, 0.25, 0.5, 0.75, 1]) {
      if (width < 480 && share % 0.5) continue;
      const middle = share === 0.5;
      const mark = svg("line", { class: "grid", x1: across(share), x2: across(share), y1: head - 4, y2: height - 20, "stroke-dasharray": middle ? "4 3" : "" });
      if (middle) mark.style.stroke = "var(--muted)";
      picture.append(mark);
      text(across(share), height - 5, `${share * 100}%`, { "text-anchor": "middle" });
    }
    text(across(0.5), 14, "50%: no link with scoring", { "text-anchor": "middle" });
    rows.forEach((row, i) => {
      const y = head + line * (i + 0.5);
      text(0, y + 4, measureName(row.measure), { class: "strong" });
      text(width, y + 4, `${row.scored} of ${row.touches}`, { class: "strong", "text-anchor": "end" });
      if (!row.touches) return;
      const range = svg("line", { x1: across(row.low), x2: across(row.high), y1: y, y2: y, "stroke-width": 6, "stroke-linecap": "round", opacity: 0.35 });
      range.style.stroke = "var(--accent)";
      const dot = svg("circle", { cx: across(row.scored / row.touches), cy: y, r: 5.5 });
      dot.style.fill = "var(--accent)";
      picture.append(range, dot);
    });
    holder.replaceChildren(picture);
  });
  return html("div", { class: "chart" }, holder);
}

// The whole video from left to right, with a mark for every touch.
export function timeline({ touches, duration, onChoose }) {
  const holder = html("div");
  let chosen = null, marks = {};
  const colours = { left: "var(--lamp-left)", right: "var(--lamp-right)", unknown: "var(--box-muted)" };
  function choose(touch) {
    chosen = touch;
    for (const [key, group] of Object.entries(marks)) {
      group.setAttribute("opacity", chosen == null || Number(key) === chosen ? 1 : 0.5);
      group.querySelector(".pointer").style.display = Number(key) === chosen ? "" : "none";
    }
  }
  redrawOnResize(holder, (width) => {
    const middle = 34, height = 86;
    const across = (seconds) => 10 + (seconds / duration) * (width - 20);
    const picture = svg("svg", { viewBox: `0 0 ${width} ${height}`, height, role: "group", "aria-label": "Touches through the video" });
    const base = svg("line", { x1: 0, x2: width, y1: middle, y2: middle, "stroke-width": 1 });
    base.style.stroke = "var(--box-line)";
    picture.append(base);
    marks = {};
    for (const touch of touches) {
      const x = across(touch.seconds);
      const group = svg("g", { class: "tick", tabindex: 0, role: "button", "aria-label": `Touch ${touch.touch} at ${touch.time}, ${SCORED[touch.scorer]}` });
      group.append(svg("rect", { class: "hit", x: x - 7, y: 4, width: 14, height: 62 }));
      const bar = (y, tall, colour) => {
        const shape = svg("rect", { class: "mark", x: x - 3, y, width: 6, height: tall, rx: 2 });
        shape.style.fill = colour;
        group.append(shape);
      };
      if (touch.scorer === "left" || touch.scorer === "both") bar(middle - 24, 22, colours.left);
      if (touch.scorer === "right" || touch.scorer === "both") bar(middle + 2, 22, colours.right);
      if (touch.scorer === "unknown") bar(middle - 11, 22, colours.unknown);
      const pointer = svg("path", { class: "pointer", d: `M${x - 5} 4h10l-5 5z` });
      pointer.style.fill = "var(--box-ink)";
      group.append(pointer);
      group.addEventListener("click", () => onChoose(touch.touch));
      group.addEventListener("keydown", (event) => { if (event.key === "Enter") onChoose(touch.touch); });
      marks[touch.touch] = group;
      picture.append(group);
    }
    for (const [share, anchor] of [[0, "start"], [0.5, "middle"], [1, "end"]]) {
      const label = svg("text", { x: across(duration * share), y: height - 6, "text-anchor": anchor });
      label.textContent = clock(duration * share);
      picture.append(label);
    }
    holder.replaceChildren(picture);
    choose(chosen);
  });
  return { node: holder, choose };
}

export const SCORED = {
  left: "scored by the left fencer", right: "scored by the right fencer",
  both: "double touch", unknown: "scorer unknown",
};

export function clock(seconds, decimals = 0) {
  const rounded = Number(seconds.toFixed(decimals));
  const minutes = Math.floor(rounded / 60);
  return `${minutes}:${(rounded - minutes * 60).toFixed(decimals).padStart(decimals ? decimals + 3 : 2, "0")}`;
}
