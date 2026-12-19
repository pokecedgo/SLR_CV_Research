// The flow chart of one round. data: {runKey, live, replay, steps, text, body, bones,
// kept, title, scores, curve, error}
const W = 1200, H = 400;
const BOX = {
  videos: [0, 130, 148, 140], pose: [196, 130, 158, 140], subset: [402, 48, 204, 304],
  sign_model: [660, 22, 196, 150], signer_model: [660, 228, 196, 150],
  scores: [904, 125, 132, 150], curve: [1080, 125, 108, 150],
};
const ORDER = ["videos", "pose", "subset", "sign_model", "signer_model", "scores", "curve"];
const mid = (k) => BOX[k][1] + BOX[k][3] / 2;
const right = (k) => BOX[k][0] + BOX[k][2];
const bend = (a, b, y1, y2) => {
  const x1 = right(a) + 3, x2 = BOX[b][0] - 9, m = (x1 + x2) / 2;
  return `M${x1} ${y1} C${m} ${y1} ${m} ${y2} ${x2} ${y2}`;
};
const ARROWS = [
  ["videos", "pose", bend("videos", "pose", 200, 200), ""],
  ["pose", "subset", bend("pose", "subset", 200, 200), ""],
  ["subset", "sign_model", bend("subset", "sign_model", 150, mid("sign_model")), "sign"],
  ["subset", "signer_model", bend("subset", "signer_model", 250, mid("signer_model")), "who"],
  ["sign_model", "scores", bend("sign_model", "scores", mid("sign_model"), 178), "sign"],
  ["signer_model", "scores", bend("signer_model", "scores", mid("signer_model"), 222), "who"],
  ["scores", "curve", bend("scores", "curve", 200, 200), ""],
];
const played = new Set();      // replays already shown in this browser tab

function picture(k, d) {
  const s = (w, h, ...kids) => svg("svg", { viewBox: `0 0 ${w} ${h}`, width: w, height: h,
    "aria-hidden": "true" }, ...kids);
  if (k === "videos") return s(64, 46,
    svg("rect", { x: 10, y: 1, width: 52, height: 34, rx: 4, fill: "#dfe3e8" }),
    svg("rect", { x: 5, y: 6, width: 52, height: 34, rx: 4, fill: "#b9c0c9" }),
    svg("rect", { x: 0, y: 11, width: 52, height: 34, rx: 4, fill: "#5a626e" }),
    svg("path", { d: "M21 20 L34 28 L21 36 Z", fill: "#fff" }));
  if (k === "pose") return s(60, 46,
    svg("path", { d: "M30 16 V32 M14 40 L20 24 L40 24 L46 40", fill: "none",
      stroke: "#b9c0c9", "stroke-width": 2.5, "stroke-linecap": "round",
      "stroke-linejoin": "round" }),
    ...[[30, 8], [20, 24], [40, 24], [14, 40], [46, 40], [30, 32]].map(([x, y]) =>
      svg("circle", { cx: x, cy: y, r: 3.6, fill: "#5a626e" })));
  if (k === "sign_model" || k === "signer_model") {
    // A bar from 0 to 100% with a tick at random guessing; it fills when the box is done.
    const v = d.scores && (k === "sign_model" ? d.scores.sign : d.scores.who);
    const c = d.scores && (k === "sign_model" ? d.scores.signChance : d.scores.whoChance);
    return s(150, 22, svg("rect", { x: 0, y: 6, width: 150, height: 10, rx: 5, class: "bar" }),
      v && svg("rect", { x: 0, y: 6, width: 150 * v, height: 10, rx: 5, class: "barfill" }),
      c && svg("line", { x1: 150 * c, x2: 150 * c, y1: 1, y2: 21, class: "bartick" }));
  }
  if (k === "curve") {
    const pts = d.curve || [];
    if (pts.length < 2) return s(80, 46);
    const x = (i) => 5 + (70 * i) / (pts.length - 1), y = (v) => 43 - 40 * v;
    const line = (f, c) => svg("polyline", { fill: "none", stroke: c, "stroke-width": 2,
      points: pts.map((p, i) => `${x(i)},${y(p[f])}`).join(" ") });
    const at = pts.findIndex((p) => p.here);
    return s(80, 46, line("sign", "#2a78d6"), line("who", "#eb6834"),
      at >= 0 && svg("circle", { class: "newdot", cx: x(at), cy: y(pts[at].sign), r: 4,
        fill: "#2a78d6", stroke: "#fff", "stroke-width": 1.5 }),
      at >= 0 && svg("circle", { class: "newdot", cx: x(at), cy: y(pts[at].who), r: 4,
        fill: "#eb6834", stroke: "#fff", "stroke-width": 1.5 }));
  }
  return null;
}

function bodyPicture(d) {
  const kept = new Set(d.kept), p = d.body.points;
  const legs = d.kept.some((i) => i >= 514 && i < 522);    // knees and below
  const g = svg("svg", { viewBox: legs ? "10 8 180 244" : "20 8 160 196", class: "body", role: "img",
    "aria-label": `Body diagram with ${d.kept.length} points lit up` });
  g.append(svg("ellipse", { cx: 100, cy: 48, rx: 29, ry: 35, class: "skin" }),
    svg("path", { class: "skin", d: "M61 105 Q100 88 139 105 L128 204 L72 204 Z" }));
  for (const s of [1, -1]) g.append(svg("polyline", { class: "arm", points:
    [[139, 108], [162, 158], [148, 130]].map(([x, y]) => `${s > 0 ? x : 200 - x},${y}`).join(" ") }));
  for (const [a, b] of d.bones) g.append(svg("line", { class: "bone", x1: p[a][0],
    y1: p[a][1], x2: p[b][0], y2: p[b][1] }));
  p.forEach(([x, y], i) => { if (!kept.has(i)) g.append(svg("circle",
    { class: "off", cx: x, cy: y, r: i < 468 ? 0.6 : 1.1 })); });
  // Points light up from the middle outwards.
  d.kept.forEach((i, n) => g.append(svg("circle", { class: "on", cx: p[i][0], cy: p[i][1],
    r: i < 468 ? 1.1 : 2.5, style: `animation-delay:${Math.round(600 * n / d.kept.length)}ms` })));
  return g;
}

export default function (component) {
  const { data, parentElement } = component;
  let ui = parentElement._flow;
  if (!ui) {
    const stage = el("div", { class: "stage" });
    const scroller = el("div", { class: "scroller" }, stage);
    const info = el("div", { class: "info", "aria-live": "polite" });
    const root = el("div", { class: "studio flow" }, scroller, info);
    parentElement.append(root);
    ui = parentElement._flow = { root, stage, scroller, info, timers: [], open: null };
    ui.fit = () => {
      const k = Math.max(0.62, Math.min(1.12, scroller.clientWidth / (W + 4)));
      stage.style.transform = `scale(${k})`;
      scroller.style.height = `${H * k + 6}px`;
    };
    ui.watch = new ResizeObserver(ui.fit);
    ui.watch.observe(scroller);
  }

  const build = () => {
    ui.stage.replaceChildren();
    ui.boxes = {}; ui.arrows = [];
    const wires = svg("svg", { class: "wires", viewBox: `0 0 ${W} ${H}`, width: W, height: H,
      "aria-hidden": "true" });
    for (const [from, to, path, kind] of ARROWS) {
      const g = svg("g", { class: `arrow ${kind}` }, svg("path", { class: "wire", d: path }));
      const [x, y] = path.split(" ").slice(-2);
      g.append(svg("path", { class: "head", d: `M${x} ${y - 5} l8 5 l-8 5 Z` }));
      for (let i = 0; i < 3; i++) {
        const dot = svg("circle", { class: "dot", r: 4 });
        if (!calm()) dot.append(svg("animateMotion", { dur: "1.5s", begin: `${-i * 0.5}s`,
          repeatCount: "indefinite", path }));
        g.append(dot);
      }
      wires.append(g);
      ui.arrows.push([from, to, g]);
    }
    ui.stage.append(wires);
    for (const k of ORDER) {
      const [x, y, w, h] = BOX[k], t = data.text[k];
      const note = el("span", { class: "note" });
      const b = el("button", { class: `box ${k}`, type: "button", "data-step": k,
        style: `left:${x}px;top:${y}px;width:${w}px;height:${h}px`,
        onclick: () => { ui.open = ui.open === k ? null : k; explain(); } },
        el("span", { class: "mark", "aria-hidden": "true" }),
        el("span", { class: "name" }, t.title),
        k === "subset" ? bodyPicture(data) : picture(k, data), note);
      ui.boxes[k] = { b, note };
      ui.stage.append(b);
    }
    ui.fit();
  };

  const scoreRow = (cls, label, v) => el("span", { class: `score ${cls}` },
    el("b", {}, pct(v)), label);

  const paint = (steps) => {
    ui.steps = steps;
    for (const k of ORDER) {
      const { b, note } = ui.boxes[k], s = steps[k];
      const changed = b.dataset.state !== s.state;
      b.dataset.state = s.state;
      if (k === "scores" && s.state === "done" && data.scores) {
        if (changed || !note.querySelector(".score")) note.replaceChildren(
          scoreRow("sign", "sign", data.scores.sign), scoreRow("who", "signer", data.scores.who));
      } else note.textContent = s.state === "failed" ? "Stopped here" : s.note || "";
      const word = { pending: "waiting", active: "running now", done: "finished",
        failed: "failed" }[s.state];
      b.setAttribute("aria-label", `${data.text[k].title}, ${word}. Click to learn more.`);
    }
    for (const [from, to, g] of ui.arrows) {
      const flowing = steps[to].state === "active";
      const passed = ["done", "failed"].includes(steps[to].state) || flowing;
      g.classList.toggle("flowing", flowing);
      g.classList.toggle("passed", passed);
    }
    explain();
  };

  const explain = () => {
    const failed = ORDER.find((k) => ui.steps[k].state === "failed");
    for (const k of ORDER) ui.boxes[k].b.setAttribute("aria-expanded", ui.open === k);
    const k = ui.open;
    ui.info.className = "info";
    if (k) {
      const t = data.text[k];
      ui.info.replaceChildren(el("b", {}, t.title), el("span", {}, " " + t.what + " "),
        el("span", { class: "why" }, t.why));
    } else if (failed) {
      ui.info.className = "info bad";
      ui.info.replaceChildren(el("b", {}, `Stopped at “${data.text[failed].title}”.`),
        " " + (data.error || ui.steps[failed].note));
    } else ui.info.replaceChildren(el("span", { class: "hint" },
      "Click any box to see what it does and why it matters."));
  };

  // Rebuild only when the round changes, so a live update does not restart the dots.
  const shape = JSON.stringify([data.runKey, data.kept.length, data.curve]);
  const fresh = ui.shape !== shape;
  if (fresh) {
    ui.timers.forEach(clearTimeout); ui.timers = []; ui.shape = shape;
    if (ui.runKey !== data.runKey) ui.open = null;
    ui.runKey = data.runKey;
    build();
  }
  ui.play = () => {
    ui.timers.forEach(clearTimeout); ui.timers = [];
    const shown = Object.fromEntries(ORDER.map((k) => [k, { state: "pending", note: "" }]));
    const beats = [["videos"], ["pose"], ["subset"], ["sign_model", "signer_model"],
      ["scores"], ["curve"]];
    paint(shown);
    beats.forEach((ks, i) => {
      ui.timers.push(setTimeout(() => {
        for (const k of ks) shown[k] = { state: "active", note: "" };
        paint(shown);
      }, 650 * i));
      ui.timers.push(setTimeout(() => {
        for (const k of ks) shown[k] = data.steps[k];
        paint(shown);
      }, 650 * i + 600));
    });
  };
  const once = `${data.runKey}#${data.replay}`;
  if (data.replay && !played.has(once) && !calm()) { played.add(once); ui.play(); }
  else if (fresh || data.live) paint(data.steps);

  return () => {
    ui.timers.forEach(clearTimeout); ui.watch.disconnect(); ui.root.remove();
    delete parentElement._flow;
  };
}
