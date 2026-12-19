// The trade-off curve. data: {points:[{id,dataset,subset,title,n,sign,who,strong,signChance,
// whoChance,colour,headline,quick,locked}], datasets:[...], selected}
const COLS = { sign: "#2a78d6", who: "#eb6834" };
const LIGHT = { green: ["#0aac23", "Green"], yellow: ["#fbb315", "Yellow"], red: ["#dc3c3d", "Red"] };
const norm = (v, c) => (v - c) / (1 - c);

export default function (component) {
  const { data, parentElement } = component;
  let ui = parentElement._curve;
  if (!ui) {
    ui = parentElement._curve = { normal: false, off: new Set(), first: true };
    ui.controls = el("div", { class: "controls" });
    ui.plot = el("div", { class: "plot" });
    ui.tip = el("div", { class: "mini" });
    ui.root = el("div", { class: "studio curve" }, ui.controls, ui.plot);
    parentElement.append(ui.root);
    ui.watch = new ResizeObserver(() => { if (ui.width !== ui.plot.clientWidth) ui.draw(false); });
    ui.watch.observe(ui.plot);
  }
  let seen;
  try { seen = new Set(JSON.parse(localStorage.getItem("studio-seen-rounds") || "null") || []); }
  catch { seen = new Set(); }
  const neverLooked = seen.size === 0;
  const isNew = (p) => !neverLooked && !seen.has(p.id);

  const controls = () => {
    const sw = el("button", { class: "switch", type: "button", role: "switch",
      "aria-checked": ui.normal, onclick: () => { ui.normal = !ui.normal; controls(); ui.draw(true); } },
      el("i"), "Normalize by chance level");
    const sets = data.datasets.map((d) => el("button", { class: "chip", type: "button",
      "aria-pressed": !ui.off.has(d), onclick: () => {
        ui.off.has(d) ? ui.off.delete(d) : ui.off.add(d); controls(); ui.draw(true); } },
      d.toUpperCase()));
    ui.controls.replaceChildren(el("span", { class: "lbl" }, "Dataset"), ...sets, sw,
      tipButton(data.tips.normal));
  };

  ui.draw = (animate) => {
    const w = ui.width = ui.plot.clientWidth;
    if (!w) return;
    const move = animate && !calm();
    const pts = data.points.filter((p) => !ui.off.has(p.dataset));
    const cols = [...new Map(pts.map((p) => [p.subset, p])).values()]
      .sort((a, b) => a.n - b.n || a.title.localeCompare(b.title));
    const H = 470, L = 54, R = 184, T = 34, B = 104;
    const step = (w - L - R) / Math.max(1, cols.length);
    const X = (s) => L + step * (cols.findIndex((c) => c.subset === s) + 0.5);
    const Y = (v) => T + (H - T - B) * (1 - Math.max(0, v));
    const val = (p, f) => { const raw = p[f], c = f === "sign" ? p.signChance : p.whoChance;
      return ui.normal ? norm(raw, c) : raw; };
    const g = svg("svg", { width: w, height: H, role: "img", "aria-label":
      "Sign accuracy and signer ID for each keypoint set. The table below has the numbers." });
    if (!cols.length) { ui.plot.replaceChildren(el("p", { class: "empty" }, "Turn on a dataset to see its rounds.")); return; }

    // Sweet spot: neighbouring sets where every full round is green.
    const green = cols.map((c) => { const f = pts.filter((p) => p.subset === c.subset && !p.quick);
      return f.length > 0 && f.every((p) => p.colour === "green"); });
    let labelled = false;
    for (let i = 0; i < cols.length; i++) {
      if (!green[i]) continue;
      let j = i; while (green[j + 1]) j++;
      g.append(svg("rect", { class: "sweet", x: L + step * i, width: step * (j - i + 1), y: T, height: H - T - B }));
      if (!labelled) g.append(svg("text", { class: "sweetlbl", x: L + step * (i + j + 1) / 2, y: T - 10,
        "text-anchor": "middle" }, "Sweet spot: readable and close to private"));
      labelled = true; i = j;
    }
    for (const v of [0, .25, .5, .75, 1]) g.append(
      svg("line", { class: "grid", x1: L, x2: w - R, y1: Y(v), y2: Y(v) }),
      svg("text", { class: "ax", x: L - 10, y: Y(v) + 4, "text-anchor": "end" },
        ui.normal ? (v === 0 ? "Guess" : v === 1 ? "Perfect" : "") : pct(v)));
    for (const c of cols) {
      const x = X(c.subset);
      g.append(svg("text", { class: "axn", x, y: H - B + 22, "text-anchor": "middle" }, c.n));
      // Wrap the name to at most three short lines.
      const lines = [""]; const room = Math.max(6, Math.floor(step / 6.1));
      for (const word of c.title.split(" ")) {
        const t = (lines.at(-1) + " " + word).trim();
        if (t.length > room && lines.at(-1)) lines.push(word); else lines[lines.length - 1] = t;
      }
      lines.slice(0, 4).forEach((t, i) => g.append(svg("text", { class: "axt", x,
        y: H - B + 38 + 13 * i, "text-anchor": "middle" }, t)));
    }
    g.append(svg("text", { class: "axt", x: L, y: H - 4 }, "Number of keypoints kept"));

    const ends = [];
    const sets = data.datasets.filter((d) => !ui.off.has(d));
    sets.forEach((d, di) => {
      const full = cols.map((c) => pts.filter((p) => p.dataset === d && p.subset === c.subset && !p.quick).at(-1)).filter(Boolean);
      const tag = sets.length > 1 ? ` (${d.toUpperCase()})` : "";
      if (full.length) {
        const c = ui.normal ? [[0, "Random guessing"]] :
          [[full[0].whoChance, "Guessing the signer"], [full[0].signChance, "Guessing the sign"]];
        for (const [v, t] of c) {
          g.append(svg("line", { class: "chance", x1: L, x2: w - R, y1: Y(v), y2: Y(v) }));
          ends.push({ y: Y(v), t: `${t}${ui.normal ? "" : " " + pct(v)}${tag}`, c: "#5a626e", thin: true });
        }
      }
      for (const [f, cls, label] of [["strong", "strongline", "Strongest model on signer"],
          ["who", "wholine", "Can tell the signer"], ["sign", "signline", "Can tell the sign"]]) {
        if (!full.length) continue;
        const path = svg("path", { class: cls, d: full.map((p, i) =>
          `${i ? "L" : "M"}${X(p.subset)} ${Y(val(p, f))}`).join(" "),
          "stroke-opacity": di ? 0.55 : 1 });
        g.append(path);
        if (move && f !== "strong") path.animate?.([{ clipPath: "inset(-20px 100% -20px 0)" },
          { clipPath: "inset(-20px 0 -20px 0)" }], { duration: 900, easing: "ease-out" });
        ends.push({ y: Y(val(full.at(-1), f)), t: label + tag, c: f === "sign" ? COLS.sign : COLS.who,
          thin: f === "strong" });
      }
    });
    // Direct labels at the right end, pushed apart so they never overlap.
    ends.sort((a, b) => a.y - b.y);
    ends.forEach((e, i) => { e.ly = Math.max(e.y, i ? ends[i - 1].ly + 17 : 0); });
    for (const e of ends) g.append(
      svg("path", { d: `M${w - R - step / 2 + 8} ${e.y} L${w - R + 6} ${e.ly}`, stroke: e.c, "stroke-width": 1,
        "stroke-opacity": e.t.startsWith("Guess") || e.t.startsWith("Random") ? 0 : .5 }),
      svg("rect", { x: w - R + 8, y: e.ly - 1.5, width: 12, height: e.thin ? 2 : 4, fill: e.c }),
      svg("text", { class: "endlbl", x: w - R + 25, y: e.ly + 4 }, e.t));

    const hair = svg("line", { class: "hair", y1: T, y2: H - B });
    g.append(hair);
    pts.forEach((p, i) => {
      const grp = svg("g", { class: `pt ${isNew(p) ? "new" : ""}`, style: `--d:${move ? 60 * i + 250 : 0}ms` });
      for (const f of ["who", "sign"]) {
        const x = X(p.subset) + (p.quick ? 10 : 0), y = Y(val(p, f)), c = COLS[f];
        const shape = data.datasets.indexOf(p.dataset) % 2
          ? svg("rect", { x: x - 5, y: y - 5, width: 10, height: 10 }) : svg("circle", { cx: x, cy: y, r: 5.5 });
        shape.setAttribute("fill", p.quick ? "#fff" : c);
        shape.setAttribute("stroke", p.quick ? c : "#fff");
        shape.setAttribute("stroke-width", 2);
        shape.setAttribute("class", `mk ${move ? "pop" : ""}`);
        if (isNew(p)) grp.append(svg("circle", { class: "ring", cx: x, cy: y, r: 9, stroke: c }));
        grp.append(shape);
      }
      if (isNew(p)) grp.append(svg("text", { class: "newlbl", x: X(p.subset), y: Y(val(p, "sign")) - 14,
        "text-anchor": "middle" }, "New"));
      g.append(grp);
    });

    // One tall hit area per column: easy to hover, and reachable by keyboard.
    for (const c of cols) {
      const here = pts.filter((p) => p.subset === c.subset);
      const show = () => {
        hair.setAttribute("x1", X(c.subset)); hair.setAttribute("x2", X(c.subset)); hair.style.opacity = 1;
        ui.tip.replaceChildren(...here.map((p) => el("div", { class: "row" },
          el("div", { class: "t" }, el("i", { style: `background:${LIGHT[p.colour][0]}` }), p.title),
          el("div", { class: "s" }, `${p.n} points${p.quick ? ", quick check" : p.locked ? ", in your paper" : ""}`),
          el("div", { class: "v" }, el("b", { class: "sign" }, pct(p.sign)), "sign right",
            el("b", { class: "who" }, pct(p.who)), "signer right"),
          el("div", { class: "s" }, `${LIGHT[p.colour][1]}: ${p.headline}. Guessing the signer gets ${pct(p.whoChance)}; `
            + `the strongest model got ${pct(p.strong)}.`))));
        ui.tip.style.opacity = 1;
        const x = X(c.subset), left = x > w / 2 ? x - 282 : x + 18;
        ui.tip.style.left = `${Math.max(0, left)}px`; ui.tip.style.top = `${T + 26}px`;
      };
      const hide = () => { hair.style.opacity = 0; ui.tip.style.opacity = 0; };
      g.append(svg("rect", { class: "hit", x: X(c.subset) - step / 2, y: T, width: step, height: H - T,
        tabindex: 0, role: "img", "aria-label": here.map((p) => `${p.title}, ${p.n} points: sign ${pct(p.sign)}, signer ${pct(p.who)}`).join("; "),
        onmouseenter: show, onmouseleave: hide, onfocus: show, onblur: hide }));
    }
    ui.tip.style.opacity = 0;
    ui.plot.replaceChildren(g, ui.tip);
  };
  controls();
  const sig = JSON.stringify(data);
  if (ui.sig !== sig) { ui.sig = sig; ui.draw(true); }
  // Remember what has been shown, so only later rounds are marked as new.
  const t = setTimeout(() => { try { localStorage.setItem("studio-seen-rounds",
    JSON.stringify(data.points.map((p) => p.id))); } catch { /* private window */ } }, 2500);
  return () => { clearTimeout(t); ui.watch.disconnect(); ui.root.remove(); delete parentElement._curve; };
}
