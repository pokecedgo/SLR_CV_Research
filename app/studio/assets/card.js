// The report card. data: {id, sentence, extra, verdict:{colour,headline,reason,rule},
// sign:{value,chance,sd}, who:{value,chance,sd,strongest}, compare, why, facts:[{label,value,tip}],
// tips:{...}, badge}
const ARC = Math.PI * 80;
function gauge(title, g, cls, tips) {
  const at = (v) => [100 - 80 * Math.cos(Math.PI * v), 96 - 80 * Math.sin(Math.PI * v)];
  const tick = (v, r1, r2, c) => {
    const a = Math.PI * v, dx = -Math.cos(a), dy = -Math.sin(a);
    return svg("line", { class: c, x1: 100 + r1 * dx, y1: 96 + r1 * dy, x2: 100 + r2 * dx,
      y2: 96 + r2 * dy });
  };
  const path = "M20 96 A80 80 0 0 1 180 96";
  const fill = svg("path", { class: "fill", d: path, "stroke-dasharray": `${ARC} ${ARC}`,
    "stroke-dashoffset": calm() ? ARC * (1 - g.value) : ARC });
  requestAnimationFrame(() => requestAnimationFrame(() => {
    fill.setAttribute("stroke-dashoffset", ARC * (1 - g.value)); }));
  const strong = g.strongest && g.strongest - g.value >= 0.01;
  const num = el("div", { class: "num" });
  countUp(num, g.value);
  const dial = svg("svg", { viewBox: "0 0 200 104", role: "img", "aria-label":
    `${title} ${pct(g.value)}. Random guessing gets ${pct(g.chance)}.` },
    svg("path", { class: "track", d: path }), fill, tick(g.chance, 66, 94, "chance"),
    strong && svg("circle", { class: "strong", cx: at(g.strongest)[0], cy: at(g.strongest)[1],
      r: 6 }));
  return el("div", { class: `gauge ${cls}` }, el("div", { class: "q" }, title),
    el("div", { class: "dial" }, dial, num),
    el("div", { class: "key" }, el("i", { class: "k-chance" }),
      `Random guessing: ${pct(g.chance)}`, tipButton(tips.chance)),
    strong ? el("div", { class: "key" }, el("i", { class: "k-strong" }),
      `Strongest model tried: ${pct(g.strongest)}`, tipButton(tips.strongest)) : null);
}

function change(label, v, goodUp) {
  // A point or so either way is run-to-run noise, not a change worth a colour.
  const r = Math.round(v), flat = Math.abs(v) < 1.5;
  const good = flat ? "flat" : (r > 0) === goodUp ? "good" : "bad";
  const word = flat ? "about the same" : `${good === "good" ? "better" : "worse"}`;
  return el("div", { class: `chg ${good}` },
    el("span", { class: "arr", "aria-hidden": "true" }, flat ? "≈" : r > 0 ? "▲" : "▼"),
    el("span", {}, el("b", {}, r === 0 ? "No change" : `${r > 0 ? "+" : "−"}${Math.abs(r)} point${Math.abs(r) === 1 ? "" : "s"}`),
      el("small", {}, `${label}, ${word}`)));
}

export default function (component) {
  const { data: d, parentElement } = component;
  const sig = JSON.stringify(d);
  if (parentElement._sig === sig) return;
  parentElement._sig = sig;
  parentElement._card?.remove();
  const light = (c) => el("i", { class: `lamp ${c} ${d.verdict.colour === c ? "lit" : ""}` });
  const card = el("section", { class: "studio card", "aria-label": "Report card" },
    el("div", { class: "top" },
      el("div", { class: "light", role: "img", "aria-label": `Traffic light: ${d.verdict.colour}` },
        light("red"), light("yellow"), light("green")),
      el("div", { class: "say" },
        el("p", { class: "verdict" }, d.verdict.headline,
          tipButton({ term: "How the light is chosen", plain: d.verdict.rule }),
          el("span", { class: `badge ${d.badge.kind}` }, d.badge.text)),
        el("p", { class: "sentence" }, d.sentence),
        d.extra ? el("p", { class: "extra" }, d.extra) : null)),
    el("div", { class: "mid" },
      gauge("Can it tell the sign?", d.sign, "sign", d.tips),
      gauge("Can it tell who’s signing?", d.who, "who", d.tips),
      el("div", { class: "side" },
        el("div", {}, el("h4", {}, "Compared to last round"),
          d.compare ? el("div", {},
            change("reading the sign", d.compare.sign, true),
            change("spotting the signer", d.compare.who, false),
            el("small", { class: "vs" }, `Last round: ${d.compare.title}, ${d.compare.n_points} points`))
            : el("small", { class: "vs" }, "This is the first round, so there is nothing to compare yet.")),
        el("div", {}, el("h4", {}, "Why this matters for your paper"), el("p", {}, d.why)))),
    el("dl", { class: "facts" }, ...d.facts.map((f, i) => {
      const t = tipButton(f.tip);
      if (i === 0) t.classList.add("left");
      if (i === d.facts.length - 1) t.classList.add("right");
      return el("div", {}, el("dt", {}, f.label, t), el("dd", {}, f.value));
    })));
  parentElement._card = card;
  parentElement.append(card);
}
