// The draft as two-column A4 pages. data: {title, authors, affiliation, keywords, abstract:[p],
// blocks:[h1|h2|p|table|fig|ref], marks, css}. Text is filled in column by column, and a
// paragraph that does not fit is split between words, as a typesetter would.
const PAGE = 1123, TOP = 78, BOTTOM = 72;

function inline(p) {
  const out = [];
  const words = (text, wrap) => { for (const w of text.match(/\S+\s*|\s+/g) || []) out.push(() => wrap(w)); };
  if (p.lead) words(p.lead + " ", (w) => el("b", {}, w));
  for (const t of p.tokens) {
    if (t.needs) out.push(() => el("span", { class: "needs" }, "[needs source]"));
    else if (t.cite) t.cite.forEach((c, i) => out.push(() => el("span", {}, i ? "" : "(",
      el("a", { href: `sources?paper=${encodeURIComponent(c.key)}`, target: "_self", title: c.title }, c.label),
      i < t.cite.length - 1 ? "; " : ")")));
    else words(t.t, (w) => document.createTextNode(w));
  }
  return out;
}
const flags = (p) => `${p.ai ? "ai" : ""} ${p.changed ? "changed" : ""}`;

function header(d) {
  const row = (k, ...v) => [el("div", {}, k), el("div", {}, ...v)];
  return el("div", { class: "head" }, el("h1", {}, d.title),
    el("div", { class: `authors ${d.authors ? "" : "todo"}` }, d.authors || "Your name goes here"),
    el("div", { class: `affil ${d.affiliation ? "" : "todo"}` }, d.affiliation || "Your university goes here"),
    el("div", { class: "front" }, ...(d.keywords ? row("Keywords:", d.keywords + (d.keywords.endsWith(".") ? "" : ".")) : []),
      ...(d.abstract.length ? row("Abstract:", ...d.abstract.map((p) =>
        el("p", { class: flags(p) }, ...inline(p).map((f) => f())))) : [])));
}

function layOut(d, sheets) {
  let cols = [], at = -1, waiting = [];
  const addPage = () => {
    const first = !sheets.children.length;
    const sheet = el("div", { class: "sheet", lang: "en" });
    sheets.append(sheet);
    if (first) sheet.append(header(d));
    const room = PAGE - TOP - BOTTOM - (first ? sheet.firstChild.offsetHeight : 0);
    const pair = [0, 1].map(() => el("div", { class: "col", style: `height:${Math.max(160, room)}px` }));
    sheet.append(el("div", { class: "cols" }, ...pair),
      el("div", { class: "foot" }, String(sheets.children.length)));
    cols.push(...pair);
  };
  const next = () => {
    at += 1;
    if (at >= cols.length) addPage();
    // Figures that did not fit go to the top of the next column.
    while (waiting.length) {
      cols[at].append(waiting[0]);
      if (!fits(waiting[0]) && cols[at].children.length > 1) { waiting[0].remove(); break; }
      waiting.shift();
    }
  };
  const fits = (n) => n.offsetTop + n.offsetHeight <= cols[at].clientHeight + 1;
  // Take headings off the end of a column so they move along with their text.
  const looseHeadings = () => {
    const h = [];
    while (/^H[23]$/.test(cols[at].lastElementChild?.tagName || "")) {
      h.unshift(cols[at].lastElementChild); h[0].remove();
    }
    return h;
  };
  const moveOn = () => { const h = looseHeadings(); next(); cols[at].append(...h); };

  const flow = (make, bits) => {
    let from = 0, stuck = 0;
    while (from < bits.length) {
      const p = make(from > 0);
      cols[at].append(p);
      const fill = (n) => p.replaceChildren(...bits.slice(from, n).map((f) => f()));
      fill(bits.length);
      if (fits(p)) return;
      let lo = from, hi = bits.length;              // most words that still fit
      while (lo < hi - 1) { const mid = (lo + hi) >> 1; fill(mid); fits(p) ? (lo = mid) : (hi = mid); }
      const line = parseFloat(getComputedStyle(p).lineHeight);
      fill(lo);
      const tooShort = lo === from || p.offsetHeight < 1.8 * line;
      if (tooShort && stuck < 2) { p.remove(); stuck += 1; moveOn(); continue; }
      if (tooShort) { fill(bits.length); return; }  // cannot happen on a real page; never loop
      // Never leave one line alone at the top of the next column: bring a second along.
      const full = p.offsetHeight;
      p.replaceChildren(...bits.slice(lo).map((f) => f()));
      const alone = p.offsetHeight < 1.8 * line && full > 2.8 * line;
      fill(lo);
      while (alone && lo > from + 1 && p.offsetHeight > full - 0.5 * line) fill(--lo);
      p.classList.add("more");
      from = lo; stuck = 0;
      next();
    }
  };
  const whole = (n) => {
    cols[at].append(n);
    if (!fits(n)) { n.remove(); waiting.push(n); }
  };

  next();
  let last = "";
  for (const b of d.blocks) {
    if (b.kind === "h1" || b.kind === "h2") {
      const h = el(b.kind === "h1" ? "h2" : "h3", {}, b.text ? el("span", {}, b.text) : null, el("span", {}, b.title));
      cols[at].append(h);
      if (!fits(h)) { h.remove(); moveOn(); cols[at].append(h); }
    } else if (b.kind === "p") {
      const indent = last === "p" && !b.lead;
      flow((rest) => el("p", { class: `${indent && !rest ? "indent" : ""} ${flags(b)}` }), inline(b));
    } else if (b.kind === "ref") {
      const bits = inline({ tokens: [{ t: b.who }] });
      bits.push(() => el("i", {}, b.venue));
      flow((rest) => el("p", { class: `ref ${rest ? "rest" : ""}` }), bits);
    } else if (b.kind === "table") {
      const tr = (cells, tag) => el("tr", {}, ...cells.map((c) => el(tag, {}, c)));
      whole(el("div", { class: "tbl" }, el("div", { class: "cap" }, `${b.label}: ${b.caption}`),
        el("table", {}, el("thead", {}, tr(b.head, "th")), el("tbody", {}, ...b.rows.map((r) => tr(r, "td"))),
          el("tfoot", {}, tr(b.foot, "td")))));
    } else if (b.kind === "fig") {
      whole(el("figure", {}, el("img", { src: b.src, alt: b.caption, style: `height:${Math.round(307 * b.ratio)}px` }),
        el("div", { class: "cap" }, `${b.label}: ${b.caption}`)));
    }
    if (b.kind !== "table" && b.kind !== "fig") last = b.kind;
  }
  for (let i = 0; waiting.length && i < 20; i++) next();
}

// A clean copy in its own window, where the browser can save it as a PDF.
function savePdf(sheets, d) {
  const win = window.open("", "_blank");
  if (!win) return false;
  const doc = win.document;
  doc.title = d.title;
  const style = doc.createElement("style");
  style.textContent = d.css + "@page{size:A4;margin:0} body{margin:0;background:#fff}"
    + ".sheet{break-after:page;width:210mm;height:296.8mm} .sheet:last-child{break-after:auto}";
  doc.head.append(style);
  const copy = doc.importNode(sheets, true);
  copy.style.transform = "none";
  copy.classList.remove("marks");
  copy.querySelectorAll("a").forEach((a) => a.removeAttribute("href"));
  doc.body.append(copy);
  Promise.all([...doc.images].map((i) => i.decode().catch(() => 0))).then(() => { win.focus(); win.print(); });
  return true;
}

export default function (component) {
  const { data, parentElement } = component;
  const sig = JSON.stringify(data);
  let ui = parentElement._paper;
  if (!ui || ui.sig !== sig) {
    ui?.watch.disconnect();
    ui?.root.remove();
    const sheets = el("div", { class: `sheets ${data.marks ? "marks" : ""}` });
    const holder = el("div", { class: "holder" }, sheets), desk = el("div", { class: "desk" }, holder);
    const count = el("span", {}), note = el("span", { role: "status" });
    const bar = el("div", { class: "bar" }, count, el("span", {}, note, " ", el("button", { type: "button",
      onclick: () => { note.textContent = savePdf(sheets, data) ? "" : "Allow pop-ups for this page, then try again."; } },
      "Save as PDF")));
    ui = parentElement._paper = { sig, root: el("div", { class: "studio" }, bar, desk) };
    parentElement.append(ui.root);
    layOut(data, sheets);
    const n = sheets.children.length;
    count.textContent = `${n} page${n === 1 ? "" : "s"}`;
    const fit = () => {
      const s = Math.min(1.3, (desk.clientWidth - 40) / 794);
      if (s <= 0) return;
      sheets.style.transform = `scale(${s})`;
      holder.style.width = `${794 * s}px`;
      holder.style.height = `${sheets.offsetHeight * s}px`;
    };
    ui.watch = new ResizeObserver(fit);
    ui.watch.observe(desk);
    fit();
  }
  return () => { ui.watch.disconnect(); ui.root.remove(); delete parentElement._paper; };
}
