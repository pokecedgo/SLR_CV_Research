// Shared by every studio component. Text always goes in through textContent.
const NS = "http://www.w3.org/2000/svg";
const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

function el(tag, attrs = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") n.className = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v);
  }
  n.append(...kids.filter((x) => x !== null && x !== undefined && x !== false));
  return n;
}

function svg(tag, attrs = {}, ...kids) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v);
  }
  n.append(...kids.filter((x) => x !== null && x !== undefined && x !== false));
  return n;
}

// "What's this?" button: opens on hover, focus or tap. tip = {term, plain, paper}
function tipButton(tip, label) {
  const bubble = el("span", { class: "bubble", role: "tooltip" },
    el("b", {}, tip.term), el("span", {}, tip.plain),
    tip.paper ? el("span", { class: "paper" }, "In your paper: " + tip.paper) : null);
  return el("span", { class: "tipwrap" },
    el("button", { class: "tip", type: "button", "aria-label": `What is ${tip.term}?` },
      label || "?"), bubble);
}

const pct = (x) => `${Math.round(100 * x)}%`;

function countUp(node, to, ms = 900) {
  if (calm()) { node.textContent = pct(to); return; }
  const t0 = performance.now();
  const tick = (t) => {
    const k = Math.min(1, (t - t0) / ms), e = 1 - Math.pow(1 - k, 3);
    node.textContent = pct(to * e);
    if (k < 1 && node.isConnected !== false) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}
