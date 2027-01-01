// Corner shapes follow the system, as in Opensky's other windows.
if (!/Mac/.test(navigator.platform))
  document.documentElement.classList.add("win");
if (navigator.platform.startsWith("Win"))
  document.documentElement.classList.add("windows");

// Position marks from direct DIP pixels, native pixel offsets, or 0..1000 grid.
function overlayPoint(step, pixel) {
  if (step && step.rawPixel === true)
    return { x: Number(step.x) || 0, y: Number(step.y) || 0 };
  if (pixel)
    return { x: pixel.x / devicePixelRatio, y: pixel.y / devicePixelRatio };
  return {
    x: ((Number(step?.x) || 0) * innerWidth) / 1000,
    y: ((Number(step?.y) || 0) * innerHeight) / 1000,
  };
}

const place = (el, left, top, width, height) =>
  Object.assign(el.style, {
    left: left + "px",
    top: top + "px",
    width: width + "px",
    height: height + "px",
  });

function add(action) {
  const el = document.createElement("div");
  el.className = "mark " + action;
  document.body.append(el);
  return el;
}

// A box stands a little outside its target, but never off the screen.
function drawBox(el, x, y, w, h) {
  const edge = 4;
  const left = Math.max(edge, x - 10);
  const top = Math.max(edge, y - 10);
  const right = Math.min(innerWidth - edge, x + w + 10);
  const bottom = Math.min(innerHeight - edge, y + h + 10);
  place(el, left, top, Math.max(0, right - left), Math.max(0, bottom - top));
}

function drawLine(el, x, y, w, h) {
  place(el, x, y, w, h);
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("width", "100%");
  svg.setAttribute("height", "100%");
  svg.innerHTML = '<line x2="100%" y2="100%"/>';
  el.append(svg);
}

// SmartDive psychedelic iridescent cursor SVG anchored with its tip at (0, 0).
const POINTER_SVG =
  '<svg viewBox="0 0 32 36" width="30" height="34" aria-hidden="true">' +
  "<defs>" +
  '<linearGradient id="smartdive-prism" x1="0%" y1="0%" x2="100%" y2="100%">' +
  '<stop offset="0%" stop-color="#00f5ff"/>' +
  '<stop offset="26%" stop-color="#a855f7"/>' +
  '<stop offset="54%" stop-color="#ec4899"/>' +
  '<stop offset="78%" stop-color="#facc15"/>' +
  '<stop offset="100%" stop-color="#22d3ee"/>' +
  "</linearGradient>" +
  '<linearGradient id="smartdive-rim" x1="0%" y1="0%" x2="100%" y2="100%">' +
  '<stop offset="0%" stop-color="#ffffff"/>' +
  '<stop offset="50%" stop-color="#e0faff"/>' +
  '<stop offset="100%" stop-color="#f5d0fe"/>' +
  "</linearGradient>" +
  '<linearGradient id="smartdive-sheen" x1="0%" y1="0%" x2="80%" y2="100%">' +
  '<stop offset="0%" stop-color="#ffffff" stop-opacity="0.65"/>' +
  '<stop offset="55%" stop-color="#ffffff" stop-opacity="0.14"/>' +
  '<stop offset="100%" stop-color="#ffffff" stop-opacity="0"/>' +
  "</linearGradient>" +
  "</defs>" +
  '<path class="pointer-body" d="M 0 0 L 0 26.5 L 6.8 20.4 L 12.4 32 L 16.6 29.9 L 11.1 18.6 L 20.6 18.2 Z" fill="url(#smartdive-prism)" stroke="url(#smartdive-rim)"/>' +
  '<path class="pointer-facet" d="M 1.5 3.1 L 1.5 22.3 L 6.8 17.6 L 16.9 17.2 Z" fill="url(#smartdive-sheen)"/>' +
  "</svg>";

let peak = null;
let lastPos = null;

function movePointer(step, pixel) {
  const pos = overlayPoint(step, pixel);
  lastPos = pos;
  const at = `translate(${pos.x}px, ${pos.y}px)`;
  if (!peak?.isConnected) {
    peak = document.createElement("div");
    peak.innerHTML = POINTER_SVG;
    peak.className = "pointer";
    document.body.append(peak);
    // Enter smoothly from slightly below and to the right.
    peak.style.transform = at + " translate(28px, 42px)";
    void peak.offsetWidth;
  }
  peak.className = step.slow ? "pointer slow" : "pointer";
  peak.style.transform = at;
}

function spawnTapRipple(x, y) {
  const ripple = document.createElement("div");
  ripple.className = "tap-ripple";
  ripple.style.left = x + "px";
  ripple.style.top = y + "px";
  document.body.append(ripple);
  let removed = false;
  const cleanup = () => {
    if (removed) return;
    removed = true;
    ripple.remove();
  };
  ripple.addEventListener("animationend", cleanup, { once: true });
  setTimeout(cleanup, 700);
}

function tapPointer(step, pixel) {
  const hasCoords =
    step &&
    step.x !== undefined &&
    step.y !== undefined &&
    Number.isFinite(Number(step.x)) &&
    Number.isFinite(Number(step.y));
  if (hasCoords) {
    movePointer(step, pixel);
  }
  if (peak?.isConnected) {
    peak.classList.remove("tap");
    void peak.offsetWidth;
    peak.classList.add("tap");
  }
  if (lastPos) {
    spawnTapRipple(lastPos.x, lastPos.y);
  }
}

sky.on("clear", () => {
  document.body.replaceChildren();
  peak = null;
  lastPos = null;
});

sky.on("mark", (s, pixel) => {
  if (!s) return;
  if (s.action === "pointer") return movePointer(s, pixel);
  if (s.action === "tap") return tapPointer(s, pixel);
  if (s.action === "numbers") {
    document.body.replaceChildren();
    peak = null;
    lastPos = null;
    for (const { x, y, number } of s.points) {
      const badge = add("number");
      badge.style.left = x + "px";
      badge.style.top = y + "px";
      badge.textContent = String(number);
    }
    return;
  }
  const el = add(s.action);
  const { x, y } = overlayPoint(s, pixel);
  if (s.action === "label") {
    place(el, x, y, 0, 0);
    return placeLabel(el, s, x, y);
  }
  const w = ((s.w || 0) * innerWidth) / 1000;
  const h = ((s.h || 0) * innerHeight) / 1000;
  if (s.action === "line") drawLine(el, x, y, w, h);
  else drawBox(el, x, y, w, h);
  if (s.text) placeCaption(el, s.text);
});
