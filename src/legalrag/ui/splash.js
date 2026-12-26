/* The opening: a section sign made of the letters of one contract page. Scrolling takes it apart;
   the letters of the answer stay red, and every letter lands where the contract prints it. */

import { createPainter, rgb } from "./painter.js";

const [DEEP, RED, HOT, SPARK] = ["#a3141b", "#e0252b", "#ff3d41", "#ffb9b5"].map(rgb);
const [WHITE, GREY, BLACK] = ["#ffffff", "#9a9a9a", "#000000"].map(rgb);
const MARK = rgb("#ff7377"); // --mark in app.css
const WIDE = 1.2; // width / height: from here on the name stands beside the sign, as in app.css

const clamp = (x) => Math.min(1, Math.max(0, x));
const smooth = (x) => x * x * (3 - 2 * x);
const span = (p, from, to) => smooth(clamp((p - from) / (to - from)));
const mix = (a, b, x) => a + (b - a) * x;
const ease = (seconds, dt) => 1 - Math.exp(-dt / seconds); // the same speed on 60 and 144 Hz screens

/* How the sign moves. It turns and leans towards the mouse. Dragging it, with the mouse or a finger,
   spins it freely; let go and it keeps its momentum, then swings back to the front like a pendulum. */
function createMotion(root, reach) {
  const now = { x: 0, y: 0, spin: 0 };
  const goal = { x: 0, y: 0 };
  let speed = 0; // of the spin, radians per second
  let held = null; // the pointer that drags: { id, x, at }

  const aim = (e) => {
    goal.x = clamp(e.clientX / innerWidth) * 2 - 1;
    goal.y = clamp(e.clientY / innerHeight) * 2 - 1;
  };
  const drop = (e) => {
    if (held?.id !== e.pointerId) return;
    if (e.timeStamp - held.at > 90) speed = 0; // it stood still before it was let go
    held = null;
    root.classList.remove("held");
  };
  root.addEventListener("pointerdown", (e) => {
    if (held || e.button || e.target.closest("button")) return;
    held = { id: e.pointerId, x: e.clientX, at: e.timeStamp };
    speed = 0;
    root.setPointerCapture(e.pointerId);
    root.classList.add("held");
  });
  root.addEventListener("pointermove", (e) => {
    if (held?.id !== e.pointerId) {
      if (e.pointerType !== "touch") aim(e);
      return;
    }
    const by = (e.clientX - held.x) / reach();
    const seconds = Math.max(0.004, (e.timeStamp - held.at) / 1000);
    now.spin += by;
    speed = mix(speed, Math.max(-14, Math.min(14, by / seconds)), 0.5);
    [held.x, held.at] = [e.clientX, e.timeStamp];
    if (e.pointerType !== "touch") goal.y = clamp(e.clientY / innerHeight) * 2 - 1;
  });
  root.addEventListener("pointerup", drop);
  root.addEventListener("pointercancel", drop); // a finger that scrolls after all
  root.addEventListener("lostpointercapture", drop);
  root.addEventListener("pointerleave", () => {
    if (!held) [goal.x, goal.y] = [0, 0];
  });

  return {
    now,
    reset() {
      [now.x, now.y, now.spin, goal.x, goal.y, speed] = [0, 0, 0, 0, 0, 0];
      held = null;
      root.classList.remove("held");
    },
    step(dt) {
      now.x += (goal.x - now.x) * ease(0.13, dt);
      now.y += (goal.y - now.y) * ease(0.13, dt);
      if (held) return;
      speed += (-7 * Math.sin(now.spin) - 1.9 * speed) * dt;
      now.spin += speed * dt;
    },
  };
}

/* the same sequence each time, so the opening always looks alike */
function randomizer(seed) {
  let s = seed;
  return () => {
    s = (s * 16807) % 2147483647;
    return s / 2147483647;
  };
}

/* spread about n points evenly over the shape of the section sign; its height is 1 */
function signPoints(n, random) {
  const [w, h] = [420, 560];
  const canvas = Object.assign(document.createElement("canvas"), { width: w, height: h });
  const pen = canvas.getContext("2d", { willReadFrequently: true });
  pen.font = '500 520px "STIX Two Text", serif';
  pen.textAlign = "center";
  pen.fillText("§", w / 2, 430);
  const { data } = pen.getImageData(0, 0, w, h);
  const inside = (x, y) => x < w && y < h && data[(Math.floor(y) * w + Math.floor(x)) * 4 + 3] > 120;
  let [x0, x1, y0, y1, area] = [w, 0, h, 0, 0];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (!inside(x, y)) continue;
      area += 1;
      [x0, x1, y0, y1] = [Math.min(x0, x), Math.max(x1, x), Math.min(y0, y), Math.max(y1, y)];
    }
  }
  const step = Math.sqrt(area / n);
  const height = y1 - y0;
  const points = [];
  for (let y = y0; y <= y1; y += step) {
    for (let x = x0; x <= x1; x += step) {
      const [a, b] = [x + random() * step, y + random() * step];
      if (inside(a, b)) points.push([(a - (x0 + x1) / 2) / height, (b - (y0 + y1) / 2) / height]);
    }
  }
  for (let i = points.length - 1; i > 0; i--) {
    const k = Math.floor(random() * (i + 1));
    [points[i], points[k]] = [points[k], points[i]];
  }
  return { points, ratio: (x1 - x0) / height };
}

function makeParts(letters, random) {
  const { chars } = letters;
  const { points, ratio } = signPoints(Math.round(chars.length * 0.88), random);
  const heights = chars.map((c) => c[2]);
  const [low, high] = [Math.min(...heights), Math.max(...heights)];
  const order = chars.map((_, i) => [random(), i]).sort((a, b) => a[0] - b[0]).map((x) => x[1]);
  const parts = chars.map(([char, tx, ty, quoted], i) => {
    let at = points[order[i]];
    const dust = !at; // letters that do not fit in the sign drift around it
    if (dust) {
      const [r, angle] = [0.5 + random() * 0.38, random() * Math.PI * 2];
      at = [Math.cos(angle) * r * 0.86, Math.sin(angle) * r];
    }
    const [k, depth] = [random(), random()];
    let ink = DEEP;
    if (!dust && k >= 0.24) ink = k < 0.72 ? RED : k < 0.965 ? HOT : SPARK;
    return {
      char, tx, ty, quoted, k, ink,
      sx: at[0], sy: at[1], sz: (random() - 0.5) * (dust ? 0.7 : 0.15),
      angle: random() * Math.PI * 2, radius: 0.52 + Math.sqrt(random()) * 0.75, depth: 0.45 + depth * depth * 1.5,
      phase: random() * Math.PI * 2, late: (ty - low) / (high - low || 1),
      size: dust ? 0.55 + random() * 0.3 : 0.8 + random() * 0.5, alpha: dust ? 0.55 : 0.72 + random() * 0.28,
    };
  });
  return { parts, ratio };
}

/* null if this browser cannot draw it: the app then starts without the opening */
export function createSplash(root, letters) {
  const stage = root.querySelector(".stage");
  const canvas = root.querySelector("canvas");
  const painter = createPainter(canvas, letters.chars.map((c) => c[0]), letters.chars.length);
  if (!painter) return null;
  const [left, right] = root.querySelectorAll("h1 span");
  const line = root.querySelector(".line");
  const cue = root.querySelector(".cue");
  const behind = document.querySelectorAll(".top, main");
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  const { parts, ratio } = makeParts(letters, randomizer(7));

  let [W, H, frame, shown, born, last] = [0, 0, 0, 0, 0, 0];
  let auto = null; // set while the button plays the opening
  let lost = false; // the graphics card gave up, for example after sleep
  let page = null; // where the app shows the contract page
  let pane = null;
  let marks = [];

  const signHeight = () => (W > H * WIDE ? Math.min(H * 0.8, H - 148, W * 0.46) : Math.min(H * 0.46, W * 0.95));
  const motion = createMotion(root, () => signHeight() * 0.3); // about half as wide as the sign

  function measure() {
    if (root.hidden) return;
    [W, H] = [innerWidth, innerHeight];
    painter.resize(W, H, Math.min(2, devicePixelRatio || 1));
    const element = document.querySelector(`main .page[data-page="${letters.page}"]`);
    page = element?.getBoundingClientRect() || null;
    pane = element?.closest(".pane").getBoundingClientRect() || null;
    marks = element ? [...element.querySelectorAll(".mark")].map((m) => m.getBoundingClientRect()) : [];
    root.style.setProperty("--gap", `${signHeight() * ratio * 1.16}px`);
    if (calm.matches) draw(0, 9);
  }

  /* p: how far the opening is scrolled, 0 to 1. t: seconds since it appeared. */
  function draw(p, t) {
    const still = calm.matches;
    const sign = signHeight();
    const loose = Math.max(still ? 0 : 1 - span(t, 0.15, 1.9), span(p, 0.05, 0.34));
    const { x: mx, y: my, spin } = motion.now;
    const held = still ? 0 : 1 - loose; // how much the sign, rather than the scrolling, decides
    const [cx, cy] = [W / 2, H / 2 - (W > H * WIDE ? H * 0.012 : 0)];
    const [signX, signY] = [cx + mx * sign * 0.05 * held, cy + my * sign * 0.012 * held];
    const sway = Math.sin(t * 0.42) * 0.3 * (1 - Math.abs(mx)); // only while the mouse is away
    const turn = (sway + Math.sin((mx * Math.PI) / 2) * 1.05 + spin) * held;
    const tilt = my * 0.38 * held;
    const [cos, sin, tcos, tsin] = [Math.cos(turn), Math.sin(turn), Math.cos(tilt), Math.sin(tilt)];
    painter.clear(BLACK);

    const top = pane ? pane.top : 0;
    const bottom = pane ? Math.min(H, pane.bottom) : H;
    const scale = page ? page.width / letters.width : 1;
    let sheet = H + 40;
    if (page) {
      sheet = mix(H + 40, Math.max(top, page.top), span(p, 0.55, 0.7));
      painter.box(WHITE, page.left, sheet, page.width, Math.min(bottom, page.bottom) - sheet);
      marks.forEach((m, i) => {
        painter.box(MARK, m.left, m.top, m.width * span(p, 0.85 + i * 0.012, 0.885 + i * 0.012), m.height);
      });
    }
    const marked = span(p, 0.85, 0.95) >= 0.5;
    const swing = t * 0.02 + p * 1.5;
    const reach = Math.min(W, H * 2.1) * 0.56;

    for (const q of parts) {
      // 1: in the sign, which turns with the mouse; what is behind is dimmer
      const deep = q.sz * cos - q.sx * sin;
      const z = deep * tcos + q.sy * tsin;
      const near = 1 / (1 - z * 0.55);
      let x = signX + (q.sx * cos + q.sz * sin) * near * sign;
      let y = signY + (q.sy * tcos - deep * tsin) * near * sign;
      let size = sign * 0.0165 * q.size * near;
      let { alpha, ink } = q;
      alpha = Math.min(1, alpha * Math.max(0.35, 1 + z * 1.5));
      if (!still && loose < 1) {
        x += Math.sin(t * 0.9 + q.phase) * 1.4;
        y += Math.cos(t * 0.8 + q.phase * 2) * 1.4;
      }
      // 2: loose, around the headline
      const away = smooth(clamp(loose * 1.35 - q.k * 0.35));
      if (away > 0) {
        const angle = q.angle + swing * (0.5 + 0.5 * q.depth) - (1 - away) * 2.1;
        const far = q.radius * (1 + 0.12 * q.depth);
        x = mix(x, cx + Math.cos(angle) * far * reach, away);
        y = mix(y, cy + Math.sin(angle) * far * H * 0.62, away);
        size = mix(size, q.quoted ? 17 : 8 + 9 * q.depth, away);
        alpha = mix(alpha, q.quoted ? 0.95 : 0.12 + 0.16 * q.depth, away);
        if (away > 0.35 + q.k * 0.4) ink = q.quoted ? HOT : q.k < 0.4 ? WHITE : GREY;
      }
      // 3: back where the contract prints it, the first lines first
      const home = page ? span(p, 0.57 + q.late * 0.13, 0.73 + q.late * 0.13) : 0;
      if (home > 0) {
        const goal = page.top + q.ty * scale;
        x = mix(x, page.left + q.tx * scale, home);
        y = mix(y, goal, home);
        size = mix(size, letters.size * scale, home);
        alpha = mix(alpha, goal < top || goal > bottom ? 0 : 1, home);
      }
      if (page && y > sheet && x > page.left && x < page.right) ink = q.quoted && !marked ? RED : BLACK;
      if (alpha < 0.02 || x < -20 || x > W + 20 || y < -20 || y > H + 20) continue;
      painter.letter(q.char, ink !== BLACK, ink, x, y, size, alpha);
    }
    painter.show();

    const words = still ? 1 : span(t, 0.7, 1.9);
    const parted = span(p, 0.04, 0.24);
    const [enter, leave] = [span(p, 0.24, 0.38), span(p, 0.5, 0.6)];
    for (const [word, side] of [[left, -1], [right, 1]]) {
      word.style.opacity = (1 - parted) * words;
      word.style.transform = `translateX(${side * parted * 16}vw)`;
    }
    line.style.opacity = enter * (1 - leave);
    line.style.transform = `translateY(${(1 - enter - leave) * 38}vh)`;
    cue.style.opacity = (1 - span(p, 0.02, 0.1)) * words;
    cue.style.visibility = p > 0.1 ? "hidden" : "";
    stage.style.opacity = 1 - span(p, 0.93, 1);
  }

  function step(now) {
    if (root.hidden) return;
    born ||= now;
    const dt = Math.min(0.05, Math.max(0, (now - (last || now)) / 1000));
    last = now;
    const end = root.scrollHeight - H;
    if (auto) {
      const x = clamp((now - auto.at) / auto.ms);
      root.scrollTop = mix(auto.from, end, x < 0.5 ? 2 * x * x : 1 - 2 * (1 - x) ** 2);
      if (x === 1) auto = null;
    }
    const wanted = end > 0 ? clamp(root.scrollTop / end) : 0;
    shown += (wanted - shown) * ease(0.11, dt);
    if (Math.abs(wanted - shown) < 0.0006) shown = wanted;
    motion.step(dt);
    draw(shown, (now - born) / 1000);
    if (shown > 0.997) close();
    else frame = requestAnimationFrame(step);
  }

  function open() {
    if (lost) return;
    root.hidden = false;
    root.scrollTop = 0;
    [shown, born, last, auto] = [0, 0, 0, null];
    motion.reset();
    for (const el of behind) el.inert = true;
    root.querySelector(".track").style.height = calm.matches ? "100vh" : "";
    measure();
    cancelAnimationFrame(frame);
    if (!calm.matches) frame = requestAnimationFrame(step);
    root.focus();
  }

  function close() {
    if (root.hidden) return;
    root.hidden = true;
    auto = null;
    for (const el of behind) el.inert = false;
    // The wheel is often still turning: it must not push the page away.
    let quiet = 0;
    let last = 0;
    const hold = (e) => {
      e.preventDefault();
      clearTimeout(quiet);
      quiet = setTimeout(release, 220);
    };
    function release() {
      removeEventListener("wheel", hold, true);
      clearTimeout(last);
    }
    last = setTimeout(release, 1200);
    quiet = setTimeout(release, 220);
    addEventListener("wheel", hold, { capture: true, passive: false });
  }

  canvas.addEventListener("webglcontextlost", () => {
    lost = true;
    close();
  });
  root.querySelector("button").addEventListener("click", () => {
    if (calm.matches) close();
    else auto = { at: performance.now(), from: root.scrollTop, ms: 4200 };
  });
  root.addEventListener("wheel", () => {
    auto = null;
    if (calm.matches) close();
  }, { passive: true });
  root.addEventListener("keydown", (e) => {
    if (e.key === "Escape") close();
  });
  return { open, close, measure };
}
