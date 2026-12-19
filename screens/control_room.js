// The video wall. Python decides everything about safety; this file only plays the clips and draws the results.
const RED = "#ff3b47", YELLOW = "#ffc21e", WHITE = "#ffffff", DIM = "#9db0bc";
const BOX = ["rgba(255,255,255,0.72)", YELLOW, YELLOW, RED];  // person box colour by severity (0 = nothing wrong)
const LABEL = ["Normal", "Medium", "High", "Critical"];
const walls = new WeakMap();

export default function ({ parentElement, data }) {
  let wall = walls.get(parentElement);
  if (!wall) walls.set(parentElement, (wall = new Wall(parentElement)));
  wall.use(data);
  return () => { wall.stop(); walls.delete(parentElement); };
}

class Wall {
  constructor(root) {
    this.$ = (q) => root.querySelector(q);
    this.time = 0; this.chosen = null; this.spoken = new Set(); this.video = null; this.sound = new Audio();
    this.$(".play").onclick = () => (this.playing ? this.pause() : this.play());
    this.$(".scrub input").oninput = (e) => { const time = Number(e.target.value); this.pause(); this.seek(time); };
    this.$(".maptoggle").onclick = (e) => {
      const show = this.$(".plan").hasAttribute("hidden");
      this.$(".plan").toggleAttribute("hidden", !show); e.currentTarget.setAttribute("aria-pressed", show);
      this.draw();
    };
    new ResizeObserver(() => this.draw()).observe(this.$(".stage"));
  }

  use(data) {
    this.data = data; this.spoken.clear(); this.shown = null;
    this.rooms = Object.fromEntries(Object.keys(data.cameras).map((n) => [n, this.limits(n)]));
    this.scrubBars();
    if (!this.video) this.build(); else this.draw();
  }

  build() {
    const names = Object.keys(this.data.cameras), [w, h] = this.data.size;
    // All cameras are in one video, two by two. Its own time drives the boxes and the alarms, so they always fit the picture.
    this.video = Object.assign(document.createElement("video"), { muted: true, playsInline: true, loop: true, preload: "auto" });
    this.picture = Object.assign(document.createElement("canvas"), { width: 2 * w, height: 2 * h });  // the last good picture
    this.video.onseeked = () => this.draw();
    // Fetched as bytes, so that jumping to any moment works on every server.
    fetch("app/static/cameras.mp4").then((r) => { if (!r.ok) throw Error(r.status); return r.arrayBuffer(); })
      .then((bytes) => {
        this.video.onloadeddata = () => { this.seek(this.time); if (this.playing) this.play(); };
        this.video.src = URL.createObjectURL(new Blob([bytes], { type: "video/mp4" }));
      })
      .catch(() => { this.$(".headline b").textContent = "Camera feed could not be loaded — please reload"; });
    for (let i = 0; i < names.length - 1; i++) {
      const thumb = add(this.$(".thumbs"), "button", "thumb"); thumb.type = "button"; thumb.title = "Show on the big screen";
      add(thumb, "canvas"); add(thumb, "span", "tag");
      const pick = () => { this.chosen = thumb.dataset.name; this.chosenUntil = performance.now() + 8000; this.draw(); };
      thumb.onclick = pick;
    }
    this.$(".scrub input").max = this.data.seconds;
    this.seek(this.data.start);
    this.play();
  }

  play() {
    this.playing = true; this.$(".play").textContent = "❙❙ Pause";
    // Only a browser that forbids playing pauses the wall. A play that was cut short by a jump is fine.
    if (this.video.src) this.video.play().catch((e) => { if (e.name === "NotAllowedError") this.pause(); });
    cancelAnimationFrame(this.timer); this.timer = requestAnimationFrame(() => this.tick());
  }

  pause() {
    this.playing = false; this.$(".play").textContent = "▶ Play"; cancelAnimationFrame(this.timer);
    this.video.pause();
    this.draw();
  }

  stop() { this.pause(); this.sound.pause(); URL.revokeObjectURL(this.video.src); }

  seek(time) {
    this.time = time; this.spoken.clear();
    if (this.video.readyState) this.video.currentTime = time;
    this.draw();
  }

  tick() {
    if (!this.playing) return;
    if (this.video.readyState > 1 && !this.video.seeking) {
      const time = this.video.currentTime;
      if (time < this.time - 1) this.spoken.clear();  // the video starts again
      this.time = Math.min(time, this.data.seconds - 0.01);
    }
    this.draw();
    this.timer = requestAnimationFrame(() => this.tick());
  }

  // ---------- what is happening now ----------
  active(name) {
    return this.data.cameras[name].alerts.filter((a) => a.start <= this.time && (a.end === null || a.end > this.time));
  }

  level(name) { return Math.max(0, ...this.active(name).map((a) => a.severity)); }

  people(name) {  // boxes were checked 8 times per second; slide them smoothly in between
    const frames = this.data.cameras[name].people, at = Math.min(this.time * this.data.fps, frames.length - 1), n = Math.floor(at);
    const next = new Map((frames[n + 1] || []).map((p) => [p.id, p]));
    return frames[n].map((p) => {
      const q = next.get(p.id);
      return q ? { ...p, box: p.box.map((v, i) => v + (q.box[i] - v) * (at - n)) } : p;
    });
  }

  before(name, id) {  // the same person one second ago
    const frames = this.data.cameras[name].people, n = Math.max(Math.floor(this.time * this.data.fps) - this.data.fps, 0);
    return frames[n].find((p) => p.id === id);
  }

  draw() {
    if (!this.video) return;
    const names = Object.keys(this.data.cameras), newest = (n) => Math.max(0, ...this.active(n).filter((a) => a.severity === this.level(n)).map((a) => a.start));
    let order = [...names].sort((a, b) => this.level(b) - this.level(a) || newest(b) - newest(a));  // the most serious camera gets the big screen
    if (this.chosen && performance.now() < this.chosenUntil) order = [this.chosen, ...order.filter((n) => n !== this.chosen)];
    if (this.video.readyState > 1 && !this.video.seeking) this.picture.getContext("2d").drawImage(this.video, 0, 0);
    this.camera(this.$(".big"), order[0], true);
    [...this.$(".thumbs").children].forEach((thumb, i) => { thumb.dataset.name = order[i + 1]; this.camera(thumb.querySelector("canvas"), order[i + 1], false, thumb); });
    if (!this.$(".plan").hasAttribute("hidden")) this.plan(names);
    this.updateBig(order[0]);
    this.alarms(names);
    const total = this.data.seconds;
    this.$(".scrub .fill").style.width = `${this.time / total * 100}%`;
    this.$(".scrub input").value = this.time;
  }

  // ---------- draw one camera, cropped to fill its box ----------
  camera(canvas, name, big, thumb) {
    const g = canvas.getContext("2d"), [w, h] = this.data.size, cam = this.data.cameras[name];
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = Math.round(canvas.clientWidth * dpr), ch = Math.round(canvas.clientHeight * dpr);
    if (!cw || !ch) return;
    if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }
    g.setTransform(1, 0, 0, 1, 0, 0); g.fillStyle = "#05080b"; g.fillRect(0, 0, cw, ch);
    const scale = Math.max(cw / w, ch / h), place = cam.number - 1;              // fill the box, crop the overflow
    g.setTransform(scale, 0, 0, scale, (cw - w * scale) / 2, (ch - h * scale) / 2);
    g.imageSmoothingQuality = "high";
    g.drawImage(this.picture, (place % 2) * w, (place > 1) * h, w, h, 0, 0, w, h);
    const unit = big ? 1 : 2.4;
    for (const z of cam.zones) {
      const closed = z.robot && this.data.robot, pts = z.points.map(([x, y]) => [x * w, y * h]);
      shape(g, pts);
      if (closed) { g.fillStyle = hatch(g, RED, 14); g.fill(); }
      else { g.fillStyle = "rgba(90,170,255,0.10)"; g.fill(); }
      g.strokeStyle = closed ? RED : "rgba(150,200,255,0.9)"; g.lineWidth = 2 * unit;
      g.setLineDash(closed ? [] : [11 * unit, 7 * unit]); g.stroke(); g.setLineDash([]);
      if (big) {
        const x = Math.min(...pts.map((p) => p[0])), y = Math.max(...pts.map((p) => p[1]));
        pill(g, z.robot ? `${z.name} · robot ${this.data.robot ? "running" : "stopped"}` : z.name, x, y, 15, closed ? RED : "#8fd0ff");
      }
    }
    for (const p of this.people(name)) {
      const [x1, y1, x2, y2] = p.box, colour = BOX[p.level];
      g.save();
      if (p.level) { g.shadowColor = colour; g.shadowBlur = 12 * unit; }
      g.strokeStyle = colour; g.lineWidth = (p.level ? 3 : 1.5) * unit; corners(g, x1, y1, x2, y2, Math.min((x2 - x1) * 0.28, 22));
      g.restore();
      if (big && p.approach) this.arrow(g, p, this.before(name, p.id));
      if (big && (p.level || p.approach)) pill(g, `${p.id}  ${p.why}`, x1 - 1, y1, 16, colour, true);
      else if (big) pill(g, `${p.id}`, x1 - 1, y1, 15, "rgba(255,255,255,0.75)");
    }
    g.setTransform(1, 0, 0, 1, 0, 0);
    if (thumb) {
      const level = this.level(name);
      thumb.className = `thumb level${level}`;
      const tag = thumb.querySelector(".tag"), text = `${cam.number} · ${cam.place}` + (level ? ` · ${LABEL[level]}` : "");
      if (tag.textContent !== text) tag.textContent = text;
    }
  }

  arrow(g, p, old) {  // where this person will be in two seconds
    if (!old) return;
    const [x, y] = this.feet(p), [a, b] = this.feet(old), [w, h] = this.data.size;
    const from = [x * w, y * h], to = [(x + (x - a) * 2) * w, (y + (y - b) * 2) * h], turn = Math.atan2(to[1] - from[1], to[0] - from[0]);
    for (const [colour, width] of [["#05080b", 11], [YELLOW, 6]]) {
      g.save(); g.strokeStyle = g.fillStyle = colour; g.lineWidth = width; g.lineJoin = "miter";
      g.beginPath(); g.moveTo(...from); g.lineTo(...to); g.stroke();
      g.translate(...to); g.rotate(turn); g.beginPath(); g.moveTo(20, 0); g.lineTo(-6, -13); g.lineTo(-6, 13); g.closePath();
      g.lineWidth = width - 6; if (width > 6) g.stroke(); g.fill(); g.restore();
    }
  }

  updateBig(name) {
    const cam = this.data.cameras[name], level = this.level(name);
    this.$(".cam .num").textContent = cam.number;
    this.$(".cam .place").textContent = cam.place;
  }

  // ---------- floor map ----------
  feet(p) { const [w, h] = this.data.size; return [(p.box[0] + p.box[2]) / 2 / w, p.box[3] / h]; }

  floor(name, [x, y]) {  // a floor point further up in the picture is further away from the camera
    const depth = 1 / Math.max(y - this.data.cameras[name].horizon, 0.08);
    return [(x - 0.5) * depth, depth];
  }

  limits(name) {  // the part of the floor that this room must show
    const cam = this.data.cameras[name];
    const spots = [...cam.zones.flatMap((z) => z.points), ...cam.people.flat().map((p) => this.feet(p))].map((q) => this.floor(name, q));
    const xs = spots.map((q) => q[0]), ys = spots.map((q) => q[1]);
    return spots.length ? [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)] : [-1, 1, 1, 3];
  }

  plan(names) {
    const canvas = this.$(".plan canvas"), g = canvas.getContext("2d"), W = 704, H = 430, w = 340, h = 203;
    if (canvas.width !== W) { canvas.width = W; canvas.height = H; }
    g.fillStyle = "#070b0f"; g.fillRect(0, 0, W, H);
    names.forEach((name, i) => {
      const cam = this.data.cameras[name], left = 12 + (i % 2) * w, top = 12 + (i > 1) * h, [x0, x1, y0, y1] = this.rooms[name], level = this.level(name);
      if (level) { g.fillStyle = level === 3 ? "rgba(255,59,71,0.18)" : "rgba(255,194,30,0.16)"; g.fillRect(left, top, w, h); }
      const spot = (q) => { const [x, y] = this.floor(name, q); return [left + 60 + (x - x0) / (x1 - x0) * (w - 100), top + h - 34 - (y - y0) / (y1 - y0) * (h - 84)]; };
      for (const z of cam.zones) {
        const closed = z.robot && this.data.robot;
        shape(g, z.points.map(spot)); if (closed) { g.fillStyle = hatch(g, RED, 12); g.fill(); }
        g.strokeStyle = closed ? RED : "rgba(150,200,255,0.8)"; g.lineWidth = closed ? 3 : 2; g.stroke();
      }
      for (const p of this.people(name)) {
        const [x, y] = spot(this.feet(p));
        g.beginPath(); g.arc(x, y, 14, 0, 7); g.fillStyle = p.level ? BOX[p.level] : "#35c98a"; g.fill(); g.strokeStyle = "#05080b"; g.lineWidth = 2.5; g.stroke();
        g.fillStyle = "#05080b"; g.font = "700 18px Barlow, sans-serif"; g.textAlign = "center"; g.fillText(p.id, x, y + 6); g.textAlign = "left";
      }
      g.fillStyle = "#cfdae1"; g.font = "600 21px Barlow, sans-serif"; g.fillText(`${cam.number}  ${cam.place}`, left + 14, top + 28);
      g.save(); g.fillStyle = "#8aa0ac"; g.translate(left + 24, top + h - 22); g.fillRect(-10, -6, 15, 12); g.beginPath(); g.moveTo(5, 0); g.lineTo(13, -7); g.lineTo(13, 7); g.fill(); g.restore();  // camera
    });
    g.strokeStyle = "#8aa0ac"; g.lineWidth = 7; g.strokeRect(12, 12, 2 * w, 2 * h);  // walls, with a door between the rooms
    g.lineWidth = 5; g.beginPath();
    for (const y of [12, 12 + h]) { g.moveTo(12 + w, y); g.lineTo(12 + w, y + 75); g.moveTo(12 + w, y + 130); g.lineTo(12 + w, y + h); }
    for (const x of [12, 12 + w]) { g.moveTo(x, 12 + h); g.lineTo(x + 215, 12 + h); g.moveTo(x + 280, 12 + h); g.lineTo(x + w, 12 + h); }
    g.stroke();
  }

  // ---------- alarms ----------
  alarms(names) {
    const now = this.time, begun = names.flatMap((n) => this.data.cameras[n].alerts).filter((a) => a.start <= now);
    const live = begun.filter((a) => a.end === null || a.end > now).sort((a, b) => b.severity - a.severity || b.start - a.start);
    const top = live[0], level = top ? top.severity : 0;
    this.$(".wall").className = `wall level${level}`;
    const sign = this.$(".headline .sign");
    sign.toggleAttribute("hidden", !top); if (top) sign.src = `app/static/signs/${top.kind}.svg`;
    const headline = top ? top.headline : "All clear", where = top ? `${top.camera} · ${top.zone} · ${top.who}` : "All cameras normal";
    if (this.$(".headline b").textContent !== headline) this.$(".headline b").textContent = headline;
    if (this.$(".headline small").textContent !== where) this.$(".headline small").textContent = where;
    this.$("time").textContent = this.clock(now);
    const unsure = names.reduce((sum, n) => sum + this.people(n).filter((p) => p.unclear).length, 0);
    const check = this.$(".check"); check.toggleAttribute("hidden", !unsure);
    if (unsure) check.textContent = `${unsure} to check`;

    const key = live.map((a) => a.id).join();
    if (key !== this.shown) {
      this.shown = key;
      this.$(".alarms").replaceChildren(...live.map((a) => this.chip(a)));
    }
    for (const span of this.$(".alarms").querySelectorAll("[data-start]")) {
      const seconds = `${Math.floor(now - span.dataset.start)}s`; if (span.textContent !== seconds) span.textContent = seconds;
    }
    const fresh = live.find((a) => now - a.start < 0.5 && !this.spoken.has(a.id));
    if (this.playing && this.data.voice && fresh) {
      this.spoken.add(fresh.id);
      this.sound.src = `app/static/sounds/${this.data.voice}_${fresh.kind}.mp3`; this.sound.play().catch(() => {});
    }
  }

  chip(a) {
    const chip = add(null, "div", `chip level${a.severity}`);
    const sign = add(chip, "img"); sign.src = `app/static/signs/${a.kind}.svg`; sign.alt = "";
    const text = add(chip, "div");
    add(text, "b", "", a.headline);
    add(text, "small", "", `${a.camera} · ${a.zone}` + (a.who === "Camera" ? "" : ` · ${a.who.toLowerCase()}`) + (a.seconds_ahead ? ` · warned ${a.seconds_ahead.toFixed(1)}s early` : ""));
    const time = add(chip, "time"); time.dataset.start = a.start;
    return chip;
  }

  scrubBars() {
    const total = this.data.seconds, bars = document.createDocumentFragment();
    for (const cam of Object.values(this.data.cameras)) {
      for (const a of [...cam.alerts].sort((x, y) => x.severity - y.severity)) {
        const i = add(bars, "i", `level${a.severity}`);
        i.style.left = `${a.start / total * 100}%`; i.style.width = `${((a.end ?? total) - a.start) / total * 100}%`;
      }
    }
    this.$(".scrub .bars").replaceChildren(bars);
  }

  clock(seconds) { return new Date((this.data.clock_start + Math.floor(seconds)) * 1000).toISOString().slice(11, 19); }
}

function add(parent, tag, name = "", text = "") {
  const item = Object.assign(document.createElement(tag), { className: name, textContent: text });
  if (parent) parent.append(item);
  return item;
}

function shape(g, points) {
  g.beginPath(); points.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y))); g.closePath();
}

function corners(g, x1, y1, x2, y2, cut) {  // draw only the four corners of the box, like a camera focus mark
  g.beginPath();
  for (const [x, y, dx, dy] of [[x1, y1, 1, 1], [x2, y1, -1, 1], [x1, y2, 1, -1], [x2, y2, -1, -1]]) {
    g.moveTo(x + dx * cut, y); g.lineTo(x, y); g.lineTo(x, y + dy * cut);
  }
  g.stroke();
}

const patterns = new Map();
function hatch(g, colour, size) {  // diagonal stripes, like the paint on a real danger area
  if (!patterns.has(colour + size)) {
    const tile = document.createElement("canvas"); tile.width = tile.height = size;
    const t = tile.getContext("2d"); t.strokeStyle = colour; t.lineWidth = size / 5; t.beginPath();
    for (const d of [-size, 0, size]) { t.moveTo(d, size); t.lineTo(d + size, 0); }
    t.globalAlpha = 0.5; t.stroke(); patterns.set(colour + size, tile);
  }
  return g.createPattern(patterns.get(colour + size), "repeat");
}

function pill(g, text, x, bottom, size, accent, solid) {  // a small rounded tag that reads on a dark picture
  g.font = `600 ${size}px Barlow, "Segoe UI", sans-serif`;
  const pad = size * 0.5, w = g.measureText(text).width + pad * 2 + 6, high = size + 10;
  const left = Math.min(Math.max(x, 2), g.canvas.width / g.getTransform().a - w), top = Math.max(bottom - high, 2);
  g.beginPath(); g.roundRect(left, top, w, high, 4);
  g.fillStyle = solid ? accent : "rgba(5,8,11,0.78)"; g.fill();
  g.fillStyle = accent; g.fillRect(left, top, 3, high);
  g.fillStyle = solid ? (accent === YELLOW ? "#05080b" : "#ffffff") : "#eef3f6";
  g.fillText(text, left + pad + 4, top + high - size * 0.42);
}
