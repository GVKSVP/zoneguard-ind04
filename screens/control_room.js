// The control room. Python decides everything about safety; this file only plays the cameras and draws the results.
const walls = new WeakMap(), calm = matchMedia("(prefers-reduced-motion: reduce)");
let clip, voice = "";  // the loaded video and the chosen voice are kept while the app is open, also on other pages

export default function ({ parentElement, data, setStateValue }) {
  let wall = walls.get(parentElement);
  if (!wall) walls.set(parentElement, (wall = new Wall(parentElement)));
  wall.tell = (running, press) => setStateValue("robot", { running, press });
  wall.use(data);
  return () => { wall.stop(); walls.delete(parentElement); };
}

class Wall {
  constructor(root) {
    this.$ = (q) => root.querySelector(q);
    this.big = 0; this.held = null; this.spoken = new Set(); this.sound = new Audio();
    const look = getComputedStyle(this.$(".wall"));
    [this.night, this.text, this.warn, this.danger, this.sign] = ["--night", "--text", "--warn", "--stop", "--sign"].map((name) => look.getPropertyValue(name).trim());
    this.colour = [this.text, this.warn, this.warn, this.danger];  // by severity, 0 = nothing wrong
    this.$(".play").onclick = () => (this.playing ? this.pause() : this.play());
    this.$(".scrub input").oninput = (e) => { const time = Number(e.target.value); this.pause(); this.seek(time); };
    this.$(".held button").onclick = () => this.hold(null);
    this.$(".robot").onclick = () => { this.robot(!this.on); this.press = Date.now(); this.tell(this.on, this.press); };
    this.$(`.voice [value="${voice}"]`).checked = true;
    this.$(".voice").onchange = (e) => { voice = e.target.value; this.sound.pause(); if (voice && this.top) this.say(this.top); };
    this.$(".map").onclick = (e) => { this.mapped = !this.mapped; e.currentTarget.setAttribute("aria-pressed", this.mapped); this.draw(); };
    document.addEventListener("keydown", (this.keys = (e) => this.key(e)));
    this.sizes = new ResizeObserver((all) => {
      const sharp = Math.min(devicePixelRatio || 1, 2);
      for (const { target: c } of all) Object.assign(c, { width: c.clientWidth * sharp, height: c.clientHeight * sharp, sharp });
      this.draw();
    });
    this.sizes.observe(this.$(".big"));
  }

  use(data) {
    if (this.press && this.press !== data.press) return;  // an older answer: the one for the last press is on its way
    this.data = data; this.spoken.clear();
    this.alerts = data.cameras.flatMap((cam, i) => cam.alerts.map((a) => ({ ...a, camera: i })));
    this.rooms = data.cameras.map((cam) => this.limits(cam));
    this.robot(data.robot); this.lanes();
    if (this.video) this.draw(); else this.build();
  }

  build() {
    this.tiles = this.data.cameras.map((cam, i) => {
      const tile = add(this.$(".alarms"), "button", "thumb"); tile.type = "button"; tile.onclick = () => this.hold(i);
      tile.canvas = add(tile, "canvas"); add(tile, "b", "", `${cam.number} ${cam.place}`);
      const state = add(tile, "span"); tile.state = add(state, "span"); tile.more = add(state, "span");
      this.sizes.observe(tile.canvas);
      return tile;
    });
    // All cameras are in one video, two by two. Its own time drives the boxes and the alarms, so they always fit the picture.
    this.video = Object.assign(document.createElement("video"), { muted: true, playsInline: true, loop: true, preload: "auto" });
    this.video.onseeked = () => this.draw();
    this.video.onloadeddata = () => { this.$(".wait").hidden = true; this.seek(this.time); if (this.playing) this.play(); };
    this.video.onerror = () => { this.$(".wait").textContent = "The camera pictures could not be loaded. Please load this page again."; clip = null; };
    // Fetched as a whole, so that jumping to any moment works on every server.
    clip ??= fetch("app/static/cameras.mp4").then((r) => (r.ok ? r.blob() : Promise.reject())).then((b) => URL.createObjectURL(b));
    clip.then((url) => { this.video.src = url; }, this.video.onerror);
    this.$(".scrub input").max = this.data.seconds;
    this.seek(this.data.start); this.play();
  }

  play() {
    this.state(true);
    // Only a browser that forbids playing pauses the wall. A play that was cut short by a jump is fine.
    if (this.video.src) this.video.play().catch((e) => { if (e.name === "NotAllowedError") this.pause(); });
    cancelAnimationFrame(this.timer); this.timer = requestAnimationFrame(() => this.tick());
  }

  pause() { this.state(false); cancelAnimationFrame(this.timer); this.video.pause(); this.draw(); }

  state(playing) { this.playing = playing; this.$(".play").classList.toggle("on", playing); this.$(".play").setAttribute("aria-label", playing ? "Pause" : "Play"); }

  stop() { this.pause(); this.sound.pause(); this.sizes.disconnect(); document.removeEventListener("keydown", this.keys); }

  seek(time) {
    this.time = Math.min(Math.max(time, 0), this.data.seconds - 0.05); this.spoken.clear();
    if (this.video.readyState) this.video.currentTime = this.time;
    this.draw();
  }

  tick() {
    if (this.video.readyState > 1 && !this.video.seeking) {
      const time = this.video.currentTime;
      if (time < this.time - 1) this.spoken.clear();  // the video starts again
      if (Math.floor(time * 24) !== Math.floor(this.time * 24)) {  // the video has 24 pictures per second: draw each one once
        this.time = Math.min(time, this.data.seconds - 0.05); this.draw();
      }
    }
    this.timer = requestAnimationFrame(() => this.tick());
  }

  key(e) {  // space plays and pauses, the arrows move the time, unless another control needs the key
    const on = e.composedPath()[0], line = on === this.$(".scrub input"), step = { ArrowLeft: -0.5, ArrowRight: 0.5 }[e.key];
    const needed = (q) => !line && on.closest?.(q);
    if (e.key === " " && !needed("button, a, input, select, textarea")) this.$(".play").click();
    else if (step && !needed("input, select, textarea")) { this.pause(); this.seek(this.time + step); }
    else return;
    e.preventDefault();
  }

  hold(i) { this.held = i; this.draw(); }

  robot(on) { this.on = on; this.$(".robot").setAttribute("aria-checked", on); put(this.$(".robot span"), on ? "Robot running" : "Robot stopped"); }

  // ---------- what is happening now ----------
  draw() {
    if (!this.video) return;
    const now = this.time, going = this.alerts.filter((a) => a.start <= now && (a.end === null || a.end > now));
    const same = (a, b) => a.camera === b.camera && a.who === b.who;
    const live = going.filter((a) => a.kind !== "approach" || !going.some((b) => b.kind === "robot" && same(a, b)))  // inside: the early warning is over
      .sort((a, b) => b.severity - a.severity || b.start - a.start);
    this.plate(live[0]); this.others(live); this.speak(live);
    const line = this.$(".scrub input"); line.value = now; line.setAttribute("aria-valuetext", this.clock(now)); put(this.$("time"), this.clock(now));
    const ready = this.video.readyState > 1 && !this.video.seeking;  // while it jumps, the last picture stays
    if (ready) this.camera(this.$(".big"), this.big, true);
    this.tiles.forEach((tile, i) => { if (this.mapped) this.plan(tile.canvas, i); else if (ready) this.camera(tile.canvas, i); });
  }

  plate(top) {  // the most serious alarm
    const seconds = top && Math.floor(this.time - top.start), key = top ? `${top.kind} ${top.camera} ${top.who}` : "ok";
    put(this.$(".since"), top ? ` · ${seconds ? `for ${seconds} s` : "just now"}` + (top.ahead ? ` · warned ${top.ahead.toFixed(1)} s earlier` : "") : "");
    this.top = top;
    if (key === this.shown) return;
    this.shown = key;
    const box = this.$(".headline"); box.className = `headline level${top ? top.severity : 0}`;
    this.$(".headline img").src = `app/static/signs/${top ? top.kind : "ok"}.svg`;
    put(this.$(".headline b"), top ? top.text : "All clear");
    put(this.$(".headline p span"), top ? this.data.cameras[top.camera].place + (top.who === "Camera" ? "" : ` · ${top.who}`) : "");
    flash(box, { transform: "scale(1.04)" });
  }

  others(live) {  // the most serious camera gets the big screen; each small camera tells its own alarm
    const big = this.held ?? (live.length ? live[0].camera : this.big);
    if (big !== this.big) { this.big = big; flash(this.$(".big"), { opacity: 0.2 }); }
    this.$(".held").hidden = this.held === null; put(this.$(".held span"), `Camera ${this.data.cameras[big].number} stays here`);
    this.tiles.forEach((tile, i) => {
      const mine = live.filter((a) => a.camera === i && (a !== live[0] || i !== big)), first = mine[0];
      tile.className = `thumb level${first ? first.severity : 0}${i === big ? " shown" : ""}`; tile.setAttribute("aria-pressed", this.held === i);
      put(tile.state, first ? first.short : i === big ? "On the big screen" : "No alarm"); put(tile.more, mine.length > 1 ? `+${mine.length - 1}` : "");
    });
  }

  speak(live) {
    const fresh = live.find((a) => this.time - a.start < 0.5 && !this.spoken.has(a));
    if (this.playing && voice && fresh && (this.sound.paused || fresh.severity > this.loud)) this.say(fresh);  // never cut off a more serious one
  }

  say(alarm) {
    this.spoken.add(alarm); this.loud = alarm.severity;
    this.sound.src = `app/static/sounds/${voice}_${alarm.kind}.mp3`; this.sound.play().catch(() => {});
  }

  people(i) {  // boxes were checked 8 times per second; slide them smoothly in between
    const frames = this.data.cameras[i].people, at = Math.min(this.time * this.data.fps, frames.length - 1), n = Math.floor(at);
    const next = new Map((frames[n + 1] || []).map((p) => [p.id, p]));
    return frames[n].map((p) => {
      const q = next.get(p.id);
      return q ? { ...p, box: p.box.map((v, k) => v + (q.box[k] - v) * (at - n)) } : p;
    });
  }

  // ---------- one camera picture ----------
  camera(canvas, i, big) {
    const g = canvas.getContext("2d"), [w, h] = this.data.size, { width: cw, height: ch, sharp } = canvas;
    if (!cw || !ch) return;
    const scale = Math.max(cw / w, ch / h), px = sharp / scale * (cw / sharp < 700 ? 0.75 : 1);  // fill the box; px = one point on the screen
    g.setTransform(scale, 0, 0, scale, (cw - w * scale) / 2, ch - h * scale);  // only the ceiling is cut: people and zones are lower
    g.drawImage(this.video, (i % 2) * w, (i > 1) * h, w, h, 0, 0, w, h);
    for (const z of this.data.cameras[i].zones) {
      const closed = z.robot && this.data.robot;
      if (!closed && !big) continue;
      shape(g, z.points.map(([x, y]) => [x * w, y * h]));
      if (closed) { g.globalAlpha = 0.15; g.fillStyle = this.danger; g.fill(); g.globalAlpha = 1; }
      g.strokeStyle = closed ? tape(g, this.danger, px) : this.text; g.lineWidth = (closed ? (big ? 8 : 4) : 2) * px; g.stroke();
      if (!closed && cw / sharp > 700) this.label(g, z.name, Math.min(...z.points.map((q) => q[0])) * w, Math.max(...z.points.map((q) => q[1])) * h, 0, px * 0.75);
    }
    for (const p of this.people(i)) {
      if (!big && !p.level) continue;
      const [x1, y1, x2, y2] = p.box;
      g.strokeStyle = this.colour[p.level]; g.lineWidth = (p.level ? 3 : 1.5) * px; g.strokeRect(x1, y1, x2 - x1, y2 - y1);
      if (big && p.approach) this.arrow(g, i, p, px);
      if (big) this.label(g, p.level ? `${p.id}  ${p.why}` : p.unclear ? `${p.id} ?` : `${p.id}`, x1 - 1.5 * px, y1, p.level, px);
    }
  }

  label(g, text, x, bottom, level, px) {
    g.font = `600 ${22 * px}px ${this.sign}`;
    const wide = g.measureText(text).width + 16 * px, left = Math.min(x, this.data.size[0] - wide);
    g.fillStyle = level ? this.colour[level] : this.night; g.fillRect(left, bottom - 30 * px, wide, 30 * px);
    g.fillStyle = level === 1 || level === 2 ? this.night : "#fff"; g.fillText(text, left + 8 * px, bottom - 8 * px);
  }

  arrow(g, i, p, px) {  // where this person will be in two seconds
    const old = this.data.cameras[i].people[Math.max(Math.floor((this.time - 1) * this.data.fps), 0)].find((q) => q.id === p.id);
    if (!old) return;
    const [w, h] = this.data.size, [x, y] = this.feet(p), [a, b] = this.feet(old), dx = (x - a) * 2 * w, dy = (y - b) * 2 * h, long = Math.hypot(dx, dy), s = 14 * px;
    g.save(); g.translate(x * w, y * h); g.rotate(Math.atan2(dy, dx));
    shape(g, [[0, -s / 3], [long - s, -s / 3], [long - s, -s], [long + s / 2, 0], [long - s, s], [long - s, s / 3], [0, s / 3]]);
    g.strokeStyle = this.night; g.lineWidth = 6 * px; g.stroke(); g.fillStyle = this.warn; g.fill(); g.restore();
  }

  // ---------- floor map ----------
  feet(p) { const [w, h] = this.data.size; return [(p.box[0] + p.box[2]) / 2 / w, p.box[3] / h]; }

  floor(cam, [x, y]) {  // a floor point further up in the picture is further away from the camera
    const depth = 1 / Math.max(y - cam.horizon, 0.08);
    return [(x - 0.5) * depth, depth];
  }

  limits(cam) {  // the part of the floor that this room must show
    const spots = [...cam.zones.flatMap((z) => z.points), ...cam.people.flat().map((p) => this.feet(p))].map((q) => this.floor(cam, q));
    const xs = spots.map((q) => q[0]), ys = spots.map((q) => q[1]);
    return spots.length ? [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)] : [-1, 1, 1, 3];
  }

  plan(canvas, i) {  // the same room from above, with the camera at the lower edge
    const g = canvas.getContext("2d"), cam = this.data.cameras[i], { sharp } = canvas, w = canvas.width / sharp, h = canvas.height / sharp, [x0, x1, y0, y1] = this.rooms[i];
    const spot = (q) => { const [x, y] = this.floor(cam, q); return [24 + (x - x0) / (x1 - x0) * (w - 48), h - 18 - (y - y0) / (y1 - y0) * (h - 62)]; };
    g.setTransform(sharp, 0, 0, sharp, 0, 0); g.clearRect(0, 0, w, h);
    for (const z of cam.zones) {
      const closed = z.robot && this.data.robot;
      shape(g, z.points.map(spot)); if (closed) { g.globalAlpha = 0.35; g.fillStyle = this.danger; g.fill(); g.globalAlpha = 1; }
      g.strokeStyle = closed ? tape(g, this.danger, 1) : this.text; g.lineWidth = closed ? 4 : 1.5; g.stroke();
    }
    g.textAlign = "center"; g.font = `600 17px ${this.sign}`;
    for (const p of this.people(i)) {
      const [x, y] = spot(this.feet(p));
      g.beginPath(); g.arc(x, y, 11, 0, 7); g.fillStyle = this.colour[p.level]; g.fill(); g.strokeStyle = this.night; g.lineWidth = 2; g.stroke();
      g.fillStyle = p.level === 3 ? "#fff" : this.night; g.fillText(p.id, x, y + 6);
    }
  }

  // ---------- time line ----------
  lanes() {
    const at = (s) => `${s / this.data.seconds * 100}%`, cams = this.data.cameras;
    this.$(".names").replaceChildren(...cams.map((c) => { const name = add(null, "span", "", `${c.number} `); add(name, "span", "", c.place); return name; }));
    this.$(".lanes").replaceChildren(...cams.map((c) => {
      const lane = add(null, "div");
      for (const a of [...c.alerts].sort((a, b) => a.severity - b.severity)) {  // red last, so that it lies on top
        Object.assign(add(lane, "i", `level${a.severity}`).style, { left: at(a.start), width: at((a.end ?? this.data.seconds) - a.start) });
      }
      return lane;
    }));
    this.$(".times").replaceChildren(...[0, 5, 10].map((s) => { const t = add(null, "span", "", this.clock(s)); t.style.left = at(s); return t; }));
  }

  clock(seconds) { return new Date((this.data.clock_start + Math.floor(seconds)) * 1000).toISOString().slice(11, 19); }
}

function add(parent, tag, name = "", text = "") {
  const item = Object.assign(document.createElement(tag), { className: name, textContent: text });
  if (parent) parent.append(item);
  return item;
}

function put(item, text) { if (item.textContent !== text) item.textContent = text; }

function flash(item, from) { if (!calm.matches) item.animate([from, {}], 220); }

function shape(g, points) { g.beginPath(); points.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y))); g.closePath(); }

let stripes;
function tape(g, colour, px) {  // red and white stripes, like the tape around a real danger area
  if (!stripes) {
    stripes = Object.assign(document.createElement("canvas"), { width: 24, height: 24 });
    const t = stripes.getContext("2d"); t.fillStyle = "#fff"; t.fillRect(0, 0, 24, 24); t.fillStyle = colour;
    for (const x of [-24, 0, 24]) { shape(t, [[x, 24], [x + 24, 0], [x + 36, 0], [x + 12, 24]]); t.fill(); }
  }
  const pattern = g.createPattern(stripes, "repeat"); pattern.setTransform(new DOMMatrix([px, 0, 0, px, 0, 0]));
  return pattern;
}
