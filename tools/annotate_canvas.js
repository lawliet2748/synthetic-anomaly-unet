// Canvas side of tools/annotate.py: zoom/pan, SAM clicks, brush strokes, overlay display.
(function () {
  const S = {
    zoom: 1, panX: 0, panY: 0, mode: "sam", view: "fill", radius: 3,
    img: null, ov: null, st: null, stroke: null, panning: null, space: false,
    mouse: null, busy: false, ver: 0,
  };
  let cv, ctx;

  function $(id) { return document.getElementById(id); }

  async function api(path, body) {
    const r = await fetch("/annot/" + path, body === undefined ? {} : {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    if (!r.ok) { status("錯誤：" + r.status + " " + (await r.text())); throw new Error(r.status); }
    return r.json();
  }

  function loadImg(url) {
    return new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = url; });
  }

  async function refresh(full) {
    const st = await api("state");
    await apply(st, full || !S.st || S.st.idx !== st.idx);
  }
  window.annotRefresh = refresh;

  async function apply(st, reloadImage) {
    S.st = st;
    S.ver++;
    if (reloadImage) {
      S.img = await loadImg("/annot/image.png?v=" + st.idx + "_" + S.ver);
      fit();
    }
    S.ov = await loadImg("/annot/overlay.png?mode=" + S.view + "&v=" + S.ver);
    renderObjs();
    status();
    draw();
  }

  function status(msg) {
    const st = S.st;
    let s = "";
    if (st) {
      const o = st.cur >= 0 ? st.objects[st.cur] : null;
      s = `${st.id}（${st.role === "test" ? "測試" : "素材"}）${st.w}×${st.h} ｜ 物件 ${st.objects.length} 個` +
        (o ? ` ｜ 目前 obj${o.k + 1}：面積 ${o.area} px、holes ${o.holes}、點 ${o.npts}` : " ｜ 尚無物件（點選即自動建立）") +
        (st.dirty ? " ｜ <b style='color:#d00'>未儲存</b>" : "");
    }
    if (msg) s += " ｜ " + msg;
    $("annot-status").innerHTML = s;
  }

  function renderObjs() {
    const box = $("annot-objs");
    box.innerHTML = "";
    S.st.objects.forEach((o) => {
      const el = document.createElement("span");
      el.textContent = `obj${o.k + 1} · ${o.area}px · holes ${o.holes}`;
      el.style.borderColor = o.color;
      if (o.k === S.st.cur) { el.className = "cur"; el.style.background = o.color; el.style.color = "#000"; }
      el.onclick = async () => apply(await api("select", { k: o.k }), false);
      box.appendChild(el);
    });
  }

  function fit() {
    if (!S.img) return;
    const w = cv.clientWidth || 900;
    cv.width = w;
    cv.height = Math.round(Math.min(window.innerHeight * 0.78, w * S.img.height / S.img.width));
    S.zoom = Math.min(cv.width / S.img.width, cv.height / S.img.height);
    S.panX = (cv.width - S.img.width * S.zoom) / 2;
    S.panY = (cv.height - S.img.height * S.zoom) / 2;
    draw();
  }

  function draw() {
    if (!ctx) return;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, cv.width, cv.height);
    if (!S.img) return;
    ctx.imageSmoothingEnabled = false;
    ctx.setTransform(S.zoom, 0, 0, S.zoom, S.panX, S.panY);
    if (S.view !== "binary") ctx.drawImage(S.img, 0, 0);
    if (S.ov) ctx.drawImage(S.ov, 0, 0);
    // click points of the current object
    const r = Math.max(2.5, 5 / S.zoom);
    (S.st ? S.st.points : []).forEach(([x, y, l]) => {
      ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fillStyle = l === 1 ? "#00e676" : "#ff1744"; ctx.fill();
      ctx.lineWidth = 1.5 / S.zoom; ctx.strokeStyle = "#000"; ctx.stroke();
    });
    // in-progress stroke
    if (S.stroke && S.stroke.pts.length) {
      ctx.lineCap = "round"; ctx.lineJoin = "round";
      ctx.lineWidth = 2 * S.radius + 1;
      ctx.strokeStyle = S.stroke.erase ? "rgba(255,255,255,0.6)" : "rgba(255,80,80,0.6)";
      ctx.beginPath();
      S.stroke.pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      if (S.stroke.pts.length === 1) ctx.lineTo(S.stroke.pts[0][0] + 0.01, S.stroke.pts[0][1]);
      ctx.stroke();
    }
    // brush cursor
    if (S.mouse && S.mode !== "sam") {
      ctx.beginPath(); ctx.arc(S.mouse[0], S.mouse[1], S.radius + 0.5, 0, Math.PI * 2);
      ctx.lineWidth = 1 / S.zoom; ctx.strokeStyle = S.mode === "erase" ? "#fff" : "#f33"; ctx.stroke();
    }
  }

  function toImg(ev) {
    const rect = cv.getBoundingClientRect();
    const sx = cv.width / rect.width, sy = cv.height / rect.height;
    const cx = (ev.clientX - rect.left) * sx, cy = (ev.clientY - rect.top) * sy;
    return [(cx - S.panX) / S.zoom, (cy - S.panY) / S.zoom, cx, cy];
  }

  function inside(x, y) { return S.img && x >= 0 && y >= 0 && x < S.img.width && y < S.img.height; }

  async function busy(fn) {
    if (S.busy) return;
    S.busy = true;
    try { await fn(); } finally { S.busy = false; }
  }

  function onDown(ev) {
    ev.preventDefault();
    const [x, y, cx, cy] = toImg(ev);
    if (ev.button === 1 || (ev.button === 0 && S.space)) {
      S.panning = [cx, cy, S.panX, S.panY];
      return;
    }
    if (!inside(x, y)) return;
    if (S.mode === "sam") {
      if (ev.button === 0 || ev.button === 2) {
        const label = ev.button === 0 ? 1 : 0;
        busy(async () => { status("SAM 推論中…"); await apply(await api("click", { x, y, label }), false); });
      }
      return;
    }
    const erase = S.mode === "erase" || ev.button === 2;
    S.stroke = { erase, pts: [[x, y]] };
    draw();
  }

  function onMove(ev) {
    const [x, y, cx, cy] = toImg(ev);
    S.mouse = [x, y];
    if (S.panning) {
      const [px, py, ox, oy] = S.panning;
      S.panX = ox + cx - px; S.panY = oy + cy - py;
    } else if (S.stroke) {
      S.stroke.pts.push([x, y]);
    }
    draw();
  }

  function onUp() {
    if (S.panning) { S.panning = null; return; }
    if (!S.stroke) return;
    const s = S.stroke;
    S.stroke = null;
    busy(async () => apply(await api("stroke", { points: s.pts, radius: S.radius, erase: s.erase }), false));
  }

  function onWheel(ev) {
    ev.preventDefault();
    const [, , cx, cy] = toImg(ev);
    const f = ev.deltaY < 0 ? 1.2 : 1 / 1.2;
    const z = Math.min(40, Math.max(0.2, S.zoom * f));
    S.panX = cx - (cx - S.panX) * z / S.zoom;
    S.panY = cy - (cy - S.panY) * z / S.zoom;
    S.zoom = z;
    draw();
  }

  function setMode(m) {
    S.mode = m;
    document.querySelectorAll("#annot-bar [data-mode]").forEach((b) => b.classList.toggle("on", b.dataset.mode === m));
    draw();
  }

  async function setView(v) {
    S.view = v;
    document.querySelectorAll("#annot-bar [data-view]").forEach((b) => b.classList.toggle("on", b.dataset.view === v));
    await apply(S.st, false);
  }

  function setRadius(r) {
    S.radius = Math.max(0, Math.min(20, r));
    $("annot-radius").value = S.radius;
    $("annot-rval").textContent = S.radius;
    draw();
  }

  async function act(a) {
    if (a === "fit") return fit();
    if (a === "delete" && !confirmDelete()) return;
    busy(async () => apply(await api(a, {}), false));
  }

  function confirmDelete() {
    // no browser dialogs: require a second click within 2 s
    const now = Date.now();
    if (S.delArmed && now - S.delArmed < 2000) { S.delArmed = 0; return true; }
    S.delArmed = now;
    status("再按一次「刪除目前物件」確認");
    return false;
  }

  function onKey(ev) {
    if (!cv || ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName) &&
      document.activeElement.type !== "range") return;
    const k = ev.key.toLowerCase();
    if (k === " ") { S.space = ev.type === "keydown"; ev.preventDefault(); return; }
    if (ev.type !== "keydown") return;
    const views = ["fill", "outline", "binary", "off"];
    const map = {
      s: () => setMode("sam"), b: () => setMode("brush"), e: () => setMode("erase"),
      n: () => act("new"), z: () => act("undo"), f: () => fit(),
      h: () => setView(views[(views.indexOf(S.view) + 1) % views.length]),
      "[": () => setRadius(S.radius - 1), "]": () => setRadius(S.radius + 1),
    };
    if (map[k]) { ev.preventDefault(); map[k](); }
  }

  function init() {
    cv = $("annot-canvas");
    if (!cv || cv.dataset.ready) return false;
    cv.dataset.ready = "1";
    ctx = cv.getContext("2d");
    cv.addEventListener("mousedown", onDown);
    window.addEventListener("mousemove", (ev) => { if (ev.target === cv || S.panning || S.stroke) onMove(ev); });
    window.addEventListener("mouseup", onUp);
    cv.addEventListener("mouseleave", () => { S.mouse = null; draw(); });
    cv.addEventListener("wheel", onWheel, { passive: false });
    cv.addEventListener("contextmenu", (ev) => ev.preventDefault());
    window.addEventListener("keydown", onKey);
    window.addEventListener("keyup", onKey);
    window.addEventListener("resize", fit);
    document.querySelectorAll("#annot-bar [data-mode]").forEach((b) => (b.onclick = () => setMode(b.dataset.mode)));
    document.querySelectorAll("#annot-bar [data-view]").forEach((b) => (b.onclick = () => setView(b.dataset.view)));
    document.querySelectorAll("#annot-bar [data-act]").forEach((b) => (b.onclick = () => act(b.dataset.act)));
    $("annot-radius").oninput = (ev) => setRadius(parseInt(ev.target.value, 10));
    refresh(true);
    return true;
  }

  // Gradio renders asynchronously: wait for the canvas to appear
  const timer = setInterval(() => { if (init()) clearInterval(timer); }, 200);
})();
