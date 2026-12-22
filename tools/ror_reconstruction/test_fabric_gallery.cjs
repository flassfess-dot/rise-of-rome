"use strict";
// Проверка галереи: node test_fabric_gallery.cjs <путь к index.html> — JSON, клики, главы, файлы.
const fs = require("fs"), path = require("path"), vm = require("vm");
const fails = [];
const ok = (c, m) => { if (!c) fails.push(m); };
const indexPath = process.argv[2];
if (!indexPath || !fs.existsSync(indexPath)) { console.error("Укажи путь к index.html"); process.exit(1); }
const html = fs.readFileSync(indexPath, "utf8"), dir = path.dirname(path.resolve(indexPath));
const dm = html.match(/<script type="application\/json" id="dataset">([\s\S]*?)<\/script>/);
const sm = html.match(/<script>([\s\S]*?)<\/script>/);
if (!dm || !sm) { console.error("Нет dataset или скрипта"); process.exit(1); }
const rows = JSON.parse(dm[1]);
const sum = f => rows.reduce((s, r) => s + f(r), 0);
ok(rows.length === 45, "моделей " + rows.length + ", ждём 45");
ok(new Set(rows.map(r => r.name)).size === 45, "имена моделей не уникальны");
ok(sum(r => r.total) === 56480, "кадров " + sum(r => r.total) + ", ждём 56480");
ok(sum(r => r.clips.length) === 102, "глав " + sum(r => r.clips.length) + ", ждём 102");

class El {
  constructor(tag) { this.tagName = tag; this.children = []; this.attrs = {}; this.text = ""; this.on = {}; }
  get textContent() { return this.text; }
  set textContent(v) { this.text = String(v); this.children = []; }
  append(...n) { this.children.push(...n); }
  replaceChildren(...n) { this.children = n; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  addEventListener(t, f) { (this.on[t] = this.on[t] || []).push(f); }
  fire(t) { (this.on[t] || []).forEach(f => f({})); }
}
const byId = {};
for (const id of ["film", "name", "status", "glb", "open", "units", "views", "numbers"]) byId[id] = new El(id);
byId.dataset = new El("script"); byId.dataset.text = dm[1];
const video = byId.film;
video.load = () => {}; video.play = () => Promise.resolve(); video.currentTime = 0;
vm.runInNewContext(sm[1], { document: { getElementById: id => byId[id] || null, createElement: t => new El(t) }, console });

const units = byId.units.children;
ok(units.length === 45, "кнопок выбора " + units.length);
for (let i = 0; i < units.length; i++) {
  units[i].fire("click");
  const r = rows[i];
  ok(units[i].attrs["aria-pressed"] === "true", "кнопка " + i + " не выбрана");
  ok(units.every((b, j) => b.attrs["aria-pressed"] === String(i === j)), "выделение не уникально у " + i);
  ok(byId.name.text === r.name, "имя не совпало у " + i);
  ok(byId.status.text === r.status, "статус не совпал у " + i);
  ok(byId.glb.href === r.model && byId.open.href === r.video, "ссылки не совпали у " + i);
  ok(video.poster === r.poster && video.src === r.video, "постер/видео не совпали у " + i);
  ok(byId.views.children.length === r.clips.length, "глав у модели " + i + " " + byId.views.children.length);
  r.clips.forEach((ch, j) => {
    const b = byId.views.children[j];
    ok(b.text === "D" + String(ch.view).padStart(2, "0") + (ch.detail ? " крупно" : ""), "подпись главы " + i + "/" + j);
    b.fire("click");
    ok(video.currentTime === ch.start, "переход главы " + i + "/" + j);
    video.fire("timeupdate");
    ok(b.attrs["aria-pressed"] === "true", "подсветка главы по времени " + i + "/" + j);
  });
}

const realDir = fs.realpathSync(dir);
const localFile = f => {
  if (typeof f !== "string" || !f || f.startsWith("data:") || f.startsWith("//") || /^[a-z][a-z0-9+.-]*:/i.test(f)) return false;
  const abs = path.resolve(dir, f);
  let real;
  try { real = fs.realpathSync(abs); } catch { return false; }
  if (real !== realDir && !real.startsWith(realDir + path.sep)) return false;
  let st;
  try { st = fs.statSync(real); } catch { return false; }
  return st.isFile();
};
const need = [];
const links = [...html.matchAll(/<a[^>]*href="([^"]+)"/gi)].map(m => m[1]);
["all.mp4", "baskets.mp4", "audit.csv"].forEach(n => { ok(links.includes(n), "нет общей ссылки на " + n); need.push(n); });
rows.forEach(r => {
  const pre = "models/" + r.code + "/";
  ["poster", "model", "video"].forEach(k => {
    const f = r[k];
    ok(typeof f === "string" && f.startsWith(pre), "у " + r.code + " поле " + k + " без префикса " + pre);
    if (typeof f === "string" && f.startsWith(pre)) need.push(f);
  });
  r.clips.forEach((ch, j) => {
    const p = ch.poster;
    ok(typeof p === "string" && p !== "" && path.basename(p) === p, "постер главы " + r.code + "/" + j + " не basename");
    if (typeof p === "string" && p !== "") need.push(pre + p);
  });
});
const missing = need.filter(f => !localFile(f));
ok(missing.length === 0, "нет локальных файлов в папке выдачи: " + missing.slice(0, 5).join(", ") + (missing.length > 5 ? "…" : ""));

if (fails.length) { fails.forEach(f => console.error("СБОЙ: " + f)); console.error("Провалено проверок: " + fails.length); process.exit(1); }
console.log("OK: 45 моделей, 56480 кадров, 102 главы, клики, ссылки и файлы в порядке");
