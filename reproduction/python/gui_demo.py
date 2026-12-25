"""MoireLab live demo GUI: compare the classical, CNN and hybrid methods in the browser.

    python python/gui_demo.py                 # opens http://127.0.0.1:7860
    python python/gui_demo.py --port 8000 --no-browser

Uses only the Python standard library for the web server (no extra packages).
  * Image: one of the 24 TIP2018 test samples (with reference) or your own photo.
  * Methods:
      - classical MSF_CRMD (MATLAB): precomputed for the samples; for an uploaded photo
        MATLAB is started in the background if it is installed (~20 s);
      - every checkpoint in checkpoints/*.pt (e1_best_ema.pt = CNN E1, e4_best_ema.pt = final hybrid E4).
  * The hybrid row shows every stage: custom-FFT spectrum, learned mask, filtered input,
    tone correction and the output.
"""
from __future__ import annotations

import argparse
import base64
import glob
import io
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m3_tip as T  # noqa: E402
from demo_hybrid import protocol_256, psnr, stages  # noqa: E402
from tip_panels import load_run  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "tip2018_sample"
CLASSICAL_MODES = {"moire_only": "Klasik: yalnız Fourier filtresi",
                   "full_dc": "Klasik: Fourier + renk düzeltme"}
torch.set_num_threads(max(1, torch.get_num_threads()))


# ----------------------------------------------------------------------------- helpers
def png_b64(arr, cmap=None, lo=None, hi=None):
    """uint8 RGB image or float 2-D map -> base64 PNG (maps are coloured with a matplotlib colormap)."""
    if arr.ndim == 2:
        from matplotlib import colormaps
        lo = np.percentile(arr, 1) if lo is None else lo
        hi = np.percentile(arr, 99.9) if hi is None else hi
        rgba = colormaps[cmap or "gray"](np.clip((arr - lo) / max(hi - lo, 1e-12), 0, 1))
        arr = (rgba[..., :3] * 255).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def ssim(a, b):
    return float(structural_similarity(a.astype(np.float32) / 255, b.astype(np.float32) / 255,
                                       channel_axis=2, data_range=1.0))


def find_matlab():
    for c in [shutil.which("matlab")] + sorted(glob.glob("/Applications/MATLAB_*.app/bin/matlab"))[::-1]:
        if c and Path(c).exists():
            return c
    return None


class Backend:
    def __init__(self, random_weights=False):
        self.lock = threading.Lock()
        self.models = {}            # label -> (path, model or None)
        nice = {"e1_best_ema": "CNN E1", "e4_best_ema": "Hibrit E4 (final)"}
        for p in sorted((ROOT / "checkpoints").glob("*.pt")):
            self.models[nice.get(p.stem, p.stem)] = [p, None]
        if random_weights:          # for testing the GUI without trained checkpoints
            for label, kw in [("test_random_cnn", {}), ("test_random_hybrid", {"fourier_front": True})]:
                torch.manual_seed(0)
                self.models[label] = [None, T.build_model(T.Config(**kw)).eval()]
        self.matlab = find_matlab()
        self.samples = []
        if (SAMPLE / "test" / "manifest.csv").exists():
            rows = T._read_manifest(SAMPLE / "test" / "manifest.csv")
            self.samples = sorted(({"name": r["name"], "psnr_in": float(r["psnr_in"]),
                                    "shard": int(r["shard"]), "row": int(r["row"])} for r in rows),
                                  key=lambda r: r["psnr_in"])
            self.store = T.ShardStore(SAMPLE / "test")

    def model(self, label):
        entry = self.models[label]
        if entry[1] is None:
            entry[1], _ = load_run(entry[0], torch.device("cpu"))
        return entry[1]

    def info(self):
        models = []
        for label in self.models:
            m = self.model(label)
            models.append({"id": label, "hybrid": bool(getattr(m, "fourier_front", False)),
                           "params": sum(p.numel() for p in m.parameters())})
        return {"samples": [{"name": s["name"], "psnr_in": s["psnr_in"]} for s in self.samples],
                "models": models, "matlab": bool(self.matlab),
                "classical_modes": [{"id": k, "label": v} for k, v in CLASSICAL_MODES.items()]}

    # ------------------------------------------------------------------ classical (MATLAB)
    def classical(self, img, sample_name, mode):
        if sample_name:
            p = SAMPLE / "classical" / mode / f"{sample_name}.png"
            if p.exists():
                return np.array(Image.open(p).convert("RGB")), "önceden hesaplandı (MATLAB)"
        if not self.matlab:
            return None, "MATLAB bulunamadı"
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "in", Path(tmp) / "out"
            src.mkdir()
            Image.fromarray(img).save(src / "upload.png")
            cmd = (f"cd('{ROOT}'); setup; run_msf_crmd_tip2018('{src}', '{out}', {{'{mode}'}}, 0)")
            t0 = time.perf_counter()
            r = subprocess.run([self.matlab, "-batch", cmd], capture_output=True, text=True,
                               stdin=subprocess.DEVNULL, timeout=600)
            res = out / mode / "upload.png"
            if r.returncode or not res.exists():
                return None, "MATLAB hatası: " + (r.stderr or r.stdout)[-300:]
            return (np.array(Image.open(res).convert("RGB")),
                    f"MATLAB ile canlı çalıştırıldı ({time.perf_counter() - t0:.0f} s, açılış dahil)")

    # ------------------------------------------------------------------ one request
    def run(self, req):
        sample_name = req.get("sample") or None
        if sample_name:
            s = next(s for s in self.samples if s["name"] == sample_name)
            img, ref = (np.array(a) for a in self.store.get(f"shard_{s['shard']:05d}", s["row"]))
        else:
            raw = base64.b64decode(req["image"].split(",", 1)[1])
            with tempfile.NamedTemporaryFile(suffix=".png") as f:
                f.write(raw)
                f.flush()
                if req.get("crop", True):
                    img = protocol_256(f.name)
                else:
                    img = np.array(Image.open(f.name).convert("RGB").resize((256, 256), Image.BILINEAR))
            ref = None

        def card(title, arr, note="", ms=None, metrics=True):
            c = {"title": title, "img": png_b64(arr), "note": note}
            if ms is not None:
                c["ms"] = round(ms)
            if ref is not None and metrics:
                c["psnr"], c["ssim"] = round(psnr(arr, ref), 2), round(ssim(arr, ref), 4)
            return c

        cards, stage_rows = [card("Giriş (moiré)", img)], []
        for mode in req.get("classical", []):
            t0 = time.perf_counter()
            out, note = self.classical(img, sample_name, mode)
            if out is None:
                cards.append({"title": CLASSICAL_MODES[mode], "img": None, "note": note})
            else:
                cards.append(card(CLASSICAL_MODES[mode], out, note,
                                  (time.perf_counter() - t0) * 1000 if "canlı" in note else None))
        for label in req.get("models", []):
            with self.lock:
                model = self.model(label)
                st = stages(model, img)
            hybrid = "mask" in st
            cards.append(card(("Hibrit: " if hybrid else "CNN: ") + label, st["output"], "CPU", st["ms"]))
            row = {"label": label, "hybrid": hybrid, "panels": [
                {"title": "log |F| (kendi FFT'miz)", "img": png_b64(st["spectrum"], "magma")}]}
            if hybrid:
                row["panels"] += [
                    {"title": f"Öğrenilen maske (min {st['mask'].min():.3f}; koyu = bastırılan frekans, kontrast artırılmış)",
                     "img": png_b64(st["mask"], "gray", np.percentile(st["mask"], 0.5), 1.0)},
                    {"title": f"Maske sonrası (−{st['removed_energy_%']:.3f}% enerji)",
                     "img": png_b64(st["filtered"])}]
            row["panels"] += [{"title": "Ton düzeltmesi (ToneHead)", "img": png_b64(st["tone"])},
                              {"title": "Çıktı (ton + doku)", "img": png_b64(st["output"])}]
            stage_rows.append(row)
        if ref is not None:
            cards.append(card("Referans (temiz)", ref, "PSNR bu görüntüye göre ölçülür", metrics=False))
        return {"cards": cards, "stages": stage_rows}


# ----------------------------------------------------------------------------- web server
PAGE = r"""<!DOCTYPE html>
<html lang="tr"><head><meta charset="utf-8"><title>MoireLab canlı demo</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2430;--muted:#667085;--line:#e3e6eb;--acc:#257de0}
*{box-sizing:border-box}body{margin:0;font:15px/1.45 -apple-system,"Helvetica Neue",Arial,sans-serif;background:var(--bg);color:var(--ink)}
header{padding:16px 28px;background:#fff;border-bottom:1px solid var(--line)}
header h1{margin:0;font-size:20px}header p{margin:2px 0 0;color:var(--muted);font-size:13px}
main{display:grid;grid-template-columns:300px 1fr;gap:20px;padding:20px 28px}
aside{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;align-self:start;position:sticky;top:12px}
aside h3{margin:14px 0 6px;font-size:13px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted)}
aside h3:first-child{margin-top:0}select,button{width:100%;font:inherit}select{padding:6px}
label{display:block;margin:4px 0;cursor:pointer}.small{font-size:12px;color:var(--muted)}
button{margin-top:16px;padding:10px;border:0;border-radius:8px;background:var(--acc);color:#fff;font-weight:600;cursor:pointer}
button:disabled{opacity:.5;cursor:wait}
.row{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:12px}.c{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:9px}
.c img{border:1px solid var(--line);width:100%;aspect-ratio:1;image-rendering:pixelated;border-radius:6px;cursor:zoom-in;display:block}
.c .t{font-weight:600;font-size:13px;margin-bottom:6px;min-height:2.6em}.c .m{font-size:12.5px;margin-top:6px}.c .n{font-size:12px;color:var(--muted)}
.best{outline:2px solid #00b894}.gain{color:#00875a;font-weight:600}.loss{color:#c0392b;font-weight:600}
section h2{font-size:16px;margin:18px 0 8px}.empty{color:var(--muted);padding:40px 0}
#zoom{position:fixed;inset:0;background:rgba(0,0,0,.8);display:none;align-items:center;justify-content:center;cursor:zoom-out}
#zoom img{width:min(90vh,90vw);image-rendering:pixelated}
#status{margin-top:10px;font-size:13px;color:var(--muted)}
</style></head><body>
<header><h1>MoireLab: moiré giderme canlı demo</h1>
<p>Klasik Fourier yöntemi · CNN (M3) · Hibrit Fourier-CNN (öğrenilebilir frekans maskesi). Görüntüye tıklayınca büyür.</p></header>
<main><aside>
<h3>Görüntü</h3>
<label><input type="radio" name="src" value="sample" checked> TIP2018 test örneği</label>
<select id="sample"></select>
<label style="margin-top:8px"><input type="radio" name="src" value="upload"> Kendi fotoğrafım</label>
<input type="file" id="file" accept="image/*">
<label class="small"><input type="checkbox" id="crop" checked> TIP2018 kırpması (merkez 2/3, 256×256)</label>
<h3>Yöntemler</h3><div id="methods"></div>
<button id="run">Çalıştır</button><div id="status"></div>
</aside>
<div><section><h2>Karşılaştırma</h2><div id="cards" class="row"><div class="empty">Bir görüntü ve yöntem seçip “Çalıştır”a basın.</div></div></section>
<section id="stagesec"></section></div></main>
<div id="zoom"><img></div>
<script>
const $=s=>document.querySelector(s);
fetch('api/info').then(r=>r.json()).then(info=>{
  $('#sample').innerHTML=info.samples.map(s=>`<option value="${s.name}">${s.name.replace('image_test_','')} · giriş ${s.psnr_in.toFixed(1)} dB</option>`).join('');
  let h=info.classical_modes.map(m=>`<label><input type="checkbox" data-k="classical" value="${m.id}" ${m.id=='full_dc'?'checked':''}> ${m.label}</label>`).join('');
  if(!info.matlab) h+='<div class="small">MATLAB yok: klasik yöntem yalnız örneklerde (önceden hesaplanmış).</div>';
  h+=info.models.map(m=>`<label><input type="checkbox" data-k="models" value="${m.id}" checked> ${m.hybrid?'Hibrit':'CNN'}: ${m.id} <span class="small">(${(m.params/1e6).toFixed(1)}M)</span></label>`).join('');
  if(!info.models.length) h+='<div class="small">checkpoints/ klasöründe model yok (bkz. checkpoints/README.md).</div>';
  $('#methods').innerHTML=h;
  if(location.search.includes('run')) $('#run').click();
});
const readFile=f=>new Promise(res=>{const r=new FileReader();r.onload=()=>res(r.result);r.readAsDataURL(f)});
$('#file').onchange=()=>document.querySelector('input[value=upload]').checked=true;
$('#sample').onchange=()=>document.querySelector('input[value=sample]').checked=true;
$('#run').onclick=async()=>{
  const req={classical:[],models:[],crop:$('#crop').checked};
  document.querySelectorAll('#methods input:checked').forEach(i=>req[i.dataset.k].push(i.value));
  if(document.querySelector('input[name=src]:checked').value=='sample') req.sample=$('#sample').value;
  else{const f=$('#file').files[0]; if(!f){$('#status').textContent='Önce bir fotoğraf seçin.';return} req.image=await readFile(f)}
  $('#run').disabled=true;$('#status').textContent=(req.image&&req.classical.length)?'Çalışıyor… (MATLAB açılışı ~20 sn sürebilir)':'Çalışıyor…';
  try{
    const r=await fetch('api/run',{method:'POST',body:JSON.stringify(req)}); const d=await r.json();
    if(d.error) throw new Error(d.error); show(d); $('#status').textContent='';
  }catch(e){$('#status').textContent='Hata: '+e.message}
  $('#run').disabled=false;
};
function show(d){
  const pin=d.cards[0].psnr, outs=d.cards.filter(c=>c.psnr!=null&&c.title!='Giriş (moiré)'&&!c.title.startsWith('Referans'));
  const best=outs.length?Math.max(...outs.map(c=>c.psnr)):null;
  $('#cards').innerHTML=d.cards.map(c=>{
    let m='';
    if(c.psnr!=null){const g=c.psnr-pin; m=`PSNR <b>${c.psnr.toFixed(2)} dB</b>`+(c.title.startsWith('Giriş')||c.title.startsWith('Referans')?'':` <span class="${g>=0?'gain':'loss'}">${g>=0?'+':''}${g.toFixed(2)}</span>`)+` · SSIM ${c.ssim.toFixed(3)}`}
    if(c.ms!=null) m+=(m?' · ':'')+`${c.ms} ms`;
    const isBest=best!=null&&c.psnr===best&&outs.includes(c);
    return `<div class="c ${isBest?'best':''}"><div class="t">${c.title}</div>${c.img?`<img src="${c.img}">`:''}<div class="m">${m}</div><div class="n">${c.note||''}</div></div>`}).join('');
  $('#stagesec').innerHTML=d.stages.map(s=>`<h2>${s.hybrid?'Hibrit':'CNN'} aşamaları: ${s.label}</h2><div class="row">`+
    s.panels.map(p=>`<div class="c"><div class="t">${p.title}</div><img src="${p.img}"></div>`).join('')+'</div>').join('');
  document.querySelectorAll('.c img').forEach(i=>i.onclick=()=>{$('#zoom img').src=i.src;$('#zoom').style.display='flex'});
}
$('#zoom').onclick=()=>$('#zoom').style.display='none';
</script></body></html>"""


def make_handler(backend):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype):
            data = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path in ("/", "/index.html"):
                self._send(200, PAGE, "text/html; charset=utf-8")
            elif path == "/api/info":
                self._send(200, json.dumps(backend.info()), "application/json")
            else:
                self._send(404, "not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/run":
                return self._send(404, "not found", "text/plain")
            try:
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                out = backend.run(req)
            except Exception as e:  # report the error in the page instead of a dead request
                out = {"error": f"{type(e).__name__}: {e}"}
            self._send(200, json.dumps(out), "application/json")

        def log_message(self, fmt, *args):
            pass
    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--random-weights", action="store_true", help="add untrained models (GUI test only)")
    a = ap.parse_args()
    backend = Backend(a.random_weights)
    server = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(backend))
    url = f"http://127.0.0.1:{a.port}/"
    print(f"MoireLab demo: {url}  (modeller: {', '.join(backend.models) or 'yok'}; "
          f"MATLAB: {'var' if backend.matlab else 'yok'})  Ctrl+C ile kapatın.")
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
