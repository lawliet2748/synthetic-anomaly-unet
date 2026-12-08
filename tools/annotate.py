"""Local SAM annotation tool for the 19 defect images (Gradio + canvas).

Start:  .venv/Scripts/python.exe tools/annotate.py      then open http://127.0.0.1:7860

Images are shown at working scale (src/preprocess.py); masks are saved at working scale as
data/annotations/<original file stem>_obj<k>.png (binary 0/255), one file per object.

Each object is built from three layers:  mask = (sam | brush_add) & ~brush_erase
so SAM clicks can be refined after brushing without losing brush edits.
Existing annotation files are loaded into the brush_add layer.
"""
import argparse
import sys
import threading
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocess import ROOT, load_and_preprocess, load_config  # noqa: E402

PALETTE = [(255, 60, 60), (60, 160, 255), (255, 200, 0), (200, 80, 255), (0, 220, 120),
           (255, 120, 200), (255, 140, 0), (120, 255, 255)]
HOLE_COLOR = (0, 255, 255)
UNDO_DEPTH = 30


# --------------------------------------------------------------------------- state
class Obj:
    def __init__(self, h, w):
        self.sam = np.zeros((h, w), bool)
        self.add = np.zeros((h, w), bool)
        self.sub = np.zeros((h, w), bool)
        self.points = []          # [(x, y, label)] in image coords
        self.logits = None        # SAM low-res logits of the chosen mask
        self.crop = None          # (x0, y0) when crop mode embedded a crop for this object
        self.history = []

    def mask(self):
        return (self.sam | self.add) & ~self.sub

    def snapshot(self):
        self.history.append((self.sam.copy(), self.add.copy(), self.sub.copy(),
                             list(self.points), None if self.logits is None else self.logits.copy(),
                             self.crop))
        del self.history[:-UNDO_DEPTH]

    def undo(self):
        if not self.history:
            return False
        self.sam, self.add, self.sub, self.points, self.logits, self.crop = self.history.pop()
        return True


class Annotator:
    def __init__(self, cfg, assignment):
        self.cfg = cfg
        self.acfg = cfg["annotate"]
        self.out_dir = ROOT / self.acfg["out_dir"]
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.items = []
        for source in ("light2_defect", "light1_defect"):
            folder = ROOT / cfg["paths"][source]
            for tag, e in sorted(assignment.get(source, {}).items()):
                self.items.append(dict(source=source, path=folder / e["file"], id=tag,
                                       role=e["role"], category=e["category"]))
        self.lock = threading.Lock()
        self.predictor = None
        self.idx = -1
        self.goto(0)

    # ---- SAM
    def _sam(self):
        if self.predictor is None:
            from segment_anything import SamPredictor, sam_model_registry
            ckpt = ROOT / self.acfg["sam_checkpoint"]
            if not ckpt.exists():
                raise FileNotFoundError(f"SAM checkpoint missing: {ckpt}")
            sam = sam_model_registry[self.acfg["sam_model"]](checkpoint=str(ckpt))
            sam.to("cuda" if torch.cuda.is_available() else "cpu").eval()
            self.predictor = SamPredictor(sam)
            self.embedded = None
        return self.predictor

    def _embed(self, key, img):
        p = self._sam()
        if self.embedded != key:
            with torch.inference_mode():
                p.set_image(img)
            self.embedded = key
        return p

    def _run_sam(self, o):
        if not o.points:
            o.sam[:] = False
            o.logits = None
            return
        crop = self.acfg.get("crop_size")
        h, w = self.img.shape[:2]
        if crop and max(h, w) > crop:
            if o.crop is None:
                x, y = o.points[0][:2]
                o.crop = (int(np.clip(x - crop // 2, 0, max(0, w - crop))),
                          int(np.clip(y - crop // 2, 0, max(0, h - crop))))
            x0, y0 = o.crop
            sub = self.img[y0:y0 + crop, x0:x0 + crop]
            p = self._embed(("crop", self.idx, x0, y0), sub)
        else:
            x0 = y0 = 0
            sub = self.img
            p = self._embed(("full", self.idx), sub)
        pts = np.array([[x - x0, y - y0] for x, y, _ in o.points], np.float32)
        lab = np.array([l for *_, l in o.points], np.int32)
        with torch.inference_mode():
            if len(o.points) == 1 or o.logits is None:
                masks, scores, logits = p.predict(point_coords=pts, point_labels=lab, multimask_output=True)
                best = int(np.argmax(scores))
            else:
                masks, scores, logits = p.predict(point_coords=pts, point_labels=lab,
                                                  mask_input=o.logits[None], multimask_output=False)
                best = 0
        o.logits = logits[best]
        o.sam[:] = False
        o.sam[y0:y0 + sub.shape[0], x0:x0 + sub.shape[1]] = masks[best]

    # ---- image navigation / io
    def ann_files(self, item):
        return sorted(self.out_dir.glob(f"{glob_escape(item['path'].stem)}_obj*.png"),
                      key=lambda p: int(p.stem.rsplit("_obj", 1)[1]))

    def goto(self, idx):
        idx = int(np.clip(idx, 0, len(self.items) - 1))
        self.idx = idx
        it = self.items[idx]
        self.img = load_and_preprocess(it["path"], self.cfg, source=it["source"])
        h, w = self.img.shape[:2]
        self.objs = []
        for f in self.ann_files(it):
            m = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_GRAYSCALE)
            if m.shape != (h, w):
                raise ValueError(f"{f.name}: mask {m.shape} != working image {(h, w)}")
            o = Obj(h, w)
            o.add = m > 127
            self.objs.append(o)
        self.cur = 0 if self.objs else -1
        self.dirty = False

    def save(self):
        it = self.items[self.idx]
        for f in self.ann_files(it):
            f.unlink()
        k = 0
        for o in self.objs:
            m = o.mask()
            if m.any():
                k += 1
                ok, buf = cv2.imencode(".png", m.astype(np.uint8) * 255)
                buf.tofile(str(self.out_dir / f"{it['path'].stem}_obj{k}.png"))
        self.dirty = False
        return k

    def progress(self):
        done = [bool(self.ann_files(it)) for it in self.items]
        return sum(done), len(done), done

    # ---- object edits
    def current(self, create=False):
        if self.cur < 0 and create:
            self.new_obj()
        return self.objs[self.cur] if self.cur >= 0 else None

    def new_obj(self):
        h, w = self.img.shape[:2]
        self.objs.append(Obj(h, w))
        self.cur = len(self.objs) - 1
        self.dirty = True

    def delete_obj(self):
        if self.cur >= 0:
            self.objs.pop(self.cur)
            self.cur = min(self.cur, len(self.objs) - 1)
            self.dirty = True

    def click(self, x, y, label):
        o = self.current(create=True)
        o.snapshot()
        o.points.append((float(x), float(y), int(label)))
        self._run_sam(o)
        self.dirty = True

    def stroke(self, pts, radius, erase):
        o = self.current(create=True)
        o.snapshot()
        layer = np.zeros(o.add.shape, np.uint8)
        pts = np.round(np.asarray(pts, np.float32)).astype(np.int32)
        r = max(0, int(round(radius)))
        if len(pts) == 1:
            cv2.circle(layer, tuple(pts[0]), r, 1, -1)
        else:
            for a, b in zip(pts[:-1], pts[1:]):
                cv2.line(layer, tuple(a), tuple(b), 1, thickness=2 * r + 1)
                cv2.circle(layer, tuple(b), r, 1, -1)
            cv2.circle(layer, tuple(pts[0]), r, 1, -1)
        painted = layer.astype(bool)
        if erase:
            o.sub |= painted
            o.add &= ~painted
        else:
            o.add |= painted
            o.sub &= ~painted
        self.dirty = True

    def undo(self):
        o = self.current()
        if o is not None and o.undo():
            self.dirty = True

    # ---- views
    def state(self):
        it = self.items[self.idx]
        done, total, _ = self.progress()
        objs = []
        for k, o in enumerate(self.objs):
            m = o.mask()
            objs.append(dict(k=k, area=int(m.sum()), holes=count_holes(m), npts=len(o.points),
                             color="rgb(%d,%d,%d)" % PALETTE[k % len(PALETTE)]))
        o = self.current()
        return dict(idx=self.idx, n=len(self.items), id=it["id"], name=it["path"].name,
                    role=it["role"], category=it["category"], w=self.img.shape[1], h=self.img.shape[0],
                    cur=self.cur, objects=objs, points=[] if o is None else o.points,
                    dirty=self.dirty, done=done, total=total)

    def overlay(self, mode):
        h, w = self.img.shape[:2]
        out = np.zeros((h, w, 4), np.uint8)
        if mode == "off":
            return out
        if mode == "binary":
            out[..., 3] = 255
            for o in self.objs:
                out[o.mask()] = (255, 255, 255, 255)
            return out
        for k, o in enumerate(self.objs):
            m = o.mask()
            if not m.any():
                continue
            col = PALETTE[k % len(PALETTE)]
            if mode == "fill":
                a = 110 if k == self.cur else 60
                out[m] = (*col, a)
            cs, hier = cv2.findContours(m.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
            for i, c in enumerate(cs):
                is_hole = hier[0][i][3] != -1
                cv2.drawContours(out, cs, i, (*(HOLE_COLOR if is_hole else col), 255), 1)
        return out


def glob_escape(s):
    return "".join(f"[{c}]" if c in "[]*?" else c for c in s)


def count_holes(m):
    if not m.any():
        return 0
    cs, hier = cv2.findContours(m.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    return int(sum(1 for i in range(len(cs)) if hier[0][i][3] != -1))


def png(arr, rgb=True):
    if arr.ndim == 3 and arr.shape[2] == 3 and rgb:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
    ok, buf = cv2.imencode(".png", arr)
    return Response(buf.tobytes(), media_type="image/png", headers={"Cache-Control": "no-store"})


# --------------------------------------------------------------------------- web
class ClickReq(BaseModel):
    x: float
    y: float
    label: int


class StrokeReq(BaseModel):
    points: list[list[float]]
    radius: float
    erase: bool


class SelectReq(BaseModel):
    k: int


HEAD = (Path(__file__).with_name("annotate_canvas.js")).read_text(encoding="utf-8")
CSS = """
#annot-root { user-select: none; }
#annot-root canvas { background: #222; cursor: crosshair; display: block; width: 100%; }
#annot-bar { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-bottom: 6px; font-size: 13px; }
#annot-bar button { padding: 3px 9px; border: 1px solid #888; border-radius: 4px; background: #f4f4f4; color: #111; }
#annot-bar button.on { background: #2563eb; color: #fff; border-color: #2563eb; }
#annot-objs { display: flex; flex-wrap: wrap; gap: 6px; margin: 4px 0; font-size: 13px; }
#annot-objs span { padding: 2px 8px; border-radius: 10px; border: 2px solid; cursor: pointer; }
#annot-objs span.cur { font-weight: bold; box-shadow: 0 0 0 2px #000 inset; }
#annot-status { font-size: 13px; min-height: 18px; }
"""
CANVAS_HTML = """
<div id="annot-root">
  <div id="annot-bar">
    <b>模式</b>
    <button data-mode="sam" class="on">SAM 點選 (S)</button>
    <button data-mode="brush">筆刷 (B)</button>
    <button data-mode="erase">橡皮擦 (E)</button>
    <span>筆刷半徑 <input id="annot-radius" type="range" min="0" max="20" value="3"> <span id="annot-rval">3</span> px</span>
    <b>| 物件</b>
    <button data-act="new">新物件 (N)</button>
    <button data-act="delete">刪除目前物件</button>
    <button data-act="undo">復原 (Z)</button>
    <b>| 顯示</b>
    <button data-view="fill" class="on">填色+輪廓</button>
    <button data-view="outline">只有輪廓</button>
    <button data-view="binary">黑白 mask</button>
    <button data-view="off">隱藏 (H)</button>
    <button data-act="fit">適合視窗 (F)</button>
  </div>
  <div id="annot-objs"></div>
  <div id="annot-status">載入中…</div>
  <canvas id="annot-canvas" width="900" height="700"></canvas>
</div>
"""
HELP = """
**操作**
- SAM 模式：**左鍵**點前景、**右鍵**點背景（同一物件可累積多點）
- 筆刷／橡皮擦：左鍵拖曳；筆刷模式下**右鍵拖曳 = 橡皮擦**
- 滾輪縮放、**中鍵或按住空白鍵拖曳**平移、F 適合視窗
- N 新物件（每個異物各一個）、點上方色塊切換物件、Z 復原
- `[` `]` 調筆刷半徑，H 切換顯示
- 環狀物：**青色輪廓 = mask 內的洞**；物件列會顯示 holes 數。中空處被填滿時，在洞內按右鍵，或用橡皮擦擦掉
- 切換影像時會自動儲存
"""


def build_app(ann):
    app = FastAPI()

    def with_lock(fn):
        with ann.lock:
            fn()
            return JSONResponse(ann.state())

    @app.get("/annot/state")
    def st():
        with ann.lock:
            return JSONResponse(ann.state())

    @app.get("/annot/image.png")
    def image(v: str = ""):
        with ann.lock:
            return png(ann.img)

    @app.get("/annot/overlay.png")
    def overlay(mode: str = "fill", v: str = ""):
        with ann.lock:
            return png(ann.overlay(mode))

    @app.post("/annot/click")
    def click(r: ClickReq):
        return with_lock(lambda: ann.click(r.x, r.y, r.label))

    @app.post("/annot/stroke")
    def stroke(r: StrokeReq):
        return with_lock(lambda: ann.stroke(r.points, r.radius, r.erase))

    @app.post("/annot/undo")
    def undo():
        return with_lock(ann.undo)

    @app.post("/annot/new")
    def new():
        return with_lock(ann.new_obj)

    @app.post("/annot/delete")
    def delete():
        return with_lock(ann.delete_obj)

    @app.post("/annot/select")
    def select(r: SelectReq):
        def f():
            if 0 <= r.k < len(ann.objs):
                ann.cur = r.k
        return with_lock(f)

    # ---------------- gradio control panel
    def labels():
        _, _, done = ann.progress()
        return [f"{'✓' if d else '·'} {it['id']} [{'測試' if it['role'] == 'test' else '素材'}] {it['category']}"
                for it, d in zip(ann.items, done)]

    def panel(msg=""):
        done, total, _ = ann.progress()
        it = ann.items[ann.idx]
        lab = labels()
        md = (f"### 進度 {done} / {total}\n"
              f"**{it['id']}**（{'測試' if it['role'] == 'test' else '素材'}，{it['category']}）  \n"
              f"`{it['path'].name}`")
        return gr.update(choices=lab, value=lab[ann.idx]), md, msg

    def nav(target):
        with ann.lock:
            msg = ""
            if ann.dirty:
                k = ann.save()
                msg = f"已自動儲存 {ann.items[ann.idx]['id']}（{k} 個物件）"
            ann.goto(target)
            return panel(msg)

    def on_pick(label):
        if label is None:
            return panel()
        return nav(labels().index(label))

    def on_save():
        with ann.lock:
            k = ann.save()
            return panel(f"已儲存 {ann.items[ann.idx]['id']}：{k} 個物件 → {ann.acfg['out_dir']}")

    refresh_js = "() => { if (window.annotRefresh) window.annotRefresh(true); }"
    with gr.Blocks(title="Socket 異物標註") as demo:
        with gr.Row():
            with gr.Column(scale=5):
                gr.HTML(CANVAS_HTML)
            with gr.Column(scale=2, min_width=260):
                info = gr.Markdown()
                pick = gr.Dropdown(label="影像", choices=labels(), value=labels()[ann.idx])
                with gr.Row():
                    prev_b = gr.Button("◀ 上一張")
                    next_b = gr.Button("下一張 ▶")
                save_b = gr.Button("儲存", variant="primary")
                msg = gr.Markdown()
                gr.Markdown(HELP)
        outs = [pick, info, msg]
        prev_b.click(lambda: nav(ann.idx - 1), None, outs).then(None, None, None, js=refresh_js)
        next_b.click(lambda: nav(ann.idx + 1), None, outs).then(None, None, None, js=refresh_js)
        pick.input(on_pick, pick, outs).then(None, None, None, js=refresh_js)
        save_b.click(on_save, None, outs).then(None, None, None, js=refresh_js)
        demo.load(lambda: panel(), None, outs)

    return gr.mount_gradio_app(app, demo, path="/", head=f"<script>{HEAD}</script>", css=CSS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/common.yaml")
    ap.add_argument("--assignment", default="configs/defect_assignment.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ann = Annotator(cfg, load_config(args.assignment))
    print("loading SAM", cfg["annotate"]["sam_model"], "...")
    ann._sam()
    app = build_app(ann)
    host, port = cfg["annotate"]["host"], cfg["annotate"]["port"]
    print(f"open http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
