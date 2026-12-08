"""IC socket foreign-object inspection: one class, one call.

    from socket_inspector import SocketInspector
    insp = SocketInspector("models/exp_C2_color.onnx")      # or ".../last.pt"
    r = insp.inspect("socket.jpg")                          # path, or an image array
    r["ng"], r["max_area"], r["regions"]

Backends (chosen by the model file extension):
  .onnx  onnxruntime (CPU; GPU if onnxruntime-gpu is installed)         -> no PyTorch needed
  .pt    PyTorch checkpoint of this project (needs torch,
         segmentation-models-pytorch and the project's src/model.py on the path)

Input: the socket crop from the upstream socket detector (the same kind of crop as in
training), colour. Output: see SocketInspector.inspect. Decision rule and preprocessing are
fixed in the model card (<model>.json) and must not be changed without re-validation.
"""
import json
from pathlib import Path

import cv2
import numpy as np

DEFAULTS = dict(working_size=(640, 640), prob_threshold=0.5, ng_area_px=300)


class SocketInspector:
    def __init__(self, model_path, device="auto", card_path=None):
        """model_path: .onnx or .pt. device: "auto" | "cpu" | "cuda".
        card_path: model card JSON (defaults to <model>.json next to an .onnx file)."""
        self.model_path = Path(model_path)
        cfg = dict(DEFAULTS)
        card = Path(card_path) if card_path else self.model_path.with_suffix(".json")
        if card.exists():
            c = json.loads(card.read_text(encoding="utf-8"))
            cfg.update(working_size=tuple(c["preprocess"]["working_size"]),
                       prob_threshold=c["decision"]["prob_threshold"], ng_area_px=c["decision"]["ng_area_px"])
            self.card = c
        else:
            self.card = None
        self.size = cfg["working_size"]                   # (width, height)
        self.prob_threshold = cfg["prob_threshold"]
        self.ng_area_px = cfg["ng_area_px"]
        if self.model_path.suffix.lower() == ".onnx":
            self._init_onnx(device)
        elif self.model_path.suffix.lower() == ".pt":
            self._init_torch(device)
        else:
            raise ValueError(f"unsupported model file {self.model_path} (use .onnx or .pt)")

    # ------------------------------------------------------------------ backends
    def _init_onnx(self, device):
        import onnxruntime as ort
        avail = ort.get_available_providers()
        providers = ["CPUExecutionProvider"]
        if device in ("auto", "cuda") and "CUDAExecutionProvider" in avail:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        elif device == "cuda":
            raise RuntimeError("CUDA requested but onnxruntime-gpu is not installed")
        self._sess = ort.InferenceSession(str(self.model_path), providers=providers)
        self.backend = f"onnxruntime ({self._sess.get_providers()[0]})"
        self._run = lambda x: self._sess.run(["prob"], {"image": x})[0]

    def _init_torch(self, device):
        import torch
        from src.model import load_checkpoint                # project module; add the project root to sys.path
        dev = "cuda" if device in ("auto", "cuda") and torch.cuda.is_available() else "cpu"
        if device == "cuda" and dev != "cuda":
            raise RuntimeError("CUDA requested but not available")
        model, ck = load_checkpoint(self.model_path, device=dev)
        if (ck["experiment"].get("input") or {}).get("gray"):
            raise ValueError("grayscale checkpoints are not supported")
        self.backend = f"pytorch ({dev})"

        def run(x):
            with torch.no_grad():
                t = torch.from_numpy(x).to(dev)
                if dev == "cuda":
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        return torch.sigmoid(model(t).float()).cpu().numpy()
                return torch.sigmoid(model(t)).numpy()
        self._run = run

    # ------------------------------------------------------------------ core
    @staticmethod
    def _load(image, bgr):
        if isinstance(image, (str, Path)):
            buf = np.fromfile(str(image), dtype=np.uint8)       # works with non-ASCII Windows paths
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if img is None:
                raise OSError(f"cannot decode {image}")
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = np.asarray(image)
        if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
            raise ValueError("image array must be HxWx3 uint8")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if bgr else img

    def preprocess(self, rgb):
        """Whole crop -> working size (non-uniform resize, INTER_AREA), CHW float32 0..1."""
        work = cv2.resize(rgb, self.size, interpolation=cv2.INTER_AREA) if rgb.shape[1::-1] != self.size else rgb
        return work, work.transpose(2, 0, 1)[None].astype(np.float32) / 255.0

    def inspect(self, image, bgr=True, return_maps=False):
        """image: file path, or HxWx3 uint8 array (BGR as from cv2.imread by default; bgr=False for RGB).

        Returns a dict:
          ng          bool    True = foreign object (largest region >= ng_area_px)
          max_area    int     largest region, working-scale pixels (the decision score)
          max_prob    float   highest pixel probability (reference only)
          regions     list    every region, largest first:
                              {area, prob_max, bbox: [x, y, w, h] in ORIGINAL image pixels,
                               centre: [x, y] in original pixels, is_ng,
                               contour: {outer: [[x, y], ...], holes: [[[x, y], ...], ...]}}
                              contour = the region's real outline in original pixels: the outer
                              boundary and, for hollow regions (e.g. a ring), every inner boundary.
                              Traced along the pixel edges of the working-scale mask (8-connected
                              region) and scaled back, so it matches the region as the model sees it.
          image_size  [w, h]  original size
          maps        (return_maps=True) prob (HxW float32) and mask (HxW bool) at ORIGINAL size
        """
        rgb = self._load(image, bgr)
        H, W = rgb.shape[:2]
        _, x = self.preprocess(rgb)
        prob = self._run(x)[0, 0]
        mask = prob >= self.prob_threshold
        n, lab, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        sx, sy = W / self.size[0], H / self.size[1]
        regions = []
        for i in range(1, n):
            bx, by, bw, bh, area = st[i]
            regions.append(dict(area=int(area), prob_max=float(prob[lab == i].max()),
                                bbox=[int(round(bx * sx)), int(round(by * sy)), int(round(bw * sx)), int(round(bh * sy))],
                                centre=[int(round(cen[i][0] * sx)), int(round(cen[i][1] * sy))],
                                is_ng=bool(area >= self.ng_area_px),
                                contour=self._contour(lab[by:by + bh, bx:bx + bw] == i, bx, by, sx, sy)))
        regions.sort(key=lambda r: -r["area"])
        max_area = regions[0]["area"] if regions else 0
        out = dict(ng=bool(max_area >= self.ng_area_px), max_area=max_area, max_prob=float(prob.max()),
                   regions=regions, image_size=[W, H])
        if return_maps:
            p = cv2.resize(prob, (W, H), interpolation=cv2.INTER_LINEAR)
            out["maps"] = dict(prob=p, mask=p >= self.prob_threshold)
        return out

    @staticmethod
    def _contour(comp, ox, oy, sx, sy):
        """Outline of one connected component (bool crop of the working-scale mask at offset ox, oy).
        The crop is first enlarged by k = ceil(scale) (nearest), so the traced outline follows the
        working pixels' edges rather than their centres; thin regions keep their full width.
        Returns {outer, holes} as integer [x, y] lists in original-image pixels."""
        k = max(1, int(np.ceil(max(sx, sy))))
        up = np.repeat(np.repeat(comp, k, 0), k, 1) if k > 1 else comp
        cs, hier = cv2.findContours(np.pad(up, 1).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

        def scale(c):   # enlarged pixel centre -> working coords -> original pixel centre (1-px pad removed)
            xy = (c.reshape(-1, 2).astype(np.float64) - 1 + 0.5) / k + (ox, oy)
            return np.rint(np.column_stack([xy[:, 0] * sx - 0.5, xy[:, 1] * sy - 0.5])).astype(int).tolist()
        outer, holes = [], []
        for c, h in zip(cs, hier[0]):
            if h[3] < 0:        # top level = outer boundary (one per 8-connected component)
                outer = scale(c) if len(c) > len(outer) else outer
            else:
                holes.append(scale(c))
        return dict(outer=outer, holes=holes)

    @staticmethod
    def contour_mask(contour, shape):
        """Filled region (uint8 0/255, given HxW) from a `contour` dict: outer filled, holes open,
        boundary pixels of both included. Drawn per region, so an island inside a ring is not erased."""
        m = np.zeros(shape, np.uint8)
        outer = np.asarray(contour["outer"], np.int32).reshape(-1, 1, 2)
        holes = [np.asarray(h, np.int32).reshape(-1, 1, 2) for h in contour["holes"]]
        cv2.drawContours(m, [outer], -1, 255, cv2.FILLED)
        if holes:
            cv2.drawContours(m, holes, -1, 0, cv2.FILLED)
        cv2.drawContours(m, [outer] + holes, -1, 255, 1)
        return m

    @staticmethod
    def draw(image_bgr, result, colour=(0, 0, 255), alpha=0.35):
        """Operator view on a BGR image: every region drawn as its real extent (contour) - a
        semi-transparent fill (holes left open) plus the outline, thick for NG regions - and the
        verdict. Results without `contour` (older versions) fall back to the bounding box."""
        out = image_bgr.copy()
        H, W = out.shape[:2]
        fill = np.zeros((H, W), np.uint8)
        lines = []
        for r in result["regions"]:
            c = r.get("contour")
            if c and c["outer"]:
                polys = [np.asarray(c["outer"], np.int32).reshape(-1, 1, 2)]
                holes = [np.asarray(h, np.int32).reshape(-1, 1, 2) for h in c["holes"]]
                fill |= SocketInspector.contour_mask(c, (H, W))
                lines.append((polys + holes, r["is_ng"]))
            else:
                x, y, w, h = r["bbox"]
                cv2.rectangle(out, (x, y), (x + w, y + h), colour, 3 if r["is_ng"] else 1)
        if alpha > 0 and fill.any():
            m = fill > 0
            out[m] = (out[m] * (1 - alpha) + np.asarray(colour, np.float64) * alpha).astype(np.uint8)
        for polys, ng in lines:
            cv2.polylines(out, polys, True, colour, 3 if ng else 1, cv2.LINE_AA)
        text = f"{'NG' if result['ng'] else 'OK'}  largest {result['max_area']} px"
        cv2.putText(out, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255) if result["ng"] else (0, 160, 0), 3)
        return out

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Inspect socket images")
    ap.add_argument("model")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    insp = SocketInspector(args.model, device=args.device)
    print(f"backend: {insp.backend}")
    for p in args.images:
        r = insp.inspect(p)
        regs = [{k: v for k, v in g.items() if k != "contour"} for g in r["regions"][:5]]   # contours are long
        print(json.dumps(dict(file=p, ng=r["ng"], max_area=r["max_area"], max_prob=round(r["max_prob"], 4),
                              regions=regs), ensure_ascii=False))
