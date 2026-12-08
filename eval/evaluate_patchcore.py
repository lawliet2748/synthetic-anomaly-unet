"""PatchCore vs UNet (exp_C2_color last.pt) on the real test set. Research comparison only.

  python eval/evaluate_patchcore.py

Reads splits/test.txt (eval/ is the allowed reader): the 59 main test images (9 real defects +
50 light1 clean) and test_pass_extra (558). PatchCore thresholds come from
runs/patchcore/thresholds.json, decided on validation images before this program first ran:
  primary    anomaly map > pixel threshold -> 8-connected -> largest region >= 300 px = NG
  reference  anomaly-map maximum > image threshold (max over validation clean images) = NG
UNet: the fixed project rule (prob >= 0.5, largest region >= 300 px).

Outputs
  outputs/patchcore/results.json, per_image.csv, pass_extra.csv
  outputs/viz/patchcore/defects/*.png, defects_compare.png    image+GT | UNet | PatchCore
  outputs/viz/patchcore/false_ng/*.png, _index.png             every clean / pass_extra image either model flags
  outputs/viz/patchcore/fa82051/*.png                           the two val_bg_extra images with the blue object
  outputs/viz/patchcore/complementarity.png, roc_image.png
"""
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.evaluate import analyse, load_test  # noqa: E402
from scripts.infer import check_test_access, predict as unet_predict, source_of  # noqa: E402
from scripts.patchcore_build import load_bank  # noqa: E402
from src.model import load_checkpoint  # noqa: E402
from src.patchcore import predict as pc_predict  # noqa: E402
from src.preprocess import ROOT, load_and_preprocess, load_config, to_model_input  # noqa: E402
from src.scoring import heatmap, image_scores, overlay  # noqa: E402

C_UNET, C_PC = "#eda100", "#2a78d6"            # exp_C2_color's slot; slot 1 for PatchCore
INK, INK2, GRIDC = "#0b0b0b", "#52514e", "#e4e3df"
UNET_RUN = "exp_C2_color"
SERIAL_A = ["data/raw/pass_extra/2026-09-22-20-12-17_0_socket_0.97.jpg",
           "data/raw/pass_extra/2026-09-22-20-17-34_0_socket_0.97.jpg"]
VIZ = ROOT / "outputs/viz/patchcore"
OUT = ROOT / "outputs/patchcore"


# --------------------------------------------------------------------------- location classes
def landmarks():
    """Locating-hole centres (light1 medians at working scale, outputs/viz/scale_check/geometry.csv)."""
    holes = []
    with open(ROOT / "outputs/viz/scale_check/geometry.csv", encoding="utf-8") as f:
        for r in csv.DictReader(ln for ln in f if not ln.startswith("#")):
            if r["landmark"].startswith("hole"):
                holes.append((float(r["l1_x"]), float(r["l1_y"])))
    return holes


def location(cx, cy, shape, holes, edge_band):
    """engraving (serial band, top-left) > locating hole (<= 30 px) > frame edge (<= edge_band) > interior."""
    h, w = shape
    if 0.03 * w <= cx <= 0.20 * w and cy <= 0.06 * h + 8:          # src/socket_id.py BAND, plus a margin
        return "engraving"
    if any((cx - x) ** 2 + (cy - y) ** 2 <= 30 ** 2 for x, y in holes):
        return "hole"
    if min(cx, cy, w - cx, h - cy) <= edge_band:
        return "edge"
    return "interior"


def largest(binm):
    n, lab, st, cen = cv2.connectedComponentsWithStats(binm.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return dict(area=int(st[i, cv2.CC_STAT_AREA]), cx=float(cen[i][0]), cy=float(cen[i][1]))


# --------------------------------------------------------------------------- display
def pc_display(amap, thr):
    """PatchCore map scaled so that the pixel threshold sits at 0.5, like UNet's probability 0.5."""
    return np.clip(amap / (2 * thr), 0, 1)


def label(img, text, colour=(255, 255, 255)):
    bar = np.zeros((24, img.shape[1], 3), np.uint8)
    cv2.putText(bar, text, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def crop(img, cx, cy, size):
    pad = size
    big = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    x0, y0 = int(cx) - size // 2 + pad, int(cy) - size // 2 + pad
    return big[y0:y0 + size, x0:x0 + size]


def compare_panel(img, gt, prob, amap, thr, title, zoom_at=None, size=320, zsize=128):
    """Row 1: image (+GT) | UNet heatmap | UNet mask | PatchCore heatmap | PatchCore mask.
    Row 2 (if zoom_at): the same five at 2.5x around zoom_at."""
    up, pp = prob >= 0.5, amap > thr
    cells = [overlay(img, None, gt), heatmap(prob), overlay(img, up, gt), heatmap(pc_display(amap, thr)),
             overlay(img, pp, gt)]
    names = ["image (GT green)", "UNet prob", "UNet >= 0.5", "PatchCore (thr = mid)", "PatchCore > thr"]
    row = np.hstack([label(cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA), n)
                     for c, n in zip(cells, names)])
    rows = [label(row, title)]
    if zoom_at is not None:
        z = [cv2.resize(crop(c, *zoom_at, zsize), (size, size), interpolation=cv2.INTER_NEAREST) for c in cells]
        rows.append(label(np.hstack(z), f"zoom x{size / zsize:.1f} at ({int(zoom_at[0])},{int(zoom_at[1])})"))
    return np.vstack(rows)


def save(path, rgb):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


# --------------------------------------------------------------------------- metrics
def auroc_ci(y, s, n_boot=2000, seed=0):
    """AUROC with a stratified bootstrap 95 % interval (defects and cleans resampled separately)."""
    y, s = np.asarray(y), np.asarray(s, float)
    a = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    b = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        b.append(roc_auc_score(y[idx], s[idx]))
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(auroc=round(a, 4), ci95=[round(float(lo), 4), round(float(hi), 4)])


def timed(fn, *a):
    torch.cuda.synchronize()
    t = time.perf_counter()
    r = fn(*a)
    torch.cuda.synchronize()
    return r, (time.perf_counter() - t) * 1000


def main():
    pcfg = yaml.safe_load((ROOT / "configs/patchcore.yaml").read_text(encoding="utf-8"))
    th = json.loads((ROOT / pcfg["memory_bank"]["out_dir"] / "thresholds.json").read_text(encoding="utf-8"))
    pix_thr, img_thr, ng_area = th["pixel_threshold"], th["image_threshold"], th["ng_area_px"]
    common, ecfg = load_config(), load_config("configs/eval.yaml")
    edge_band = ecfg.get("edge_band_px", 40)
    holes = landmarks()

    items = load_test(common)                                             # 59, with GT masks
    with open(ROOT / "splits/test_tags.csv", encoding="utf-8") as f:
        extra_files = [ROOT / r["path"] for r in csv.DictReader(f) if r["type"] == "test_pass_extra"]
    check_test_access(extra_files, allow_test=True)
    for p in extra_files:
        items.append(dict(path=str(p.relative_to(ROOT)).replace("\\", "/"), name=p.stem, light="pass_extra",
                          type="test_pass_extra", category="", defect=False, objs=[],
                          img=load_and_preprocess(p, common, source=source_of(p, common))))
    print(f"{len(items)} test images (59 main + {len(extra_files)} test_pass_extra)", flush=True)

    # ---------------------------------------------------------------- inference, both models
    unet, ck = load_checkpoint(ROOT / "runs" / UNET_RUN / ecfg["checkpoint"])
    in_cfg = ck["experiment"].get("input")
    unet_predict(unet, to_model_input(items[0]["img"], in_cfg))           # warm-up
    torch.cuda.reset_peak_memory_stats()
    probs, t_unet = [], []
    for it in items:
        p, ms = timed(unet_predict, unet, to_model_input(it["img"], in_cfg))
        probs.append(p.astype(np.float16))
        t_unet.append(ms)
    mem_unet = torch.cuda.max_memory_allocated() / 2 ** 30
    del unet
    torch.cuda.empty_cache()

    pc = load_bank(pcfg)
    pc_predict(pc, [items[0]["img"]])
    torch.cuda.reset_peak_memory_stats()
    maps, t_pc = [], []
    for it in items:
        (m, _), ms = timed(pc_predict, pc, [it["img"]])
        maps.append(m[0].astype(np.float16))
        t_pc.append(ms)
    mem_pc = torch.cuda.max_memory_allocated() / 2 ** 30
    print(f"UNet {np.median(t_unet):.1f} ms/img, PatchCore {np.median(t_pc):.1f} ms/img", flush=True)

    # ---------------------------------------------------------------- per image
    strict = float(np.nextafter(np.float32(pix_thr), np.float32(np.inf)))   # ">" threshold via the ">=" helpers
    rows = []
    for it, p, m in zip(items, probs, maps):
        p, m = p.astype(np.float32), m.astype(np.float32)
        ru, _, _ = analyse(p, it, 0.5, ng_area)
        rp, _, _ = analyse(m, it, strict, ng_area) if it["type"] != "test_pass_extra" else (None, None, None)
        sp = image_scores(m, strict)
        r = dict(name=it["name"], path=it["path"], light=it["light"], type=it["type"], category=it["category"],
                 defect=it["defect"],
                 unet_area=ru["max_cc_area"], unet_prob=ru["max_prob"], unet_ng=ru["ng"],
                 pc_area=sp["max_cc_area"], pc_max=round(float(m.max()), 4), pc_ng=sp["max_cc_area"] >= ng_area,
                 pc_ref_ng=bool(m.max() > img_thr))
        if it["defect"]:
            r.update(unet_iou=ru["iou"], unet_obj=f"{ru['objects_detected']}/{ru['n_objects']}",
                     unet_area_on_obj=ru["max_area_on_object"],
                     pc_iou=rp["iou"], pc_obj=f"{rp['objects_detected']}/{rp['n_objects']}",
                     pc_area_on_obj=rp["max_area_on_object"], pc_extra_max=rp["max_extra_area"])
            # is the single hottest pixel on the object (GT dilated 7 px)? = can the model point at it at all
            near = cv2.dilate(np.any(it["objs"], 0).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
            r.update(unet_peak_on_obj=bool(near.flat[int(np.argmax(p))]), pc_peak_on_obj=bool(near.flat[int(np.argmax(m))]),
                     pc_frac_above=round(float((m > pix_thr).mean()), 4),
                     pc_frac_above_off_obj=round(float((m[~near] > pix_thr).mean()), 4))
        for tag, binm in (("unet", p >= 0.5), ("pc", m > pix_thr)):
            reg = largest(binm)
            r[f"{tag}_loc"] = "" if reg is None else location(reg["cx"], reg["cy"], binm.shape, holes, edge_band)
            r[f"{tag}_cx"], r[f"{tag}_cy"] = (round(reg["cx"]), round(reg["cy"])) if reg else ("", "")
        rows.append(r)

    main_rows = [r for r in rows if r["type"] != "test_pass_extra"]
    extra_rows = [r for r in rows if r["type"] == "test_pass_extra"]
    keys = list(dict.fromkeys(k for r in main_rows for k in r))
    for name, rr in (("per_image.csv", main_rows), ("pass_extra.csv", extra_rows)):
        with open(OUT / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(rr)

    # ---------------------------------------------------------------- summary numbers
    def counts(rr, key):
        d = [r for r in rr if r["defect"]]
        c = [r for r in rr if not r["defect"]]
        return dict(missed=sum(not r[key] for r in d), defects=len(d), false_ng=sum(r[key] for r in c), clean=len(c))

    groups = {"light1_defect": [r for r in main_rows if r["defect"] and r["light"] == "light1"],
              "light2_novel": [r for r in main_rows if r["type"] == "novel_object" and r["light"] == "light2"],
              "light2_seen": [r for r in main_rows if r["type"] == "seen_type"],
              "test_clean": [r for r in main_rows if r["type"] == "clean"],
              "test_pass_extra": extra_rows}
    decision = {k: {m: counts(rr, m) for m in ("unet_ng", "pc_ng", "pc_ref_ng")} for k, rr in groups.items()}

    y = [int(r["defect"]) for r in main_rows]
    y_all = y + [0] * len(extra_rows)
    auc = dict(
        image_59=dict(unet_max_prob=auroc_ci(y, [r["unet_prob"] for r in main_rows]),
                      unet_max_area=auroc_ci(y, [r["unet_area"] for r in main_rows]),
                      pc_map_max=auroc_ci(y, [r["pc_max"] for r in main_rows]),
                      pc_max_area=auroc_ci(y, [r["pc_area"] for r in main_rows])),
        image_59_plus_pass_extra=dict(
            unet_max_prob=auroc_ci(y_all, [r["unet_prob"] for r in main_rows + extra_rows]),
            unet_max_area=auroc_ci(y_all, [r["unet_area"] for r in main_rows + extra_rows]),
            pc_map_max=auroc_ci(y_all, [r["pc_max"] for r in main_rows + extra_rows]),
            pc_max_area=auroc_ci(y_all, [r["pc_area"] for r in main_rows + extra_rows])))
    gt_all = np.concatenate([(np.any(it["objs"], 0) if it["defect"] else np.zeros(it["img"].shape[:2], bool)).ravel()
                             for it in items[:len(main_rows)]])
    auc["pixel_59"] = dict(unet=round(float(roc_auc_score(gt_all, np.concatenate([p.ravel() for p in probs[:59]]))), 4),
                           pc=round(float(roc_auc_score(gt_all, np.concatenate([m.ravel() for m in maps[:59]]))), 4))

    combo = {}
    for name, rr in (("main_59", main_rows), ("test_pass_extra", extra_rows)):
        combo[name] = {f"unet_{'NG' if a else 'OK'}_pc_{'NG' if b else 'OK'}":
                       sum(r["unet_ng"] == a and r["pc_ng"] == b for r in rr) for a in (True, False) for b in (True, False)}
    loc = {}
    for tag in ("unet", "pc"):
        for name, rr in (("test_clean", groups["test_clean"]), ("test_pass_extra", extra_rows)):
            ng = [r for r in rr if r[f"{tag}_ng"]]
            loc[f"{tag}_{name}"] = {k: sum(r[f"{tag}_loc"] == k for r in ng)
                                    for k in ("engraving", "hole", "edge", "interior")}

    bank = json.loads((ROOT / "outputs/patchcore/build.json").read_text(encoding="utf-8"))
    res = dict(thresholds=th, decision=decision, auroc=auc, complementarity=combo, false_ng_location=loc,
               speed=dict(unet_ms_median=round(float(np.median(t_unet)), 1),
                          pc_ms_median=round(float(np.median(t_pc)), 1),
                          unet_gpu_peak_gb=round(mem_unet, 2), pc_gpu_peak_gb=round(mem_pc, 2),
                          note="batch 1, RTX 5070, includes host->device copy; UNet bf16, PatchCore fp32"),
               files=dict(unet_onnx_mb=round((ROOT / "deploy/models/exp_C2_color.onnx").stat().st_size / 2 ** 20, 1),
                          unet_last_pt_mb=round((ROOT / "runs" / UNET_RUN / "last.pt").stat().st_size / 2 ** 20, 1),
                          pc_memory_bank_mb=bank["file_mb"],
                          pc_backbone_params_m=round(sum(p.numel() for p in pc.feature_extractor.parameters()) / 1e6, 1)),
               memory_bank=bank)
    (OUT / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("thresholds", "decision", "auroc", "complementarity", "false_ng_location",
                                          "speed", "files")}, indent=1, ensure_ascii=False))

    # ---------------------------------------------------------------- figures
    index = {it["path"]: k for k, it in enumerate(items)}

    def get(path):
        k = index[path]
        return items[k], probs[k].astype(np.float32), maps[k].astype(np.float32)
    defect_panels = []
    for r in main_rows:
        if not r["defect"]:
            continue
        it, p, m = get(r["path"])
        gt = np.any(it["objs"], 0)
        ys, xs = np.nonzero(gt)
        title = (f"{r['name']} {r['light']} {r['type']} {r['category']} | UNet area {r['unet_area']} IoU {r['unet_iou']:.2f}"
                 f" | PatchCore area {r['pc_area']} IoU {r['pc_iou']:.2f}")
        pnl = compare_panel(it["img"], gt, p, m, pix_thr, title, zoom_at=(xs.mean(), ys.mean()), zsize=160)
        save(VIZ / "defects" / f"{r['name']}.png", pnl)
        defect_panels.append(compare_panel(it["img"], gt, p, m, pix_thr, title, size=200))
    save(VIZ / "defects_compare.png", np.vstack(defect_panels))

    flagged = [r for r in rows if not r["defect"] and (r["unet_ng"] or r["pc_ng"])]
    flagged.sort(key=lambda r: -max(r["pc_area"], r["unet_area"]))
    thumbs = []
    for k, r in enumerate(flagged):
        it, p, m = get(r["path"])
        by = "both" if r["unet_ng"] and r["pc_ng"] else ("UNet" if r["unet_ng"] else "PatchCore")
        tag = "pc" if r["pc_ng"] else "unet"
        title = (f"{r['type']} {r['name'][:19]} | flagged by {by} | UNet {r['unet_area']}px ({r['unet_loc'] or '-'})"
                 f" | PatchCore {r['pc_area']}px ({r['pc_loc'] or '-'})")
        pnl = compare_panel(it["img"], None, p, m, pix_thr, title, zoom_at=(r[f"{tag}_cx"], r[f"{tag}_cy"]))
        save(VIZ / "false_ng" / f"{k:03d}_{by}_{r[f'{tag}_loc']}_{r['name'][:19]}.png", pnl)
        if k < 60:
            t = cv2.resize(overlay(it["img"], m > pix_thr if r["pc_ng"] else p >= 0.5), (160, 160),
                           interpolation=cv2.INTER_AREA)
            thumbs.append(label(t, f"{k} {by[:4]} {r[f'{tag}_loc'][:4]}"))
    if thumbs:
        cols = 10
        thumbs += [np.full_like(thumbs[0], 255)] * (-len(thumbs) % cols)
        save(VIZ / "false_ng" / "_index.png",
             np.vstack([np.hstack(thumbs[i:i + cols]) for i in range(0, len(thumbs), cols)]))

    # SERIAL_A (validation images, judged NOT a defect): both models, zoom on UNet's largest region
    unet, ck = load_checkpoint(ROOT / "runs" / UNET_RUN / ecfg["checkpoint"])
    for rel in SERIAL_A:
        img = load_and_preprocess(ROOT / rel, common, source=source_of(ROOT / rel, common))
        p = unet_predict(unet, to_model_input(img, in_cfg))
        m = pc_predict(pc, [img])[0][0]
        # the blue object lies between the pins (interior); frame-edge regions are ignored for the zoom
        n, lab, st, cen = cv2.connectedComponentsWithStats((p >= 0.5).astype(np.uint8), connectivity=8)
        inner = [i for i in range(1, n) if min(cen[i][0], cen[i][1], img.shape[1] - cen[i][0], img.shape[0] - cen[i][1]) > edge_band]
        i = max(inner, key=lambda i: st[i, cv2.CC_STAT_AREA]) if inner else None
        at = tuple(cen[i]) if i is not None else (320, 320)
        su, sp = image_scores(p, 0.5), image_scores(m, strict)
        title = (f"SERIAL_A val_bg_extra {Path(rel).stem[:19]} | UNet max {su['max_cc_area']}px | PatchCore max "
                 f"{sp['max_cc_area']}px, map max {m.max():.2f} (image thr {img_thr:.2f})")
        save(VIZ / "fa82051" / f"{Path(rel).stem[:19]}.png", compare_panel(img, None, p, m, pix_thr, title,
                                                                              zoom_at=at, zsize=96))

    # light2 material images (NOT test; their masks are allowed): share of the area away from the
    # object that PatchCore puts above the threshold -> how much of light2 is "unfamiliar" as such
    from scripts.build_real_assets import read_mask
    mat = []
    for rel in [ln for ln in (ROOT / "splits/material.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]:
        pth = ROOT / rel
        img = load_and_preprocess(pth, common, source=source_of(pth, common))
        gt = np.any([read_mask(f) for f in (ROOT / "data/annotations").glob(f"{pth.stem}_obj*.png")], 0)
        near = cv2.dilate(gt.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
        m = pc_predict(pc, [img])[0][0]
        p = unet_predict(unet, to_model_input(img, in_cfg))
        mat.append(dict(file=pth.name, pc_frac_above_off_obj=round(float((m[~near] > pix_thr).mean()), 4),
                        pc_offobj_median=round(float(np.median(m[~near])), 2),
                        unet_frac_above_off_obj=round(float((p[~near] >= 0.5).mean()), 5)))
    res["light2_material_off_object"] = dict(
        images=mat, pc_frac_mean=round(float(np.mean([d["pc_frac_above_off_obj"] for d in mat])), 4),
        pc_offobj_median=round(float(np.median([d["pc_offobj_median"] for d in mat])), 2),
        unet_frac_mean=round(float(np.mean([d["unet_frac_above_off_obj"] for d in mat])), 5),
        test_clean_pixel_median=round(float(np.median(np.concatenate([maps[k].astype(np.float32).ravel()
                                                                      for k, it in enumerate(items[:59]) if not it["defect"]]))), 2))
    (OUT / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in res["light2_material_off_object"].items() if k != "images"}))

    # complementarity scatter + image ROC
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
    for rr, mk, lab_, c in ((extra_rows, "o", "test_pass_extra (old-system PASS)", "#9a9893"),
                            ([r for r in main_rows if not r["defect"]], "s", "test_clean (light1)", INK2),
                            ([r for r in main_rows if r["defect"]], "*", "real defects (9)", "#d62828")):
        ax[0].scatter([r["unet_area"] + 1 for r in rr], [r["pc_area"] + 1 for r in rr], marker=mk, s=60 if mk == "*" else 14,
                      c=c, alpha=0.9 if mk == "*" else 0.5, label=lab_, edgecolors="none")
    for a in (ax[0].axvline, ax[0].axhline):
        a(ng_area + 1, color=INK, lw=0.8, ls="--")
    ax[0].set(xscale="log", yscale="log", xlabel="UNet largest region + 1 (px)",
              ylabel="PatchCore largest region + 1 (px)", title="Largest region per image (dashed: 300 px rule)")
    ax[0].legend(fontsize=8, frameon=False, loc="upper left")
    for key, c, lab_ in (("unet_prob", C_UNET, "UNet max prob"), ("unet_area", C_UNET, "UNet largest region"),
                         ("pc_max", C_PC, "PatchCore map max"), ("pc_area", C_PC, "PatchCore largest region")):
        fpr, tpr, _ = roc_curve(y, [r[key] for r in main_rows])
        ax[1].plot(fpr, tpr, color=c, lw=2, ls="-" if "area" in key else ":", label=lab_)
    ax[1].set(xlabel="false-NG rate (50 clean)", ylabel="detection rate (9 defects)",
              title="Image-level ROC, 59 main test images")
    ax[1].legend(fontsize=8, frameon=False, loc="lower right")
    for a in ax:
        a.grid(color=GRIDC, lw=0.6)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(VIZ / "complementarity_roc.png", dpi=130)
    print("done")


if __name__ == "__main__":
    main()
