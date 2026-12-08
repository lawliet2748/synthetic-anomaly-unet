"""False-NG test on the extra test-only subset(s) (default: pass_extra = old-system PASS images).

  python eval/evaluate_extra.py [--type pass_extra]

Same primary rule as eval/evaluate.py (configs/eval.yaml): largest connected component of
prob >= 0.5, NG if >= 300 px; max_prob for reference. No conclusions are drawn here: a reported
image can be a false NG or a real defect missed by the old system; a human decides.

Outputs
  outputs/eval/<type>_scores.csv, <type>_summary.json
  outputs/viz/eval_extra/<rank>_<image>_<flagged-by>.png   every image flagged NG by any experiment,
      sorted by the highest largest-component area; per experiment: overlay + zoom on its largest region
  outputs/viz/eval_extra/_index.png                          thumbnails of all flagged images in rank order
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_real_assets import write_png  # noqa: E402
from scripts.infer import check_test_access, source_of  # noqa: E402
from src.model import load_checkpoint  # noqa: E402
from src.preprocess import ROOT, load_and_preprocess, load_config, to_model_input  # noqa: E402
from src.scoring import image_scores, overlay  # noqa: E402


@torch.no_grad()
def predict_batch(model, imgs, dtype=torch.bfloat16):
    x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).cuda().float() / 255
    with torch.autocast("cuda", dtype=dtype):
        return torch.sigmoid(model(x).float())[:, 0].cpu().numpy()


def short(e):
    """exp_A -> A, exp_C2_color -> C2c, exp_C2_gray -> C2g (file names / labels)."""
    return e.replace("exp_", "").replace("_color", "c").replace("_gray", "g")


def largest_region(prob, thr):
    n, lab, st, cen = cv2.connectedComponentsWithStats((prob >= thr).astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return dict(area=int(st[i, cv2.CC_STAT_AREA]), cx=float(cen[i][0]), cy=float(cen[i][1]))


def panel(img, probs, rows_i, exps, thr, ng_area, rank, name, crop=112):
    cols = []
    for e in exps:
        p = probs[e].astype(np.float32) / 255
        pred = p >= thr
        ov = overlay(img, pred)
        r = rows_i[e]
        reg = largest_region(p, thr)
        if reg:
            cv2.circle(ov, (int(reg["cx"]), int(reg["cy"])), max(10, int(np.sqrt(reg["area"])) + 6), (255, 0, 255), 2)
        top = cv2.resize(ov, (320, 320), interpolation=cv2.INTER_AREA)
        if reg:
            pad = crop
            big = cv2.copyMakeBorder(overlay(img, pred), pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            big_raw = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            x0, y0 = int(reg["cx"]) - crop // 2 + pad, int(reg["cy"]) - crop // 2 + pad
            z = np.hstack([cv2.resize(a[y0:y0 + crop, x0:x0 + crop], (160, 160), interpolation=cv2.INTER_NEAREST)
                           for a in (big_raw, big)])
        else:
            z = np.full((160, 320, 3), 235, np.uint8)
        verdict = "NG" if r["ng"] else ("region<300" if r["area"] > 0 else "no region")
        bar = np.zeros((20, 320, 3), np.uint8)
        cv2.putText(bar, f"{e}: {r['area']}px p{r['prob']:.2f} {verdict}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (255, 90, 90) if r["ng"] else (255, 255, 255), 1, cv2.LINE_AA)
        cols.append(np.vstack([bar, top, z]))
    body = np.hstack(sum([[c, np.full((c.shape[0], 4, 3), 255, np.uint8)] for c in cols], [])[:-1])
    head = np.zeros((22, body.shape[1], 3), np.uint8)
    flagged = [e for e in exps if rows_i[e]["ng"]]
    cv2.putText(head, f"#{rank} {name}  flagged NG by: {', '.join(flagged)}  (magenta circle = largest region; "
                      f"zoom: raw | prediction)", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([head, body])


def write_section(path, typ, summ, exps, n, n_group, cfg):
    """Markdown section for outputs/report.md (included by eval/evaluate.py)."""
    L = [f"## {typ}（{n} 張，舊系統判 PASS 的保留測試子集）\n",
         f"判定規則同主要判定點（最大連通區域 ≥ {cfg['ng_area_px']} px）。**被判 NG 的圖一律為「待人工判斷」**，"
         "不直接算誤判：這批可能混有舊系統漏掉的真實異物。",
         f"白平衡分組依整張影像的 Lab b 平均（b < {cfg['wb_groups']['blue_below']:g} 偏藍、"
         f"≥ {cfg['wb_groups']['yellow_from']:g} 偏黃、其餘中性），各組張數：偏藍 {n_group['blue']}、"
         f"中性 {n_group['neutral']}、偏黃 {n_group['yellow']}。位置依最大區域中心距影像邊緣是否 ≤ "
         f"{cfg.get('edge_band_px', 40)} px。\n",
         "| 實驗 | 判 NG（待人工判斷） | 比例 | 邊緣帶／內部 | 偏藍／中性／偏黃 | 有任何預測區域 |",
         "|---|---|---|---|---|---|"]
    for e in exps:
        s = summ[e]
        L.append(f"| {e} | **{s['ng']}** | {100 * s['ng_rate']:.1f}% | {s['location']['edge']}／{s['location']['interior']} | "
                 f"{s['by_wb_group']['blue']}／{s['by_wb_group']['neutral']}／{s['by_wb_group']['yellow']} | {s['area_gt0']} |")
    if summ.get("previously_flagged") is not None:
        L.append(f"\n其中 {summ['previously_flagged']} 張在 2026-09-29 曾被 exp_A、B、C 任一組判 NG（`splits/pass_extra_flagged.txt`）；"
                 "各實驗在這些圖中再判 NG 的張數：" +
                 "、".join(f"{e} {summ[e]['ng_among_previously_flagged']}" for e in exps) + "。")
    L.append(f"\n被判 NG 的圖（依最大面積排序，標出報出的實驗）：`outputs/viz/eval_{typ}/`。\n")
    L.append("限制：這個子集只有舊系統判 PASS 的圖，無法證明在這種外觀下仍抓得到異物；"
             "exp_A、B、C 的訓練背景沒有 pass_extra，C2 兩組有（時間上早於這個子集）。\n")
    path.write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--type", default="test_pass_extra")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--exps", nargs="+", default=None, help="override configs/eval.yaml experiments")
    args = ap.parse_args()
    cfg = load_config(args.config)
    common = load_config("configs/common.yaml")
    thr, ng_area = cfg["prob_threshold"], cfg["ng_area_px"]
    exps = args.exps or cfg["experiments"]
    with open(ROOT / "splits/test_tags.csv", encoding="utf-8") as f:
        tags = [r for r in csv.DictReader(f) if r["type"] == args.type]
    files = [ROOT / t["path"] for t in tags]
    check_test_access(files, allow_test=True)                     # eval/ is the allowed reader
    t0 = time.time()
    imgs = [load_and_preprocess(p, common, source=source_of(p, common)) for p in files]
    print(f"{args.type}: {len(imgs)} images loaded ({time.time() - t0:.0f}s)")

    rows = [dict(file=p.name) for p in files]
    keep = {e: {} for e in exps}                                   # uint8 prob maps of images with a region
    for e in exps:
        model, ck = load_checkpoint(ROOT / "runs" / e / cfg["checkpoint"])
        t0 = time.time()
        for i in range(0, len(imgs), args.batch):
            probs = predict_batch(model, [to_model_input(im, ck["experiment"].get("input"))
                                          for im in imgs[i:i + args.batch]])
            for j, p in enumerate(probs):
                s = image_scores(p, thr)
                k = i + j
                rows[k][f"{e}_area"] = s["max_cc_area"]
                rows[k][f"{e}_prob"] = round(s["max_prob"], 4)
                rows[k][f"{e}_ng"] = s["max_cc_area"] >= ng_area
                if s["max_cc_area"] > 0:
                    keep[e][k] = (p * 255).round().astype(np.uint8)
        print(f"{e} (step {ck.get('step')}): {time.time() - t0:.0f}s")
        del model
        torch.cuda.empty_cache()

    # per image: white-balance group (Lab b of the whole working-scale image; thresholds fixed
    # in configs/eval.yaml before the C2 results) and, per experiment, where its largest region is
    wb = cfg.get("wb_groups", {"blue_below": 0.0, "yellow_from": 6.0})
    edge_band = cfg.get("edge_band_px", 40)
    for k, im in enumerate(imgs):
        b = float(cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[..., 2].mean())
        rows[k]["lab_b"] = round(b, 2)
        rows[k]["wb_group"] = "blue" if b < wb["blue_below"] else ("yellow" if b >= wb["yellow_from"] else "neutral")
        for e in exps:
            reg = largest_region(keep[e][k].astype(np.float32) / 255, thr) if k in keep[e] else None
            rows[k][f"{e}_loc"] = "" if reg is None else (
                "edge" if min(reg["cx"], reg["cy"], im.shape[1] - reg["cx"], im.shape[0] - reg["cy"]) <= edge_band
                else "interior")

    data_dir = ROOT / cfg["out_data"]
    with open(data_dir / f"{args.type}_scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n = len(rows)
    summ = {}
    groups = ("blue", "neutral", "yellow")
    n_group = {g: sum(r["wb_group"] == g for r in rows) for g in groups}
    print(f"\n{'experiment':<14}{'NG':>6}{'NG %':>8}{'area>0':>8}  edge/interior   NG by WB group {n_group}")
    for e in exps:
        ngr = [r for r in rows if r[f"{e}_ng"]]
        pos = sum(r[f"{e}_area"] > 0 for r in rows)
        loc = {x: sum(r[f"{e}_loc"] == x for r in ngr) for x in ("edge", "interior")}
        by_wb = {g: sum(r["wb_group"] == g for r in ngr) for g in groups}
        summ[e] = dict(n=n, ng=len(ngr), ng_rate=len(ngr) / n, area_gt0=pos, location=loc, by_wb_group=by_wb,
                       rule_of_three_upper=3 / n if not ngr else None)
        print(f"{e:<14}{len(ngr):>6}{100 * len(ngr) / n:>7.2f}%{pos:>8}  {loc['edge']:>4}/{loc['interior']:<4}      {by_wb}")
    any_ng = [k for k, r in enumerate(rows) if any(r[f"{e}_ng"] for e in exps)]
    by_count = {c: sum(1 for k in any_ng if sum(rows[k][f"{e}_ng"] for e in exps) == c) for c in range(1, len(exps) + 1)}
    print(f"flagged NG by any experiment: {len(any_ng)} images (by number of experiments: {by_count})")
    summ["flagged_any"] = len(any_ng)
    summ["flagged_by_count"] = by_count
    summ["wb_group_sizes"] = n_group
    summ["previously_flagged"] = None
    prev_path = ROOT / "splits/pass_extra_flagged.txt"
    if prev_path.exists():
        prev = {ln.strip() for ln in prev_path.read_text(encoding="utf-8").splitlines() if ln.strip() and ln[0] != "#"}
        summ["previously_flagged"] = sum(r["file"] in prev for r in rows)
        for e in exps:
            summ[e]["ng_among_previously_flagged"] = sum(r[f"{e}_ng"] and r["file"] in prev for r in rows)
    (data_dir / f"{args.type}_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    write_section(data_dir / f"{args.type}_section.md", args.type, summ, exps, n, n_group, cfg)

    out = ROOT / "outputs/viz" / ("eval_extra" if args.type == "pass_extra" else f"eval_{args.type}")
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.png"):
        old.unlink()
    order = sorted(any_ng, key=lambda k: -max(rows[k][f"{e}_area"] for e in exps))
    thumbs = []
    for rank, k in enumerate(order, 1):
        rows_i = {e: dict(area=rows[k][f"{e}_area"], prob=rows[k][f"{e}_prob"], ng=rows[k][f"{e}_ng"]) for e in exps}
        probs = {e: keep[e].get(k, np.zeros(imgs[k].shape[:2], np.uint8)) for e in exps}
        who = "-".join(short(e) for e in exps if rows_i[e]["ng"])
        name = Path(rows[k]["file"]).stem
        write_png(out / f"{rank:03d}_{name}_{who}.png", panel(imgs[k], probs, rows_i, exps, thr, ng_area, rank, name))
        t = cv2.resize(imgs[k], (160, 160), interpolation=cv2.INTER_AREA)
        for e in exps:
            reg = largest_region(probs[e].astype(np.float32) / 255, thr)
            if reg and rows_i[e]["ng"]:
                cv2.circle(t, (int(reg["cx"] / 4), int(reg["cy"] / 4)), 8, (255, 0, 255), 1)
        cv2.rectangle(t, (0, 0), (160, 14), (0, 0, 0), -1)
        cv2.putText(t, f"#{rank} {who} {max(rows_i[e]['area'] for e in exps)}px", (2, 11), cv2.FONT_HERSHEY_SIMPLEX,
                    0.35, (255, 255, 255), 1, cv2.LINE_AA)
        thumbs.append(t)
    if thumbs:
        cols = 10
        while len(thumbs) % cols:
            thumbs.append(np.full_like(thumbs[0], 255))
        write_png(out / "_index.png", np.vstack([np.hstack(thumbs[r:r + cols]) for r in range(0, len(thumbs), cols)]))
    print(f"-> {out} ({len(order)} flagged images)")


if __name__ == "__main__":
    main()
