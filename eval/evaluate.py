"""Real-test evaluation of the experiments' last.pt (the ONLY code allowed to read the test set).

  python eval/evaluate.py [--config configs/eval.yaml]

Test set = splits/test.txt, grouped by splits/test_tags.csv (light / type / category):
  L1-01 (light1 defect), 8 light2 defect images (novel_object / seen_type), 50 light1 clean.
Decision rules are fixed in docs/DESIGN.md / configs/eval.yaml (primary: largest connected component
area of prob >= 0.5, NG if >= 300 px; max_prob reported for reference only).

Outputs
  outputs/eval/<exp>_per_image.csv, summary.json, curves_*.csv
  outputs/viz/eval/<exp>/<image>.png          image | overlay (GT green, prediction red) | heatmap
  outputs/viz/eval/<exp>/clean_fp/<image>.png zoom on every predicted region in clean images
  outputs/viz/eval/compare/defects_compare.png  each defect image: GT | A | B | C heatmaps
  outputs/viz/eval/curves.png                  miss rate vs false-NG rate for both scores
  outputs/report.md                            (plus eval/report_notes.md if present)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_real_assets import read_mask, write_png  # noqa: E402
from scripts.infer import check_test_access, predict, source_of  # noqa: E402
from src.model import load_checkpoint  # noqa: E402
from src.preprocess import ROOT, load_and_preprocess, load_config, to_model_input  # noqa: E402
from src.scoring import heatmap, image_scores, overlay  # noqa: E402

# categorical slots 1-5 (validated with the dataviz palette validator; contrast WARN relieved by the
# legend and the numeric tables in the report)
COLORS = {"exp_A": "#2a78d6", "exp_B": "#eb6834", "exp_C": "#1baf7a", "exp_C2_color": "#eda100",
          "exp_C2_gray": "#e87ba4"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


# --------------------------------------------------------------------------- data
MAIN_TYPES = {"clean", "novel_object", "seen_type"}   # extra subsets (e.g. pass_extra) are evaluated separately


def load_test(common):
    files = [ln for ln in (ROOT / "splits/test.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    with open(ROOT / "splits/test_tags.csv", encoding="utf-8") as f:
        tags = {r["path"]: r for r in csv.DictReader(f)}
    assert set(files) == set(tags), "splits/test.txt and splits/test_tags.csv disagree"
    files = [f for f in files if tags[f]["type"] in MAIN_TYPES]
    check_test_access([ROOT / f for f in files], allow_test=True)     # eval/ is the allowed reader
    items = []
    for rel in files:
        t = tags[rel]
        p = ROOT / rel
        img = load_and_preprocess(p, common, source=source_of(p, common))
        objs = []
        if t["type"] != "clean":
            objs = [read_mask(f) for f in sorted((ROOT / "data/annotations").glob(f"{p.stem}_obj*.png"),
                                                 key=lambda q: int(q.stem.rsplit("_obj", 1)[1]))]
            assert objs, f"no annotation for test image {p.name}"
            assert all(m.shape == img.shape[:2] for m in objs)
        # defect images use their id (L1-01, L2-xx); clean ones their timestamp
        name = t["id"] or "clean_" + (p.stem.split("Pass_")[1][:19] if "Pass_" in p.stem else p.stem)
        items.append(dict(path=rel, name=name, light=t["light"], type=t["type"], category=t["category"],
                          defect=t["type"] != "clean", img=img, objs=objs))
    return items


# --------------------------------------------------------------------------- per image
def analyse(prob, item, thr, ng_area):
    s = image_scores(prob, thr)
    pred = prob >= thr
    n, lab, st, cen = cv2.connectedComponentsWithStats(pred.astype(np.uint8), connectivity=8)
    comps = [dict(area=int(st[i, cv2.CC_STAT_AREA]), cx=float(cen[i][0]), cy=float(cen[i][1]), label=i)
             for i in range(1, n)]
    row = dict(name=item["name"], path=item["path"], light=item["light"], type=item["type"], category=item["category"],
               max_cc_area=s["max_cc_area"], max_prob=round(s["max_prob"], 4), n_cc=s["n_cc"],
               ng=s["max_cc_area"] >= ng_area)
    row["correct"] = row["ng"] == item["defect"]
    if item["defect"]:
        gt = np.any(item["objs"], 0)
        row["objects_detected"] = sum(bool((pred & m).any()) for m in item["objs"])
        row["n_objects"] = len(item["objs"])
        row["iou"] = round(float((pred & gt).sum() / max((pred | gt).sum(), 1)), 4)
        near = cv2.dilate(gt.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        extra = [c for c in comps if not (near & (lab == c["label"])).any()]
        # largest component that overlaps the object (the one that makes the NG call "for the right reason")
        on_obj = [c["area"] for c in comps if (gt & (lab == c["label"])).any()]
        row["max_area_on_object"] = max(on_obj) if on_obj else 0
    else:
        extra = comps
    row["extra_regions"] = len(extra)
    row["extra_areas"] = sorted((c["area"] for c in extra), reverse=True)
    row["max_extra_area"] = max(row["extra_areas"]) if extra else 0
    return row, pred, extra


def image_panel(item, prob, pred, row, size=320):
    gt = np.any(item["objs"], 0) if item["defect"] else None
    ov = overlay(item["img"], pred, gt)
    cells = [cv2.resize(a, (size, size), interpolation=cv2.INTER_AREA) for a in (item["img"], ov, heatmap(prob))]
    body = np.hstack(cells)
    bar = np.zeros((22, body.shape[1], 3), np.uint8)
    verdict = ("NG" if row["ng"] else "OK") + (" correct" if row["correct"] else " WRONG")
    txt = (f"{row['name']} {row['light']} {row['type']} {row['category']} | max_cc {row['max_cc_area']}px "
           f"max_prob {row['max_prob']:.3f} | {verdict}")
    cv2.putText(bar, txt[:110], (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255) if row["correct"] else (255, 90, 90), 1, cv2.LINE_AA)
    return np.vstack([bar, body])


def fp_zoom(item, pred, extra, row, crop=96, k=4):
    """Full image with marked regions + a zoom on each predicted region of a clean image."""
    full = overlay(item["img"], pred)
    for c in extra:
        cv2.circle(full, (int(c["cx"]), int(c["cy"])), max(8, int(np.sqrt(c["area"]))), (255, 0, 255), 2)
    full = cv2.resize(full, (crop * k, crop * k), interpolation=cv2.INTER_AREA)
    zooms = []
    pad = crop
    big_img = cv2.copyMakeBorder(item["img"], pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    big_pred = cv2.copyMakeBorder(pred.astype(np.uint8), pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    for c in sorted(extra, key=lambda c: -c["area"])[:6]:
        x0, y0 = int(c["cx"]) - crop // 2 + pad, int(c["cy"]) - crop // 2 + pad
        raw = big_img[y0:y0 + crop, x0:x0 + crop]
        z = overlay(raw, big_pred[y0:y0 + crop, x0:x0 + crop].astype(bool))
        pair = np.hstack([cv2.resize(a, (crop * 2, crop * 2), interpolation=cv2.INTER_NEAREST) for a in (raw, z)])
        cv2.putText(pair, f"{c['area']}px at ({int(c['cx'])},{int(c['cy'])})", (4, 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 0, 255), 1, cv2.LINE_AA)
        zooms.append(pair)
    right = np.vstack(zooms) if zooms else np.full((crop * 2, crop * 4, 3), 255, np.uint8)
    h = max(full.shape[0], right.shape[0])
    full = np.vstack([full, np.full((h - full.shape[0], full.shape[1], 3), 255, np.uint8)])
    right = np.vstack([right, np.full((h - right.shape[0], right.shape[1], 3), 255, np.uint8)])
    body = np.hstack([full, np.full((h, 6, 3), 255, np.uint8), right])
    bar = np.zeros((22, body.shape[1], 3), np.uint8)
    cv2.putText(bar, f"{row['name']} (clean) max_cc {row['max_cc_area']}px max_prob {row['max_prob']:.3f} "
                     f"{'NG (false)' if row['ng'] else 'OK'}; regions {row['extra_areas'][:8]}",
                (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, body])


# --------------------------------------------------------------------------- curves
def curve(rows, score):
    """Miss rate (defect images) vs false-NG rate (clean images) over all thresholds of `score`
    (NG <=> score >= t)."""
    d = np.array([r[score] for r in rows if r["type"] != "clean"], float)
    c = np.array([r[score] for r in rows if r["type"] == "clean"], float)
    ts = np.unique(np.concatenate([d, c, [np.inf]]))
    pts = [(float(t), float((d < t).mean()), float((c >= t).mean())) for t in ts]
    # zero-miss operating point: largest threshold that still flags every defect image
    t0 = d.min()
    zero_miss_fp = float((c >= t0).mean()) if t0 > 0 else 1.0
    return pts, dict(zero_miss_threshold=float(t0), zero_miss_fp_rate=zero_miss_fp,
                     n_defect=len(d), n_clean=len(c))


def plot_curves(allrows, cfg, path):
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), facecolor=SURFACE)
    for ax, score, title in ((axes[0], "max_cc_area", "primary score: largest component area"),
                             (axes[1], "max_prob", "reference score: max probability")):
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for exp, rows in allrows.items():
            pts, zm = curve(rows, score)
            fp = [p[2] for p in pts]
            miss = [p[1] for p in pts]
            ax.step(fp, miss, where="post", color=COLORS[exp], linewidth=2, label=exp)
            if score == "max_cc_area":
                d = np.array([r[score] for r in rows if r["type"] != "clean"])
                c = np.array([r[score] for r in rows if r["type"] == "clean"])
                t = cfg["ng_area_px"]
                ax.plot([(c >= t).mean()], [(d < t).mean()], marker="o", markersize=9, color=COLORS[exp],
                        markeredgecolor=SURFACE, markeredgewidth=2, linestyle="none")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("false-NG rate on light1 clean (n=50)")
        ax.set_ylabel("miss rate on defect images (n=9)")
        ax.set_title(title, loc="left", fontsize=9.5)
    axes[0].legend(loc="upper right", frameon=False)
    axes[0].text(0.02, -0.2, f"dots: primary decision point (area >= {cfg['ng_area_px']} px)", transform=axes[0].transAxes,
                 fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


# --------------------------------------------------------------------------- report
def fmt_list(xs, n=6):
    return ", ".join(str(x) for x in xs[:n]) + (" ..." if len(xs) > n else "")


def write_report(allrows, summaries, cfg, path, notes_path):
    exps = list(allrows)
    L = []
    L.append("# IC Socket 異物檢測：真實測試報告\n")
    L.append(f"- 評估 checkpoint：各實驗 `{cfg['checkpoint']}`（事先決定，不依測試結果挑選）")
    L.append(f"- **主要判定**：最大連通區域面積（機率 ≥ {cfg['prob_threshold']} 二值化）≥ {cfg['ng_area_px']} px → NG。"
             "最大機率只作參考。規則在讀取測試影像前寫入 docs/DESIGN.md。")
    L.append("- 工作尺度 640×640；面積單位為工作尺度像素。\n")

    L.append("## 1. 主要判定點下的比較\n")
    groups = [("光源1 異物（L1-01）", lambda r: r["light"] == "light1" and r["type"] != "clean", "miss"),
              ("光源2 異物 novel_object", lambda r: r["light"] == "light2" and r["type"] == "novel_object", "miss"),
              ("光源2 異物 seen_type", lambda r: r["light"] == "light2" and r["type"] == "seen_type", "miss"),
              ("異物合計", lambda r: r["type"] != "clean", "miss"),
              ("光源1 乾淨 test_clean", lambda r: r["type"] == "clean", "fp")]
    L.append("| 組別 | 張數 | " + " | ".join(exps) + " |")
    L.append("|---|---|" + "---|" * len(exps))
    for gname, f, kind in groups:
        n = sum(1 for r in allrows[exps[0]] if f(r))
        cells = []
        for e in exps:
            rows = [r for r in allrows[e] if f(r)]
            bad = [r["name"] for r in rows if not r["correct"]]
            label = "漏檢" if kind == "miss" else "誤判"
            cells.append(f"{label} **{len(bad)}**" + (f"（{', '.join(bad[:5])}{' …' if len(bad) > 5 else ''}）" if bad else ""))
        L.append(f"| {gname} | {n} | " + " | ".join(cells) + " |")
    L.append("\n光源2 沒有乾淨測試圖，因此**光源2 的誤判率無法量測**；只能從異物圖上異物以外的預測區域間接觀察（見第 3 節）。\n")

    L.append("## 2. 漏檢／誤判曲線摘要\n")
    L.append("| 實驗 | 分數 | 零漏檢時的門檻 | 零漏檢時的誤判率（光源1 乾淨, n=50） |")
    L.append("|---|---|---|---|")
    for e in exps:
        for score in ("max_cc_area", "max_prob"):
            zm = summaries[e]["curves"][score]
            thr = f"{zm['zero_miss_threshold']:.0f} px" if score == "max_cc_area" else f"{zm['zero_miss_threshold']:.3f}"
            note = "（有異物面積為 0，無法零漏檢）" if zm["zero_miss_threshold"] <= 0 else ""
            L.append(f"| {e} | {score}{'（主要）' if score == 'max_cc_area' else '（參考）'} | {thr} | "
                     f"{zm['zero_miss_fp_rate']:.2f}{note} |")
    L.append("\n曲線圖：`outputs/viz/eval/curves.png`（圓點為主要判定點）。\n")

    L.append("## 3. 異物測試圖逐張結果\n")
    L.append("| 圖 | 光源 | 類型 | 類別 | " + " | ".join(f"{e} 面積 / 機率 / 物件 / IoU" for e in exps) + " |")
    L.append("|---|---|---|---|" + "---|" * len(exps))
    for i, r0 in enumerate(allrows[exps[0]]):
        if r0["type"] == "clean":
            continue
        cells = []
        for e in exps:
            r = allrows[e][i]
            mark = "" if r["correct"] else " ❌"
            cells.append(f"{r['max_cc_area']} / {r['max_prob']:.2f} / {r['objects_detected']}/{r['n_objects']} / "
                         f"{r['iou']:.2f}{mark}")
        L.append(f"| {r0['name']} | {r0['light']} | {r0['type']} | {r0['category']} | " + " | ".join(cells) + " |")
    L.append("\n❌ = 主要判定點下判錯。「物件」= 預測區域與標註重疊的物件數／物件總數。\n")
    L.append("異物以外的預測區域（異物圖上，距標註 3 px 以外）：\n")
    L.append("| 實驗 | 有額外區域的異物圖 | 最大額外區域 |")
    L.append("|---|---|---|")
    for e in exps:
        rows = [r for r in allrows[e] if r["type"] != "clean"]
        withx = [f"{r['name']}（{fmt_list(r['extra_areas'], 3)} px）" for r in rows if r["extra_regions"]]
        mx = max((r["max_extra_area"] for r in rows), default=0)
        L.append(f"| {e} | {'; '.join(withx) if withx else '無'} | {mx} px |")

    L.append("\n## 4. 光源1 乾淨圖（test_clean, n=50）\n")
    L.append("| 實驗 | 判 NG | 有任何預測區域 | 最大區域面積 | 最大機率（最高的一張） |")
    L.append("|---|---|---|---|---|")
    for e in exps:
        rows = [r for r in allrows[e] if r["type"] == "clean"]
        ng = [r["name"] for r in rows if r["ng"]]
        anyr = [r for r in rows if r["n_cc"] > 0]
        mx = max(rows, key=lambda r: r["max_cc_area"])
        mp = max(rows, key=lambda r: r["max_prob"])
        L.append(f"| {e} | {len(ng)}{'（' + fmt_list(ng, 4) + '）' if ng else ''} | {len(anyr)} | "
                 f"{mx['max_cc_area']} px（{mx['name']}） | {mp['max_prob']:.3f}（{mp['name']}） |")
    L.append("\n有預測區域的乾淨圖放大圖：`outputs/viz/eval/<實驗>/clean_fp/`。\n")

    L.append("## 5. 各組最差案例\n")
    for e in exps:
        rows = allrows[e]
        dft = sorted([r for r in rows if r["type"] != "clean"], key=lambda r: r["max_area_on_object"])[:3]
        cln = sorted([r for r in rows if r["type"] == "clean"], key=lambda r: -r["max_cc_area"])[:2]
        L.append(f"**{e}**")
        for r in dft:
            L.append(f"- 異物 {r['name']}（{r['category']}, {r['type']}）：物件上最大區域 {r['max_area_on_object']} px、"
                     f"IoU {r['iou']:.2f}、max_prob {r['max_prob']:.2f} → {'NG' if r['ng'] else 'OK（漏檢）'}")
        for r in cln:
            L.append(f"- 乾淨 {r['name']}：最大區域 {r['max_cc_area']} px、max_prob {r['max_prob']:.3f} → "
                     f"{'NG（誤判）' if r['ng'] else 'OK'}")
        L.append("")
    L.append("可能原因見第 7 節（目視檢查後撰寫）。圖：`outputs/viz/eval/<實驗>/`、`outputs/viz/eval/compare/`。\n")

    if "exp_C2_color" in exps and "exp_C2_gray" in exps:
        L.append("## 5b. 彩色與灰階（exp_C2_color vs exp_C2_gray）\n")
        L.append("每個異物在彩色與灰階模型下的最大連通區域（物件上）與 IoU；灰階對比度下降的風險分析見 `outputs/eval/gray_contrast.csv`。\n")
        L.append("| 圖 | 類別 | 彩色 物件上面積 | 灰階 物件上面積 | 彩色 IoU | 灰階 IoU | 判定 彩色／灰階 |")
        L.append("|---|---|---|---|---|---|---|")
        for i, r0 in enumerate(allrows["exp_C2_color"]):
            if r0["type"] == "clean":
                continue
            c, g = r0, allrows["exp_C2_gray"][i]
            L.append(f"| {r0['name']} | {r0['category']} | {c['max_area_on_object']} | {g['max_area_on_object']} | "
                     f"{c['iou']:.2f} | {g['iou']:.2f} | {'NG' if c['ng'] else '漏檢'}／{'NG' if g['ng'] else '漏檢'} |")
        L.append("")

    extra_md = ROOT / cfg["out_data"] / "test_pass_extra_section.md"
    if extra_md.exists():
        L.append(extra_md.read_text(encoding="utf-8").strip() + "\n")

    L.append("## 6. 限制（解讀時必須注意）\n")
    L.append("- 測試異物只有 **9 張**（光源1 1 張、光源2 8 張），每組差 1 張就是 11%（光源2 為 12.5%）；組間差異多半落在單張的範圍內，需謹慎解讀。")
    L.append("- 光源1（產線目標光源）的真實異物只有 **1 張**（L1-01），無法估計光源1 的漏檢率。")
    L.append("- 光源2 測試同時包含**光源差異與解析度差異**（光源2 原圖即 640×640、非等比壓縮且過曝），而且 18 張是**同一顆 socket 約三分鐘內的擺拍**，不代表多顆 socket 或長時間的變異。")
    L.append("- 光源2 沒有乾淨測試圖，光源2 的誤判率無法量測。")
    L.append("- seen_type 的物件類別在 B、C、C2 的訓練素材中出現過（同類型、不同擺放）；A 沒有使用真實素材。")
    L.append("- C2 兩組的訓練背景含 pass_extra（train_bg_extra，時間早於 test_pass_extra）；A、B、C 沒有。")
    L.append("- peek_A（exp_A 在素材圖上的非正式觀察）不列入任何結論。")
    L.append("- 合成驗證集的數字不可跨組比較；本報告的跨組比較只依真實測試。\n")

    if notes_path.exists():
        L.append("## 7. 目視檢查與可能原因\n")
        L.append(notes_path.read_text(encoding="utf-8").strip() + "\n")
    else:
        L.append("## 7. 目視檢查與可能原因\n\n（待撰寫：eval/report_notes.md）\n")
    path.write_text("\n".join(L), encoding="utf-8")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    common = load_config("configs/common.yaml")
    thr, ng_area = cfg["prob_threshold"], cfg["ng_area_px"]
    viz, data_dir = ROOT / cfg["out_viz"], ROOT / cfg["out_data"]
    data_dir.mkdir(parents=True, exist_ok=True)
    items = load_test(common)
    print(f"test images: {len(items)} ({sum(i['defect'] for i in items)} defect, "
          f"{sum(not i['defect'] for i in items)} clean)")

    allrows, summaries, probs = {}, {}, {}
    for exp in cfg["experiments"]:
        model, ck = load_checkpoint(ROOT / "runs" / exp / cfg["checkpoint"])
        out = viz / exp
        (out / "clean_fp").mkdir(parents=True, exist_ok=True)
        rows, probs[exp] = [], []
        for it in items:
            prob = predict(model, to_model_input(it["img"], ck["experiment"].get("input")))
            row, pred, extra = analyse(prob, it, thr, ng_area)
            rows.append(row)
            probs[exp].append(prob.astype(np.float16) if it["defect"] else None)
            write_png(out / f"{row['name']}.png", image_panel(it, prob, pred, row))
            if not it["defect"] and row["n_cc"] > 0:
                write_png(out / "clean_fp" / f"{row['name']}.png", fp_zoom(it, pred, extra, row))
        allrows[exp] = rows
        with open(data_dir / f"{exp}_per_image.csv", "w", newline="", encoding="utf-8") as f:
            keys = ["name", "light", "type", "category", "max_cc_area", "max_prob", "n_cc", "ng", "correct",
                    "objects_detected", "n_objects", "iou", "max_area_on_object", "extra_regions", "extra_areas", "path"]
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        summ = dict(step=ck.get("step"), curves={})
        for score in ("max_cc_area", "max_prob"):
            pts, zm = curve(rows, score)
            summ["curves"][score] = zm
            with open(data_dir / f"{exp}_curve_{score}.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["threshold", "miss_rate", "false_ng_rate"])
                w.writerows(pts)
        d = [r for r in rows if r["type"] != "clean"]
        c = [r for r in rows if r["type"] == "clean"]
        summ.update(misses=[r["name"] for r in d if not r["ng"]], false_ng=[r["name"] for r in c if r["ng"]],
                    objects_detected=sum(r["objects_detected"] for r in d), n_objects=sum(r["n_objects"] for r in d))
        summaries[exp] = summ
        print(f"{exp} (step {summ['step']}): misses {len(summ['misses'])}/{len(d)} {summ['misses']}, "
              f"false NG {len(summ['false_ng'])}/{len(c)}, objects detected {summ['objects_detected']}/{summ['n_objects']}, "
              f"zero-miss FP (area) {summ['curves']['max_cc_area']['zero_miss_fp_rate']:.2f}")
        del model
    (data_dir / "summary.json").write_text(json.dumps(summaries, indent=1, ensure_ascii=False), encoding="utf-8")

    # side-by-side heatmaps per defect image
    cmp_dir = viz / "compare"
    cmp_dir.mkdir(parents=True, exist_ok=True)
    size, rows_img = 256, []
    for k, it in enumerate(items):
        if not it["defect"]:
            continue
        gt = np.any(it["objs"], 0)
        cells = [cv2.resize(overlay(it["img"], None, gt), (size, size), interpolation=cv2.INTER_AREA)]
        heads = [f"{it['name']} {it['light']} {it['type'][:5]} {it['category']}"]
        for exp in cfg["experiments"]:
            p = probs[exp][k].astype(np.float32)
            hm = heatmap(p)
            cs, _ = cv2.findContours((p >= thr).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(hm, cs, -1, (255, 255, 255), 1)
            cells.append(cv2.resize(hm, (size, size), interpolation=cv2.INTER_AREA))
            r = allrows[exp][k]
            heads.append(f"{exp} {r['max_cc_area']}px p{r['max_prob']:.2f} {'NG' if r['ng'] else 'MISS'}")
        row = np.hstack(sum([[c, np.full((size, 4, 3), 255, np.uint8)] for c in cells], [])[:-1])
        bar = np.zeros((20, row.shape[1], 3), np.uint8)
        for j, h in enumerate(heads):
            cv2.putText(bar, h[:34], (j * (size + 4) + 3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1,
                        cv2.LINE_AA)
        rows_img.append(np.vstack([bar, row]))
        write_png(cmp_dir / f"{it['name']}.png", rows_img[-1])
    write_png(cmp_dir / "defects_compare.png",
              np.vstack(sum([[r, np.full((6, rows_img[0].shape[1], 3), 255, np.uint8)] for r in rows_img], [])[:-1]))

    plot_curves(allrows, cfg, viz / "curves.png")
    write_report(allrows, summaries, cfg, ROOT / cfg["report"], ROOT / cfg["notes"])
    print(f"report -> {ROOT / cfg['report']}")


if __name__ == "__main__":
    main()
