"""Evaluate the stain generator (definitions fixed in configs/stain_gen.yaml `eval` before training).

  python scripts/evaluate_stain_gen.py [--run runs/stain_gen]

Backgrounds: val_bg + val_bg_extra only (never used for the generator's training; no test.txt image).
1 quantitative  L1 inside the range, generated vs direct transfer (baseline: unchanged input), outside
                the range unchanged, low-pass lightness / colour change and pin positions (high-pass NCC)
2 diversity     same background + range, repeated runs (no random input exists: deterministic model);
                same background + centre, different range shapes; similarity to the original stain
3 visual        original / range / generated / direct transfer / original stain (+ |generated - input| x4)
4 detector      exp_C4_color last.pt on whole images (clean, direct transfer, generated): NG, max_area;
                observation only
Writes outputs/stain_generator_eval/*.json|csv, outputs/viz/stain_gen_eval/, outputs/report_stain_generator.md
"""
import argparse
import csv
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.infer import check_test_access, predict  # noqa: E402
from src.model import load_checkpoint  # noqa: E402
from src.preprocess import ROOT, load_config, to_model_input  # noqa: E402
from src.scoring import image_scores  # noqa: E402
from src.stain import StainPairs, augment_fields, extract_stain, stain_support, to_lab  # noqa: E402
from src.stain_model import generate_full, load_stain_gen  # noqa: E402

VIZ = ROOT / "outputs/viz/stain_gen_eval"
REPORT = ROOT / "outputs/report_stain_generator.md"


# --------------------------------------------------------------------------- measures
def lowpass_change(a, b, sigma):
    """Low-pass Lab change b - a (H, W, 3)."""
    return cv2.GaussianBlur(to_lab(b), (0, 0), sigma) - cv2.GaussianBlur(to_lab(a), (0, 0), sigma)


def hp_ncc(a, b, m, sigma):
    def f(x):
        L = to_lab(x)[..., 0]
        return (L - cv2.GaussianBlur(L, (0, 0), sigma))[m]
    u, v = f(a), f(b)
    u, v = u - u.mean(), v - v.mean()
    return float((u * v).sum() / np.sqrt((u * u).sum() * (v * v).sum() + 1e-9))


def pattern(dl, m, size):
    """dL inside the range, cut to the range bbox, resized to size x size (outside range = 0)."""
    ys, xs = np.nonzero(m)
    sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    return cv2.resize(np.where(m, dl, 0)[sl].astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)


def ncc(u, v):
    u, v = u - u.mean(), v - v.mean()
    return float((u * v).sum() / np.sqrt((u * u).sum() * (v * v).sum() + 1e-9))


def best_dihedral_ncc(u, ref):
    """Max NCC over the 8 rotations / flips (the stain is augmented by flips and rotations)."""
    out = []
    for k in range(4):
        r = np.rot90(ref, k)
        out += [ncc(u, r), ncc(u, r[:, ::-1])]
    return max(out)


def texture(dl, m):
    """Internal variation of the lightness change inside the range: std / |mean| (eroded range)."""
    e = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    e = e if e.sum() > 20 else m
    v = dl[e]
    return float(v.std() / (abs(v.mean()) + 1e-6))


def coverage(ch, m, thr=1.0):
    """Share of the range where the low-pass change is noticeable (|dL| or |db| >= thr)."""
    return float(((np.abs(ch[..., 0]) >= thr) | (np.abs(ch[..., 2]) >= thr))[m].mean())


def q(x, ps=(0, 5, 50, 95, 100)):
    return [round(float(v), 4) for v in np.percentile(x, ps)]


# --------------------------------------------------------------------------- figures
def zoom(a, f):
    return cv2.resize(a, None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST)


def label(img, text, h=18):
    bar = np.full((h, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (3, h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return np.concatenate([bar, img], 0)


def outline(img, mask):
    out = np.ascontiguousarray(img.copy())
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cs, -1, (255, 0, 255), 1)
    return out


def window(mask, size):
    ys, xs = np.nonzero(mask)
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    H, W = mask.shape
    y0, x0 = int(np.clip(cy - size // 2, 0, H - size)), int(np.clip(cx - size // 2, 0, W - size))
    return slice(y0, y0 + size), slice(x0, x0 + size)


def write(path, rgb):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.ascontiguousarray(rgb[..., ::-1]))


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stain_gen.yaml")
    ap.add_argument("--run", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ec = cfg["eval"]
    run = ROOT / (args.run or cfg["train"]["out_dir"])
    out_dir = ROOT / ec["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    common = load_config()
    files = [ROOT / ln for lst in ec["backgrounds"] for ln in (ROOT / lst).read_text(encoding="utf-8").splitlines()
             if ln.strip()]
    check_test_access(files, allow_test=False)
    sig = cfg["source"]["lowpass_sigma"]
    crop = cfg["crop_px"]
    gen, ck = load_stain_gen(run / "last.pt")
    stain = extract_stain(cfg, common)
    pairs = StainPairs(cfg, bg_lists=ec["backgrounds"], common=common, stain=stain)
    rngk = lambda *k: np.random.default_rng([cfg["seed"] + ec["seed_offset"], *k])
    names = [Path(x).stem for x in ec["backgrounds"]]
    t0 = time.time()

    # ---- original stain pattern (real stained crop vs its clean estimate)
    sup0 = stain["support"]
    dl0 = lowpass_change(stain["clean"], stain["crop"], sig)[..., 0]
    P = ec["pattern_size_px"]
    pat0 = pattern(dl0, sup0, P)
    tex0 = texture(dl0, sup0)

    # ---- 1 quantitative (+ samples reused for the visual and detector parts)
    rows, keep = [], []
    for i in range(ec["n_pairs"]):
        bg, mask, tgt, meta = pairs.full_pair(rngk(0, i))
        g, used = generate_full(gen, bg, mask, crop)
        m = mask
        e = lambda a: float(np.abs(a.astype(np.int16) - tgt.astype(np.int16))[m].mean())
        cg, ct = lowpass_change(bg, g, sig), lowpass_change(bg, tgt, sig)
        changed = (np.abs(tgt.astype(int) - bg.astype(int)).sum(-1) > 0) & m
        rows.append(dict(i=i, background=names[meta["bg"][0]], range_kind=meta["mask"]["kind"],
                         range_area=int(m.sum()), range_cut_by_crop=int(m.sum() - used.sum()),
                         l1_generated=round(e(g), 3), l1_unchanged=round(e(bg), 3),
                         outside_unchanged=bool(np.array_equal(g[~m], bg[~m])),
                         dL_target=round(float(ct[..., 0][m].mean()), 3), dL_generated=round(float(cg[..., 0][m].mean()), 3),
                         db_target=round(float(ct[..., 2][m].mean()), 3), db_generated=round(float(cg[..., 2][m].mean()), 3),
                         texture_target=round(texture(ct[..., 0], m), 3), texture_generated=round(texture(cg[..., 0], m), 3),
                         coverage_target=round(coverage(ct, m), 3), coverage_generated=round(coverage(cg, m), 3),
                         pin_ncc_generated=round(hp_ncc(bg, g, m, sig), 4),
                         pin_ncc_target=round(hp_ncc(bg, tgt, changed if changed.sum() > 10 else m, sig), 4),
                         sim_original_generated=round(best_dihedral_ncc(pattern(cg[..., 0], m, P), pat0), 4),
                         sim_original_target=round(best_dihedral_ncc(pattern(ct[..., 0], m, P), pat0), 4)))
        if i < max(ec["n_visual"], ec["n_detector"]):
            keep.append((bg, mask, tgt, g))
    with open(out_dir / "pairs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    col = lambda k, rs=rows: np.array([r[k] for r in rs], float)

    def quant(rs):
        return dict(n=len(rs), l1_generated_mean=round(col("l1_generated", rs).mean(), 3),
                    l1_unchanged_mean=round(col("l1_unchanged", rs).mean(), 3),
                    l1_generated_q=q(col("l1_generated", rs)),
                    dL_target_mean=round(col("dL_target", rs).mean(), 3), dL_generated_mean=round(col("dL_generated", rs).mean(), 3),
                    db_target_mean=round(col("db_target", rs).mean(), 3), db_generated_mean=round(col("db_generated", rs).mean(), 3),
                    texture_target_median=round(float(np.median(col("texture_target", rs))), 3),
                    texture_generated_median=round(float(np.median(col("texture_generated", rs))), 3),
                    coverage_target_median=round(float(np.median(col("coverage_target", rs))), 3),
                    coverage_generated_median=round(float(np.median(col("coverage_generated", rs))), 3),
                    pin_ncc_generated_q=q(col("pin_ncc_generated", rs)), pin_ncc_target_q=q(col("pin_ncc_target", rs)),
                    outside_unchanged=f"{sum(r['outside_unchanged'] for r in rs)}/{len(rs)}",
                    range_cut_by_crop=int(sum(r["range_cut_by_crop"] > 0 for r in rs)))
    Q = dict(all=quant(rows), **{f"background={n}": quant([r for r in rows if r["background"] == n]) for n in names},
             **{f"range={k}": quant([r for r in rows if r["range_kind"] == k]) for k in cfg["mask_shapes"]["probs"]})

    # ---- 2 diversity
    div_rows = []
    for c in range(ec["n_diversity_cases"]):
        rng = rngk(1, c)
        bg, _ = pairs.background(rng)
        H, W = bg.shape[:2]
        cx, cy = int(rng.integers(96, W - 96)), int(rng.integers(96, H - 96))
        # same background + same range, repeated runs
        f0, _ = augment_fields(stain["fields"], cfg["augment"], rng)
        fh, fw = f0["w"].shape
        _, m0, _, _ = pairs.full_pair(rng, bg=bg, fields=f0, xy=(cx - fw // 2, cy - fh // 2))
        runs = [generate_full(gen, bg, m0, crop)[0] for _ in range(ec["n_seeds"])]
        rep = max(int(np.abs(a.astype(int) - runs[0].astype(int)).max()) for a in runs[1:])
        # same background + centre, different range shapes
        pg, pt, sg, st, tg, tt = [], [], [], [], [], []
        for s in range(ec["n_shapes"]):
            fs, _ = augment_fields(stain["fields"], cfg["augment"], rng)
            fh, fw = fs["w"].shape
            _, ms, ts, _ = pairs.full_pair(rng, bg=bg, fields=fs, xy=(cx - fw // 2, cy - fh // 2))
            gs = generate_full(gen, bg, ms, crop)[0]
            dg, dt = lowpass_change(bg, gs, sig)[..., 0], lowpass_change(bg, ts, sig)[..., 0]
            pg.append(pattern(dg, ms, P))
            pt.append(pattern(dt, ms, P))
            blob = pattern(cv2.GaussianBlur(ms.astype(np.float32), (0, 0), 2.0) * -1.0, ms, P)
            sg.append(best_dihedral_ncc(pg[-1], pat0))
            st.append(best_dihedral_ncc(pt[-1], pat0))
            tg.append(best_dihedral_ncc(blob, pat0))
        pair_g = [ncc(a, b) for a, b in combinations(pg, 2)]
        pair_t = [ncc(a, b) for a, b in combinations(pt, 2)]
        div_rows.append(dict(case=c, repeated_runs_max_abs_diff=rep, shapes_pairwise_ncc_generated=round(float(np.mean(pair_g)), 4),
                             shapes_pairwise_ncc_direct=round(float(np.mean(pair_t)), 4),
                             sim_original_generated=round(float(np.mean(sg)), 4), sim_original_direct=round(float(np.mean(st)), 4),
                             sim_original_plain_blob=round(float(np.mean(tg)), 4)))
    with open(out_dir / "diversity.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(div_rows[0]))
        w.writeheader()
        w.writerows(div_rows)
    dc = lambda k: np.array([r[k] for r in div_rows], float)
    D = dict(cases=len(div_rows), runs_per_case=ec["n_seeds"], shapes_per_case=ec["n_shapes"],
             repeated_runs_max_abs_diff=int(dc("repeated_runs_max_abs_diff").max()),
             shapes_pairwise_ncc_generated_mean=round(dc("shapes_pairwise_ncc_generated").mean(), 4),
             shapes_pairwise_ncc_direct_mean=round(dc("shapes_pairwise_ncc_direct").mean(), 4),
             sim_original_generated_mean=round(dc("sim_original_generated").mean(), 4),
             sim_original_direct_mean=round(dc("sim_original_direct").mean(), 4),
             sim_original_plain_blob_mean=round(dc("sim_original_plain_blob").mean(), 4),
             original_texture=round(tex0, 3))

    # ---- 3 visual
    z = ec["zoom"]
    orig = label(zoom(outline(stain["crop"][8:72, 8:72], sup0[8:72, 8:72]), z), "original stain (real)")
    blocks = []
    for k, (bg, mask, tgt, g) in enumerate(keep[:ec["n_visual"]]):
        sl = window(mask, 64)
        diff = np.clip(np.abs(g.astype(int) - bg.astype(int)) * 4, 0, 255).astype(np.uint8)
        r = rows[k]
        tiles = [label(zoom(bg[sl], z), f"{k} original ({r['background']})"),
                 label(zoom(outline(bg[sl], mask[sl]), z), f"range ({r['range_kind']})"),
                 label(zoom(g[sl], z), f"generated L1 {r['l1_generated']}"),
                 label(zoom(tgt[sl], z), "direct transfer"), orig,
                 label(zoom(diff[sl], z), "|generated - original| x4")]
        blocks.append(np.pad(np.concatenate(tiles, 1), ((0, 6), (0, 0), (0, 0)), constant_values=255))
    for p in range(0, len(blocks), 8):
        write(VIZ / f"visual_{p // 8 + 1:02d}.png", np.concatenate(blocks[p:p + 8], 0))

    # ---- 4 detector (observation only)
    det, dck = load_checkpoint(ROOT / ec["detector_run"] / "last.pt")
    in_cfg = dck["experiment"].get("input")
    ev = load_config("configs/eval.yaml")
    det_rows = []
    for k, (bg, mask, tgt, g) in enumerate(keep[:ec["n_detector"]]):
        rec = dict(i=k, background=rows[k]["background"], range_area=rows[k]["range_area"])
        for name, im in (("clean", bg), ("direct", tgt), ("generated", g)):
            s = image_scores(predict(det, to_model_input(im, in_cfg)), ev["prob_threshold"])
            rec[f"{name}_ng"] = s["max_cc_area"] >= ev["ng_area_px"]
            rec[f"{name}_max_area"] = s["max_cc_area"]
        det_rows.append(rec)
    with open(out_dir / "detector.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(det_rows[0]))
        w.writeheader()
        w.writerows(det_rows)
    DT = {n: dict(ng=int(sum(r[f"{n}_ng"] for r in det_rows)), n=len(det_rows),
                  images_with_region=int(sum(r[f"{n}_max_area"] > 0 for r in det_rows)),
                  max_area_q=q([r[f"{n}_max_area"] for r in det_rows]))
          for n in ("clean", "direct", "generated")}

    S = dict(run=str(run.relative_to(ROOT)), step=ck.get("step"), git_commit=ck.get("git_commit"),
             date=time.strftime("%Y-%m-%d"), stain=stain["diag"], quantitative=Q, diversity=D,
             detector=dict(run=ec["detector_run"], rule=f"largest region of prob >= {ev['prob_threshold']} >= {ev['ng_area_px']} px",
                           **DT), seconds=round(time.time() - t0, 1))
    (out_dir / "summary.json").write_text(json.dumps(S, indent=1, ensure_ascii=False), encoding="utf-8")
    write_report(S, cfg, run)
    print(json.dumps(dict(quantitative=Q["all"], diversity=D, detector=DT), indent=1, ensure_ascii=True))


def write_report(S, cfg, run):
    tr = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    Q, D, DT, st = S["quantitative"], S["diversity"], S["detector"], S["stain"]
    a = cfg["augment"]
    L = [f"# 污漬生成模型報告（{S['date']}）", "",
         "與異物偵測模型**完全分開**：生成的圖不加入偵測模型的任何訓練、驗證或測試 split。", "",
         "## 方法", "",
         "### 成對資料（剪貼擴增）", "",
         f"- **污漬來源**：產線誤判圖 `{cfg['source']['image']}` 中、產線確認為污漬的區域（只有這一塊）。"
         f"工作尺度中心 {tuple(st['centre_work'])}，支撐面積 {st['support_area_px']} px，等效直徑 {st['equivalent_diameter_px']:.1f} px。",
         f"- **無污漬時的樣子**：{st['n_refs']} 張 kits7_arm2 訓練背景在同位置，以相位相關＋局部 NCC 對齊，"
         f"取最好的 {cfg['source']['top_k']} 張（NCC {st['ncc_top'][0]:.2f}–{st['ncc_top'][1]:.2f}）的中位數，"
         "再以污漬外環帶對齊亮度與色彩。",
         f"- **污漬造成的變化**（支撐區域平均）：亮度 {st['centre_change']['dL']:+.1f} L、"
         f"色彩 b {st['centre_change']['db']:+.1f}、pin 對比 × {st['centre_change']['k']:.2f}。"
         "也就是一層較暗、偏黃的半透明膜，底下 pin 對比減弱但仍可見。",
         "- **仍是剪貼方式，只是避免錯位**：直接貼像素會把來源圖的 pin 一起貼過去，與目標背景的 pin 錯位。"
         "所以只轉移「污漬造成的變化」：低頻（σ 2，濾掉 4 px 的 pin 週期）的亮度比例、色彩位移，以及 pin 對比倍數；"
         "pin 本身一律來自目標背景。",
         f"- **擴增**（`configs/stain_gen.yaml`）：旋轉 0–360°、縮放 {a['scale'][0]}–{a['scale'][1]}、兩軸翻轉、"
         f"彈性變形（{a['elastic']['prob']:.0%} 機率，位移 {a['elastic']['alpha_px'][0]}–{a['elastic']['alpha_px'][1]} px）、"
         f"濃淡 {a['strength'][0]}–{a['strength'][1]}、色調 ±{a['hue_deg'][1]}°、彩度 {a['chroma'][0]}–{a['chroma'][1]}。",
         "- **背景**：偵測模型的 9 個訓練背景來源（光源1、pass_extra、七種新光源），等權重、隨機位置。"
         "production_fp 那張本身有這塊污漬，所以排除。",
         "- **範圍形狀**（使用者畫的範圍不一定和污漬同形）：與污漬相同 30%、膨脹 1–6 px 35%、膨脹 2–8 px 加不規則邊界 35%。",
         "- 每組資料：輸入＝正常圖＋範圍 mask，目標＝貼上污漬後的圖（範圍外與輸入完全相同），以範圍為中心裁 256×256。", "",
         "### 生成模型", "",
         "- smp UNet（resnet34，ImageNet 預訓練），輸入 4 通道（RGB＋範圍 mask），輸出 RGB。",
         "- 輸出＝輸入＋殘差（tanh），只在範圍內；範圍外直接沿用原圖。用殘差是為了讓 pin 細節預設保留，模型只需學「要改多少」。",
         f"- 損失：範圍內 L1（權重 {cfg['loss']['l1_weight']}）＋ 範圍邊界 {cfg['loss']['edge_band_px']} px 帶內影像梯度差的 L1"
         f"（權重 {cfg['loss']['edge_weight']}）。",
         "  - 選梯度差而不選 TV 平滑：TV 會把 pin 一起抹平；梯度差只懲罰「和目標不同的邊」，也就是接縫，不懲罰 pin 本身的邊。",
         f"- 訓練：{tr['steps']:,} 步 × batch {tr['batch_size']}，bf16，{tr['wall_s'] / 60:.0f} 分鐘"
         f"（{tr['sec_per_step']:.3f} s/步），每組資料只用一次。commit `{(tr.get('git_commit') or '')[:7]}`，git_dirty {tr.get('git_dirty')}。",
         "", "## 評估（定義在訓練前寫入 `configs/stain_gen.yaml`）", "",
         "背景只用 val_bg 與 val_bg_extra（生成模型訓練時沒有用過），不使用 test.txt 的任何影像。", "",
         "### 1. 定量", "",
         "| 範圍 | 組數 | L1 生成 vs 直接轉移 | L1 原圖 vs 直接轉移（不做任何事） | 範圍外不變 | pin 高頻 NCC 生成（中位數） | pin 高頻 NCC 直接轉移（中位數） |",
         "|---|---|---|---|---|---|---|"]
    for k, v in Q.items():
        L.append(f"| {k} | {v['n']} | {v['l1_generated_mean']:.2f} | {v['l1_unchanged_mean']:.2f} | {v['outside_unchanged']} | "
                 f"{v['pin_ncc_generated_q'][2]:.3f} | {v['pin_ncc_target_q'][2]:.3f} |")
    A = Q["all"]
    L += ["", "- L1 單位為 0–255 的 RGB，只算範圍內的像素。",
          "- 「pin 高頻 NCC」是生成圖與原圖在範圍內高頻亮度的相關，接近 1 表示 pin 位置沒動（對比可以變弱）。"
          f"生成：最低 {A['pin_ncc_generated_q'][0]:.3f}、5% 分位 {A['pin_ncc_generated_q'][1]:.3f}。",
          f"- 範圍內平均變化：亮度 直接轉移 {A['dL_target_mean']:+.2f} L、生成 {A['dL_generated_mean']:+.2f} L；"
          f"色彩 b 直接轉移 {A['db_target_mean']:+.2f}、生成 {A['db_generated_mean']:+.2f}。",
          f"- 範圍內變化的「內部起伏」（亮度變化的標準差 ÷ |平均|，中位數）：直接轉移 {A['texture_target_median']:.2f}、"
          f"生成 {A['texture_generated_median']:.2f}、原始污漬 {D['original_texture']:.2f}。",
          f"- 範圍被 256 裁切截斷的組數：{A['range_cut_by_crop']}。", "",
          "範圍內實際變色的比例（低通後 |ΔL| 或 |Δb| ≥ 1 的像素佔範圍的比例，中位數）：", "",
          "| 範圍 | 直接轉移 | 生成 |", "|---|---|---|",
          *[f"| {k} | {v['coverage_target_median']:.2f} | {v['coverage_generated_median']:.2f} |"
            for k, v in Q.items() if k.startswith("range=") or k == "all"], "",
          "### 2. 多樣性", "",
          f"每個案例：同一背景、同一中心。共 {D['cases']} 個案例。", "",
          "| 項目 | 生成模型 | 直接轉移（基準） |", "|---|---|---|",
          f"| 同一背景、同一範圍，重複 {D['runs_per_case']} 次的最大像素差 | **{D['repeated_runs_max_abs_diff']}** | — |",
          f"| 不同範圍形狀（每案例 {D['shapes_per_case']} 種）的變化圖兩兩相關（越高越相似） | {D['shapes_pairwise_ncc_generated_mean']:.3f} | {D['shapes_pairwise_ncc_direct_mean']:.3f} |",
          f"| 與原始污漬變化圖的相關（8 種旋轉翻轉取最大） | {D['sim_original_generated_mean']:.3f} | {D['sim_original_direct_mean']:.3f} |",
          "", f"- 參考：一塊沒有內部紋理的平滑色塊（範圍模糊後）與原始污漬的相關為 {D['sim_original_plain_blob_mean']:.3f}。"
          "變化圖縮到範圍外框的 32×32 後比較，所以只要都是「中間暗、邊緣淡」的一塊，相關就會偏高。",
          "- **同一輸入的結果完全相同**：模型沒有隨機輸入（4 通道：RGB＋範圍），同一張圖、同一範圍每次輸出一樣，"
          "上表「重複」一項的差異為 0 即是這個原因。多樣性只來自範圍形狀與背景。"
          "若要同一範圍生成不同結果，需改用擴散模型等具隨機性的生成方法。", ""]
    L += interpret(Q, D)
    L += ["", "### 3. 目視", "",
          "`outputs/viz/stain_gen_eval/visual_01.png`～`visual_04.png`：32 組，每組依序為原圖、畫的範圍、生成結果、直接轉移結果、"
          "原始污漬（真實），以及 |生成 − 原圖| × 4。都是 64×64 工作尺度像素放大 4 倍。", "",
          "### 4. 異物偵測模型的反應（只觀察，不下結論）", "",
          f"`{DT['run']}` last.pt，判定規則 {DT['rule']}；共 {DT['clean']['n']} 張完整工作尺度影像。", "",
          "| 影像 | 判 NG | 有任何區域的圖 | 最大區域面積（最小 / 中位數 / 最大） |", "|---|---|---|---|"]
    for n, lbl in (("clean", "原圖"), ("direct", "直接轉移"), ("generated", "生成")):
        v = DT[n]
        L.append(f"| {lbl} | {v['ng']}/{v['n']} | {v['images_with_region']} | {v['max_area_q'][0]:.0f} / {v['max_area_q'][2]:.0f} / {v['max_area_q'][4]:.0f} |")
    L += ["", "- exp_C4_color 訓練時用過這塊污漬的原圖（2%），所以它對這類污漬的反應不能代表對未見過的污漬。",
          "- 這裡的圖都是驗證背景，只作觀察，不用於任何偵測模型的調整或結論。", "",
          "## 限制", "",
          "- **只有一塊真實污漬**。所有訓練資料都是這一塊經過旋轉、縮放、變形、濃淡與色調變化而來，生成的污漬本質上是它的變形版本。",
          "- **生成多樣性受限於訓練資料**：模型是確定性的，同一輸入結果完全相同；不同範圍得到的也是同一種污漬。"
          "若要生成不同的污漬（其他顏色、形狀、透明度），需要更多真實污漬樣本。若要同一範圍生成不同結果，需改用擴散模型等具隨機性的方法。",
          "- **偏黃光源上污漬偏黃**：色彩位移是直接相加，在 kits14_arm3、kits7_arm4 這類偏黃的背景上，污漬看起來比原圖更黃。這次不修。",
          "- 變化是以 σ 2 低通量測，污漬邊緣比真實的略柔和。",
          "- 「無污漬時的樣子」用的是其他 socket（kits7_arm2）同位置的中位數；那張誤判圖的光源最接近 kits7_arm2 但未確認，且更亮。",
          "- 生成在 640×640 工作尺度進行，不是原圖解析度。",
          "- 評估的「直接轉移結果」本身也是估計，不是真實污漬照片；L1 比較的是生成模型與這個剪貼方法的一致程度。", ""]
    REPORT.write_text("\n".join(L), encoding="utf-8")


def interpret(Q, D):
    A = Q["all"]
    gain = 1 - A["l1_generated_mean"] / max(A["l1_unchanged_mean"], 1e-6)
    out = ["### 解讀", "",
           f"- 生成結果比「不做任何事」更接近直接轉移結果：範圍內 L1 降低 {gain:.0%}"
           f"（{A['l1_unchanged_mean']:.2f} → {A['l1_generated_mean']:.2f}）。"]
    if A["texture_generated_median"] < 0.8 * A["texture_target_median"]:
        out.append("- 生成的污漬內部起伏比直接轉移**平滑**：模型用 L1 學到的是各種擴增的平均樣子，而不是某一次具體的變形。")
    else:
        out.append("- 生成的污漬內部起伏與直接轉移相近。")
    if D["sim_original_generated_mean"] >= D["sim_original_plain_blob_mean"] + 0.05:
        out.append("- 生成結果與原始污漬的相似度高於平滑色塊，保留了一部分原始污漬的內部樣子。")
    else:
        out.append("- 生成結果與原始污漬的相似度**沒有高於平滑色塊**：內部接近一塊均勻的暗黃膜，"
                   "並沒有重現原始污漬的內部細節。")
    ex, ir = Q.get("range=exact", A), Q.get("range=irregular", A)
    out.append(f"- **污漬不一定填滿畫的範圍**：範圍內實際變色的比例，範圍與污漬同形時生成 {ex['coverage_generated_median']:.2f}"
               f"（直接轉移 {ex['coverage_target_median']:.2f}），不規則範圍時生成 {ir['coverage_generated_median']:.2f}"
               f"（直接轉移 {ir['coverage_target_median']:.2f}）。訓練時膨脹或不規則的範圍本來就比污漬大，"
               "所以模型學到的是「在範圍內放一塊偏圓的污漬、邊緣留一點空」；範圍的細長突出部分通常不會被填滿。")
    out.append("- 誠實結論：生成的都是**同一種污漬**（同樣偏暗、偏黃、半透明的膜），大小與位置跟著畫的範圍、亮度與色彩跟著背景調整；"
               "它不會產生另一種外觀的污漬，也不會精確照著任意畫的輪廓。")
    return out


if __name__ == "__main__":
    main()
