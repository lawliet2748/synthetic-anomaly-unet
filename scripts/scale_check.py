"""Check that light1 resized to working scale matches light2 in geometry and pin texture.

Outputs to outputs/viz/scale_check/:
  texture_<region>.png   same-position crops (light1 | light2), nearest-neighbour enlarged
  full_side_by_side.png  whole images side by side
  geometry_landmarks.png landmarks drawn on median light1 / light2 images
  geometry_overlay.png   light1 / light2 blended
  geometry.csv           per-landmark median positions, spread and differences

Only reads light2 for display and landmark comparison; nothing here is used as a
training/tuning parameter. light1 images are the earliest by timestamp (far from the
latest-50 test candidates).
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocess import ROOT, load_and_preprocess, load_config  # noqa: E402

TS = re.compile(r"(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})")

# Approximate landmark positions as fractions of (width, height); refined by search.
HOLES = {
    "hole_top_L": (0.27, 0.03),
    "hole_top_R": (0.725, 0.03),
    "hole_bot_L": (0.27, 0.965),
    "hole_bot_R": (0.725, 0.965),
    "hole_left": (0.03, 0.50),
    "hole_right": (0.965, 0.50),
}
CORNERS = ["corner_TL", "corner_TR", "corner_BR", "corner_BL"]

# Texture crop centres as fractions of (width, height).
REGIONS = {
    "pins_top_left": (0.20, 0.20),
    "pins_center_dense": (0.50, 0.50),
    "frame_top_hole": (0.27, 0.05),
    "engraving_top_left": (0.10, 0.03),
    "pins_right_rows": (0.90, 0.55),
}


def sorted_by_ts(folder):
    files = sorted(Path(folder).glob("*.jpg"), key=lambda p: TS.search(p.name).group(1))
    return files


def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)


def find_hole(g, frac, search, r_range):
    """Best dark-disk match near an expected position. Returns (x, y, score)."""
    h, w = g.shape
    cx, cy = frac[0] * w, frac[1] * h
    x0, x1 = int(max(0, cx - search)), int(min(w, cx + search))
    y0, y1 = int(max(0, cy - search)), int(min(h, cy + search))
    roi = cv2.GaussianBlur(g[y0:y1, x0:x1], (0, 0), 1.0)
    best = (np.nan, np.nan, -1.0)
    for r in r_range:
        k = 2 * r + 5
        tpl = np.full((k, k), 1.0, np.float32)
        cv2.circle(tpl, (k // 2, k // 2), r, 0.0, -1)
        if roi.shape[0] < k or roi.shape[1] < k:
            continue
        res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        if mx > best[2]:
            best = (x0 + loc[0] + k // 2, y0 + loc[1] + k // 2, mx)
    # sub-pixel refinement: dark-weighted centroid in a small window
    if not np.isnan(best[0]):
        bx, by = int(best[0]), int(best[1])
        rr = max(r_range)
        win = g[max(0, by - rr):by + rr + 1, max(0, bx - rr):bx + rr + 1]
        wgt = np.clip(np.percentile(win, 60) - win, 0, None)
        if wgt.sum() > 0:
            ys, xs = np.mgrid[0:win.shape[0], 0:win.shape[1]]
            best = (max(0, bx - rr) + (xs * wgt).sum() / wgt.sum(),
                    max(0, by - rr) + (ys * wgt).sum() / wgt.sum(), best[2])
    return best


def edge_line(g, side, depth, span=(0.12, 0.88)):
    """Fit the socket's outer edge on one side: strongest gradient per scanline within
    `depth` px of the image border. Returns line as (a, b) with coord = a*t + b, where t is
    the along-edge coordinate, plus the residual spread."""
    h, w = g.shape
    gs = cv2.GaussianBlur(g, (0, 0), 1.0)
    ts, cs = [], []
    n = w if side in ("top", "bottom") else h
    for t in range(int(span[0] * n), int(span[1] * n)):
        if side == "top":
            prof = gs[:depth, t]
        elif side == "bottom":
            prof = gs[h - depth:, t][::-1]
        elif side == "left":
            prof = gs[t, :depth]
        else:
            prof = gs[t, w - depth:][::-1]
        d = np.abs(np.diff(prof))
        i = int(np.argmax(d))
        c = i + 0.5
        if side == "bottom":
            c = h - 1 - c
        elif side == "right":
            c = w - 1 - c
        ts.append(t)
        cs.append(c)
    ts, cs = np.array(ts, float), np.array(cs, float)
    # robust fit: median-filtered, then least squares on inliers
    med = np.median(cs)
    keep = np.abs(cs - med) < 3
    if keep.sum() < 10:
        return None, np.inf
    a, b = np.polyfit(ts[keep], cs[keep], 1)
    resid = np.std(cs[keep] - (a * ts[keep] + b))
    return (a, b), resid


def corners(g, depth):
    lines = {s: edge_line(g, s, depth)[0] for s in ("top", "bottom", "left", "right")}
    out = {}
    pairs = {"corner_TL": ("top", "left"), "corner_TR": ("top", "right"),
             "corner_BR": ("bottom", "right"), "corner_BL": ("bottom", "left")}
    for name, (hs, vs) in pairs.items():
        lh, lv = lines[hs], lines[vs]
        if lh is None or lv is None:
            out[name] = (np.nan, np.nan)
            continue
        # horizontal: y = a1*x + b1 ; vertical: x = a2*y + b2
        a1, b1 = lh
        a2, b2 = lv
        y = (a1 * b2 + b1) / (1 - a1 * a2)
        x = a2 * y + b2
        out[name] = (x, y)
    return out, lines


def landmarks(img, gcfg):
    g = gray(img)
    pts = {}
    for name, frac in HOLES.items():
        x, y, s = find_hole(g, frac, gcfg["search"], range(gcfg["r_min"], gcfg["r_max"] + 1))
        ok = s >= gcfg["min_score"]
        pts[name] = (x if ok else np.nan, y if ok else np.nan, s)
    cs, _ = corners(g, gcfg["edge_depth"])
    for name, (x, y) in cs.items():
        pts[name] = (x, y, 1.0)
    return pts


def enlarge(img, k):
    return cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(out, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def save(path, rgb):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    buf.tofile(str(path))


def draw_pts(img, pts, color, k=2):
    out = enlarge(img, k)
    for name, (x, y, *_) in pts.items():
        if np.isnan(x):
            cv2.putText(out, f"{name}: FAIL", (10, 30 + 18 * list(pts).index(name)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1, cv2.LINE_AA)
            continue
        p = (int(round(x * k)), int(round(y * k)))
        cv2.drawMarker(out, p, color, cv2.MARKER_CROSS, 24, 2)
        cv2.circle(out, p, 14, color, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/common.yaml")
    ap.add_argument("--n-light1", type=int, default=20)
    ap.add_argument("--tol", type=float, default=5.0)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out_dir = ROOT / cfg["paths"]["viz"] / "scale_check"
    gcfg = dict(search=40, r_min=3, r_max=10, min_score=0.3, edge_depth=30)

    l1_files = sorted_by_ts(ROOT / cfg["paths"]["light1_clean"])[: args.n_light1]
    l2_files = sorted_by_ts(ROOT / cfg["paths"]["light2_defect"])
    l1 = [load_and_preprocess(p, cfg, source="light1_clean") for p in l1_files]
    l2 = [load_and_preprocess(p, cfg, source="light2_defect") for p in l2_files]
    print(f"light1: {len(l1)} imgs -> {l1[0].shape}; light2: {len(l2)} imgs -> {l2[0].shape}")

    # ---------------- geometry ----------------
    names = list(HOLES) + CORNERS
    P1 = np.array([[landmarks(im, gcfg)[n][:2] for n in names] for im in l1])  # (N, L, 2)
    P2 = np.array([[landmarks(im, gcfg)[n][:2] for n in names] for im in l2])
    fail1 = np.isnan(P1[..., 0]).sum(0)
    fail2 = np.isnan(P2[..., 0]).sum(0)
    m1 = np.nanmedian(P1, 0)
    m2 = np.nanmedian(P2, 0)
    s1 = np.nanstd(P1, 0)
    s2 = np.nanstd(P2, 0)
    diff = m2 - m1
    dist = np.hypot(diff[:, 0], diff[:, 1])

    rows = []
    print(f"\n{'landmark':<12} {'light1 (x,y)':>18} {'sd1':>11} {'light2 (x,y)':>18} {'sd2':>11}"
          f" {'dx':>6} {'dy':>6} {'dist':>6} fail1 fail2")
    for i, n in enumerate(names):
        print(f"{n:<12} ({m1[i,0]:7.1f},{m1[i,1]:7.1f}) ({s1[i,0]:4.1f},{s1[i,1]:4.1f})"
              f" ({m2[i,0]:7.1f},{m2[i,1]:7.1f}) ({s2[i,0]:4.1f},{s2[i,1]:4.1f})"
              f" {diff[i,0]:6.1f} {diff[i,1]:6.1f} {dist[i]:6.1f} {fail1[i]:5d} {fail2[i]:5d}")
        rows.append(dict(landmark=n, l1_x=m1[i, 0], l1_y=m1[i, 1], l1_sdx=s1[i, 0], l1_sdy=s1[i, 1],
                         l2_x=m2[i, 0], l2_y=m2[i, 1], l2_sdx=s2[i, 0], l2_sdy=s2[i, 1],
                         dx=diff[i, 0], dy=diff[i, 1], dist=dist[i],
                         l1_fail=int(fail1[i]), l2_fail=int(fail2[i])))

    # per-axis affine fit light1 -> light2 on valid landmarks
    v = ~np.isnan(m1[:, 0]) & ~np.isnan(m2[:, 0])
    sx, ox = np.polyfit(m1[v, 0], m2[v, 0], 1)
    sy, oy = np.polyfit(m1[v, 1], m2[v, 1], 1)
    rx = m2[v, 0] - (sx * m1[v, 0] + ox)
    ry = m2[v, 1] - (sy * m1[v, 1] + oy)
    print(f"\nfit light2 = s*light1 + o :  x: s={sx:.4f} o={ox:+.2f}  (resid rms {np.sqrt((rx**2).mean()):.2f})"
          f"   y: s={sy:.4f} o={oy:+.2f}  (resid rms {np.sqrt((ry**2).mean()):.2f})")

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "geometry.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
        f.write(f"# fit x: s={sx:.5f} o={ox:.3f}; y: s={sy:.5f} o={oy:.3f}\n")

    # visuals: first image of each set with its own landmarks, plus median positions
    med1 = {n: (*m1[i], 0) for i, n in enumerate(names)}
    med2 = {n: (*m2[i], 0) for i, n in enumerate(names)}
    a = label(draw_pts(l1[0], med1, (255, 0, 255)), "light1 -> working (median landmarks, magenta)")
    b = label(draw_pts(l2[0], med2, (0, 200, 255)), "light2 (median landmarks, cyan)")
    save(out_dir / "geometry_landmarks.png", np.hstack([a, b]))
    blend = (0.5 * l1[0].astype(np.float32) + 0.5 * l2[0].astype(np.float32)).astype(np.uint8)
    both = draw_pts(blend, med1, (255, 0, 255))
    for n, (x, y, _) in med2.items():
        if not np.isnan(x):
            cv2.drawMarker(both, (int(round(x * 2)), int(round(y * 2))), (0, 200, 255), cv2.MARKER_TILTED_CROSS, 20, 2)
    save(out_dir / "geometry_overlay.png", label(both, "50/50 blend; magenta=light1, cyan=light2"))
    # corner / hole close-ups: each landmark crop from light1 and light2 with markers
    tiles = []
    for i, n in enumerate(names):
        if np.isnan(m1[i, 0]) or np.isnan(m2[i, 0]):
            continue
        cx, cy = int(round((m1[i, 0] + m2[i, 0]) / 2)), int(round((m1[i, 1] + m2[i, 1]) / 2))
        crops = []
        for im, m, col in ((l1[0], m1[i], (255, 0, 255)), (l2[0], m2[i], (0, 200, 255))):
            pad = cv2.copyMakeBorder(im, 32, 32, 32, 32, cv2.BORDER_CONSTANT, value=(40, 40, 40))
            c = enlarge(pad[cy:cy + 64, cx:cx + 64], 5).copy()
            cv2.drawMarker(c, (int(round((m[0] - cx + 32) * 5)), int(round((m[1] - cy + 32) * 5))),
                           col, cv2.MARKER_CROSS, 30, 2)
            crops.append(c)
        tiles.append(label(np.hstack(crops), f"{n}  d={dist[i]:.1f}px"))
    if tiles:
        cols = 2
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
        save(out_dir / "geometry_closeups.png", grid)

    # ---------------- texture ----------------
    h, w = l1[0].shape[:2]
    crop, k = 64, 8
    for rname, (fx, fy) in REGIONS.items():
        cx, cy = int(fx * w), int(fy * h)
        x0 = int(np.clip(cx - crop // 2, 0, w - crop))
        y0 = int(np.clip(cy - crop // 2, 0, h - crop))
        panels = []
        for j in range(2):
            a = enlarge(l1[j][y0:y0 + crop, x0:x0 + crop], k)
            b = enlarge(l2[j][y0:y0 + crop, x0:x0 + crop], k)
            panels.append(np.hstack([label(a, f"light1 #{j} {l1_files[j].name[13:32]}"),
                                     np.full((a.shape[0], 8, 3), 255, np.uint8),
                                     label(b, f"light2 #{j}")]))
        save(out_dir / f"texture_{rname}.png",
             np.vstack([panels[0], np.full((8, panels[0].shape[1], 3), 255, np.uint8), panels[1]]))
    save(out_dir / "full_side_by_side.png",
         np.hstack([label(l1[0], "light1 -> working"), np.full((h, 8, 3), 255, np.uint8),
                    label(l2[0], "light2 original")]))

    bad = [(n, d) for n, d in zip(names, dist) if not np.isnan(d) and d > args.tol]
    failed = [n for i, n in enumerate(names) if np.isnan(dist[i])]
    print(f"\nmax dist {np.nanmax(dist):.2f}px; over {args.tol}px: {bad}; undetected: {failed}")
    print(f"outputs -> {out_dir}")
    return 1 if bad or failed else 0


if __name__ == "__main__":
    sys.exit(main())
