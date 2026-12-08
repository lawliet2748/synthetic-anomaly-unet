"""Time-based splits for light1, plus an overview of light2 images for manual assignment.

Writes (paths relative to project root, one per line):
  splits/train_bg.txt   light1_clean, earliest
  splits/val_bg.txt     light1_clean, the n_val_bg just before test_clean
  splits/test.txt       light1_clean latest n_test_clean + defect images with role=test
  splits/material.txt   defect images with role=material (the only ones assets may come from)
  splits/test_tags.csv, splits/material_tags.csv   light / type / category per image
Defect roles and tags come from configs/defect_assignment.yaml (decided by the user).
Also writes light2 thumbnails labelled L2-xx to outputs/viz/light2_overview/.
"""
import csv
import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocess import ROOT, load_config, read_rgb  # noqa: E402

TS = re.compile(r"(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})")


def ts(p):
    m = TS.search(p.name)
    if m is None:
        raise ValueError(f"no timestamp in {p.name}")
    return m.group(1)


def by_time(folder):
    return sorted(Path(folder).glob("*.jpg"), key=lambda p: (ts(p), p.name))


def rel(p):
    return p.resolve().relative_to(ROOT).as_posix()


def write_list(path, files):
    path.write_text("".join(f"{rel(p)}\n" for p in files), encoding="utf-8")


def span(files):
    return f"{ts(files[0])} ~ {ts(files[-1])}" if files else "-"


def label(img, text, scale=0.55):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(out, text, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def save_png(path, rgb):
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    buf.tofile(str(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/common.yaml")
    ap.add_argument("--assignment", default="configs/defect_assignment.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    sp = cfg["split"]
    split_dir = ROOT / cfg["paths"]["splits"]
    split_dir.mkdir(exist_ok=True)

    clean = by_time(ROOT / cfg["paths"]["light1_clean"])
    n_test, n_val = sp["n_test_clean"], sp["n_val_bg"]
    test_clean = clean[-n_test:]
    val_bg = clean[-n_test - n_val:-n_test]
    train_bg = clean[:-n_test - n_val]
    assert len(train_bg) + len(val_bg) + len(test_clean) == len(clean)
    assert ts(train_bg[-1]) <= ts(val_bg[0]) and ts(val_bg[-1]) <= ts(test_clean[0])

    # defect images: role / tags from the user's assignment
    assign = load_config(args.assignment)
    test_def, material, test_tags, mat_tags = [], [], [], []
    for source, light in (("light1_defect", "light1"), ("light2_defect", "light2")):
        folder = ROOT / cfg["paths"][source]
        entries = assign.get(source, {})
        on_disk = {p.name for p in folder.glob("*.jpg")}
        listed = {e["file"] for e in entries.values()}
        if on_disk != listed:
            raise SystemExit(f"{source}: assignment does not match files on disk: "
                             f"missing={sorted(on_disk - listed)} unknown={sorted(listed - on_disk)}")
        for tag, e in sorted(entries.items()):
            p = folder / e["file"]
            row = dict(path=rel(p), id=tag, light=light, category=e["category"])
            if e["role"] == "test":
                test_def.append(p)
                test_tags.append(dict(row, type=e["type"]))
            elif e["role"] == "material":
                material.append(p)
                mat_tags.append(row)
            else:
                raise SystemExit(f"{tag}: unknown role {e['role']!r}")
    assert not set(test_def) & set(material)

    write_list(split_dir / "train_bg.txt", train_bg)
    write_list(split_dir / "val_bg.txt", val_bg)
    extra, extra_tags, px_info = [], [], None
    px = sp.get("pass_extra")
    if px:
        files = by_time(ROOT / cfg["paths"][px["folder"]])
        excl = {ln.strip() for ln in (ROOT / px["exclude_list"]).read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.startswith("#")}
        test_px = [p for p in files if ts(p) >= px["test_from"]]
        period = [p for p in files if ts(p) < px["test_from"]]
        kept = [p for p in period if p.name not in excl]
        n_val = round(px["val_frac"] * len(kept))
        val_px, train_px = kept[len(kept) - n_val:], kept[:len(kept) - n_val]
        write_list(split_dir / "train_bg_extra.txt", train_px)
        write_list(split_dir / "val_bg_extra.txt", val_px)
        write_list(split_dir / "pass_extra_excluded.txt", [p for p in period if p.name in excl])
        extra = test_px
        extra_tags = [dict(path=rel(p), id="", light="pass_extra", category="none", type="test_pass_extra")
                      for p in test_px]
        px_info = (train_px, val_px, test_px, len(period) - len(kept), sum(p.name in excl for p in test_px))
    nl_tags, nl_test, nl_info = [], [], []
    nl = sp.get("new_lighting")
    if nl:
        defects = {}
        for d in nl["defects"]:
            defects.setdefault(d["folder"], {})[d["ts"]] = d
        for name in cfg["new_lighting"]["folders"].values():
            files = by_time(ROOT / "data/raw" / name)
            n_t = round(nl["test_frac"] * len(files))
            test_l, period = files[len(files) - n_t:], files[:len(files) - n_t]
            dmap = defects.get(name, {})
            found = [p for p in files if ts(p) in dmap]
            if len(found) != len(dmap):
                raise SystemExit(f"{name}: defect timestamps not found: {sorted(set(dmap) - {ts(p) for p in found})}")
            kept = [p for p in period if ts(p) not in dmap]
            n_v = round(nl["val_frac"] * len(kept))
            val_l, train_l = kept[len(kept) - n_v:], kept[:len(kept) - n_v]
            write_list(split_dir / f"train_bg_{name}.txt", train_l)
            write_list(split_dir / f"val_bg_{name}.txt", val_l)
            moved = [p for p in period if ts(p) in dmap]          # defects of the training period -> test
            for p in test_l + moved:
                d = dmap.get(ts(p))
                nl_tags.append(dict(path=rel(p), id=d["id"] if d else "", light=name,
                                    category=d["category"] if d else "none",
                                    type="lighting_defect" if d else "test_lighting"))
            nl_test += test_l + moved
            nl_info.append((name, train_l, val_l, test_l, moved, sum(ts(p) in dmap for p in test_l)))
    fp = [ROOT / f for f in sp.get("production_fp", [])]
    if fp:
        assert not {p.resolve() for p in fp} & {p.resolve() for p in test_clean + test_def + extra + nl_test}
        write_list(split_dir / "train_bg_production_fp.txt", fp)
    write_list(split_dir / "test.txt", test_clean + test_def + extra + nl_test)
    write_list(split_dir / "material.txt", material)
    clean_tags = [dict(path=rel(p), id="", light="light1", category="none", type="clean") for p in test_clean]
    fields = ["path", "id", "light", "type", "category"]
    with open(split_dir / "test_tags.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(clean_tags + test_tags + extra_tags + nl_tags)
    with open(split_dir / "material_tags.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "id", "light", "category"])
        w.writeheader()
        w.writerows(mat_tags)

    print(f"{'split':<22}{'n':>5}  time range")
    print(f"{'train_bg':<22}{len(train_bg):>5}  {span(train_bg)}")
    print(f"{'val_bg':<22}{len(val_bg):>5}  {span(val_bg)}")
    print(f"{'test: test_clean':<22}{len(test_clean):>5}  {span(test_clean)}")
    for light in ("light1", "light2"):
        for typ in ("novel_object", "seen_type"):
            ids = [t["id"] for t in test_tags if t["light"] == light and t["type"] == typ]
            if ids:
                print(f"{'test: ' + light + ' ' + typ:<22}{len(ids):>5}  {' '.join(ids)}")
    print(f"{'material':<22}{len(material):>5}  {' '.join(t['id'] for t in mat_tags)}")
    if px_info:
        train_px, val_px, test_px, n_excl, n_flag_test = px_info
        print(f"{'train_bg_extra':<22}{len(train_px):>5}  {span(train_px)}")
        print(f"{'val_bg_extra':<22}{len(val_px):>5}  {span(val_px)}")
        print(f"{'test: test_pass_extra':<22}{len(test_px):>5}  {span(test_px)}  ({n_flag_test} previously flagged, kept)")
        print(f"{'excluded (flagged)':<22}{n_excl:>5}  (training period, splits/pass_extra_excluded.txt)")
    for name, train_l, val_l, test_l, moved, n_def_test in nl_info:
        print(f"{name:<14} train {len(train_l):4d} {span(train_l)} | val {len(val_l):3d} {span(val_l)} | "
              f"test {len(test_l):3d} {span(test_l)} (+{len(moved)} defects moved from training period, "
              f"{n_def_test} defects in test period)")
    print(f"test.txt total {len(test_clean) + len(test_def) + len(extra) + len(nl_test)}")

    # light2 overview (display only, nothing computed from these images)
    l2 = by_time(ROOT / cfg["paths"]["light2_defect"])
    out_dir = ROOT / cfg["paths"]["viz"] / "light2_overview"
    out_dir.mkdir(parents=True, exist_ok=True)
    thumbs = []
    print(f"\nlight2_defect: {len(l2)} files")
    for i, p in enumerate(l2, 1):
        tag = f"L2-{i:02d}"
        print(f"  {tag}  {p.name}")
        img = read_rgb(p)
        save_png(out_dir / f"{tag}_{p.stem}.png", label(img, f"{tag}  {p.name}", 0.45))
        thumbs.append(label(cv2.resize(img, (320, 320), interpolation=cv2.INTER_AREA),
                            f"{tag} {ts(p)[11:]}", 0.5))
    cols = 6
    while len(thumbs) % cols:
        thumbs.append(np.full_like(thumbs[0], 255))
    grid = np.vstack([np.hstack(thumbs[r:r + cols]) for r in range(0, len(thumbs), cols)])
    save_png(out_dir / "_overview_grid.png", grid)
    print(f"\nthumbnails -> {out_dir}")


if __name__ == "__main__":
    main()
