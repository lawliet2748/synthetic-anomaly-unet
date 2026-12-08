# synthetic-anomaly-unet

**Supervised foreign-object segmentation trained almost entirely on synthetic defects.**
A UNet learns to segment foreign objects (screws, washers, O-rings, debris…) inside industrial IC test sockets.
Only 19 real defect images existed, so training data is produced by pasting objects onto clean socket
images; the masks come for free from the synthesis pipeline.

[中文說明](#中文說明)

> Personal project record. The original images, annotations and trained weights belong to a production
> environment and are **not** included — this repository contains the code, configs and method only.

---

## Why not anomaly detection?

The obvious choice for "few defects, many good images" is unsupervised anomaly detection (PatchCore etc.).
This project deliberately goes the other way: **generate labelled defects and train a supervised segmenter**,
then compare against PatchCore as a baseline. On the same data the supervised model was more precise and
~30× faster (see [Results](#results)).

## Pipeline

```
clean socket image ──► fake-paste negatives ──► background geometric aug ──► paste 1–3 objects ──► photometric / noise / JPEG aug
                       (invisible patches)        (±2% scale, ±1°, ±10 px)    (colour harmonised,       │
                                                                                soft shadow, feather)    ▼
                                                                         mask = ∪ coverage ≥ 0.5   UNet (resnet34)
                                                                                                         │
                                                       NG  ◄── largest 8-connected region ≥ 300 px ◄── prob ≥ 0.5
```

Key ideas:

- **"Visible change = defect, invisible change = not a defect."** Positive pastes must pass a visibility
  test; *fake pastes* (patches cut from another clean image at the same aligned location) must **fail** the
  same test. This stops the network from learning "paste seam = defect".
- **Width-aware visibility metric** (`src/synth.py: visibility_scores`) computed in Lab:
  `change = max(low, tex)` — a low-pass ΔE term for colour/brightness blobs, and a high-frequency energy
  ratio for objects that hide or add pin texture — plus an edge-contrast term. Thresholds interpolate
  between thin (≤ 3 px) and thick (≥ 8 px) objects.
- **Relative colour transfer** (`src/asset_color.py`): real objects were shot under a different, over-exposed
  light. Instead of a fixed transfer, object lightness is re-expressed relative to the local background
  (log-uniform ×0.5–2), texture gain only inside the object, white point shifted to the target light.
- **Fake-paste alignment**: phase correlation + local NCC with a distance penalty (pin grids are periodic,
  so NCC has many near-equal peaks).
- **Shared size distribution** across all asset sources so experiments differ only in *what* is pasted.
- **Procedural shapes**: polygons, ellipses, lines, fibres, rings, hollow and translucent objects.
- **Strict test isolation**: images in `splits/test.txt` are refused by every script except `eval/`; decision
  rules (threshold, checkpoint = `last.pt`) were fixed before looking at any test image.

## Experiments

All experiments share the model, steps, schedule, seed and augmentation; only the asset sources and
harmonisation change (enforced by `load_exp_config`).

| Exp | Assets | Harmonise |
|---|---|---|
| A | COCO object cut-outs + DTD texture blobs | no |
| B | real defect cut-outs 85% + procedural 15% | yes |
| C | B 70% + A 30% | yes |
| C2 | C + extra background lighting (colour / grayscale variants) | yes |
| C3 | C2 + 7 more lighting setups as backgrounds (equal weight) | yes |
| C4 | C3 + one production false-positive (a stain) as a 2% background source | yes |

## Results

Working scale 640×640. NG = largest connected region ≥ 300 px.

**Held-out test (9 real defects incl. 4 novel object types, 50 clean images)** — all experiments 9/9 detected,
0/50 false NG. Per-object IoU of exp_C2_color: 0.88–0.98 (small ring 0.90, O-ring 0.94, resistor 0.90).

**Held-out "PASS" images from the legacy system (558)** — images flagged NG (to be reviewed manually):

| exp_A | exp_B | exp_C | exp_C2_color | exp_C2_gray |
|---|---|---|---|---|
| 15 | 82 | 56 | **0** | **0** |

Adding real backgrounds from more lighting conditions removed almost all frame-edge false positives.
Grayscale input was dropped: it produced a 728 px false region on a stain where the colour model did not.

**C3 / C4 regression (979 test images across 9 lighting setups + 3 unseen real defects)** — 0 missed,
0 false NG; real-defect region areas changed by −0.8% … +4.1% between C3 and C4.

**PatchCore baseline** (anomalib, WRN50 layer2+3, 1% coreset over 1.1M patches, threshold set on validation only):

| | UNet (C2) | PatchCore |
|---|---|---|
| 59-image test | all correct | all correct |
| 558 legacy-PASS images, NG | 0 | 2 (frame marks) |
| IoU on resistor defect | 0.90 | 0.13 |
| Speed (RTX 5070) | 8.6 ms | 285 ms |

Known limitation: on synthetic translucent objects at the minimum spec size, about one third do not
produce a ≥ 300 px region. The real test set contains no faint translucent defects, so this is not verified.

## Repository layout

```
src/        preprocess, synthesis, procedural shapes, colour transfer, model, scoring, PatchCore, stain generator
scripts/    asset building, splits, training, inference, ONNX export, previews / checks
eval/       the only code allowed to read the test split
tools/      SAM-based annotation tool (Gradio), stain generator UI
deploy/     SocketInspector: standalone ONNX / PyTorch inference with region contours
configs/    every parameter (YAML), one file per experiment
docs/       DESIGN.md — design decisions and fixed evaluation rules
```

## Usage

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python scripts/make_splits.py
python scripts/build_real_assets.py          # needs data/annotations (tools/annotate.py)
python scripts/build_external_assets.py      # COCO 2017 val + DTD in data/external/
python scripts/preview_synth.py --config configs/exp_C.yaml
python scripts/train.py --config configs/exp_C.yaml
python scripts/infer.py --run runs/exp_C --images some/*.jpg --out outputs/infer
python scripts/export_onnx.py --run runs/exp_C   # -> deploy/models/exp_C.onnx
```

Data layout expected under `data/raw/` is described in `configs/common.yaml`.

Stack: PyTorch 2.11 (bf16, channels_last), segmentation-models-pytorch, OpenCV, scikit-image, SAM (vit_h),
anomalib (baseline only), ONNX Runtime.

---

## 中文說明

用**監督式 UNet 像素分割**偵測 IC socket 內的異物（螺絲、墊圈、O-ring、碎屑等），由 mask 推導整張圖 OK/NG。
真實異物圖只有 19 張，所以訓練資料以「把異物貼到乾淨 socket 圖上」合成，mask 由合成流程自動產生。

> 個人專案紀錄。原始影像、標註與訓練好的權重屬於產線環境，**不包含**在此 repo，只公開程式碼、設定與方法。

重點：

- **看得見的變化＝異物，看不見的變化＝非異物**：正樣本必須通過可見度檢查；「假貼圖」（從另一張乾淨圖同位置對齊後切下的 patch）必須**不**通過同一個檢查，避免模型學到「貼圖接縫＝異物」。
- **依物件粗細調整的可見度指標**（Lab 空間，低通色差＋高頻紋理能量比＋邊緣對比）。
- **相對色彩轉換**：素材亮度以貼上位置的局部背景為基準隨機化，白點轉到目標光源。
- **三組實驗只差素材來源與協調化**（外部素材 A／真實素材＋程序化形狀 B／混合 C），其餘設定由程式強制相同。
- **測試集隔離**：`splits/test.txt` 只有 `eval/` 能讀；判定規則（≥ 300 px、使用 last.pt）在看測試圖之前就定好。
- 與 **PatchCore**（非監督異常檢測）比較：測試集兩者全對，但 UNet 在舊系統 PASS 圖上 0 誤判（PatchCore 2 張）、定位 IoU 0.90 對 0.13、速度 8.6 ms 對 285 ms。

結果、目錄與使用方式見上方英文段落；設計決策見 [`docs/DESIGN.md`](docs/DESIGN.md)。
