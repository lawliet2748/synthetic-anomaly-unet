# Design notes

Code comments refer to this file for the rules and calibrations below.

## Ground rules

1. Images in `splits/test.txt` are never used for training, asset extraction, tuning or model selection.
   Only `eval/` may read them (`scripts/infer.py: check_test_access`).
2. Clean images are split by capture timestamp; later images form the test set (no temporal leakage).
3. Every stage writes visual samples to `outputs/viz/<stage>/` for manual inspection.
4. All parameters live in `configs/*.yaml`; seeds are fixed and runs are reproducible
   (`--resume` continues the identical synthetic sample stream).

## Data (not included)

- ~300 clean images from the target lighting (≈3700×3170), 19 real defect images (18 from a second,
  over-exposed lighting at 640×640, 1 from the target lighting). Later: ~2,500 legacy-PASS images and
  7 more lighting setups (~1,800 images).
- 10 of the defect images are used as cut-out material, 9 are test only (4 novel object types,
  4 seen types at new positions, 1 target-lighting defect).
- Annotation: SAM vit_h + brush/eraser (`tools/annotate.py`). Rings and hollow objects keep their hole
  unfilled; cut-outs have alpha 0 there.

## Working scale and preprocessing

- 640×640 (non-uniform `INTER_AREA` resize); pin pitch ≈ 4 px. The same `src/preprocess.py` function is used
  by training, synthesis, inference and evaluation. Size is never hard-coded.
- Lightings differ by a small scale + ~0.5° rotation (max 8.6 px hole offset, fitted on 6 locating holes),
  far below the minimum object size, so no alignment; covered by background geometric augmentation
  (±2% per-axis scale, ±1°, ±10 px, reflect border) applied **before** pasting so masks are never warped.

## Specification

- Minimum foreign object ≈ 35–40 px diameter at working scale; may be low-contrast, translucent or hollow.
- Synthetic sizes: long side from ~22 px up to 214 px (largest real cut-out), upscaling ≤ 1.5×.

## Synthesis (`src/synth.py`)

Per sample: pick a clean background → 50% positive; negatives are half fake-paste, half plain.

1. **Fake pastes** (on the un-augmented background): 1–2 irregular patches from another clean image at the
   same location. Global phase correlation, then local NCC within ±6 px with a 0.01/px distance penalty;
   NCC < 0.6 rejected. Local Lab mean matching, no shadow, 70% get σ 0.2–0.3 blur (σ ≥ 0.5 wipes out the pin
   grid and looks like a smooth object). Must satisfy `change < 0.5 ×` the positive threshold.
2. Background geometric augmentation.
3. **Paste 1–3 objects** (p = 0.5/0.3/0.2), random flip/rotation, premultiplied-alpha Lanczos resampling,
   ≥ 30% visible, overlaps allowed. With harmonisation: relative colour transfer, soft shadow, edge feather.
4. Mask = union of geometric coverage ≥ 0.5 (translucent objects are still labelled).
5. Training augmentation: brightness ±0.15, contrast 0.5–1.5, gamma 0.4–1.6, per-channel gain 0.75–1.3,
   saturation 0.3–1.6, 30% blur σ 0.3–1.0, noise σ 1–6, JPEG 85–98 (merged into one 256-entry LUT per channel).

### Visibility metric

In working-scale Lab, object composited on the local background, without shadow/augmentation:

- `low` = mean ΔE after σ 1.5 low-pass ÷ (std of low-passed L in the surrounding ring + 3)
- `tex` = |log(high-freq energy after ÷ before)| ÷ 0.5
- `change = max(low, tex)`; `edge` = gradient on the contour band ÷ gradient in the ring
- Width = 2 × max distance transform. Width ≤ 3 px: change ≥ 0.9 or edge ≥ 1.8; width ≥ 8 px: change ≥ 0.4 or
  edge ≥ 1.2; smoothstep in log(width) between.
- Per-pixel |ΔL| is not used (sub-pixel misalignment of identical texture looks huge per pixel but is
  invisible); mean-lightness contrast is not used (a bright ring with a dark hole averages to background).

### Relative colour mode (`src/asset_color.py`)

L = local background L × brightness (log-uniform 0.5–2.0) + texture gain (1.0–1.6, ramped in from 2 px
inside the alpha edge) × the asset's own L deviation; soft-compressed near 0/100.
(a, b) = target white point + saturation (0.8–1.3) × (asset (a, b) − source white point).

## Training

smp UNet, resnet34 ImageNet encoder, normalisation inside the model (input RGB 0–1). Dice + Focal (γ 2),
AdamW 3e-4, 500 warmup + cosine, 30,000 steps × batch 16, bf16, channels_last, 8 workers, uint8 transfer
to GPU. Validation: 400 fixed synthetic images per experiment (not comparable across experiments).
The mean probability map over negatives is logged to watch for location priors.

## Fixed evaluation rules (decided before reading any test image)

- Primary NG score: largest 8-connected region of `prob ≥ 0.5`, in working-scale pixels; NG at ≥ 300 px
  (≈30% of the smallest spec object area, ~1000 px). Max probability is reported for reference only.
- Object-level: a predicted region overlapping the ground-truth mask counts as a detection.
- Official checkpoint is always `last.pt` (never chosen by test results).
- Report by lighting, and novel vs. seen object type separately.
- Legacy-PASS images flagged NG are "to be reviewed", not automatically false positives.

## Known issues

- OpenCV 5.0's `cv2.phaseCorrelate(a, b, window)` multiplies both inputs by the window in place; in
  `paste_nulls` the cached template of background A is windowed again for each retry. Impact is believed to
  be limited (fake pastes must still pass the reverse visibility check) and is left as-is to keep released
  experiments byte-reproducible; fix on the next retraining by passing copies.
