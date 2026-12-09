# BRAID

Code and pretrained weights for BRAID:
- self-supervised pretraining (SSL);
- frozen feature extraction;
- linear probing on the extracted features.

## 1. Layout

| File | Contents |
|---|---|
| `braid/model.py` | `BRAIDEncoder` (APR, attention, state update), `BRAIDSSL` (feature-level and region-level heads), `load_encoder` / `load_ssl` / `save_ssl` (.pt) |
| `braid/ssl.py` | Pretraining windows, patch time masking, loss (cosine match + coding rate) |
| `prepare_input.py` | ROI time series → `bold` + `phase` `.npz` (TR 2.0 s resampling, band-pass, Hilbert phase, z-score) |
| `braid/probe.py` | Linear probe (inner subject split, C selection, refit, subject mean logit) |
| `pretrain.py` | SSL training (AdamW, cosine lr, EMA teacher, gradient clipping, resume) |
| `extract_features.py` | Frozen features of a list of windows: flatten(mean_t z_t) = 6,400 values per window |
| `linear_probe.py` | Probe over the outer folds you supply → one result row per fold |
| `configs/pretrain_final.json` | Hyperparameters of the released model |
| `checkpoint/braid_encoder.pt` | Pretrained encoder (student), weights only — used for feature extraction |
| `checkpoint/braid_ssl.pt` | Full SSL model (student + EMA teacher, with heads), weights only — to continue pretraining |
| `data/coords_cc200.npy` | CC200 atlas region centroids, scaled per axis to [-1, 1] |

The checkpoints hold tensors only (no optimiser state, arguments, paths or data).

## 2. Model

Notation follows the paper; code names are in parentheses (`braid/model.py`). At each time step t:
- E_t = x_t·w_r + b_r (`e`; `roi_w`, `roi_b`)
- f_t = [cos φ_t, sin φ_t] (`f`)
- **RAPR** G_t = (1 − 1/t) G_{t−1} + (1/t) (W_a f_t)(W_b f_t)ᵀ/√2 (`apr`; W_a, W_b = `hs_q`, `hs_k`, initialised to the identity)
- **Row-normalized RAPR** Ĝ_t = G_t / Σ_s |G_t[r,s]| (`G`)
- I_t = cos(φ_r − φ_s), with the diagonal set to 0 (`I_t`)
- A_t = 2-head attention: query W_q[E_t, z_{t−1}], key W_k NeRF(coordinate), self excluded (`A`; `W_q`, `W_k`). d_key = 8 is split over the 2 heads, i.e. d_k = 4 per head as in the paper.
- M_t = W_merge[A_t V_t ; (I_t/R) V_t], V_t = W_v[E_t, z_{t−1}] (`m`; `W_merge`, `W_v`)
- z_t = W_H(Ĝ_t (W_E ⊙ E_t + M_t)) (`z`; `W_h`, `W_e`). W_v, W_merge and W_H use spectral norm × 0.9.

Encoder output: Z̄ = mean_t z_t ∈ ℝ^{R×d}, R = 200, d = 32. The probe feature is flatten(Z̄) (6,400 values).

SSL objective (`braid/ssl.py`):
- feature-level loss: lin_k(flatten Z̄, 6,400 → 768) → projector → predictor (`lin_k`, `proj`, `pred`);
- region-level loss: Z̄ per region → projector → predictor (`proj_aux`, `pred_aux`);
- each loss = match (1 − cos(student, teacher), averaged over tokens) + coding rate (ε = 0.5); the two are summed;
- the student sees 40 % of its time hidden in 5-sample patches; the teacher (EMA) sees the whole window;
- 200 epochs (`configs/pretrain_final.json`).

## 3. Input

One `.npz` file per scan with two arrays, each (R = 200 CC200 regions, T time points):
- `bold`: regional time series resampled to TR 2.0 s (Fourier) and z-scored per region over time;
- `phase`: Hilbert instantaneous phase of the same time series after a zero-phase 0.01–0.1 Hz band-pass (3rd-order Butterworth), computed over the whole scan before cutting windows.

`prepare_input.py` builds this file from a `.npy` array (R, T) of regional time series in CC200 order:

```bash
python prepare_input.py --ts roi_timeseries.npy --tr 2.5 --out scan.npz      # --tr = acquisition TR in seconds
```

A window is 50 consecutive samples (100 s); window j covers samples j·50 … j·50+49.

## 4. Usage

```bash
# features with the released encoder
python extract_features.py --windows windows.csv --out feats.npz            # --gpu 0 | --cpu
# linear probe over your outer folds
python linear_probe.py --feats feats.npz --windows windows.csv --folds folds.csv --out result.csv
# pretraining
python pretrain.py --cache <cache dir> --out <run dir> [--gpu 0] [--resume]
```

`--ckpt`, `--coords` and `--config` are relative to `--root` (default `.`, the repository folder); absolute paths are used as given.

| File | Columns |
|---|---|
| `windows.csv` | `path` (scan .npz), `j` (window index); for the probe also `subject`, `label` (integer class) |
| `folds.csv` | `rep`, `fold`, `subject`, `role` (`trainval` or `test`) |
| `<cache dir>/cache_manifest.csv` | `cache_key`, `dataset`, `T` (every row is used for training); scans in `<cache dir>/scans/<cache_key>.npz` |

- **Probe protocol** (per outer fold): an inner 80/20 split of the trainval subjects selects C ∈ {1e-4, …, 1} for a standardised, class-balanced logistic regression; the model is refit on all trainval windows; a subject's score is the mean of its window logits. Binary: AUC of the subject score; prediction = subject score ≥ 0. More than two classes: softmax of the subject mean logits, macro one-vs-rest AUC, argmax prediction. bACC and macro F1 are in percent.
- **Pretraining**: at most 4 non-overlapping windows per scan. `pretrain.py` writes `ep<N>.pt` (same format as `checkpoint/braid_ssl.pt`, read with `braid.model.load_ssl`) and `resume.pt` (weights + optimiser state, for `--resume` only).

```python
from braid.model import load_encoder, load_ssl
enc = load_encoder('checkpoint/braid_encoder.pt')                 # BRAIDEncoder
student = load_ssl('checkpoint/braid_ssl.pt', 'student')          # BRAIDSSL; 'teacher' for the EMA model
```

Requirements: Python 3.10, PyTorch ≥ 2.0, NumPy, SciPy, pandas, scikit-learn.
