# BRAID

Code and pre-trained weights for BRAID (Brain Regional And Inter-regional Dependencies).

## Repository Layout

```
.
├── prepare_input.py
├── extract_features.py
├── linear_probe.py
├── pretrain.py
├── braid/
├── configs/
├── checkpoint/
└── data/
```

## Installation

The code was developed using Python 3.10 and PyTorch 2.0.

```
pip install torch numpy scipy pandas scikit-learn
```

## Run

Input preparation:

```
python prepare_input.py \
    --ts /path/to/roi_timeseries.npy \
    --tr 2.5 \
    --out /path/to/scan.npz
```

Feature extraction:

```
python extract_features.py --gpu 0 \
    --windows /path/to/windows.csv \
    --out /path/to/feats.npz
```

Linear probing:

```
python linear_probe.py \
    --feats /path/to/feats.npz \
    --windows /path/to/windows.csv \
    --folds /path/to/folds.csv \
    --out /path/to/result.csv
```

Pre-training:

```
python pretrain.py --gpu 0 \
    --cache /path/to/cache \
    --out runs/pretrain
```

`--ts`: (200, T) array of CC200 ROI time series

`--tr`: acquisition TR in seconds

`--windows`: CSV listing every 50-volume window of every scan
