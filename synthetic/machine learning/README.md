## Setup

Install dependencies from the repository root as described in the root `README.md`.

## Generate Dataset

The dataset is already included. Only run this if you want to regenerate it:

```powershell
python "Design of a real-time spin rate, orientation, velocity and trajectory ball tracking system for sports training code\synthetic\machine learning\generate_dataset.py" `
  --out-dir "Design of a real-time spin rate, orientation, velocity and trajectory ball tracking system for sports training code\synthetic\machine learning\out\dataset"
```

## Re-Run Training

The saved final model is already included. Re-running this command starts a fresh final-model training run:

```powershell
python "Design of a real-time spin rate, orientation, velocity and trajectory ball tracking system for sports training code\synthetic\machine learning\train_spin_case_tables_models.py" `
  --dataset-dir "Design of a real-time spin rate, orientation, velocity and trajectory ball tracking system for sports training code\synthetic\machine learning\out\dataset" `
  --output-dir "Design of a real-time spin rate, orientation, velocity and trajectory ball tracking system for sports training code\synthetic\machine learning\out\final model" `
  --model cnnmlp `
  --optimizer adamw `
  --activation silu `
  --batch-size 32 `
  --epochs 40 `
  --learning-rate 0.0001 `
  --weight-decay 0.0001 `
  --axis-weight 1.0 `
  --rpm-weight 3.0 `
  --rpm-target-transform raw `
  --dropout 0.05 `
  --use-batchnorm false `
  --axis-loss cosine `
  --rpm-loss mse `
  --train-weighted-sampling true `
  --train-boundary-low-max 250 `
  --train-boundary-high-min 1650 `
  --train-boundary-weight 3.0
```

