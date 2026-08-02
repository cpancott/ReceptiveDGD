# A Generative Model for Dimensionality Reduction with Millions of Features and Few Samples

This repository contains the code and resources to run the Receptive DGD model and to reproduce the paper results.

## Start Here

Recommended flow:

1. Complete installation first (see below)
2. Run the example notebook with demo data: [notebooks/training_demo.ipynb](notebooks/training_demo.ipynb).
3. After that, replace demo data with your own dataset in `data/`.
4. Keep using the notebook API or switch to CLI commands (instructions below).

## Repository Structure

```
src/
    Code for running:
        - Deep Generative Decoder (DGD) with a receptive field layer
        - Variational Autoencoder (VAE) with a receptive field layer
    Includes a README.md with example commands to run the models via command line on a toy dataset.

data/
    Folder where you can find some datasets used to reproduce experiments

Experiments/
    - Code and notebooks for reproducing results on synthetic datasets.
    - Code and notebooks for reproducing results on the ICGC dataset.
```

## Getting Started

### 1. Installation

#### Set up Conda Environment
```bash
# Create a new conda environment
conda create -n DGD_dim_reduction python=3.10.12

# Activate the environment
conda activate DGD_dim_reduction

# Install required packages
pip install -r requirements.txt
```

### 1.1 Notebook quickstart (after installation)

Start with the demo data notebook [notebooks/training_demo.ipynb](notebooks/training_demo.ipynb) to verify everything works end-to-end, then use your own dataset.

```python
from src import ReceptiveDGD

model = ReceptiveDGD(data_type="binary", device="cpu")
Z = model.fit_transform(X, epochs=200, log_every=50)
```

Notes:

- `fit` performs an internal train/val split.
- `fit_transform` trains first, then applies `transform` on the full `X`.
- If a `label` column is present in your CSV, you can use it for colored latent plots.
- You can run the notebook on demo files first, then replace `X` with your own data loaded from `data/`.

## 2 Data & Loss Options
The training pipeline now supports three input data types via `--data_type`:

- `binary`: (default) original behaviour with `WeightedBCELoss` on logits.
- `categorical`: multi-class discrete features; uses `Weighted_CrossEntropyLoss` on raw logits.
- `continuous`: real-valued features; uses `MSE` reconstruction loss.

### 2.1 Example Commands

Binary (default):
```bash
python src/main.py --model dgd --data_dir ./data/demo_data.csv --data_type binary
```

Categorical (3 classes):
```bash
python src/main.py --model vae --data_dir ./data/demo_data_multiclass.csv --data_type categorical
```

Continuous:
```bash
python src/main.py --model dgd --data_dir ./data/demo_data_continuous.csv --data_type continuous --loss mse
```

For **CSV** inputs, you can optionally include a `label` column. The pipeline automatically removes it from the feature matrix and keeps it as `y`, enabling stratified splitting and coloured plots without extra configuration.

The model also supports **NPZ** files as input.

## Usage with NPZ files

* The `.npz` file must contain the **`X`** key, which holds the dataset.
* If labels are present, they should be stored under the **`y`** key (optional).

### 2.2 Custom Train/Test Splits

By default, `src/main.py` loads a single dataset (from `--data_dir`) and performs an internal train/val or train/val/test split. To bring your own splits, use the optional arguments:

* `--train_data_path`: path to the dataset that should be split into train/val subsets.
* `--test_data_path`: external test set evaluated after training; when provided, the training data is always split into train/val automatically.

Example: train on a custom dataset and evaluate on a held-out test file.

```bash
python src/main.py \
    --model dgd \
    --train_data_path ./data/my_train.csv \
    --test_data_path ./data/my_test.csv \
    --test
```

If you only pass `--train_data_path`, the script treats that file the same way it used to treat `--data_dir`, applying the selected split mode internally.
