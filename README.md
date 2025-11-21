# A Generative Model for Dimensionality Reduction with Millions of Features and Few Samples

This repository contains the code and resources to reproduce the paper results.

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

### 2. Running Examples
Follow the instructions inside `src/README.md` to run the models on the example dataset.

### 2.1 Data & Loss Options
The training pipeline now supports three input data types via `--data_type`:

- `binary`: (default) original behaviour with `WeightedBCELoss` on logits.
- `categorical`: multi-class discrete features; uses `Weighted_CrossEntropyLoss` on raw logits. Provide `--n_classes`.
- `continuous`: real-valued features; uses `MSE` reconstruction loss.

Optional overrides with `--loss` (`weighted_bce|cross_entropy|mse`) allow forcing a loss independent of `--data_type`.

Additional new arguments:
- `--n_classes`: number of classes for categorical inputs (required when `--data_type=categorical`). Ignored otherwise.
- `--data_type`: selects input feature interpretation (binary, categorical, continuous).
- `--loss`: manual override of the automatically selected reconstruction loss.

### 2.2 Example Commands

Binary (default):
```bash
python -m src.main --model dgd --data_dir ./data/demo_data.csv --data_type binary
```

Categorical (3 classes):
```bash
python -m src.main --model vae --data_dir ./data/demo_data_multiclass.csv --data_type categorical --n_classes 3
```

Continuous:
```bash
python -m src.main --model dgd --data_dir ./data/continuous_demo.csv --data_type continuous --loss mse
```

### 2.3 Demo Data Helpers
New helper functions (see `utils/create_dataset.py`):
- `generate_demo_binary_and_loaders(...)`
- `generate_demo_multi_class_and_loaders(...)`


### 3. Reproducing Results
Navigate through the `Experiments` folder to reproduce the results from the paper.