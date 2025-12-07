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

## 2 Data & Loss Options
The training pipeline now supports three input data types via `--data_type`:

- `binary`: (default) original behaviour with `WeightedBCELoss` on logits.
- `categorical`: multi-class discrete features; uses `Weighted_CrossEntropyLoss` on raw logits. Provide `--n_classes`.
- `continuous`: real-valued features; uses `MSE` reconstruction loss.

### 2.1 Example Commands

Binary (default):
```bash
python src/main.py --model dgd --data_dir ./data/demo_data.csv --data_type binary
```

Categorical (3 classes):
```bash
python src/main.py --model vae --data_dir ./data/demo_data_multiclass.csv --data_type categorical --n_classes 3
```

Continuous:
```bash
python src/main.py --model dgd --data_dir ./data/demo_data_continuous.csv --data_type continuous --loss mse
```


The model now also supports **NPZ** files as input.

## Usage with NPZ files

* The `.npz` file must contain the **`X`** key, which holds the dataset.
* If labels are present, they should be stored under the **`y`** key (optional).