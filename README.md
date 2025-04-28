# A Generative Model for Dimensionality Reduction with Millions of Features and Few Samples


<div style="text-align: center;">
  <img src="Images/DGD_logo.jpeg" alt="DGD Logo" width="60%" height="auto" />
</div>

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

### 3. Reproducing Results
Navigate through the `Experiments` folder to reproduce the results from the paper.