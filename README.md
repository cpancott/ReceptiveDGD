# A Generative Model for Dimensionality Reduction with Millions of Features and Few Samples

This repository contains the code and resources for a generative approach to dimensionality reduction in settings with millions of features and very few samples.

## Repository Structure

```
src/
    Code for running:
        - Deep Generative Dimensionality reduction (DGD)
        - Variational Autoencoder (VAE) with a receptive field layer
    Includes a README.md with example commands to run the models via command line.

data/
    Folder where you should place the downloaded datasets from Zenodo.

Experiments/
    - Code and notebooks for simulations on synthetic datasets.
    - Code and notebooks for reproducing results on the ICGC dataset.
```

## Data

To reproduce the experiments from the paper, you must download the results from Zenodo at the following link:

https://zenodo.org/record/example-link

After downloading, place the contents inside the data/ folder.

## Getting Started

1. Clone the repository:
```
git clone https://github.com/your-repository-name.git
cd your-repository-name
```

2. Download the required data from Zenodo and place it into the data/ folder.

3. Follow the instructions inside src/README.md to run the models on the example dataset.