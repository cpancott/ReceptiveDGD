#!/bin/bash

models=('DGD' 'VAE')
std_devs=(0.1 1)
coef_radii=(0.2 0.5 1)
n_samples_list=(50 100 150 200 500 1000 2000)
n_features_list=(100000 200000 500000)
hidden_dims=(20 50 100 200)
runs=(1 2 3 4 5)

for model in "${models[@]}"; do
  for std_dev in "${std_devs[@]}"; do
    for coef_radius in "${coef_radii[@]}"; do
      for n_samples in "${n_samples_list[@]}"; do
        for n_features in "${n_features_list[@]}"; do
          for hidden_dim in "${hidden_dims[@]}"; do
            for run in "${runs[@]}"; do
              echo "Running: $model | Samples: $n_samples | Features: $n_features | Hidden: $hidden_dim | Run: $run | Std: $std_dev | Coef: $coef_radius"
              python main.py \
                --model $model \
                --n_samples $n_samples \
                --n_features $n_features \
                --hidden_dim $hidden_dim \
                --n_epochs 1000 \
                --run $run \
                --std_dev $std_dev \
                --beta 1.0 \
                --beta_warmup True \
                --beta_warmup_epochs 100 \
                --early_stopping True \
                --coef_radius $coef_radius
            done
          done
        done
      done
    done
  done
done
