import argparse
import os
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--model', type=str, default='dgd', required=False)
    parser.add_argument('--data_dir', type=str, help='Data directory', default='./data/demo_data.csv')
    parser.add_argument('--batch_size', type=int, help='Batch size', default=32)
    parser.add_argument('--window_size', type=int, help='Window size', default=300)
    parser.add_argument('--overlap', type=int, help='Overlap', default=100)
    parser.add_argument('--z_dim', type=int, default=128)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--mixture', type=int, default=10)
    parser.add_argument('--dir_save', type=str, default='./Experiments/')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--class_weights', type=int, default=100)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--hidden_layers', type=int, default=2)
    parser.add_argument('--beta_vae', type=float, default=1.0)
    parser.add_argument('--data_type', type=str, choices=['binary','categorical','continuous'], default='binary', help='Input feature type for reconstruction.')
    parser.add_argument('--n_classes', type=int, default=0, help='Number of classes for categorical data (ignored for binary/continuous).')
    parser.add_argument('--loss', type=str, default='', help='Optional override: weighted_bce|cross_entropy|mse. Empty selects by data_type.')
        
    return parser.parse_args()

def create_save_dir(base_path, dir_save):
    dir_save = os.path.join(base_path, dir_save)
    os.makedirs(dir_save, exist_ok=True)
    return dir_save

def save_params(args, dir_save):
    with open(f'{dir_save}/params.txt', 'w') as f:
        for arg, value in vars(args).items():
            f.write(f"{arg}: {value}\n")
