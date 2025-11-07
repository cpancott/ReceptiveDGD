import argparse
import os
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--model', type=str, default='dgd', required=False)
    parser.add_argument('--data_dir', type=str, help='Data directory', default='./data/demo_data.csv')
    parser.add_argument('--batch_size', type=int, help='Batch size', default=8)
    parser.add_argument('--window_size', type=int, help='Window size', default=800)
    parser.add_argument('--overlap', type=int, help='Overlap', default=200)
    parser.add_argument('--z_dim', type=int, default=128)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--mixture', type=int, default=10)
    parser.add_argument('--dir_save', type=str, default='./Experiments/')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--class_weights', type=int, default=100)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--hidden_layers', type=int, default=2)
    parser.add_argument('--multi_class', type=bool, default=False, help='Use multi-class classification for each output feature')
    
    return parser.parse_args()

def create_save_dir(base_path, dir_save):
    dir_save = os.path.join(base_path, dir_save)
    os.makedirs(dir_save, exist_ok=True)
    return dir_save

def save_params(args, dir_save):
    with open(f'{dir_save}/params.txt', 'w') as f:
        for arg, value in vars(args).items():
            f.write(f"{arg}: {value}\n")
