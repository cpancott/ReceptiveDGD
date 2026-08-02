import argparse
import os
from pathlib import Path


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in {'true', '1', 'yes', 'y', 'on'}:
        return True
    if value in {'false', '0', 'no', 'n', 'off'}:
        return False
    raise argparse.ArgumentTypeError('Boolean value expected (true/false).')

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--model', type=str, default='dgd', required=False)
    parser.add_argument('--data_dir', type=str, help='Data directory', default='./data/demo_data.csv')
    parser.add_argument('--train_data_path', type=str, default='', help='Optional path to a dedicated training dataset (overrides --data_dir when provided).')
    parser.add_argument('--test_data_path', type=str, default='', help='Optional path to an external test dataset used only for evaluation.')
    parser.add_argument('--batch_size', type=int, help='Batch size', default=32)
    parser.add_argument('--window_size', type=int, help='Window size', default=800)
    parser.add_argument('--overlap', type=int, help='Overlap', default=200)
    parser.add_argument('--split_mode', type=str, default="train_val", help='Data split mode: "train_val" or "train_val_test"')
    parser.add_argument('--z_dim', type=int, default=128)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--mixture', type=int, default=5, help='Number of mixture components in the DGD model.')
    parser.add_argument('--dir_save', type=str, default='Experiments/')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--learning_rate', type=float, default=1e-3, help='Learning rate for the main optimizer in both DGD and VAE.')
    parser.add_argument('--class_weights', type=str, default='1', help='Positive class weight (binary) or "balance" to auto-compute class weights for binary/categorical data. Ignored for continuous/1kpg/1kpg_continuous.')
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--hidden_layers', type=int, default=2)
    parser.add_argument('--beta', type=float, default=1.0,help='Beta parameter for KL divergence in VAE and GMM regularization in GMM.')
    parser.add_argument('--kl_warmup', type=str2bool, default=False, help='kl_warmup_epochs epochs instead of using a fixed beta from the')
    parser.add_argument('--kl_warmup_epochs', type=int, default=100, help='Number of epochs over which beta ramps linearly from 0 to --beta when --kl_warmup is true. Ignored otherwise.')    
    parser.add_argument('--data_type', type=str, choices=['binary','categorical','continuous','1kpg','1kpg_continuous'], default='binary', help='Input feature type for reconstruction.')
    parser.add_argument('--n_classes', type=int, default=0, help='Number of classes for categorical data (ignored for binary/continuous/1kpg/1kpg_continuous).')
    parser.add_argument('--loss', type=str, default='', help='Optional override: weighted_bce|cross_entropy|mse|binomial_n2. Empty selects by data_type.')
    parser.add_argument('--activation', type=str, default=None, help='Activation function to use in the model. Default is GELU if not specified.')
    parser.add_argument('--test', action='store_true', default=False, help='Flag to indicate testing mode.')
    parser.add_argument('--sample_weights', action='store_true', default=False, help='Optional path to per-sample weights for reconstruction loss.')
    parser.add_argument('--save_checkpoints', type=str2bool, default=True, help='Whether to save model checkpoints during train/test (true/false).')
    parser.add_argument('--data_name',default='',type=str)


    return parser.parse_args()

def create_save_dir(base_path, dir_save):
    dir_save = os.path.join(base_path, dir_save)
    os.makedirs(dir_save, exist_ok=True)
    return dir_save

def save_params(args, dir_save):
    with open(f'{dir_save}/params.txt', 'w') as f:
        for arg, value in vars(args).items():
            f.write(f"{arg}: {value}\n")
