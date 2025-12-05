import os
import sys

import pandas as pd
import numpy as np
import warnings
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import ast
from core.models import ReceptiveDecoder, ReceptiveVAE
from core.training.dgd import train_dgd
from core.training.vae import train_vae
from utils.create_dataset import load_and_split_data, create_dataloaders
from utils.utils import (
    parse_activation,
    compute_decoder_params,
    PCA_latent,
    plot_losses,
    TSNE_latent,
    resolve_class_weights,
)
from utils.config import parse_args, create_save_dir, save_params
from dgd.latent import RepresentationLayer, GaussianMixture

def main():

    args=parse_args()
    model, data_path, batch_size, mixture = args.model, args.data_dir, args.batch_size, args.mixture
    z_dim, window_size, overlap, device = args.z_dim, args.window_size, args.overlap, args.device
    hidden_layers, epochs, dropout = args.hidden_layers, args.epochs, args.dropout
    raw_class_weights = args.class_weights
    num_workers = args.num_workers
    data_type = args.data_type
    loss_override = args.loss
    declared_n_classes = args.n_classes
    activation=parse_activation(args.activation)
    
    # Path

    base_path = './'
    #extract dataset name from data_path and modify dir_save accordingly

    dataset_name = os.path.splitext(os.path.basename(data_path))[0]
    model_name = model
    if model=='vae':
        model_name+='_'+'beta_'+str(args.beta)
    dir_save = create_save_dir(base_path, f'{args.dir_save}/{model_name}/{dataset_name}/')
    save_params(args, dir_save)

    # Data loading

    print('Loading data... ')
    
    if args.split_mode == "train_val_test":
        X_train, X_val, X_test, y_train, y_val, y_test, output_features = load_and_split_data(
            data_path=data_path,
            split_mode="train_val_test"
        )
        train_loader, val_loader, test_loader = create_dataloaders(
            X_train.values,
            X_val.values,
            X_test.values,
            batch_size=args.batch_size,
            num_workers=args.num_workers
        )
        print(X_train.shape, X_val.shape, X_test.shape)

    else:
        X_train, X_val, y_train, y_val, output_features = load_and_split_data(data_path=data_path, split_mode="train_val")
        train_loader, val_loader = create_dataloaders(X_train.values, X_val.values, batch_size=args.batch_size, num_workers=args.num_workers)
    
    output_features=output_features
    n_blocks,_=compute_decoder_params(output_features,window_size,overlap)

    print(X_train.shape, X_val.shape)
    print(f'Output features: {output_features}, Number of blocks: {n_blocks}')

    # Determine n_classes based on data_type and user input (preserve old behaviour when not categorical)

    if data_type == 'categorical':
        if declared_n_classes <= 1:
            unique_values = np.unique(X_train.values)
            inferred_n_classes = int(unique_values.size)
            if inferred_n_classes <= 1:
                raise ValueError('Unable to infer more than one class for categorical data. Provide a dataset with multiple categories or set --n_classes > 1.')
            print(f'Inferred number of classes: {inferred_n_classes}')
            n_classes = inferred_n_classes
        else:
            n_classes = declared_n_classes
    else:
        if declared_n_classes > 1:
            raise ValueError('Binary or continuous data cannot use n_classes > 1. Use --data_type categorical for multiclass.')
        n_classes = 1  # binary & continuous use single-channel reconstruction

    if data_type == 'categorical' and n_classes <= 1:
        raise ValueError('Categorical data requires n_classes > 1.')

    class_weights = resolve_class_weights(raw_class_weights, data_type, X_train, n_classes)

    
    if model=='dgd':

        dgd = ReceptiveDecoder(z_dim, output_features, n_blocks, window_size, overlap, hidden_layers, dropout, n_classes, activation=activation).to(device)
        gmm = GaussianMixture(dim=z_dim,n_mix_comp=mixture).to(device)
        rep = RepresentationLayer(n_rep=z_dim,n_sample=len(X_train),value_init="zero").to(device)
        val_rep = RepresentationLayer(n_rep=z_dim,n_sample=len(X_val),value_init="zero").to(device)


        print('Start DGD Training')
        print('')


        # Model Training
        model, gmm, epoch, rep, val_rep, train_history_rec, train_history_gmm, val_history_rec, val_history_gmm = train_dgd(
            directory=dir_save,
            model=dgd,
            train_loader=train_loader,
            val_loader=val_loader,
            n_epochs=epochs,
            rep=rep,
            val_rep=val_rep,
            device=device,
            gmm=gmm,
            class_weights=class_weights,
            n_classes=n_classes,beta=args.beta,
            data_type=data_type,
            loss_override=loss_override
        )

        # Save representation
        print('Saving representation...')
        print(f'{dir_save})')
        pd.DataFrame(rep.z.detach().cpu().numpy()).to_csv(f'{dir_save}/rep_train.csv', index=False)
        pd.DataFrame(val_rep.z.detach().cpu().numpy()).to_csv(f'{dir_save}/rep_val.csv', index=False)


        # Plot pca of the latent space
        PCA_latent(rep,val_rep,y_train,y_val,dir_to_save=dir_save)
        TSNE_latent(rep,val_rep,y_train,y_val,dir_to_save=dir_save)
        plot_losses(f'{dir_save}/complete_loss_history.pkl',dir_to_save=dir_save,model='dgd')

    
    elif model=='vae':
        vae = ReceptiveVAE(
            input_features=output_features,
            latent_dim=z_dim,
            n_blocks=n_blocks,
            window_size=window_size, hidden_layers=hidden_layers,
            overlap=overlap,n_classes=n_classes,dropout=dropout,activation=activation
        ).to(device)
        
        #vae=nn.DataParallel(vae).to(device)
        
        print('Start VAE Training')
        print('')

        model, x_rec, x_rec_val, mu, mu_val, logvar, logvar_val, epoch, train_history_rec, val_history_rec = train_vae(
            vae,
            train_loader,
            val_loader,
            n_epochs=epochs,
            device=device,
            class_weights=class_weights,
            directory=dir_save,
            n_classes=n_classes,
            data_type=data_type,
            loss_override=loss_override,beta=args.beta
        )
        
        print('Saving representation...')
        pd.DataFrame(mu).to_csv(f'{dir_save}/rep_train.csv', index=False)
        pd.DataFrame(mu_val).to_csv(f'{dir_save}/rep_val.csv', index=False)

        print(f'{dir_save})')

        PCA_latent(mu,mu_val,y_train,y_val,dir_to_save=dir_save,model='vae')
        TSNE_latent(mu,mu_val,y_train,y_val,dir_to_save=dir_save,model='vae')
        plot_losses(f'{dir_save}/complete_loss_history.pkl',dir_to_save=dir_save,model='vae')
    else:
        print(f'Model {model} not recognized. Please choose either "dgd" or "vae".')
        sys.exit(1)
    
if __name__ == '__main__':
    main()
    







