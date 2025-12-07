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
from core.test.vae import test_vae
from core.test.dgd import test_dgd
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
    model, mixture = args.model,args.mixture
    raw_class_weights = args.class_weights
    loss_override = args.loss
    declared_n_classes = args.n_classes
    activation=parse_activation(args.activation)
    
    # Path

    base_path = './'
    #extract dataset name from data_path and modify dir_save accordingly

    dataset_name = os.path.splitext(os.path.basename(args.data_dir))[0]
    model_name = model
    if model=='vae':
        model_name+='_'+'beta_'+str(args.beta)
    dir_save = create_save_dir(base_path, f'{args.dir_save}/{model_name}/{dataset_name}/')
    save_params(args, dir_save)

    # Data loading

    print('Loading data... ')
    
    if args.split_mode == "train_val_test":
        X_train, X_val, X_test, y_train, y_val, y_test, output_features = load_and_split_data(
            data_path=args.data_dir,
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
        X_train, X_val, y_train, y_val, output_features = load_and_split_data(data_path=args.data_dir, split_mode="train_val")
        train_loader, val_loader = create_dataloaders(X_train.values, X_val.values, batch_size=args.batch_size, num_workers=args.num_workers)
    
    output_features=output_features
    n_blocks,_=compute_decoder_params(output_features,args.window_size,args.overlap)

    print(X_train.shape, X_val.shape)
    print(f'Output features: {output_features}, Number of blocks: {n_blocks}')

    # Determine n_classes based on data_type and user input (preserve old behaviour when not categorical)

    if args.data_type == 'categorical':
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

    if args.data_type == 'categorical' and n_classes <= 1:
        raise ValueError('Categorical data requires n_classes > 1.')

    class_weights = resolve_class_weights(raw_class_weights, args.data_type, X_train, n_classes)

    
    if model=='dgd':

        dgd = ReceptiveDecoder(args.z_dim, output_features, n_blocks, args.window_size, args.overlap, args.hidden_layers, args.dropout, n_classes, activation=activation).to(args.device)
        gmm = GaussianMixture(dim=args.z_dim,n_mix_comp=mixture).to(args.device)
        rep = RepresentationLayer(n_rep=args.z_dim,n_sample=len(X_train),value_init="zero").to(args.device)
        val_rep = RepresentationLayer(n_rep=args.z_dim,n_sample=len(X_val),value_init="zero").to(args.device)


        print('Start DGD Training')
        print('')


        # Model Training
        model, gmm, epoch, rep, val_rep, train_history_rec, train_history_gmm, val_history_rec, val_history_gmm = train_dgd(
            directory=dir_save,
            model=dgd,
            train_loader=train_loader,
            val_loader=val_loader,
            n_epochs=args.epochs,
            rep=rep,
            val_rep=val_rep,
            device=args.device,
            gmm=gmm,
            class_weights=class_weights,
            n_classes=n_classes,beta=args.beta,
            data_type=args.data_type,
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

        if args.test and args.split_mode == "train_val_test":

            print('Start DGD Testing')
            
            test_rep = RepresentationLayer(n_rep=args.z_dim,n_sample=len(X_test),value_init="zero").to(args.device)

            model, gmm, epoch, test_rep, test_history_rec, test_history_gmm = test_dgd(
                directory=dir_save,
                model=model,
                test_loader=test_loader,test_rep=test_rep,
                device=args.device,
                gmm=gmm,
                class_weights=class_weights,
                n_classes=n_classes,beta=args.beta,
                data_type=args.data_type,
                loss_override=loss_override)

            print('Saving test representation...')
            pd.DataFrame(test_rep.z.detach().cpu().numpy()).to_csv(f'{dir_save}/rep_test.csv', index=False)
            print(f'{dir_save})')

            # Plot pca of the latent space

            PCA_latent(None,test_rep,None,y_test,dir_to_save=dir_save,model='dgd',mode='test')
            TSNE_latent(None,test_rep,None,y_test,dir_to_save=dir_save,model='dgd',mode='test')
    
    elif model=='vae':
        vae = ReceptiveVAE(
            input_features=output_features,
            latent_dim=args.z_dim,
            n_blocks=n_blocks,
            window_size=args.window_size, hidden_layers=args.hidden_layers,
            overlap=args.overlap,n_classes=n_classes,dropout=args.dropout,activation=activation
        ).to(args.device)
        
        #vae=nn.DataParallel(vae).to(device)
        
        print('Start VAE Training')
        print('')

        model, x_rec, x_rec_val, mu, mu_val, logvar, logvar_val, epoch, train_history_rec, val_history_rec = train_vae(
            vae,
            train_loader,
            val_loader,
            n_epochs=args.epochs,
            device=args.device,
            class_weights=class_weights,
            directory=dir_save,
            n_classes=n_classes,
            data_type=args.data_type,
            loss_override=loss_override,beta=args.beta
        )
        
        print('Saving representation...')
        pd.DataFrame(mu).to_csv(f'{dir_save}/rep_train.csv', index=False)
        pd.DataFrame(mu_val).to_csv(f'{dir_save}/rep_val.csv', index=False)

        print(f'{dir_save})')

        PCA_latent(mu,mu_val,y_train,y_val,dir_to_save=dir_save,model='vae')
        TSNE_latent(mu,mu_val,y_train,y_val,dir_to_save=dir_save,model='vae')
        plot_losses(f'{dir_save}/complete_loss_history.pkl',dir_to_save=dir_save,model='vae')

        if args.test and args.split_mode == "train_val_test":
            
            print('Start VAE Testing')
            
            vae = ReceptiveVAE(
                input_features=output_features,
                latent_dim=args.z_dim,
                n_blocks=n_blocks,
                window_size=args.window_size, hidden_layers=args.hidden_layers,
                overlap=args.overlap,n_classes=n_classes,dropout=args.dropout,activation=activation
            ).to(args.device)

            model, x_rec_test, mu_test, logvar_test, test_rec,test_kl = test_vae(
                vae,
                test_loader,
                device=args.device,
                class_weights=class_weights,
                directory=dir_save,
                n_classes=n_classes,
                data_type=args.data_type,
                loss_override=loss_override,beta=args.beta
            )

            print('Saving test representation...')
            pd.DataFrame(mu_test).to_csv(f'{dir_save}/rep_test.csv', index=False)
            print(f'{dir_save})')
            

            PCA_latent(None,mu_test,None,y_test,dir_to_save=dir_save,model='vae',mode='test')
            TSNE_latent(None,mu_test,None,y_test,dir_to_save=dir_save,model='vae',mode='test')            

    else:
        print(f'Model {model} not recognized. Please choose either "dgd" or "vae".')
        sys.exit(1)
    
if __name__ == '__main__':
    main()
    







