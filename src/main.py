import os
import sys

import pandas as pd
import numpy as np
import warnings
import json

from core.estimators import DGDEstimator, ReceptiveVAEEstimator
from utils.create_dataset import load_and_split_data, load_dataset_only, create_dataloaders
from utils.utils import (
    parse_activation,
    compute_decoder_params,
    PCA_latent,
    plot_losses,
    TSNE_latent,
    resolve_class_weights,
)
from utils.config import parse_args, create_save_dir, save_params

def main():

    args=parse_args()
    model, mixture = args.model,args.mixture
    raw_class_weights = args.class_weights
    sample_weights = args.sample_weights
    save_checkpoints = args.save_checkpoints
    learning_rate = args.learning_rate
    loss_override = args.loss
    declared_n_classes = args.n_classes
    activation=parse_activation(args.activation)
    train_data_path = args.train_data_path.strip() or args.data_dir
    test_data_path = args.test_data_path.strip()
    
    # Path

    base_path = './'
    #extract dataset name from data_path and modify dir_save accordingly

    dataset_name = os.path.splitext(os.path.basename(train_data_path))[0]
    model_name = model
    if model=='vae':
        model_name+='_'+'beta_'+str(args.beta)
        if args.kl_warmup:
            model_name+='_'+'klwarmup_'+str(args.kl_warmup_epochs)
    dir_save = create_save_dir(base_path, f'{args.dir_save}/{model_name}/{dataset_name}/')
    save_params(args, dir_save)

    # Data loading

    print('Loading data... ')
    
    has_external_test = bool(test_data_path)
    has_test_data = False
    X_test = None
    y_test = None
    test_loader = None

    if args.data_name=='icgc': 
        mode='uint8'
        sample_weights=True

    if has_external_test:
        if args.split_mode != "train_val":
            warnings.warn('External test dataset provided; overriding --split_mode and using a train/val split for training data.')
        X_train, X_val, y_train, y_val, output_features = load_and_split_data(
            data_path=train_data_path,
            split_mode="train_val"
        )
        X_test, y_test, test_output_features = load_dataset_only(
            data_path=test_data_path
        )
        if test_output_features != output_features:
            raise ValueError('Train and test datasets must have the same number of features.')
        train_loader, val_loader, test_loader = create_dataloaders(
            X_train.values,
            X_val.values,
            X_test.values,
            batch_size=args.batch_size,
            num_workers=args.num_workers
        )
        has_test_data = True
    else:
        if args.split_mode == "train_val_test":
            X_train, X_val, X_test, y_train, y_val, y_test, output_features = load_and_split_data(
                data_path=train_data_path,
                split_mode="train_val_test"
            )
            train_loader, val_loader, test_loader = create_dataloaders(
                X_train.values,
                X_val.values,
                X_test.values,
                batch_size=args.batch_size,
                num_workers=args.num_workers
            )
            has_test_data = True
        else:
            X_train, X_val, y_train, y_val, output_features = load_and_split_data(
                data_path=train_data_path,
                split_mode="train_val",data_name=args.data_name
            )
            train_loader, val_loader = create_dataloaders(
                X_train.values,
                X_val.values,
                batch_size=args.batch_size,
                num_workers=args.num_workers
            )
    
    output_features=output_features
    n_blocks,_=compute_decoder_params(output_features,args.window_size,args.overlap)

    if has_test_data:
        print(X_train.shape, X_val.shape, X_test.shape)
    else:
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
            raise ValueError('Binary, continuous, 1kpg, or 1kpg_continuous data cannot use n_classes > 1. Use --data_type categorical for multiclass.')
        n_classes = 1  # binary, continuous, 1kpg, and 1kpg_continuous use single-channel reconstruction

    if args.data_type == 'categorical' and n_classes <= 1:
        raise ValueError('Categorical data requires n_classes > 1.')

    class_weights = resolve_class_weights(raw_class_weights, args.data_type, X_train, n_classes)

    
    if model=='dgd':
        dgd_estimator = DGDEstimator(
            z_dim=args.z_dim,
            n_blocks=n_blocks,
            window_size=args.window_size,
            overlap=args.overlap,
            hidden_layers=args.hidden_layers,
            dropout=args.dropout,
            activation=activation,
            mixture=mixture,
            device=args.device,
            learning_rate=learning_rate,
            beta=args.beta,
            data_type=args.data_type,
            n_classes=n_classes,
            class_weights=class_weights,
            loss_override=loss_override,
            output_features=output_features,
            sample_weights=sample_weights,
            save_checkpoints=save_checkpoints,
        )

        print('Start DGD Training')
        print('')

        dgd_estimator.fit(
            train_loader,
            val_loader,
            directory=dir_save,
            epochs=args.epochs,
            output_features=output_features,
        )

        rep = dgd_estimator.train_representation
        val_rep = dgd_estimator.val_representation

        # Save representation
        print('Saving representation...')
        print(f'{dir_save})')
        pd.DataFrame(rep.z.detach().cpu().numpy()).to_csv(f'{dir_save}/rep_train.csv', index=False)
        pd.DataFrame(val_rep.z.detach().cpu().numpy()).to_csv(f'{dir_save}/rep_val.csv', index=False)


        # Plot pca of the latent space
        PCA_latent(rep,val_rep,y_train,y_val,dir_to_save=dir_save)
        TSNE_latent(rep,val_rep,y_train,y_val,dir_to_save=dir_save)
        plot_losses(f'{dir_save}/complete_loss_history.pkl',dir_to_save=dir_save,model='dgd')

        if args.test and has_test_data:

            print('Start DGD Testing')

            test_rep = dgd_estimator.transform(test_loader, directory=dir_save)

            print('Saving test representation...')
            pd.DataFrame(test_rep.z.detach().cpu().numpy()).to_csv(f'{dir_save}/rep_test.csv', index=False)
            print(f'{dir_save})')

            PCA_latent(None,test_rep,None,y_test,dir_to_save=dir_save,model='dgd',mode='test')
            TSNE_latent(None,test_rep,None,y_test,dir_to_save=dir_save,model='dgd',mode='test')
    
    elif model=='vae':
        vae_estimator = ReceptiveVAEEstimator(
            input_features=output_features,
            n_blocks=n_blocks,
            window_size=args.window_size,
            overlap=args.overlap,
            hidden_layers=args.hidden_layers,
            dropout=args.dropout,
            activation=activation,
            z_dim=args.z_dim,
            device=args.device,
            learning_rate=learning_rate,
            beta=args.beta,
            kl_warmup=args.kl_warmup,
            kl_warmup_epochs=args.kl_warmup_epochs,
            data_type=args.data_type,
            n_classes=n_classes,
            class_weights=class_weights,
            loss_override=loss_override,
            sample_weights=sample_weights,
            save_checkpoints=save_checkpoints,
        )

        print('Start VAE Training')
        print('')

        vae_estimator.fit(
            train_loader,
            val_loader,
            directory=dir_save,
            epochs=args.epochs,
        )

        mu = vae_estimator.latents_train.cpu().numpy()
        mu_val = vae_estimator.latents_val.cpu().numpy()
        print('Saving representation...')
        pd.DataFrame(mu).to_csv(f'{dir_save}/rep_train.csv', index=False)
        pd.DataFrame(mu_val).to_csv(f'{dir_save}/rep_val.csv', index=False)

        print(f'{dir_save})')

        PCA_latent(mu,mu_val,y_train,y_val,dir_to_save=dir_save,model='vae')
        TSNE_latent(mu,mu_val,y_train,y_val,dir_to_save=dir_save,model='vae')
        plot_losses(f'{dir_save}/complete_loss_history.pkl',dir_to_save=dir_save,model='vae')

        if args.test and has_test_data:
            
            print('Start VAE Testing')
            
            mu_test = vae_estimator.transform(test_loader, directory=dir_save).cpu().numpy()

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





