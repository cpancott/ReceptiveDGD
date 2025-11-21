import pandas as pd
import numpy as np
import warnings
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
from utils.models import Receptive_Decoder,WeightedBCELoss,Receptive_VAE
from utils.training import train_dgd,train_vae
from utils.create_dataset import generate_binary_high_dimensional_data,load_and_split_data,create_dataloaders
from utils.utils import compute_decoder_params,PCA_latent, plot_losses
from utils.config import parse_args, create_save_dir, save_params
import sys
from dgd.latent import RepresentationLayer, GaussianMixture
import os


def main():

    args=parse_args()
    model,data_path,batch_size,mixture = args.model,args.data_dir,args.batch_size,args.mixture
    z_dim,window_size,overlap,device = args.z_dim,args.window_size,args.overlap,args.device
    hidden_layers, epochs, dropout = args.hidden_layers, args.epochs,args.dropout
    weights_1= args.class_weights
    num_workers = args.num_workers

    # Path

    base_path = './'
    #extract dataset name from data_path and modify dir_save accordingly

    dataset_name = os.path.splitext(os.path.basename(data_path))[0]
    model_name = model
    dir_save = create_save_dir(base_path, f'{args.dir_save}/{model}/{dataset_name}/')
    save_params(args, dir_save)

    # Data loading

    print('Loading data... ')

    X_train, X_val, y_train, y_val, output_features = load_and_split_data(data_path=data_path)
    train_loader, val_loader = create_dataloaders(X_train.values, X_val.values, args.batch_size,args.num_workers)
    
    output_features=output_features
    n_blocks,_=compute_decoder_params(output_features,window_size,overlap)

    print('output features ',output_features)
    print('window size ',window_size)
    print('overlap ',overlap)
    print('number of blocks before output ',n_blocks)
    print('padding',_)
    print(X_train.values.dtype)

    def infer_n_classes_from_df(df):
        unique_vals = np.unique(df.values)
        if len(unique_vals) <= 2:
            return 1
        else:
            return len(unique_vals)    

    n_classes = infer_n_classes_from_df(X_train)
    print(n_classes)

    if model=='dgd':

        dgd = Receptive_Decoder(z_dim, output_features, n_blocks, window_size, overlap, hidden_layers, dropout,n_classes).to(device)
        gmm = GaussianMixture(dim=z_dim,n_mix_comp=mixture).to(device)
        rep = RepresentationLayer(n_rep=z_dim,n_sample=len(X_train),value_init="zero").to(device)
        val_rep = RepresentationLayer(n_rep=z_dim,n_sample=len(X_val),value_init="zero").to(device)


        print('Start DGD Training')
        print('')


        # Model Training
        model, gmm, epoch,rep,val_rep,train_history_rec,train_history_gmm,val_history_rec,val_history_gmm=train_dgd(directory=dir_save,model=dgd, train_loader=train_loader, val_loader=val_loader,n_epochs=epochs, 
                                                                                                                                         rep=rep,val_rep=val_rep,device=device, gmm=gmm,weights_1=weights_1,n_classes=n_classes)
        # Save representation
        print('Saving representation...')
        pd.DataFrame(rep.z.detach().cpu().numpy()).to_csv(f'{dir_save}/rep_train.csv', index=False)
        pd.DataFrame(val_rep.z.detach().cpu().numpy()).to_csv(f'{dir_save}/rep_val.csv', index=False)


        # Plot pca of the latent space
        PCA_latent(rep,val_rep,y_train,y_val,dir_to_save=dir_save)
        plot_losses(f'{dir_save}/complete_loss_history.pkl',dir_to_save=dir_save,model='dgd')

    
    else:
        vae = Receptive_VAE(
            input_features=output_features,
            latent_dim=z_dim,
            n_blocks=n_blocks,
            window_size=window_size, hidden_layers=hidden_layers,
            overlap=overlap,n_classes=n_classes,dropout=dropout
        ).to(device)
        
        #vae=nn.DataParallel(vae).to(device)
        
        print('Start VAE Training')
        print('')

        model, x_rec, x_rec_val, mu,mu_val, logvar,logvar_val, epoch, train_history_rec,val_history_rec = train_vae(vae, train_loader, val_loader, n_epochs=epochs, device=device ,weights_1=weights_1,directory=dir_save,n_classes=n_classes)
        
        print('Saving representation...')
        pd.DataFrame(mu).to_csv(f'{dir_save}/rep_train.csv', index=False)
        pd.DataFrame(mu_val).to_csv(f'{dir_save}/rep_val.csv', index=False)

        PCA_latent(mu,mu_val,y_train,y_val,dir_to_save=dir_save,model='vae')
        plot_losses(f'{dir_save}/complete_loss_history.pkl',dir_to_save=dir_save,model='vae')


if __name__ == '__main__':
    main()
    







