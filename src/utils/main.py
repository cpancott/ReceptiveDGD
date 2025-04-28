import pandas as pd
import numpy as np
import warnings
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
from utils.models import Receptive_DGD,WeightedBCELoss
from utils.training import train
from utils.create_dataset import generate_binary_high_dimensional_data,load_and_split_data,create_dataloaders
from utils.utils import compute_decoder_params,PCA_latent
from utils.config import parse_args, create_save_dir, save_params
import sys
from dgd.latent import RepresentationLayer, GaussianMixture
import os


def main():

    args=parse_args()
    model,data_path,batch_size,mixture=args.model,args.data_dir,args.batch_size,args.mixture
    z_dim,window_size,overlap,device=args.z_dim,args.window_size,args.overlap,args.device
    epochs,weights_1=args.epochs,args.class_weights,
    num_workers=args.num_workers
    dropout=args.dropout

    # Path

    base_path = './'
    dir_save = create_save_dir(base_path, args.dir_save)
    save_params(args, dir_save)

    # Data loading

    print('Loading data... ')

    X_train, X_val, y_train, y_val, output_features = load_and_split_data(data_path=data_path)
    train_loader, val_loader = create_dataloaders(X_train.values, X_val.values, args.batch_size,args.num_workers)

    output_features=output_features
    intermediate_dim,padding_needed=compute_decoder_params(output_features,window_size,overlap)


    print(f'Creating Model with {intermediate_dim} neurons in last layer')


    # Models instantiation

    dgd = Receptive_DGD(z_dim, output_features, intermediate_dim, window_size, overlap,dropout).to(device)
    gmm = GaussianMixture(dim=z_dim,n_mix_comp=mixture).to(device)
    rep = RepresentationLayer(n_rep=z_dim,n_sample=len(X_train),value_init="zero").to(device)
    val_rep = RepresentationLayer(n_rep=z_dim,n_sample=len(X_val),value_init="zero").to(device)


    print('Start Model Training')
    print('')


    # Model Training
    model, gmm, epoch , rep , val_rep, train_history_rec,train_history_gmm,val_history_rec,val_history_gmm=train(directory=dir_save,model=dgd, train_loader=train_loader, val_loader=val_loader,n_epochs=epochs, rep=rep,val_rep=val_rep,device=device, gmm=gmm,weights_1=weights_1)

    # Save representation
    print('Saving representation...')
    pd.DataFrame(rep.z.detach().cpu().numpy()).to_csv(f'{dir_save}/rep_train.csv', index=False)
    pd.DataFrame(val_rep.z.detach().cpu().numpy()).to_csv(f'{dir_save}/rep_val.csv', index=False)


    # Plot pca of the latent space
    PCA_latent(rep,val_rep,y_train,y_val,dir_to_save=dir_save)    



if __name__ == '__main__':
    main()
    







