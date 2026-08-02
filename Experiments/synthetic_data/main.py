import os
import pickle
import argparse
import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.decomposition import PCA
from utils import generate_high_dimensional_spherical_data, SphericalDataset, create_dataloaders
from utils import dgd_train, dgd_test, vae_train, vae_test, extract_latent_representations
from plot import plot_complete_loss,plot_loss,plot_pca, plot_tsne
from models import Simple_Decoder,Simple_VAE,perform_kmeans
import sys
sys.path.append('../../src')
import dgd
from dgd.latent import RepresentationLayer, GaussianMixture

parser = argparse.ArgumentParser()

parser.add_argument('--model', type=str, default='VAE')
parser.add_argument('--n_samples', type=int, default ='number of samples', required=True)
parser.add_argument('--n_features', type=int, required=True)
parser.add_argument('--hidden_dim', type=int, help='hidden dimension',required=True)
parser.add_argument('--n_epochs',type=int,required=False,default=100)
parser.add_argument('--run',type=int)
parser.add_argument('--std_dev',type=float,default=0.1)
parser.add_argument('--device',default='cuda:1')
parser.add_argument('--early_stopping',type=str,default='True')
parser.add_argument('--coef_radius',type=float,default=1.0)
parser.add_argument('--beta', type=float, default=1.0)
parser.add_argument('--beta_warmup', type=str, default='False')
parser.add_argument('--beta_warmup_epochs', type=int, default=100)

args=parser.parse_args()

n_samples = args.n_samples

n_features = args.n_features
hidden_dim=args.hidden_dim  
epochs=args.n_epochs       
model=args.model
run=args.run
device=args.device
early_stopping= (args.early_stopping =='True')
coef_radius=args.coef_radius
n_spheres = 10           
std_dev = args.std_dev            
#save_directory=f'./std_dev_{std_dev}_coef_{coef_radius}/{model}/samples_{n_samples}_features_{n_features}_hdim_{hidden_dim}/Run_{run}/'
save_directory=f'./std_dev_{std_dev}_coef_{coef_radius}/{model}/beta_{args.beta}_warmup_{args.beta_warmup}/samples_{n_samples}_features_{n_features}_hdim_{hidden_dim}/Run_{run}/'

X, labels = generate_high_dimensional_spherical_data(
    5000, n_features, n_spheres, std_dev,coef_radius
)

z_dim=16
hidden_dim=args.hidden_dim
device=device
output_features=X.shape[1]

train_loader,val_loader,test_loader,len_train,len_val,len_test,y_train,y_val,y_test=create_dataloaders(X,labels,n_samples)


if model=='VAE':

    model=Simple_VAE(output_features, hidden_dim, z_dim).to(device)
    train_loss,val_loss,model=vae_train(model, train_loader, val_loader, epochs=epochs,
                                         beta=args.beta, beta_warmup_epochs=args.beta_warmup_epochs,
                                         beta_warmup=(args.beta_warmup == 'True'),
                                         learning_rate=1e-3, device=device,
                                         directory=save_directory, early_stopping=early_stopping)
    test_loss,model=vae_test(model,test_loader,device=device)
    test_rep=extract_latent_representations(model, test_loader, device=device)

    with open(os.path.join(save_directory, 'test_loss_history.pkl'), 'wb') as f:
        pickle.dump({
            'test_history_rec': test_loss['Mse'],
        }, f)

    plot_loss(path=save_directory,dir_to_save=save_directory,model='vae')
    plot_complete_loss(path=save_directory,dir_to_save=save_directory,model='vae')

    plot_pca(test_rep.numpy(), y_test, "PCA test",directory=save_directory)
    plot_tsne(test_rep.numpy(), y_test, "TSNE test",directory=save_directory)

    nmi_test,ari_test = perform_kmeans(test_rep.numpy(), y_test,lab='test',dir=save_directory) 

if model=='DGD':

    dgd = Simple_Decoder(z_dim, output_features, hidden_dim).to(device)
    gmm = GaussianMixture(dim=z_dim,n_mix_comp=1).to(device)
    rep = RepresentationLayer(n_rep=z_dim,n_sample=len_train,value_init="zero").to(device)
    val_rep = RepresentationLayer(n_rep=z_dim,n_sample=len_val,value_init="zero").to(device)
    test_rep = RepresentationLayer(n_rep=z_dim,n_sample=len_test,value_init="zero").to(device)

    model, gmm, epoch , rep , val_rep, train_history_rec,train_history_gmm,val_history_rec,val_history_gmm=dgd_train(directory=save_directory,model=dgd, train_loader=train_loader, val_loader=val_loader,n_epochs=epochs, rep=rep,val_rep=val_rep, gmm=gmm,device=device,early_stopping=early_stopping)
    model, gmm, test_rep, test_history_rec=dgd_test(model, test_loader, rep=rep, test_rep=test_rep, gmm=gmm,device=device)

    with open(os.path.join(save_directory, 'test_mse_history.pkl'), 'wb') as f:
        pickle.dump({'test_history_rec': test_history_rec},f)
        
    plot_loss(path=save_directory,dir_to_save=save_directory)
    plot_complete_loss(path=save_directory,dir_to_save=save_directory)

    plot_pca(test_rep.z.detach().cpu().numpy(), y_test, "PCA test",directory=save_directory)
    plot_tsne(test_rep.z.detach().cpu().numpy(), y_test, "TSNE test",directory=save_directory)

    nmi_test,ari_test = perform_kmeans(test_rep.z.detach().cpu().numpy(), y_test,lab='test',dir=save_directory)
