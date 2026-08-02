import pandas as pd
import numpy as np
import os
import pickle
import json
import torch
from torch.utils.data import DataLoader, Dataset
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm  # Importa tqdm
import matplotlib.pyplot as plt
from models import vae_loss

def generate_high_dimensional_spherical_data(n_samples, n_features, n_spheres, std_dev, radius_coeff=1.0):

    """
    Generates data distributed across multiple spherical surfaces with different centers in a high-dimensional space.

    Parameters:
    - n_samples: total number of samples to generate
    - n_features: number of features (dimensions) of the space
    - n_spheres: number of spheres (clusters) to generate
    - std_dev: standard deviation of the Gaussian distribution around the spheres
    - sphere_radius: radius of the sphere (constant for all spheres)

    Returns:
    - X: the generated data, an array of shape (n_samples, n_features)
    - labels: an array with the cluster labels 
    
    """

    sphere_radius=radius_coeff*np.sqrt(n_features)

    samples_per_sphere = n_samples // n_spheres
    X = []
    labels = []

    for i in range(n_spheres):
        center = np.random.normal(0, 1, n_features)  
        center = center / np.linalg.norm(center) * sphere_radius 

        for _ in range(samples_per_sphere):
            z = np.random.normal(0, std_dev, n_features)
            point = (sphere_radius * (center + z)) / np.linalg.norm(center + z)  
            X.append(point)
            labels.append(i) 

    X = np.array(X)
    labels = np.array(labels)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    return X, labels



class SphericalDataset(Dataset):
    """
    Custom dataset class for spherical data.
    This class is used to create a PyTorch dataset from the generated spherical data.
    """

    def __init__(self, features):
        self.features = torch.FloatTensor(features)
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return self.features[idx],idx


def create_dataloaders(X, labels, train_samples,random_state=42,pred=False):
    """
    Create dataloaders for training, validation, and testing.
    This function splits the data into training, validation, and test sets,
    and creates dataloaders for each set.
    Parameters:
    - X: the input data
    - labels: the labels for the data
    - train_samples: number of samples to use for training
    - random_state: random seed for reproducibility
    - pred: boolean indicating if the data is for prediction or not
    Returns:
    - train_loader: dataloader for training data
    - val_loader: dataloader for validation data
    - test_loader: dataloader for testing data
    """
    batch_size=train_samples // 4 
    if train_samples >= 500: batch_size=64


    # Split dei dati
    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, 
        test_size=0.2, 
        random_state=random_state, 
        stratify=labels
    )
    
    X_train,X_val,y_train,y_val=train_test_split(
        X_train, y_train, 
        train_size=train_samples,
        test_size=0.1, 
        random_state=random_state, 
        stratify=y_train
    )
    
    
    # Creazione dataset
    train_dataset = SphericalDataset(X_train)
    val_dataset= SphericalDataset(X_val)
    test_dataset = SphericalDataset(X_test)
    
    # Creazione dataloaders

    if pred:
        train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            shuffle=False
        )
    else:
        train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            shuffle=True
        )

    val_loader=  DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False
    )
    
    len_train=len(train_dataset)
    len_test=len(test_dataset)
    len_val=len(val_dataset)

    return train_loader, val_loader, test_loader, len_train, len_val, len_test,y_train,y_val,y_test




def dgd_train(model, train_loader, val_loader, rep, val_rep, gmm, learning_rate=1e-4, learning_rate_rep=1e-2, 
             n_epochs=100, directory='./', device='cpu', patience=10,early_stopping=True):
    """
    Training and validation for the DGD model.
    """

    optim = torch.optim.Adam(model.parameters(), lr=learning_rate,weight_decay=1e-5)
    rep_optim = torch.optim.Adam(rep.parameters(), lr=learning_rate_rep)
    rep_val_optim = torch.optim.Adam(val_rep.parameters(), lr=learning_rate_rep)
    gmm_optim = torch.optim.Adam(gmm.parameters(), lr=0.001)

    train_history_rec, val_history_rec = [], []
    train_history_gmm, val_history_gmm = [], []

    mse_loss = torch.nn.MSELoss(reduction='sum')
    weight_mse=10000

    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(n_epochs):
        rep_optim.zero_grad()

        train_mse = 0
        train_gmm = 0
        val_mse = 0
        val_gmm = 0

        print(f'Epoch {epoch+1}/{n_epochs}')
        train_progress_bar = tqdm(train_loader, desc=f'Training Epoch {epoch+1}', leave=False)
                
        for i, (x, index) in enumerate(train_progress_bar):
            optim.zero_grad()
            gmm_optim.zero_grad()
            x = x.to(device)
            index = index.to(device)
            
            z = rep(index)
            y = model(z)
            recon_loss = mse_loss(y, x) *weight_mse

            distrib_loss = gmm(z).sum() 

            loss = recon_loss + distrib_loss
            loss.backward()

            optim.step()
            gmm_optim.step()

            train_mse += recon_loss
            train_gmm += distrib_loss

            train_progress_bar.set_postfix({'Reconstruction Loss': train_mse.item() / (i+1), 'GMM Loss': train_gmm.item() / (i+1)})

        rep_optim.step()
        
        d_x = len(train_loader.dataset)*x.shape[1]
        d_z = len(train_loader.dataset)*z.shape[1]
         
        # dobbiamo dividere per il numero di batch e numero di features (diverso sia per gmm e mse ma almeno sempre costante)

        train_history_rec.append(train_mse.item()/d_x)
        train_history_gmm.append(train_gmm.item()/d_z)

        torch.cuda.empty_cache()
        print(f'Epoch {epoch+1} Train - Reconstruction: {train_mse.item()/d_x:.4f}, GMM: {train_gmm.item()/d_z:.4f}')

        model.eval()

        rep_val_optim.zero_grad()

        val_progress_bar = tqdm(val_loader, desc=f'Validation Epoch {epoch+1}', leave=False)
        
        for i, (x, index_rep) in enumerate(val_progress_bar):
            x = x.to(device)
            index_rep = index_rep.to(device)
            
            z = val_rep(index_rep)
            y = model(z)

            recon_loss = mse_loss(y, x) *weight_mse
            distrib_loss = gmm(z).sum()
            val_loss = recon_loss + distrib_loss
            val_loss.backward()

            val_mse += recon_loss
            val_gmm += distrib_loss

            val_progress_bar.set_postfix({'Reconstruction Loss': val_mse.item() / (i+1), 'GMM Loss': val_gmm.item() / (i+1)})

        d_x = len(val_loader.dataset)*x.shape[1]
        d_z = len(val_loader.dataset)*z.shape[1]

        val_history_gmm.append(val_gmm.item()/d_z)
        val_history_rec.append(val_mse.item()/d_x)

        current_val_loss = val_mse.item()/d_x
        if early_stopping:
            # Early stopping
            if current_val_loss < best_val_loss:
                best_val_loss = current_val_loss
                patience_counter = 0

            else:
                patience_counter += 1
                print(f"Early stopping patience counter: {patience_counter}/{patience}")
            
            if patience_counter >= patience:
                print("Early stopping triggered")
                break
        else:
            best_val_loss = current_val_loss

        print(f'Epoch {epoch+1} Validation - Reconstruction: {val_mse.item()/d_x:.4f}, GMM: {val_gmm.item()/d_z:.4f}')

        rep_val_optim.step()

    # Save final model
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, 'complete_loss_history.pkl'), 'wb') as f:
        pickle.dump({
            'train_history_rec': train_history_rec,
            'train_history_gmm': train_history_gmm,
            'val_history_rec': val_history_rec,
            'val_history_gmm': val_history_gmm
        }, f)


    return model, gmm, epoch, rep, val_rep, train_history_rec, train_history_gmm, val_history_rec, val_history_gmm


def dgd_test(model, test_loader, rep, test_rep, gmm,learning_rate_rep=1e-2, epochs=300, directory='./', device='cpu'):

    """
    Test the DGD model.
    """
        
    rep_test_optim=torch.optim.Adam(test_rep.parameters(), lr=learning_rate_rep)

    test_history_rec= []
    mse_loss = torch.nn.MSELoss(reduction='sum')
    weight_mse=10000
    
    for epoch in range(epochs):
        
        test_mse=0

        model.eval()

        rep_test_optim.zero_grad()

        test_progress_bar = tqdm(test_loader, desc=f'Test Epoch {epoch+1}', leave=False)
        
        for i, (x, index_rep) in enumerate(test_progress_bar):
            x = x.to(device)
            index_rep = index_rep.to(device)
            
            z = test_rep(index_rep)
            y = model(z)

            recon_loss = mse_loss(y, x)*weight_mse
            distrib_loss = gmm(z).sum()
            test_loss = recon_loss + distrib_loss
            test_loss.backward()

            test_mse += recon_loss
            test_progress_bar.set_postfix({'Reconstruction Loss': test_mse.item() / (i+1)})

        d_x = len(test_loader.dataset)*x.shape[1]
        d_z = len(test_loader.dataset)*z.shape[1]

        test_history_rec.append(test_mse.item()/d_x)

        rep_test_optim.step()
        
        print(f'Epoch {epoch+1} Test - Reconstruction: {test_mse.item()/d_x:.4f}')
    
    return model,gmm,test_rep,test_history_rec




def vae_train(model, train_loader, val_loader, epochs=50, beta=1.0, beta_warmup=False,
              beta_warmup_epochs=100,
              learning_rate=1e-3, device='cpu', directory='./', patience=10, early_stopping=True):
    """
    Train the VAE model.
    """
    
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate,weight_decay=1e-5)
    train_losses = {"Mse": [], "Kl": [], "Total": []}
    val_losses = {"Mse": [], "Kl": [], "Total": []}

    best_val_mse = float('inf') 
    patience_counter = 0  
    best_model_state = None

    stop_training = False  

    for epoch in range(epochs):

        if beta_warmup and beta_warmup_epochs > 0:
            beta_current = beta * min(1.0, epoch / beta_warmup_epochs)
        else:
            beta_current = beta

        model.train()
        train_mse, train_kl, train_total = 0, 0, 0

        for batch_data, _ in tqdm(train_loader, desc=f"Train Epoch {epoch+1}/{epochs}"):
            batch_data = batch_data.to(device)
            optimizer.zero_grad()

            reconstruction, mu, logvar,z = model(batch_data)
            mse_loss, kl_loss = vae_loss(reconstruction, batch_data, mu, logvar)
            weight_mse=10000
            loss = beta_current * kl_loss + mse_loss*weight_mse

            if torch.isnan(loss):
                print("NaN detected in training loss. Stopping training.")
                stop_training = True
                break

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_mse += mse_loss.item()*weight_mse
            train_kl += kl_loss.item()
            train_total += loss.item()

        d_x = len(train_loader.dataset) * batch_data.shape[1]
        d_z = len(train_loader.dataset) * mu.shape[1]

        train_losses["Mse"].append(train_mse / d_x)
        train_losses["Kl"].append(train_kl / d_z)
        train_losses["Total"].append(train_mse / d_x + train_kl / d_z)

        model.eval()
        val_mse, val_kl, val_total = 0, 0, 0

        with torch.no_grad():
            for batch_data, _ in tqdm(val_loader, desc=f"Val Epoch {epoch+1}/{epochs}"):
                batch_data = batch_data.to(device)

                reconstruction, mu, logvar,z = model(batch_data)
                mse_loss, kl_loss = vae_loss(reconstruction, batch_data, mu, logvar)
                loss = beta_current * kl_loss + mse_loss*weight_mse

                if torch.isnan(loss):
                    print("NaN detected in validation loss. Stopping training.")
                    stop_training = True
                    break

                val_mse += mse_loss.item()*weight_mse
                val_kl += kl_loss.item()
                val_total += loss.item()


        d_x = len(val_loader.dataset) * batch_data.shape[1]
        d_z = len(val_loader.dataset) * mu.shape[1]

        val_losses["Mse"].append(val_mse / d_x)
        val_losses["Kl"].append(val_kl / d_z)
        val_losses["Total"].append(val_mse / d_x + val_kl / d_z)

        print(f"Epoch {epoch+1}/{epochs}")
        print(f"Train Loss: REC={train_losses['Mse'][-1]:.4f}, KL={train_losses['Kl'][-1]:.4f}, Total={train_losses['Total'][-1]:.4f}")
        print(f"Val Loss: REC={val_losses['Mse'][-1]:.4f}, KL={val_losses['Kl'][-1]:.4f}, Total={val_losses['Total'][-1]:.4f}")


        if early_stopping:
            if val_losses["Mse"][-1] < best_val_mse:
                best_val_mse = val_losses["Mse"][-1]
                patience_counter = 0
                best_model_state = model.state_dict()
                print("Best model updated.")
            else:
                patience_counter += 1
                print(f"Early Stopping Patience Counter: {patience_counter}/{patience}")

            if patience_counter >= patience:
                print("Early stopping triggered.")
                break
        else:
            best_val_mse = val_losses["Mse"][-1]
            best_model_state = model.state_dict()


    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, 'complete_loss_history.pkl'), 'wb') as f:
        pickle.dump({
            'train_history_rec': train_losses['Mse'],
            'train_history_kl': train_losses['Kl'],
            'val_history_rec': val_losses['Mse'],
            'val_history_kl': val_losses['Kl']
        }, f)

    return train_losses, val_losses,model


def vae_test(model,test_loader,device='cpu'):
    """
    Test the VAE model.
    """
    model.eval()
    test_mse, test_kl = 0, 0

    test_losses = {"Mse": [], "Kl": [], "Total": []}
    weight_mse=10000
    with torch.no_grad():
        for batch_data, _ in tqdm(test_loader):
            batch_data = batch_data.to(device)

            reconstruction, mu, logvar,z = model(batch_data)
            mse_loss, kl_loss = vae_loss(reconstruction, batch_data, mu, logvar)
            loss = kl_loss + mse_loss*weight_mse


            if torch.isnan(loss):
                print("NaN detected in validation loss. Stopping training.")
                stop_training = True
                break

            test_mse += mse_loss.item() *weight_mse
            test_kl += kl_loss.item()
            
        d_x = len(test_loader.dataset) * batch_data.shape[1]
        d_z = len(test_loader.dataset) * mu.shape[1]

        test_losses["Mse"].append(test_mse / d_x)
        test_losses["Kl"].append(test_kl / d_z)

    return test_losses,model



def extract_latent_representations(model, data_loader, device="cpu"):
    """
    Extracts the latent representations from the model for the given data loader.
    Parameters:
    - model: the trained model
    - data_loader: the data loader containing the data
    - device: the device to use for computation (CPU or GPU)
    Returns:
    - latents: the extracted latent representations
    """

    model.eval()  
    latents = []

    with torch.no_grad():
        for batch_data, idx in data_loader:
            batch_data = batch_data.to(device)
            reconstruction, mu, logvar,z = model(batch_data)
            latents.append(mu.detach().cpu())

    latents = torch.cat(latents, dim=0) 
    return latents.cpu()