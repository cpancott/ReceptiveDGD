import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pickle
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score

# DGD

class Simple_Decoder(nn.Module):
    """
    Simple Decoder for the DGD model.
    This decoder takes in a latent representation and outputs the reconstructed data.
    """
    def __init__(self, input_features, output_features,hidden_dim):
        super(Simple_Decoder, self).__init__()
        
        self.output_features = output_features
        self.input_features = input_features
        self.hidden_dim=hidden_dim

        self.sequential = nn.Sequential(
            nn.Linear(self.input_features, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.output_features),
        )

    def forward(self, x):
        x = self.sequential(x)  
        return x
    

# VAE

class Encoder(nn.Module):
    """
    Encoder for the VAE model.
    This encoder takes in the input data and outputs the mean and log variance of the latent representation.
    """
    def __init__(self, input_dim, hidden_dim, latent_dim):
        super(Encoder, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc21 = nn.Linear(hidden_dim, latent_dim)  
        self.fc22 = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x):
        h1 = torch.relu(self.fc1(x))
        mu = self.fc21(h1)
        logvar = self.fc22(h1)
        return mu, logvar

class Decoder(nn.Module):
    """
    Decoder for the VAE model.
    This decoder takes in the latent representation and outputs the reconstructed data.
    """
    def __init__(self, latent_dim, hidden_dim, output_dim):
        super(Decoder, self).__init__()
        self.fc3 = nn.Linear(latent_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, output_dim)

    def forward(self, z):
        h3 = torch.relu(self.fc3(z))
        return self.fc4(h3)

class Simple_VAE(nn.Module):
    """
    Variational Autoencoder (VAE) model.
    This model consists of an encoder and a decoder.
    The encoder maps the input data to a latent representation, and the decoder reconstructs the data from the latent representation.
    """
    def __init__(self, input_dim, hidden_dim, latent_dim):
        super(Simple_VAE, self).__init__()
        self.encoder = Encoder(input_dim, hidden_dim, latent_dim)
        self.decoder = Decoder(latent_dim, hidden_dim, input_dim)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encoder(x)
        logvar=torch.clamp(logvar, min=-5, max=5)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar, z

def vae_loss(recon_x, x, mu, logvar):
    """
    Loss function for the VAE model.
    This loss function consists of two parts: the reconstruction loss and the KL divergence.
    The reconstruction loss measures how well the model reconstructs the input data,
    and the KL divergence measures how well the latent representation follows a normal distribution.
    """
    mse = torch.nn.MSELoss(reduction='sum')(recon_x, x)
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return mse , kl

def perform_kmeans(x, y, n_clusters=10, max_iter=1000,lab='train',dir='./'):
    """
    Perform KMeans clustering on the data and compute NMI and ARI scores.
    """
    
    model = KMeans(n_clusters=n_clusters, max_iter=max_iter, init='k-means++', random_state=42)
    y_pred = model.fit_predict(x)
    nmi = normalized_mutual_info_score(y, y_pred)
    ari = adjusted_rand_score(y, y_pred)
    results = {'nmi': nmi, 'ari': ari}

    with open(f'{dir}/clustering_results_{lab}.pkl', 'wb') as file:
        pickle.dump(results, file)

    return ari, nmi
