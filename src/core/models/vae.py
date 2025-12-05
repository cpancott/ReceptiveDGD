import torch
import torch.nn as nn
from .encoder import ReceptiveEncoder
from .decoder import ReceptiveDecoder

class ReceptiveVAE(nn.Module):
    def __init__(self, input_features, latent_dim, n_blocks, window_size, hidden_layers, overlap, n_classes, dropout,activation=None):
        super().__init__()
        self.encoder = ReceptiveEncoder(
            input_features=input_features,
            latent_dim=latent_dim,
            n_blocks=n_blocks,
            window_size=window_size,
            hidden_layers=hidden_layers,
            overlap=overlap,
            dropout=dropout,
            n_classes=n_classes,activation=activation
        )
        self.decoder = ReceptiveDecoder(
            input_features=latent_dim,
            output_features=input_features,
            n_blocks=n_blocks,
            window_size=window_size,
            hidden_layers=hidden_layers,
            overlap=overlap,
            n_classes=n_classes,
            dropout=dropout,
            activation=activation
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encoder(x)
        logvar = torch.clamp(logvar, min=-5, max=5)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decoder(z)
        return reconstruction, mu, logvar
