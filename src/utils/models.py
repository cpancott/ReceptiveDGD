import math
import pickle
import torch.nn.functional as F
import torch
import torch.nn as nn
import torch.optim as optim
import sys
from dgd.latent import RepresentationLayer, GaussianMixture

class Receptive_Decoder(nn.Module):
    def __init__(self, input_features, output_features, intermediate_dim, window_size, overlap,
                 hidden_layers, dropout=0.2, n_classes=3):
        super().__init__()
        self.output_features = output_features
        self.input_features = input_features
        self.intermediate_dim = intermediate_dim
        self.window_size = window_size
        self.overlap = overlap
        self.dropout = dropout
        self.hidden_layers = hidden_layers
        self.n_classes = n_classes

        layers = []
        in_dim = input_features
        for i in range(int(hidden_layers)):
            out_dim = in_dim * 2
            layers += [nn.Linear(in_dim, out_dim), nn.GELU(), nn.Dropout(self.dropout)]
            in_dim = out_dim
        layers += [nn.Linear(in_dim, self.intermediate_dim), nn.GELU()]
        self.intermediate_layers = nn.Sequential(*layers)

        self.weights = nn.Parameter(torch.randn(self.intermediate_dim, self.window_size))
        self.biases = nn.Parameter(torch.zeros(1, output_features, n_classes))

        self.classifier = nn.Linear(output_features, output_features * n_classes)

    def forward(self, x):
        x = self.intermediate_layers(x)
        x = x.unsqueeze(2)
        weights = self.weights.unsqueeze(0)
        block_contributions = x * weights

        main_length = self.window_size - self.overlap
        total_output_length = main_length * self.intermediate_dim + self.overlap
        batch_size = x.size(0)
        device = x.device

        start_indices = torch.arange(self.intermediate_dim, device=device) * main_length
        block_positions = torch.arange(self.window_size, device=device)
        idx = (start_indices.unsqueeze(1) + block_positions.unsqueeze(0)).unsqueeze(0).expand(batch_size, -1, -1)
        idx = idx.reshape(batch_size, -1)
        block_contributions = block_contributions.reshape(batch_size, -1)

        final_output = torch.zeros(batch_size, total_output_length, device=device)
        final_output = final_output.scatter_add(1, idx, block_contributions)

        if final_output.size(1) > self.output_features:
            final_output = final_output[:, :self.output_features]
        elif final_output.size(1) < self.output_features:
            pad = torch.zeros((batch_size, self.output_features - final_output.size(1)), device=device)
            final_output = torch.cat([final_output, pad], dim=1)

        logits = self.classifier(final_output)
        logits = logits.view(batch_size, self.output_features, self.n_classes)
        logits = logits + self.biases
        return logits

class Receptive_Decoder_(nn.Module):
    def __init__(self, input_features, output_features, intermediate_dim, window_size, overlap, hidden_layers, dropout=0.2):
        super(Receptive_Decoder_, self).__init__()
        self.output_features = output_features
        self.input_features = input_features
        self.intermediate_dim = intermediate_dim
        self.window_size = window_size
        self.overlap = overlap
        self.dropout = dropout
        self.hidden_layers = hidden_layers

        layers = []
        in_dim = input_features

        for i in range(int(hidden_layers)):
            out_dim = in_dim * 2  
            layers.extend([
                nn.Linear(in_dim, out_dim),
                nn.GELU(),
                nn.Dropout(self.dropout)
            ])
            in_dim = out_dim  

        layers.extend([
            nn.Linear(in_dim, self.intermediate_dim),
            nn.GELU()
        ])

        self.intermediate_layers = nn.Sequential(*layers)
        self.weights = nn.Parameter(torch.randn(self.intermediate_dim, self.window_size))
        self.biases = nn.Parameter(torch.zeros(1,self.output_features))

    def forward(self, x):
        # Apply intermediate layers to x
        x = self.intermediate_layers(x)  # Shape: (batch_size, intermediate_dim)

        # Compute block contributions
        x = x.unsqueeze(2)  # Shape: (batch_size, intermediate_dim, 1)
        weights = self.weights.unsqueeze(0)  # Shape: (1, intermediate_dim, window_size)
        block_contributions = x * weights    # Shape: (batch_size, intermediate_dim, window_size)

        # Calculate main_length and total_output_length
        main_length = self.window_size - self.overlap
        total_output_length = main_length * self.intermediate_dim + self.overlap

        # Prepare indices for assembling the final output
        batch_size = x.size(0)
        device = x.device

        # Compute the starting indices for each block
        start_indices = torch.arange(self.intermediate_dim, device=device) * main_length  # Shape: (intermediate_dim,)
        # Compute the indices for each position within a block
        block_positions = torch.arange(self.window_size, device=device)  # Shape: (window_size,)

        # Compute the indices for scattering
        idx = start_indices.unsqueeze(1) + block_positions.unsqueeze(0)  # Shape: (intermediate_dim, window_size)
        idx = idx.unsqueeze(0).expand(batch_size, -1, -1)  # Shape: (batch_size, intermediate_dim, window_size)


        # Flatten idx and block_contributions for scatter_add
        idx = idx.reshape(batch_size, -1)  # Shape: (batch_size, intermediate_dim * window_size)
        block_contributions = block_contributions.reshape(batch_size, -1)  # Shape: (batch_size, intermediate_dim * window_size)

        # Initialize the final output tensor
        final_output = torch.zeros(batch_size, total_output_length, device=device)

        # Use scatter_add to assemble the final output
        final_output = final_output.scatter_add(1, idx, block_contributions)

        # Adjust the final output to match output_features

        if final_output.size(1) > self.output_features:
            final_output = final_output[:, :self.output_features] + self.biases # Truncate
        elif final_output.size(1) < self.output_features:
            padding = torch.zeros((batch_size, self.output_features - final_output.size(1)), device=device)
            final_output = torch.cat([final_output, padding], dim=1)  + self.biases # Pad with zeros

        return final_output
    
class Receptive_Encoder(nn.Module):
    def __init__(self, input_features, latent_dim, intermediate_dim, window_size, overlap,
                 hidden_layers, dropout=0.2):
        super(Receptive_Encoder, self).__init__()
        self.input_features = input_features
        self.latent_dim = latent_dim
        self.intermediate_dim = intermediate_dim
        self.window_size = window_size
        self.overlap = overlap
        self.dropout = dropout
        
        self.main_length = window_size - overlap
        self.weights = nn.Parameter(torch.randn(self.intermediate_dim, self.window_size))
        self.biases = nn.Parameter(torch.zeros(self.intermediate_dim))

        start_factor = 2 ** hidden_layers

        dims = [intermediate_dim]
        current_dim = latent_dim * start_factor

        dims.append(current_dim)

        for _ in range(hidden_layers):
            current_dim = max(latent_dim, current_dim // 2)
            dims.append(current_dim)

        dims[-1] = latent_dim

        layers = []
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(self.dropout))

        self.intermediate_layers = nn.Sequential(*layers)

        self.fc_mu = nn.Linear(latent_dim, latent_dim)
        self.fc_logvar = nn.Linear(latent_dim, latent_dim)

    def forward(self, x):
        batch_size = x.size(0)
        device = x.device
        
        processed = torch.zeros(batch_size, self.intermediate_dim, device=device)
        
        for i in range(self.intermediate_dim):
            start_idx = i * self.main_length
            end_idx = min(start_idx + self.window_size, self.input_features)
            
            window = torch.zeros(batch_size, self.window_size, device=device)
            window[:, :end_idx - start_idx] = x[:, start_idx:end_idx]
            
            processed[:, i] = torch.sum(window * self.weights[i], dim=1)
        
        processed = processed + self.biases
        processed = F.gelu(processed)
        
        hidden = self.intermediate_layers(processed)
        
        mu = self.fc_mu(hidden)
        logvar = self.fc_logvar(hidden)

        return mu, logvar


class Receptive_VAE(nn.Module):
    def __init__(self, input_features, latent_dim, intermediate_dim, window_size,hidden_layers, overlap,n_classes):
        super(Receptive_VAE, self).__init__()
        
        self.encoder = Receptive_Encoder(
            input_features=input_features,
            latent_dim=latent_dim,
            intermediate_dim=intermediate_dim,
            window_size=window_size,hidden_layers=hidden_layers,
            overlap=overlap
        )
        
        self.decoder = Receptive_Decoder(
            input_features=latent_dim,
            output_features=input_features,
            intermediate_dim=intermediate_dim,
            window_size=window_size,hidden_layers=hidden_layers,
            overlap=overlap,n_classes=n_classes
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encoder(x)
        logvar=torch.clamp(logvar, min=-5, max=5)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decoder(z)
        return reconstruction, mu, logvar



class WeightedBCELoss(nn.Module):
    def __init__(self, weights_0=1,weights_1=10,reduction='sum'):
        super(WeightedBCELoss, self).__init__()
        self.weights_0 = weights_0
        self.weights_1 = weights_1
        self.reduction=reduction


    def forward(self, y_pred, y_true):

        bce_loss = nn.functional.binary_cross_entropy_with_logits(y_pred, y_true, reduction=self.reduction)
        weights = self.weights_0 * (1 - y_true) + self.weights_1 * y_true
        weighted_loss = weights * bce_loss
        return weighted_loss.sum()
    
class Weighted_CrossEntropyLoss(nn.Module):
    def __init__(self, weights=None, reduction='sum'):
        super(Weighted_CrossEntropyLoss, self).__init__()
        self.weights = weights
        self.reduction = reduction

    def forward(self, y_pred, y_true):
        """
        y_pred: logits grezzi (non passare softmax o log_softmax!)
        y_true: indici delle classi corrette (tensor di interi)
        """
        y_pred = y_pred.permute(0, 2, 1)
        ce_loss = F.cross_entropy(
            y_pred,
            y_true,
            weight=self.weights,
            reduction=self.reduction
        )
        return ce_loss
    
    
def KL_Loss(reconstruction,x,mu,logvar,beta=0.0):
    """
    Compute KL_Loss for VAE 
    """
    
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

    return beta*kl_loss

