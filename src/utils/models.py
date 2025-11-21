import math
import pickle
import torch.nn.functional as F
import torch
import torch.nn as nn
import torch.optim as optim
import sys
from dgd.latent import RepresentationLayer, GaussianMixture

class Receptive_Decoder(nn.Module):
    def __init__(self, input_features, output_features, n_blocks, window_size, overlap,
                 hidden_layers, dropout, n_classes):
        super().__init__()
        self.output_features = output_features
        self.input_features = input_features
        self.n_blocks = n_blocks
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
        layers += [nn.Linear(in_dim, self.n_blocks), nn.GELU()]
        self.intermediate_layers = nn.Sequential(*layers)

        self.weights = nn.Parameter(torch.randn(self.n_blocks, self.window_size))
        self.biases = nn.Parameter(torch.zeros(1, output_features, n_classes))

        if n_classes > 1:
            # Use lightweight per-feature, per-class affine instead of huge dense layer
            # Scale has shape (1, output_features, n_classes)
            self.classifier_scale = nn.Parameter(
                torch.ones(1, output_features, n_classes)
            )
        else:
            self.classifier_scale = None

    def forward(self, x):
        x = self.intermediate_layers(x)
        x = x.unsqueeze(2)
        weights = self.weights.unsqueeze(0)
        block_contributions = x * weights

        main_length = self.window_size - self.overlap
        total_output_length = main_length * self.n_blocks + self.overlap
        batch_size = x.size(0)
        device = x.device

        start_indices = torch.arange(self.n_blocks, device=device) * main_length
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

        if self.n_classes == 1:
            final_output = final_output + self.biases.squeeze(2)
            return final_output
        else:
            # Per-feature per-class affine: logits[b, i, c] = final_output[b, i]*scale[0,i,c] + bias[0,i,c]
            logits = final_output.unsqueeze(2) * self.classifier_scale + self.biases
            return logits

    
import torch
import torch.nn as nn
import torch.nn.functional as F


class Receptive_Encoder(nn.Module):
    def __init__(
        self,
        input_features,
        latent_dim,
        n_blocks,
        window_size,
        overlap,
        hidden_layers,
        dropout=0.2,
        n_classes=1,
        embed_dim=32,
    ):
        super().__init__()

        self.input_features = input_features
        self.latent_dim = latent_dim
        self.n_blocks = n_blocks
        self.window_size = window_size
        self.overlap = overlap
        self.dropout = dropout
        self.n_classes = n_classes
        self.embed_dim = embed_dim

        self.main_length = window_size - overlap

        # -------------------------
        # Embedding only if multi-class
        # -------------------------
        if self.n_classes > 1:
            # x will be integer labels in [0, n_classes-1]
            self.embedding = nn.Embedding(n_classes, embed_dim)
        else:
            # no embedding in single-class / continuous mode
            self.embedding = None

        # Per-block window weights & biases (same as your original idea)
        self.weights = nn.Parameter(torch.randn(self.n_blocks, self.window_size))
        self.biases = nn.Parameter(torch.zeros(self.n_blocks))

        # -------------------------
        # Hidden layers (same structure you had)
        # -------------------------
        start_factor = 2 ** hidden_layers

        dims = [n_blocks]
        current_dim = latent_dim * start_factor
        dims.append(current_dim)

        for _ in range(hidden_layers):
            current_dim = max(latent_dim, current_dim // 2)
            dims.append(current_dim)

        dims[-1] = latent_dim  # force final dim to latent_dim

        layers = []
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(self.dropout))

        self.intermediate_layers = nn.Sequential(*layers)

        # Latent projections
        self.fc_mu = nn.Linear(latent_dim, latent_dim)
        self.fc_logvar = nn.Linear(latent_dim, latent_dim)

    def forward(self, x):

        batch_size, input_len = x.shape
        device = x.device

        if self.n_classes > 1:
            x = x.long()
            x_emb = self.embedding(x)     

            x_feat = x_emb.mean(dim=2)     
        else:
            x_feat = x.float()             


        processed = torch.zeros(batch_size, self.n_blocks, device=device)

        for i in range(self.n_blocks):
            start_idx = i * self.main_length
            end_idx = min(start_idx + self.window_size, self.input_features)

            window = torch.zeros(batch_size, self.window_size, device=device)
            window[:, : end_idx - start_idx] = x_feat[:, start_idx:end_idx]

            processed[:, i] = torch.sum(window * self.weights[i], dim=1)

        processed = processed + self.biases
        processed = F.gelu(processed)

        hidden = self.intermediate_layers(processed)

        mu = self.fc_mu(hidden)
        logvar = self.fc_logvar(hidden)

        return mu, logvar



class Receptive_VAE(nn.Module):
    def __init__(self, input_features, latent_dim, n_blocks, window_size,hidden_layers, overlap,n_classes,dropout):
        super(Receptive_VAE, self).__init__()
        
        self.encoder = Receptive_Encoder(
            input_features=input_features,
            latent_dim=latent_dim,
            n_blocks=n_blocks,
            window_size=window_size,hidden_layers=hidden_layers,
            overlap=overlap,dropout=dropout
        )
        
        self.decoder = Receptive_Decoder(
            input_features=latent_dim,
            output_features=input_features,
            n_blocks=n_blocks,
            window_size=window_size,hidden_layers=hidden_layers,
            overlap=overlap,n_classes=n_classes,dropout=dropout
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
    def __init__(self, weights_0=None,weights_1=None,reduction='sum'):
        super(WeightedBCELoss, self).__init__()
        self.weights_0 = weights_0
        self.weights_1 = weights_1
        self.reduction=reduction


    def forward(self, y_pred, y_true):

        if self.weights_0 is None:
            self.weights_0=1
        if self.weights_1 is None:
            self.weights_1=1
        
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

