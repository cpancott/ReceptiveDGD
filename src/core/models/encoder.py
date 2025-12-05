import torch
import torch.nn as nn
import torch.nn.functional as F

class ReceptiveEncoder(nn.Module):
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
        embed_dim=32,activation=None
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
        self.activation = activation
        if self.activation is None:
            self.activation = nn.GELU()

        self.main_length = window_size - overlap

        if self.n_classes > 1:
            self.embedding = nn.Embedding(n_classes, embed_dim)
        else:
            self.embedding = None

        self.weights = nn.Parameter(torch.randn(self.n_blocks, self.window_size))
        self.biases = nn.Parameter(torch.zeros(self.n_blocks))

        start_factor = 2 ** hidden_layers
        dims = [n_blocks]
        current_dim = latent_dim * start_factor
        dims.append(current_dim)

        for _ in range(hidden_layers):
            current_dim = max(latent_dim, current_dim // 2)
            dims.append(current_dim)
        dims[-1] = latent_dim

        layers = []
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(self.activation)
            layers.append(nn.Dropout(self.dropout))
        self.intermediate_layers = nn.Sequential(*layers)

        self.fc_mu = nn.Linear(latent_dim, latent_dim)
        self.fc_logvar = nn.Linear(latent_dim, latent_dim)

    def forward(self, x):
        batch_size, _ = x.shape
        device = x.device

        if self.n_classes > 1:
            x = x.long()
            x_emb = self.embedding(x)
            x_feat = x_emb.mean(dim=2)
        else:
            x_feat = x.float()

        processed = torch.zeros(batch_size, self.n_blocks, device=device)
        main_length = self.window_size - self.overlap

        for i in range(self.n_blocks):
            start_idx = i * main_length
            end_idx = min(start_idx + self.window_size, self.input_features)
            window = torch.zeros(batch_size, self.window_size, device=device)
            window[:, : end_idx - start_idx] = x_feat[:, start_idx:end_idx]
            processed[:, i] = torch.sum(window * self.weights[i], dim=1)

        processed = processed + self.biases
        processed = self.activation(processed)
        #processed = F.gelu(processed)
        hidden = self.intermediate_layers(processed)

        mu = self.fc_mu(hidden)
        logvar = self.fc_logvar(hidden)
        return mu, logvar

