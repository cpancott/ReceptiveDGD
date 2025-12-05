import torch
import torch.nn as nn
import torch.nn.functional as F

class ReceptiveDecoder(nn.Module):
    def __init__(self, input_features, output_features, n_blocks, window_size, overlap,
                 hidden_layers, dropout, n_classes,activation=None):
        super().__init__()
        self.output_features = output_features
        self.input_features = input_features
        self.n_blocks = n_blocks
        self.window_size = window_size
        self.overlap = overlap
        self.dropout = dropout
        self.hidden_layers = hidden_layers
        self.n_classes = n_classes
        self.activation = activation

        if self.activation is None:
            self.activation = nn.GELU()

        layers = []
        in_dim = input_features
        for _ in range(int(hidden_layers)):
            out_dim = in_dim * 2
            layers += [nn.Linear(in_dim, out_dim), self.activation, nn.Dropout(self.dropout)]
            in_dim = out_dim
        layers += [nn.Linear(in_dim, self.n_blocks), self.activation]
        self.intermediate_layers = nn.Sequential(*layers)

        self.weights = nn.Parameter(torch.randn(self.n_blocks, self.window_size))
        self.biases = nn.Parameter(torch.zeros(1, output_features, n_classes))

        if n_classes > 1:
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
            logits = final_output.unsqueeze(2) * self.classifier_scale + self.biases
            return logits
