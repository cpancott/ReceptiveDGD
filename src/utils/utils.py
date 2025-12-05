import ast
import math
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

def compute_decoder_params(output_features, window_size, overlap):

    if window_size > output_features:
        return 1, window_size - output_features 

    if overlap >= window_size:
        raise ValueError("Overlap must be smaller than window size")

    num_neurons = math.ceil((output_features - window_size) / (window_size - overlap)) + 1
    total_length_needed = (window_size - overlap) * (num_neurons - 1) + window_size
    padding_needed = max(0, total_length_needed - output_features)

    return num_neurons, padding_needed


def PCA_latent(rep_train, rep_val, y_train=None, y_val=None, dir_to_save='./', model='dgd'):


    if model=='dgd':
        pca = PCA(n_components=2)  # Reduce to 2 components (for 2D plotting)
        train_lat = pca.fit_transform(rep_train.z.detach().cpu().numpy())
        val_lat = pca.transform(rep_val.z.detach().cpu().numpy())  # Use transform to apply the same PCA
    else:
        pca = PCA(n_components=2)  # Reduce to 2 components (for 2D plotting)
        train_lat = pca.fit_transform(rep_train)
        val_lat = pca.transform(rep_val)  # Use transform to apply the same PCA

    df_train = pd.DataFrame({
        "Dim 1": train_lat[:, 0],
        "Dim 2": train_lat[:, 1]
    })

    df_val = pd.DataFrame({
        "Dim 1": val_lat[:, 0],
        "Dim 2": val_lat[:, 1]
    })

    # Add label columns if available
    if y_train is not None:
        df_train['label'] = list(y_train)
    else:
        df_train['label'] = 'no_label'

    if y_val is not None:
        df_val['label'] = list(y_val)
    else:
        df_val['label'] = 'no_label'

    # Determine labels
    all_labels = pd.concat([df_train['label'], df_val['label']]).unique()
    sorted_labels = [label for label in all_labels]
    palette = sns.color_palette("hls", len(sorted_labels))
    label_palette = dict(zip(sorted_labels, palette))

    # Plotting
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), constrained_layout=True)

    sns.scatterplot(x="Dim 1", y="Dim 2", hue='label', data=df_train,
                    palette=label_palette, ax=axes[0], s=50,
                    edgecolor='gray', linewidth=0.4)

    sns.scatterplot(x="Dim 1", y="Dim 2", hue='label', data=df_val,
                    palette=label_palette, ax=axes[1], s=50,
                    edgecolor='gray', linewidth=0.4)

    # Remove duplicate legends if only 'no_label' exists
    if not (y_train is None and y_val is None):
        axes[0].get_legend().remove()
        axes[1].get_legend().remove()

        legend_elements = [plt.Line2D([0], [0], marker='o', color='w', label=label,
                                      markerfacecolor=label_palette[label], markeredgecolor='gray',
                                      markersize=10, markeredgewidth=0.5)
                           for label in sorted_labels]
        fig.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.12, 1), title='Label')
    else:
        # No labels: remove legends
        axes[0].legend_.remove()
        axes[1].legend_.remove()

    # Grid and titles
    axes[0].grid()
    axes[1].grid()
    axes[0].set_title('Train')
    axes[1].set_title('Validation')

    # Save
    plt.savefig(f'{dir_to_save}/PCA_latent.png', bbox_inches='tight')
    plt.close()

def TSNE_latent(rep_train, rep_val, y_train=None, y_val=None, dir_to_save='./', model='dgd'):
    

    if model=='dgd':
        perplexity = min(30, (len(rep_val.z.detach().cpu().numpy()) - 1) // 3)
        tsne = TSNE(n_components=2, learning_rate='auto', init='pca', perplexity=perplexity)
        train_lat = tsne.fit_transform(rep_train.z.detach().cpu().numpy())
        val_lat = tsne.fit_transform(rep_val.z.detach().cpu().numpy())  # TSNE does not support transform()
    else:
        perplexity = min(30, (len(rep_val) - 1) // 3)
        tsne = TSNE(n_components=2, learning_rate='auto', init='pca', perplexity=perplexity)
        train_lat = tsne.fit_transform(rep_train)
        val_lat = tsne.fit_transform(rep_val)  # TSNE does not support transform()

    df_train = pd.DataFrame({
        "Dim 1": train_lat[:, 0],
        "Dim 2": train_lat[:, 1]
    })

    df_val = pd.DataFrame({
        "Dim 1": val_lat[:, 0],
        "Dim 2": val_lat[:, 1]
    })

    # Add label columns if available
    if y_train is not None:
        df_train['label'] = list(y_train)
    else:
        df_train['label'] = 'no_label'

    if y_val is not None:
        df_val['label'] = list(y_val)
    else:
        df_val['label'] = 'no_label'

    # Determine labels
    all_labels = pd.concat([df_train['label'], df_val['label']]).unique()
    sorted_labels = [label for label in all_labels]
    palette = sns.color_palette("hls", len(sorted_labels))
    label_palette = dict(zip(sorted_labels, palette))

    # Plotting
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), constrained_layout=True)

    sns.scatterplot(x="Dim 1", y="Dim 2", hue='label', data=df_train,
                    palette=label_palette, ax=axes[0], s=50,
                    edgecolor='gray', linewidth=0.4)

    sns.scatterplot(x="Dim 1", y="Dim 2", hue='label', data=df_val,
                    palette=label_palette, ax=axes[1], s=50,
                    edgecolor='gray', linewidth=0.4)

    # Remove duplicate legends if only 'no_label' exists
    if not (y_train is None and y_val is None):
        axes[0].get_legend().remove()
        axes[1].get_legend().remove()

        legend_elements = [plt.Line2D([0], [0], marker='o', color='w', label=label,
                                      markerfacecolor=label_palette[label], markeredgecolor='gray',
                                      markersize=10, markeredgewidth=0.5)
                           for label in sorted_labels]
        fig.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.12, 1), title='Label')
    else:
        axes[0].legend_.remove()
        axes[1].legend_.remove()

    # Grid and titles
    axes[0].grid()
    axes[1].grid()
    axes[0].set_title('Train')
    axes[1].set_title('Validation')

    # Save
    plt.savefig(f'{dir_to_save}/TSNE_latent.png', bbox_inches='tight')
    plt.close()

def plot_losses(file,dir_to_save,model):
    # plot two subplots train-val rec and train-val gmm 
    # losses are stored in a pickle file
    import pickle

    with open(file, 'rb') as f:
        history = pickle.load(f)
    
    if model in ['dgd','vae']:

        if model=='dgd':
            train_losses_rec = history['train_history_rec']
            val_losses_rec = history['val_history_rec']
            train_losses_reg = history['train_history_gmm']
            val_losses_reg = history['val_history_gmm']

        elif model=='vae':
            train_losses_rec = history['train_history_rec']
            val_losses_rec = history['val_history_rec']
            train_losses_reg = history['train_history_kl']
            val_losses_reg = history['val_history_kl']

        fig, axes = plt.subplots(1, 2, figsize=(16, 6), constrained_layout=True)
        axes[0].plot(train_losses_rec, label='Train Reconstruction Loss')
        axes[0].plot(val_losses_rec, label='Validation Reconstruction Loss')
        axes[0].set_title('Reconstruction Loss over Epochs')
        axes[0].set_xlabel('Epochs')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid()

        axes[1].plot(train_losses_reg, label='Train Regularization Loss')
        axes[1].plot(val_losses_reg, label='Validation Regularization Loss')
        axes[1].set_title('Regularization Loss over Epochs')
        axes[1].set_xlabel('Epochs')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid()
    
    else:
        train_losses_rec = history['train_history_rec']
        val_losses_rec = history['val_history_rec']

        plt.figure(figsize=(8, 6))
        plt.plot(train_losses_rec, label='Train Reconstruction Loss')
        plt.plot(val_losses_rec, label='Validation Reconstruction Loss')
        plt.title('Reconstruction Loss over Epochs')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid()

    plt.savefig(f'{dir_to_save}/losses.png', bbox_inches='tight')
    plt.close()


def parse_activation(activation_str):
    import torch.nn as nn

    if activation_str is None:
        return nn.GELU()
    
    activations = {
        'relu': nn.ReLU(),
        'gelu': nn.GELU(),
        'leaky_relu': nn.LeakyReLU(),
        'sigmoid': nn.Sigmoid(),
        'tanh': nn.Tanh(),
        'elu': nn.ELU(),
        'selu': nn.SELU(),
        'softplus': nn.Softplus()
    }

    activation = activations.get(activation_str.lower())
    if activation is None:
        raise ValueError(f"Unsupported activation function: {activation_str}. Supported: {list(activations.keys())}")

    return activation


def _features_to_numpy(features):
    if hasattr(features, 'to_numpy'):
        return features.to_numpy(copy=False)
    return np.asarray(features)


def compute_balanced_class_weights(data_type, features, n_classes):
    values = _features_to_numpy(features)
    if data_type == 'binary':
        positives = np.count_nonzero(values)
        total = values.size
        negatives = total - positives
        if positives == 0 or negatives == 0:
            warnings.warn('balance requested for binary data but one class has zero frequency; using weight 1.0.')
            return 1.0
        return float(negatives / positives)

    if data_type == 'categorical':
        if n_classes <= 0:
            raise ValueError('For categorical data you must specify --n_classes > 0 to balance classes.')
        flattened = np.asarray(values).reshape(-1)
        if flattened.size == 0:
            warnings.warn('balance requested with empty training data; using uniform weights.')
            return np.ones(n_classes, dtype=np.float32)
        categorical = flattened.astype(int, copy=False)
        if (categorical < 0).any() or (categorical >= n_classes).any():
            raise ValueError('Categorical features contain values outside the expected [0, n_classes) range.')
        counts = np.bincount(categorical, minlength=n_classes)
        weights = np.zeros(n_classes, dtype=np.float32)
        total = counts.sum()
        for idx, count in enumerate(counts):
            if count == 0:
                warnings.warn(f'Class {idx} absent in training data; assigning weight 0.0.')
                weights[idx] = 0.0
            else:
                weights[idx] = total / (n_classes * count)
        return weights

    warnings.warn('balance requested for continuous data; ignoring and using weight 1.0.')
    return 1.0


def parse_literal_class_weights(token):
    try:
        parsed = ast.literal_eval(token)
    except (ValueError, SyntaxError):
        return None
    if parsed is None:
        return None
    if isinstance(parsed, (int, float)):
        return float(parsed)
    if isinstance(parsed, (list, tuple)):
        try:
            return [float(x) for x in parsed]
        except (TypeError, ValueError):
            return None
    if isinstance(parsed, dict):
        converted = {}
        for key, value in parsed.items():
            try:
                converted[key] = float(value)
            except (TypeError, ValueError):
                return None
        return converted
    return None


def _normalize_class_weights(value, data_type, n_classes):
    if isinstance(value, (int, float)):
        if data_type == 'categorical':
            return [float(value)] * n_classes
        return float(value)
    if isinstance(value, tuple):
        return [_normalize_class_weights(v, 'numeric', n_classes) for v in value]
    return value


def resolve_class_weights(raw_value, data_type, features, n_classes):
    if raw_value is None:
        return None
    if isinstance(raw_value, str):
        token = raw_value.strip()
        if token.lower() == 'balance':
            weights = compute_balanced_class_weights(data_type, features, n_classes)
            print(f'Using balanced class weights: {weights}')
            return weights
        literal_value = parse_literal_class_weights(token)
        if literal_value is not None:
            return _normalize_class_weights(literal_value, data_type, n_classes)
        try:
            numeric_value = float(token)
        except ValueError:
            warnings.warn(f'Could not parse class_weights "{raw_value}"; defaulting to 1.0.')
            numeric_value = 1.0
        return _normalize_class_weights(numeric_value, data_type, n_classes)
    return _normalize_class_weights(raw_value, data_type, n_classes)