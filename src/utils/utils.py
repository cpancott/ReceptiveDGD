import math
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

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