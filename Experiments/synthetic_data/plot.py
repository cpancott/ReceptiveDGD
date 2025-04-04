import matplotlib.pyplot as plt
import numpy as np
import pickle
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

def plot_loss(path='./',dir_to_save='./',model='dgd'):
    """
    Plots the training and validation loss for reconstruction and penalty losses
    for both DGD and VAE models.
    """

    # Load the pickle file
    with open(f'{path}/complete_loss_history.pkl', 'rb') as file:
        losses = pickle.load(file)
 
    # Creazione dei grafici
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Primo grafico: train_history_rec e train_history_gmm
    axes[0].plot(losses['train_history_rec'], label="train_history_rec")
    axes[0].plot(losses['val_history_rec'], label="val_history_rec")
    axes[0].set_title("MSE")
    axes[0].legend()

    if model=='dgd':
        axes[1].plot(losses['train_history_gmm'], label="train_history_gmm")
        axes[1].plot(losses['val_history_gmm'], label="val_history_gmm")
        axes[1].set_title("GMM")    
    else:
        axes[1].plot(losses['train_history_kl'], label="train_history_kl")
        axes[1].plot(losses['val_history_kl'], label="val_history_kl")
        axes[1].set_title("KL Loss") 

    axes[1].legend()

    plt.tight_layout()
    plt.savefig(f'{dir_to_save}/losses_complete.png',dpi=400)
    plt.show()


def plot_complete_loss(path='./', dir_to_save='./', model='dgd'):
    """
    Plots the total loss for both DGD and VAE models.
    """
    with open(f'{path}/complete_loss_history.pkl', 'rb') as file:
        losses = pickle.load(file)
 
    if model=='dgd':
        train_total_loss = np.array(losses['train_history_rec']) + np.array(losses['train_history_gmm'])
        val_total_loss = np.array(losses['val_history_rec']) + np.array(losses['val_history_gmm'])
    else:
        train_total_loss = np.array(losses['train_history_rec']) + np.array(losses['train_history_kl'])
        val_total_loss = np.array(losses['val_history_rec']) + np.array(losses['val_history_kl'])


    fig, axes = plt.subplots(1, 1, figsize=(15, 5))

    axes.plot(train_total_loss, label="train")
    axes.plot(val_total_loss, label="validation")
    axes.set_title("Total Loss")
    axes.legend()

    plt.tight_layout()
    plt.savefig(f'{dir_to_save}/Total_loss.png', dpi=400)
    plt.show()


def plot_pca(data, labels, title, directory):
    """
    Plots PCA of the data with different colors for each cluster.
    """

    pca = PCA(n_components=2)
    pca_data = pca.fit_transform(data)
    plt.figure(figsize=(8, 6))
    
    # Create scatter plot with unique colors for each label
    unique_labels = np.unique(labels)
    for label in unique_labels:
        mask = labels == label
        plt.scatter(pca_data[mask, 0], pca_data[mask, 1], 
                   label=f'Cluster {label}', s=30)
    
    plt.legend()
    plt.title(title)
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.savefig(f"{directory}/{title.replace(' ', '_')}.png")
    plt.show()


def plot_tsne(data, labels, title, directory):
    """
    Plots t-SNE of the data with different colors for each cluster.
    """

    perplexity=100
    if len(data)<=100 : perplexity=10 
    tsne = TSNE(n_components=2,perplexity=perplexity)
    tsne_data = tsne.fit_transform(data)
    plt.figure(figsize=(8, 6))
    
    unique_labels = np.unique(labels)
    for label in unique_labels:
        mask = labels == label
        plt.scatter(tsne_data[mask, 0], tsne_data[mask, 1], 
                   label=f'Cluster {label}', s=30)
    
    plt.legend()
    plt.title(title)
    plt.xlabel("TSNE Component 1")
    plt.ylabel("TSNE Component 2")
    plt.savefig(f"{directory}/{title.replace(' ', '_')}.png")
    plt.show()
