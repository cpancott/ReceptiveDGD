import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import os
import json

def generate_binary_high_dimensional_data(n_samples, n_features, n_spheres, std_dev, radius_coeff=1.0, threshold=0.5):
    
    """
    Generates binary data distributed across multiple spherical surfaces with different centers in a high-dimensional space.

    Parameters:
    - n_samples: total number of samples to generate
    - n_features: number of features (dimensions) of the space
    - n_spheres: number of spheres (clusters) to generate
    - std_dev: standard deviation of the Gaussian distribution around the spheres
    - sphere_radius: radius of the sphere (constant for all spheres)
    - threshold: the value used to threshold continuous values to binary (0 or 1)

    Returns:
    - X: the generated binary data, an array of shape (n_samples, n_features)
    - labels: an array with the cluster labels 
    """

    sphere_radius = radius_coeff * np.sqrt(n_features)
    samples_per_sphere = n_samples // n_spheres
    X = []
    labels = []

    for i in range(n_spheres):
        center = np.random.normal(0, 1, n_features)  
        center = center / np.linalg.norm(center) * sphere_radius  # Normalize to sphere radius

        for _ in range(samples_per_sphere):
            z = np.random.normal(0, std_dev, n_features)  # Gaussian noise
            point = (sphere_radius * (center + z)) / np.linalg.norm(center + z)  # Project to the sphere
            
            # Apply threshold to make data binary
            point_binary = (point > threshold).astype(int)
            X.append(point_binary)
            labels.append(i)

    X = np.array(X)
    labels = np.array(labels)

    X_df=pd.DataFrame(X)
    X_df['label']=labels

    os.makedirs('../data',exist_ok=True)
    X_df.to_csv('../data/demo_data.csv',index=False)

    return X, labels

def generate_multi_class_high_dimensional_data(n_samples=500, n_features=50000, n_clusters=5):
    values = [0, 1, 2]
    y = np.random.randint(0, n_clusters, size=n_samples)

    centroids = np.random.choice(values, size=(n_clusters, n_features))

    X = np.zeros((n_samples, n_features), dtype=int)
    for i in range(n_samples):
        cluster = y[i]
        noise = np.random.choice([-2, -1 , 0, 1,  2], size=n_features, p=[0.2,0.2,0.2,0.2,0.2])
        X[i] = np.clip(centroids[cluster] + noise, 0, 2)
    
    X_df=pd.DataFrame(X)
    X_df['label']=y
    os.makedirs('../data',exist_ok=True)
    X_df.to_csv('../data/demo_data_multiclass.csv',index=False)
    
    return X, y

def generate_continuous_high_dimensional_data(n_samples=500, n_features=5000, n_clusters=5, save_path='../data/'):
    y = np.random.randint(0, n_clusters, size=n_samples)

    centroids = np.random.uniform(-5, 5, size=(n_clusters, n_features)).astype(np.float32)

    noise = np.random.normal(0, 1, size=(n_samples, n_features)).astype(np.float32)
    X = centroids[y] + noise
    
    X_df = pd.DataFrame(X)
    X_df['label'] = y
    
    os.makedirs(save_path, exist_ok=True)
    # Salvataggio binario compresso per risparmiare spazio
    X_df.to_csv(os.path.join(save_path, 'demo_data_continuous.csv'), index=False)
    
    return X, y


class Create_Dataset(Dataset):
    """
    memory_mode:
        - 'float32'  -> comportamento normale
        - 'float16'  -> usa metà RAM, nessuna perdita seria di precisione
        - 'uint8'    -> usa 4x meno RAM, ma solo se i dati sono interi/binary
    """
    def __init__(self, features, memory_mode='float32'):

        if memory_mode == 'float32':
            self.x = torch.tensor(features, dtype=torch.float32)

        elif memory_mode == 'float16':
            self.x = torch.tensor(features, dtype=torch.float16)

        elif memory_mode == 'uint8':
            self.x = torch.tensor(features, dtype=torch.uint8)

        else:
            raise ValueError("memory_mode must be 'float32', 'float16', or 'uint8'")

        self.memory_mode = memory_mode

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        # Convertiamo sempre a float32 per il modello
        return self.x[idx].to(torch.float32), idx



def _read_dataset(data_path=None, n_samples=None, n_features=None, data_name=None):
    """
    Carica un dataset da CSV, NPZ o dal dataset ICGC.
    Se data_name=='icgc', carica il dataset ICGC locale con Primary_site come label.
    """
    if data_name == 'icgc':
        # Caricamento dataset ICGC
        tumor_df = pd.DataFrame(np.load(f'{data_path}/ICGC_binary_data.npy'))

        with open(f'{data_path}/ICGC_binary_index.json', 'r') as f:
            ID_tumor = json.load(f)

        with open(f'{data_path}/ICGC_binary_columns.json', 'r') as f:
            column_mapping = json.load(f)

        with open(f'{data_path}/donor_type_mapping_binary.json', 'r') as f:
            donor_type_dict = json.load(f)

        tumor_df.index = ID_tumor['index']
        tumor_df['Primary_site'] = tumor_df.index.map(donor_type_dict)

        columns = list(column_mapping['columns'])
        columns.append("Primary_site")
        tumor_df.columns = columns
        tumor_df.rename(columns={'MT': 'M'}, inplace=True)

        X = tumor_df.drop('Primary_site', axis=1)
        y = tumor_df['Primary_site']

    else:
        # Logica originale per CSV/NPZ
        file_ext = os.path.splitext(data_path)[-1]

        if file_ext == '.csv':
            X = pd.read_csv(data_path)

            if 'label' in X.columns:
                y = X['label']
                X = X.drop('label', axis=1)
            else:
                y = None

        elif file_ext == '.npz':
            npz = np.load(data_path, allow_pickle=True)
            X = pd.DataFrame(npz['X'])
            y = npz['y'] if 'y' in npz.files else None

        else:
            raise ValueError(f"Unsupported file extension: {file_ext}")

    # Limita righe/colonne se richiesto
    if n_samples is not None:
        X = X.iloc[:n_samples]
        if y is not None:
            y = y[:n_samples]

    if n_features is not None:
        X = X.iloc[:, :n_features]

    return X, y

def normalize_1kpg_continuous(train_df, val_df, test_df=None, eps=1e-8):
    """Normalize 0/1/2 genotypes using allele frequency estimated on train."""
    train_arr = train_df.to_numpy(dtype=np.float32, copy=False)
    val_arr = val_df.to_numpy(dtype=np.float32, copy=False)

    p = train_arr.mean(axis=0, dtype=np.float64).astype(np.float32) / np.float32(2.0)
    denom = np.sqrt(np.float32(2.0) * p * (np.float32(1.0) - p) + np.float32(eps)).astype(np.float32)

    train_norm = (train_arr - (np.float32(2.0) * p)) / denom
    val_norm = (val_arr - (np.float32(2.0) * p)) / denom

    if test_df is None:
        return train_norm.astype(np.float32, copy=False), val_norm.astype(np.float32, copy=False)

    test_arr = test_df.to_numpy(dtype=np.float32, copy=False)
    test_norm = (test_arr - (np.float32(2.0) * p)) / denom
    return (
        train_norm.astype(np.float32, copy=False),
        val_norm.astype(np.float32, copy=False),
        test_norm.astype(np.float32, copy=False),
    )

def load_and_split_data(
    data_path, 
    split_mode="train_val", 
    val_size=0.2,
    test_size=0.1,
    n_samples=None,
    n_features=None,data_name=None
):
    X, y = _read_dataset(data_path, n_samples=n_samples, n_features=n_features,data_name=data_name)
    has_labels = y is not None

    if split_mode == "train_val":
        if has_labels:
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=val_size, stratify=y, random_state=12
            )
        else:
            X_train, X_val = train_test_split(
                X, test_size=val_size, random_state=12
            )
            y_train = y_val = None
        if getattr(X_train, 'shape', None) is not None and '1kpg_continuous' in str(data_path):
            X_train, X_val = normalize_1kpg_continuous(X_train, X_val)
        return X_train, X_val, y_train, y_val, X_train.shape[1]

    elif split_mode == "train_val_test":
        # First split: temp + test
        if has_labels:
            X_temp, X_test, y_temp, y_test = train_test_split(
                X, y, test_size=test_size, stratify=y, random_state=12
            )
            strat_temp = y_temp
        else:
            X_temp, X_test = train_test_split(
                X, test_size=test_size, random_state=12
            )
            y_temp = y_test = None
            strat_temp = None

        val_ratio = val_size / (1 - test_size)

        if has_labels:
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp, test_size=val_ratio, stratify=strat_temp, random_state=12
            )
        else:
            X_train, X_val = train_test_split(
                X_temp, test_size=val_ratio, random_state=12
            )
            y_train = y_val = None

        if '1kpg_continuous' in str(data_path):
            X_train, X_val, X_test = normalize_1kpg_continuous(X_train, X_val, X_test)

        return X_train, X_val, X_test, y_train, y_val, y_test, X_train.shape[1]

    else:
        raise ValueError("split_mode must be 'train_val' or 'train_val_test'")


def load_dataset_only(data_path=None, n_samples=None, n_features=None, data_name=None):
    X, y = _read_dataset(data_path, n_samples=n_samples, n_features=n_features, data_name=data_name)
    return X, y, X.shape[1]

def create_dataloaders(X_train, X_val, X_test=None, batch_size=32, num_workers=0):
    train_loader = DataLoader(Create_Dataset(X_train), batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(Create_Dataset(X_val), batch_size=batch_size, shuffle=False)

    if X_test is not None:
        test_loader = DataLoader(Create_Dataset(X_test), batch_size=batch_size, shuffle=False)
        return train_loader, val_loader, test_loader

    return train_loader, val_loader




