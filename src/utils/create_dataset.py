import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
import os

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
    print('salva')
    X_df.to_csv('../data/demo_data_multiclass.csv',index=False)
    
    return X, y


class Create_Dataset(Dataset):
    def __init__(self, features):
        self.features = torch.FloatTensor(features)
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return self.features[idx],idx


import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def load_and_split_data(data_path, n_samples=None, n_features=None):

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

        X = pd.DataFrame(npz['X'], columns=npz['columns'])

        y = npz['y'] if 'y' in npz.files else None

    else:
        raise ValueError(f"Unsupported file extension: {file_ext}. Supported: .csv, .npz")

    if n_samples is not None:
        X = X.iloc[:n_samples]
        if y is not None:
            y = y[:n_samples]

    if n_features is not None:
        X = X.iloc[:, :n_features]

    if y is not None:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, stratify=y, test_size=0.2, random_state=12)
    else:
        X_train, X_test = train_test_split(
            X, test_size=0.2, random_state=12)
        y_train = y_test = None

    return X_train, X_test, y_train, y_test, X_train.shape[1]



def create_dataloaders(X_train, X_val, batch_size,num_workers):
    train_dataset = Create_Dataset(X_train)
    val_dataset = Create_Dataset(X_val)
    
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    
    return train_loader, val_loader



