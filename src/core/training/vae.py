import torch
import os
import pickle
from tqdm import tqdm
from utils.loss_factory import get_recon_loss, KL_Loss
from utils.utils import get_beta
import numpy as np


def train_vae(model, train_loader, val_loader, learning_rate=1e-3, n_epochs=100, directory='./', device='cuda:0',
              class_weights=10, n_classes=1, data_type='binary', loss_override='', beta=0,sample_weights=None,
              save_checkpoints=True, kl_warmup=False, kl_warmup_epochs=100):
    optim = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    loss_func = get_recon_loss(data_type=data_type, n_classes=n_classes, class_weights=class_weights, override=loss_override,sample_weights=sample_weights)
    use_non_blocking = str(device).startswith('cuda')

    train_history_rec, val_history_rec = [], []
    train_history_kl, val_history_kl = [], []

    best_val_loss = float('inf')
    early_stopping_patience = 10
    patience = 0
    stop_training = False

    for epoch in range(n_epochs):
        if stop_training:
            break
        train_recon = 0
        train_kl = 0
        val_recon = 0
        val_kl = 0
        beta_t = get_beta(epoch, beta, warmup=kl_warmup, warmup_epochs=kl_warmup_epochs)
        print(f'Epoch {epoch+1}/{n_epochs} (beta={beta_t:.4f})')
        train_progress_bar = tqdm(train_loader, desc=f'Training Epoch {epoch+1}', leave=False)

        for i, (x, index) in enumerate(train_progress_bar):
            optim.zero_grad()
            if data_type == 'categorical':
                x = x.long()
            else:
                x = x.float()
            x = x.to(device, non_blocking=use_non_blocking)
            y, mu, logvar = model(x)
            recon_loss = loss_func(y, x) 
            distrib_loss = KL_Loss(y, x, mu, logvar)
            recon_loss_norm = recon_loss / x.shape[0]
            distrib_loss_norm = distrib_loss / x.shape[0]
            loss = recon_loss_norm + beta_t * distrib_loss_norm
            if torch.isnan(loss):
                print(f'NaN detected at epoch {epoch}, batch {i}. Stopping training.')
                stop_training = True
                break
            loss.backward()
            optim.step()
            train_recon += recon_loss
            train_kl += beta_t * distrib_loss
            train_progress_bar.set_postfix({
                'Reconstruction Loss': recon_loss_norm.item(),
                'KL Loss': (beta_t * distrib_loss_norm).item(),
            })

        d = len(train_loader.dataset)
        train_history_rec.append(train_recon.item() / d)
        train_history_kl.append(train_kl.item() / d)
        print(f'Epoch {epoch+1} Train - Reconstruction: {train_recon.item()/d:.4f} , KL Loss: {train_kl.item()/d:.4f}')

        model.eval()
        with torch.no_grad():
            val_progress_bar = tqdm(val_loader, desc=f'Validation Epoch {epoch+1}', leave=False)
            for i, (x_val, index_rep) in enumerate(val_progress_bar):
                if data_type == 'categorical':
                    x_val = x_val.long()
                else:
                    x_val = x_val.float()
                x_val = x_val.to(device, non_blocking=use_non_blocking)
                y_val, mu_val, logvar_val = model(x_val)
                recon_loss = loss_func(y_val, x_val) 
                distrib_loss = KL_Loss(y_val, x_val, mu_val, logvar_val)
                recon_loss_norm = recon_loss / x_val.shape[0]
                distrib_loss_norm = distrib_loss / x_val.shape[0]
                val_loss = recon_loss_norm + beta_t * distrib_loss_norm
                val_recon += recon_loss
                val_kl += beta_t * distrib_loss
                val_progress_bar.set_postfix({
                    'Reconstruction Loss': recon_loss_norm.item(),
                    'KL Loss': (beta_t * distrib_loss_norm).item(),
                })

        d = len(val_loader.dataset)
        val_history_kl.append(val_kl.item() / d)
        val_history_rec.append(val_recon.item() / d)

        if val_history_rec[-1] < best_val_loss:
            best_val_loss = val_history_rec[-1]
            patience = 0
            if save_checkpoints:
                checkpoint_path = os.path.join(directory, 'checkpoint_best_model')
                os.makedirs(checkpoint_path, exist_ok=True)
                torch.save(model.state_dict(), os.path.join(checkpoint_path, 'model_state.pth'))
                torch.save(optim.state_dict(), os.path.join(checkpoint_path, 'optim_state.pth'))
        else:
            patience += 1
        if patience > early_stopping_patience:
            print('Early stopping triggered. Training stopped.')
            break
        print(f'Epoch {epoch+1} Validation - Reconstruction: {val_recon.item()/d:.4f} , KL Loss: {val_kl.item()/d:.4f}')
        if save_checkpoints and epoch % 50 == 0:
            checkpoint_path = os.path.join(directory, f'checkpoint_epoch_{epoch}')
            os.makedirs(checkpoint_path, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(checkpoint_path, 'model_state.pth'))
            torch.save(optim.state_dict(), os.path.join(checkpoint_path, 'optim_state.pth'))

    loss_history = {
        'train_history_rec': train_history_rec,
        'train_history_kl': train_history_kl,
        'val_history_rec': val_history_rec,
        'val_history_kl': val_history_kl,
    }
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, 'complete_loss_history.pkl'), 'wb') as f:
        pickle.dump(loss_history, f)

    best_checkpoint_path = os.path.join(directory, 'checkpoint_best_model', 'model_state.pth')
    if save_checkpoints and os.path.exists(best_checkpoint_path):
        model.load_state_dict(torch.load(best_checkpoint_path, weights_only=True))
    model.eval()

    all_mu, all_logvar = [], []
    all_mu_val, all_logvar_val = [], []
    all_indices_train, all_indices_val = [], []

    with torch.no_grad():
        for x, index in tqdm(train_loader):
            all_indices_train.append(index.cpu())
            x = x.to(device, non_blocking=use_non_blocking)
            y, mu, logvar = model(x)
            all_mu.append(mu.detach().cpu())
            all_logvar.append(logvar.detach().cpu())
        y_train_final = y
    with torch.no_grad():
        for x_val, index_val in tqdm(val_loader):
            all_indices_val.append(index_val.cpu())
            x_val = x_val.to(device, non_blocking=use_non_blocking)
            y_val, mu_val, logvar_val = model(x_val)
            all_mu_val.append(mu_val.detach().cpu())
            all_logvar_val.append(logvar_val.detach().cpu())
        y_val_final = y_val

    all_mu = torch.cat(all_mu, dim=0)
    all_logvar = torch.cat(all_logvar, dim=0)
    all_mu_val = torch.cat(all_mu_val, dim=0)
    all_logvar_val = torch.cat(all_logvar_val, dim=0)
    all_indices_train = torch.cat(all_indices_train).numpy()
    all_indices_val = torch.cat(all_indices_val).numpy()
    sorted_train_idx = np.argsort(all_indices_train)
    sorted_val_idx = np.argsort(all_indices_val)
    all_mu = all_mu[sorted_train_idx]
    all_logvar = all_logvar[sorted_train_idx]
    all_mu_val = all_mu_val[sorted_val_idx]
    all_logvar_val = all_logvar_val[sorted_val_idx]

    return model, y_train_final, y_val_final, all_mu, all_mu_val, all_logvar, all_logvar_val, epoch, train_history_rec, val_history_rec
