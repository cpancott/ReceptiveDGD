import torch
import os
import pickle
from tqdm import tqdm
from utils.loss_factory import get_recon_loss, KL_Loss

# Modularized copy of train_dgd (backward compatible signature)

def train_dgd(model, train_loader, val_loader, rep, val_rep, gmm, learning_rate=1e-3, learning_rate_rep=1e-2,
              n_epochs=100, directory='./', device='cuda:0', class_weights=10, n_classes=1, beta=1.0, data_type='binary',
              loss_override='',sample_weights=None, save_checkpoints=True):
    optim = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    rep_optim = torch.optim.Adam(rep.parameters(), lr=learning_rate_rep)
    rep_val_optim = torch.optim.Adam(val_rep.parameters(), lr=learning_rate_rep)
    gmm_optim = torch.optim.Adam(gmm.parameters(), lr=0.005)

    loss_func = get_recon_loss(data_type=data_type, n_classes=n_classes, class_weights=class_weights, override=loss_override,sample_weights=sample_weights)

    train_history_rec, val_history_rec = [], []
    train_history_gmm, val_history_gmm = [], []

    best_val_loss = float('inf')
    early_stopping_patience = 10
    patience = 0

    for epoch in range(n_epochs):
        rep_optim.zero_grad()
        train_recon = 0
        train_gmm = 0
        val_recon = 0
        val_gmm = 0

        print(f'Epoch {epoch+1}/{n_epochs}')
        train_progress_bar = tqdm(train_loader, desc=f'Training Epoch {epoch+1}', leave=False)

        for i, (x, index) in enumerate(train_progress_bar):
            optim.zero_grad()
            gmm_optim.zero_grad()
            if data_type == 'categorical':
                x = x.long()
            else:
                x = x.float()
            x = x.to(device)
            index = index.to(device)

            z = rep(index)
            y = model(z)
            recon_loss = loss_func(y, x)
            distrib_loss = gmm(z).sum() / z.shape[1]

            recon_loss_norm = recon_loss / x.shape[0]
            distrib_loss_norm = distrib_loss / x.shape[0]
            loss = recon_loss_norm + beta * distrib_loss_norm
            loss.backward()
            optim.step()
            gmm_optim.step()

            train_recon += recon_loss
            train_gmm += beta * distrib_loss
            train_progress_bar.set_postfix({
                'Reconstruction Loss': recon_loss_norm.item(),
                'GMM Loss': (beta * distrib_loss_norm).item(),
            })

        rep_optim.step()
        d = len(train_loader.dataset)
        train_history_rec.append(train_recon.item() / d)
        train_history_gmm.append(train_gmm.item() / d)
        torch.cuda.empty_cache()
        print(f'Epoch {epoch+1} Train - Reconstruction: {train_recon.item()/d:.4f}, GMM: {train_gmm.item()/d:.4f}')

        model.eval()
        rep_val_optim.zero_grad()
        val_progress_bar = tqdm(val_loader, desc=f'Validation Epoch {epoch+1}', leave=False)

        for i, (x, index_rep) in enumerate(val_progress_bar):
            if data_type == 'categorical':
                x = x.long()
            else:
                x = x.float()
            x = x.to(device)
            index_rep = index_rep.to(device)
            z = val_rep(index_rep)
            y = model(z)
            recon_loss = loss_func(y, x)
            distrib_loss = gmm(z).sum() / z.shape[1]

            recon_loss_norm = recon_loss / x.shape[0]
            distrib_loss_norm = distrib_loss / x.shape[0]
            val_loss = recon_loss_norm + beta * distrib_loss_norm
            val_loss.backward()
            val_recon += recon_loss
            val_gmm += beta * distrib_loss
            val_progress_bar.set_postfix({
                'Reconstruction Loss': recon_loss_norm.item(),
                'GMM Loss': (beta * distrib_loss_norm).item(),
            })

        d = len(val_loader.dataset)
        val_history_gmm.append(val_gmm.item() / d)
        val_history_rec.append(val_recon.item() / d)

        if val_history_rec[-1] < best_val_loss:
            best_val_loss = val_history_rec[-1]
            patience = 0
            if save_checkpoints:
                checkpoint_path = os.path.join(directory, 'checkpoint_best_model')
                os.makedirs(checkpoint_path, exist_ok=True)
                torch.save(model.state_dict(), os.path.join(checkpoint_path, 'model_state.pth'))
                torch.save(rep.state_dict(), os.path.join(checkpoint_path, 'rep_state.pth'))
                torch.save(val_rep.state_dict(), os.path.join(checkpoint_path, 'val_rep_state.pth'))
                torch.save(gmm.state_dict(), os.path.join(checkpoint_path, 'gmm_state.pth'))
                torch.save(optim.state_dict(), os.path.join(checkpoint_path, 'optim_state.pth'))
                torch.save(rep_optim.state_dict(), os.path.join(checkpoint_path, 'rep_optim_state.pth'))
                torch.save(rep_val_optim.state_dict(), os.path.join(checkpoint_path, 'rep_val_optim_state.pth'))
                torch.save(gmm_optim.state_dict(), os.path.join(checkpoint_path, 'gmm_optim_state.pth'))
        else:
            patience += 1

        if patience > early_stopping_patience:
            print('Early stopping triggered. Training stopped.')
            break

        print(f'Epoch {epoch+1} Validation - Reconstruction: {val_recon.item()/d:.4f}, GMM: {val_gmm.item()/d:.4f}')
        rep_val_optim.step()

        if save_checkpoints and epoch % 50 == 0:
            checkpoint_path = os.path.join(directory, f'checkpoint_epoch_{epoch}')
            os.makedirs(checkpoint_path, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(checkpoint_path, 'model_state.pth'))
            torch.save(rep.state_dict(), os.path.join(checkpoint_path, 'rep_state.pth'))
            torch.save(val_rep.state_dict(), os.path.join(checkpoint_path, 'val_rep_state.pth'))
            torch.save(gmm.state_dict(), os.path.join(checkpoint_path, 'gmm_state.pth'))
            torch.save(optim.state_dict(), os.path.join(checkpoint_path, 'optim_state.pth'))
            torch.save(rep_optim.state_dict(), os.path.join(checkpoint_path, 'rep_optim_state.pth'))
            torch.save(rep_val_optim.state_dict(), os.path.join(checkpoint_path, 'rep_val_optim_state.pth'))
            torch.save(gmm_optim.state_dict(), os.path.join(checkpoint_path, 'gmm_optim_state.pth'))

    loss_history = {
        'train_history_rec': train_history_rec,
        'train_history_gmm': train_history_gmm,
        'val_history_rec': val_history_rec,
        'val_history_gmm': val_history_gmm,
    }
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, 'complete_loss_history.pkl'), 'wb') as f:
        pickle.dump(loss_history, f)

    return model, gmm, epoch, rep, val_rep, train_history_rec, train_history_gmm, val_history_rec, val_history_gmm
