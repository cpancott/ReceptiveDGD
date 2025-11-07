import torch
import os
import pickle
from utils.models import WeightedBCELoss,Weighted_CrossEntropyLoss, KL_Loss
from tqdm import tqdm  # Importa tqdm
import numpy as np


def train_dgd(model, train_loader, val_loader, rep, val_rep, gmm, learning_rate=1e-3, learning_rate_rep=1e-2, n_epochs=100, directory='./',device='cuda:0',weights_1=10,n_classes=1):
        
    optim = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    rep_optim = torch.optim.Adam(rep.parameters(), lr=learning_rate_rep)
    rep_val_optim = torch.optim.Adam(val_rep.parameters(), lr=learning_rate_rep)
    gmm_optim = torch.optim.Adam(gmm.parameters(), lr=0.005)

    if n_classes > 1:
        loss_func = Weighted_CrossEntropyLoss(weights=None)
    else:
        loss_func = WeightedBCELoss(weights_0=1, weights_1=weights_1)

    train_history_rec, val_history_rec = [], []
    train_history_gmm, val_history_gmm = [], []

    # early stopping params

    best_val_loss=float('inf')
    early_stopping_patience=10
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
            if n_classes > 1:
                x = x.long()
            x = x.to(device)
            index = index.to(device)
            
            z = rep(index)
            y = model(z)

            recon_loss = loss_func(y, x) / x.shape[1]
            distrib_loss = gmm(z).sum() / z.shape[1]

            loss = recon_loss + distrib_loss
            loss.backward()

            optim.step()
            gmm_optim.step()

            train_recon += recon_loss
            train_gmm += distrib_loss

            train_progress_bar.set_postfix({'Reconstruction Loss': train_recon.item() / (i+1), 'GMM Loss': train_gmm.item() / (i+1)})

        rep_optim.step()

        d = len(train_loader.dataset)

        train_history_rec.append(train_recon.item() / d)
        train_history_gmm.append(train_gmm.item() / d)

        torch.cuda.empty_cache()
        print(f'Epoch {epoch+1} Train - Reconstruction: {train_recon.item()/d:.4f}, GMM: {train_gmm.item()/d:.4f}')

        model.eval()

        rep_val_optim.zero_grad()

        val_progress_bar = tqdm(val_loader, desc=f'Validation Epoch {epoch+1}', leave=False)
        
        for i, (x,index_rep) in enumerate(val_progress_bar):
            if n_classes > 1:
                x = x.long()
            x = x.to(device)
            index_rep = index_rep.to(device)
            
            z = val_rep(index_rep)
            y = model(z)
            
            recon_loss = loss_func(y, x) / x.shape[1]
            distrib_loss = gmm(z).sum() / z.shape[1]
            val_loss = recon_loss + distrib_loss
            val_loss.backward()

            val_recon += recon_loss
            val_gmm += distrib_loss

            val_progress_bar.set_postfix({'Reconstruction Loss': val_recon.item() / (i+1), 'GMM Loss': val_gmm.item() / (i+1)})

        d = len(val_loader.dataset)

        val_history_gmm.append(val_gmm.item() / d)
        val_history_rec.append(val_recon.item() / d)

        # early stopping

        if val_history_rec[-1] < best_val_loss:
                        
            best_val_loss = val_history_rec[-1]  # Update best loss
            patience = 0  # Reset patience

            checkpoint_path = os.path.join(directory, f'checkpoint_best_model')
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
            patience += 1  # Increment patience
        
        if patience > early_stopping_patience:
            print("Early stopping triggered. Training stopped.")
            break       

        print(f'Epoch {epoch+1} Validation - Reconstruction: {val_recon.item()/d:.4f}, GMM: {val_gmm.item()/d:.4f}')

        rep_val_optim.step()

        if epoch % 50 == 0:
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



def train_vae(model, train_loader, val_loader, learning_rate=1e-3, n_epochs=100, directory='./', device='cuda:0', weights_1=10,n_classes=1):

    optim = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    if n_classes > 1:
        loss_func = Weighted_CrossEntropyLoss(weights=None)
    else: loss_func = WeightedBCELoss(weights_0=1, weights_1=weights_1)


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

        all_mu, all_logvar = [], []
        all_mu_val, all_logvar_val = [], []
        all_indices_train,all_indices_val=[],[]

        print(f'Epoch {epoch+1}/{n_epochs}')
        train_progress_bar = tqdm(train_loader, desc=f'Training Epoch {epoch+1}', leave=False)
                
        for i, (x, index) in enumerate(train_progress_bar):
            all_indices_train.append(index.cpu())  

            optim.zero_grad()
            if n_classes > 1:
                x = x.long()
            x = x.to(device)
            
            y, mu, logvar = model(x)
            recon_loss = loss_func(y, x) / x.shape[1]
            distrib_loss = KL_Loss(y, x, mu, logvar,beta=1) 

            loss = recon_loss + distrib_loss
            if torch.isnan(loss):
                print(f"NaN detected at epoch {epoch}, batch {i}. Stopping training.")
                stop_training = True
                break  
        

            loss.backward()
            #torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optim.step()

            train_recon += recon_loss
            train_kl += distrib_loss

            all_mu.append(mu.detach().cpu())
            all_logvar.append(logvar.detach().cpu())

            train_progress_bar.set_postfix({'Reconstruction Loss': train_recon.item() / (i+1), 'KL Loss': train_kl.item() / (i+1)})

        d = len(train_loader.dataset)

        train_history_rec.append(train_recon.item() / d)
        train_history_kl.append(train_kl.item() / d)

        torch.cuda.empty_cache()
        print(f'Epoch {epoch+1} Train - Reconstruction: {train_recon.item()/d:.4f} , KL Loss: {train_kl.item()/d:.4f}')


        model.eval()

        with torch.no_grad():  

            val_progress_bar = tqdm(val_loader, desc=f'Validation Epoch {epoch+1}', leave=False)

            for i, (x_val, index_rep) in enumerate(val_progress_bar):
                all_indices_val.append(index_rep.cpu())
                if n_classes > 1:
                    x_val = x_val.long()
                x_val = x_val.to(device)
                
                y_val, mu_val, logvar_val = model(x_val)
                
                recon_loss = loss_func(y_val, x_val) / x_val.shape[1]
                distrib_loss = KL_Loss(y_val, x_val, mu_val, logvar_val,beta=1) 
                val_loss = recon_loss + distrib_loss

                val_recon += recon_loss
                val_kl += distrib_loss

                all_mu_val.append(mu_val.detach().cpu())
                all_logvar_val.append(logvar_val.detach().cpu())

                val_progress_bar.set_postfix({'Reconstruction Loss': val_recon.item() / (i+1), 'KL Loss': val_kl.item() / (i+1)})

        d = len(val_loader.dataset)

        val_history_kl.append(val_kl.item() / d)
        val_history_rec.append(val_recon.item() / d)

        # early stopping

        if val_history_rec[-1] < best_val_loss:
                        
            best_val_loss = val_history_rec[-1]  
            patience = 0  

            checkpoint_path = os.path.join(directory, f'checkpoint_best_model')
            os.makedirs(checkpoint_path, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(checkpoint_path, 'model_state.pth'))
            torch.save(optim.state_dict(), os.path.join(checkpoint_path, 'optim_state.pth'))

        else:
            patience += 1  
        
        if patience > early_stopping_patience:
            print("Early stopping triggered. Training stopped.")
            break       

        print(f'Epoch {epoch+1} Validation - Reconstruction: {val_recon.item()/d:.4f}, KL Loss: {val_kl.item()/d:.4f}')

        if epoch % 50 == 0:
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
    model.load_state_dict(torch.load(best_checkpoint_path))
    model.eval()


    all_mu, all_logvar = [], []
    all_mu_val, all_logvar_val = [], []
    all_indices_train, all_indices_val = [], []

    with torch.no_grad():
        for x, index in tqdm(train_loader):
            all_indices_train.append(index.cpu())
            x = x.to(device)
            y, mu, logvar = model(x)
            all_mu.append(mu.detach().cpu())
            all_logvar.append(logvar.detach().cpu())
        y_train_final = y  

    with torch.no_grad():
        for x_val, index_val in tqdm(val_loader):
            all_indices_val.append(index_val.cpu())
            x_val = x_val.to(device)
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


