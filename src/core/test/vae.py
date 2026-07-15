import torch
import os
import pickle
from tqdm import tqdm
from utils.loss_factory import get_recon_loss, KL_Loss
import numpy as np


def test_vae(model, test_loader, directory='./', device='cuda:0',
              class_weights=10, n_classes=1, data_type='binary', loss_override='', beta=0,sample_weights=None,
              save_checkpoints=True):
    loss_func = get_recon_loss(data_type=data_type, n_classes=n_classes, class_weights=class_weights, override=loss_override,sample_weights=sample_weights)


    best_checkpoint_path = os.path.join(directory, 'checkpoint_best_model', 'model_state.pth')
    if save_checkpoints and os.path.exists(best_checkpoint_path):
        model.load_state_dict(torch.load(best_checkpoint_path,weights_only=True))
    model.eval()

    all_mu_test, all_logvar_test = [],[]
    all_indices_test = []
    test_recon = 0
    test_kl = 0
    with torch.no_grad():
        for x_test, index_test in tqdm(test_loader):
            all_indices_test.append(index_test.cpu())
            x_test = x_test.to(device)
            y_test, mu_test, logvar_test = model(x_test)
            all_mu_test.append(mu_test.detach().cpu())
            all_logvar_test.append(logvar_test.detach().cpu())
            loss = loss_func(y_test, x_test)
            distrib_loss = KL_Loss(y_test, x_test, mu_test, logvar_test)
            loss_norm = loss / x_test.shape[0]
            distrib_loss_norm = distrib_loss / x_test.shape[0]
            total_loss = loss_norm + beta * distrib_loss_norm
            test_recon += loss
            test_kl += beta * distrib_loss
        y_test_final = y_test

    all_mu_test = torch.cat(all_mu_test, dim=0)
    all_logvar_test = torch.cat(all_logvar_test, dim=0)
    all_indices_test = torch.cat(all_indices_test).numpy()
    sorted_test_idx = np.argsort(all_indices_test)
    d=len(test_loader.dataset)
    test_recon = test_recon.item() / d
    test_kl = test_kl.item() / d


    return model, y_test_final, all_mu_test, all_logvar_test, test_recon, test_kl