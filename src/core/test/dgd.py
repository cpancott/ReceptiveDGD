import torch
import os
import pickle
from tqdm import tqdm
from utils.loss_factory import get_recon_loss, KL_Loss


def test_dgd(model, test_loader, test_rep, gmm, learning_rate_rep=1e-2,
              rep_epochs=300, directory='./', device='cuda:0',  class_weights=10, n_classes=1, beta=1.0, data_type='binary',
              loss_override='',sample_weights=None, save_checkpoints=True):
    
    rep_test_optim = torch.optim.Adam(test_rep.parameters(), lr=learning_rate_rep)
    gmm_optim = torch.optim.Adam(gmm.parameters(), lr=0.005)

    loss_func = get_recon_loss(data_type=data_type, n_classes=n_classes, class_weights=class_weights, override=loss_override,sample_weights=sample_weights)

    test_history_rec = []
    test_history_gmm = []
    
    best_checkpoint_path = os.path.join(directory, 'checkpoint_best_model', 'model_state.pth')
    if save_checkpoints and os.path.exists(best_checkpoint_path):
        model.load_state_dict(torch.load(best_checkpoint_path,weights_only=True))

    for epoch in range(rep_epochs):
        test_recon = 0
        test_gmm = 0
        
        model.eval()
        rep_test_optim.zero_grad()
        test_progress_bar = tqdm(test_loader, desc=f'Testing Epoch {epoch+1}', leave=False)

        for i, (x, index_rep) in enumerate(test_progress_bar):
            if data_type == 'categorical':
                x = x.long()
            else:
                x = x.float()
            x = x.to(device)
            index_rep = index_rep.to(device)
            z = test_rep(index_rep)
            y = model(z)
            recon_loss = loss_func(y, x)
            distrib_loss = gmm(z).sum() / z.shape[1]
            recon_loss_norm = recon_loss / x.shape[0]
            distrib_loss_norm = distrib_loss / x.shape[0]
            test_loss = recon_loss_norm + beta * distrib_loss_norm
            test_loss.backward()
            test_recon += recon_loss
            test_gmm += beta * distrib_loss
            test_progress_bar.set_postfix({
                'Reconstruction Loss': recon_loss_norm.item(),
                'GMM Loss': (beta * distrib_loss_norm).item(),
            })

        d = len(test_loader.dataset)
        test_history_gmm.append(test_gmm.item() / d)
        test_history_rec.append(test_recon.item() / d)

        print(f'Epoch {epoch+1} Test - Reconstruction: {test_recon.item()/d:.4f}, GMM: {test_gmm.item()/d:.4f}')
        rep_test_optim.step()

        if save_checkpoints:
            torch.save(model.state_dict(), os.path.join(directory, 'model_state.pth'))
            torch.save(test_rep.state_dict(), os.path.join(directory, 'test_rep_state.pth'))
            torch.save(gmm.state_dict(), os.path.join(directory, 'gmm_state.pth'))
    
    loss_history = {
        'test_history_rec': test_history_rec,
        'test_history_gmm': test_history_gmm,
    }

    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, 'complete_test_loss_history.pkl'), 'wb') as f:
        pickle.dump(loss_history, f)

    return model, gmm, epoch, test_rep, test_history_rec, test_history_gmm
