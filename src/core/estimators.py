from typing import Optional

from core.models import ReceptiveDecoder, ReceptiveVAE
from core.training.dgd import train_dgd
from core.training.vae import train_vae
from core.test.dgd import test_dgd
from core.test.vae import test_vae
from dgd.latent import RepresentationLayer, GaussianMixture


class DGDEstimator:
    """High-level wrapper exposing fit/transform style API for the DGD model."""

    def __init__(
        self,
        *,
        z_dim: int,
        n_blocks: int,
        window_size: int,
        overlap: int,
        hidden_layers: int,
        dropout: float,
        activation,
        mixture: int,
        device: str,
        learning_rate: float,
        beta: float,
        data_type: str,
        n_classes: int,
        class_weights,
        loss_override: str = '', sample_weights,
        save_checkpoints: bool = True,
        output_features: Optional[int] = None,
    ) -> None:
        self.z_dim = z_dim
        self.n_blocks = n_blocks
        self.window_size = window_size
        self.overlap = overlap
        self.hidden_layers = hidden_layers
        self.dropout = dropout
        self.mixture = mixture
        self.activation = activation
        self.device = device
        self.learning_rate = learning_rate
        self.beta = beta
        self.data_type = data_type
        self.n_classes = n_classes
        self.class_weights = class_weights
        self.sample_weights= sample_weights
        self.save_checkpoints = save_checkpoints
        self.loss_override = loss_override
        self.output_features = output_features

        self.decoder: Optional[ReceptiveDecoder] = None
        self.gmm: Optional[GaussianMixture] = None
        self.train_representation: Optional[RepresentationLayer] = None
        self.val_representation: Optional[RepresentationLayer] = None
        self.test_representation: Optional[RepresentationLayer] = None
        self.train_history = {}
        self.val_history = {}
        self.test_history = {}

    def _ensure_components(self, train_size: int, val_size: int, output_features: int) -> None:
        self.output_features = output_features
        self.decoder = ReceptiveDecoder(
            self.z_dim,
            output_features,
            self.n_blocks,
            self.window_size,
            self.overlap,
            self.hidden_layers,
            self.dropout,
            self.n_classes,
            activation=self.activation,
        ).to(self.device)
        
        self.gmm = GaussianMixture(dim=self.z_dim, n_mix_comp=self.mixture).to(self.device)
        self.train_representation = RepresentationLayer(
            n_rep=self.z_dim,
            n_sample=train_size,
            value_init='zero',
        ).to(self.device)
        self.val_representation = RepresentationLayer(
            n_rep=self.z_dim,
            n_sample=val_size,
            value_init='zero',
        ).to(self.device)

    def fit(
        self,
        train_loader,
        val_loader,
        *,
        directory: str,
        epochs: int,
        output_features: Optional[int] = None,
    ):
        output_dim = output_features if output_features is not None else self.output_features
        if output_dim is None:
            raise ValueError('output_features must be provided either at initialization or fit time.')
        self._ensure_components(len(train_loader.dataset), len(val_loader.dataset), output_dim)
        result = train_dgd(
            directory=directory,
            model=self.decoder,
            train_loader=train_loader,
            val_loader=val_loader,
            n_epochs=epochs,
            rep=self.train_representation,
            val_rep=self.val_representation,
            device=self.device,
            gmm=self.gmm,
            learning_rate=self.learning_rate,
            class_weights=self.class_weights,
            n_classes=self.n_classes,
            beta=self.beta,
            data_type=self.data_type,
            loss_override=self.loss_override,
            sample_weights=self.sample_weights,
            save_checkpoints=self.save_checkpoints,
        )
        (
            self.decoder,
            self.gmm,
            self.last_epoch,
            self.train_representation,
            self.val_representation,
            train_history_rec,
            train_history_gmm,
            val_history_rec,
            val_history_gmm,
        ) = result
        self.train_history = {
            'reconstruction': train_history_rec,
            'gmm': train_history_gmm,
        }
        self.val_history = {
            'reconstruction': val_history_rec,
            'gmm': val_history_gmm,
        }
        return self

    def transform(self, loader, *, directory: str, rep_epochs: int = 300):
        if self.decoder is None or self.gmm is None:
            raise RuntimeError('Call fit before transform.')
        self.test_representation = RepresentationLayer(
            n_rep=self.z_dim,
            n_sample=len(loader.dataset),
            value_init='zero',
        ).to(self.device)
        result = test_dgd(
            directory=directory,
            model=self.decoder,
            test_loader=loader,
            test_rep=self.test_representation,
            device=self.device,
            gmm=self.gmm,
            rep_epochs=rep_epochs,
            class_weights=self.class_weights,
            n_classes=self.n_classes,
            beta=self.beta,
            data_type=self.data_type,
            loss_override=self.loss_override,
            sample_weights=self.sample_weights,
            save_checkpoints=self.save_checkpoints,
        )
        (
            self.decoder,
            self.gmm,
            _,
            self.test_representation,
            test_history_rec,
            test_history_gmm,
        ) = result
        self.test_history = {
            'reconstruction': test_history_rec,
            'gmm': test_history_gmm,
        }
        return self.test_representation


class ReceptiveVAEEstimator:
    """Estimator-style wrapper for the receptive-field VAE."""

    def __init__(
        self,
        *,
        input_features: int,
        n_blocks: int,
        window_size: int,
        overlap: int,
        hidden_layers: int,
        dropout: float,
        activation,
        z_dim: int,
        device: str,
        learning_rate: float,
        beta: float,
        data_type: str,
        n_classes: int,
        class_weights,
        loss_override: str = '',sample_weights,
        save_checkpoints: bool = True,
        kl_warmup: bool = False,
        kl_warmup_epochs: int = 100,

    ) -> None:
        self.input_features = input_features
        self.n_blocks = n_blocks
        self.window_size = window_size
        self.overlap = overlap
        self.hidden_layers = hidden_layers
        self.dropout = dropout
        self.z_dim = z_dim
        self.activation = activation
        self.device = device
        self.learning_rate = learning_rate
        self.beta = beta
        self.kl_warmup = kl_warmup
        self.kl_warmup_epochs = kl_warmup_epochs
        self.data_type = data_type
        self.n_classes = n_classes
        self.class_weights = class_weights
        self.loss_override = loss_override
        self.sample_weights=sample_weights
        self.save_checkpoints = save_checkpoints

        self.model: Optional[ReceptiveVAE] = None
        self.latents_train = None
        self.latents_val = None
        self.logvars_train = None
        self.logvars_val = None
        self.latents_test = None
        self.logvars_test = None
        self.train_history = {}
        self.val_history = {}
        self.test_metrics = {}

    def fit(self, train_loader, val_loader, *, directory: str, epochs: int):
        self.model = ReceptiveVAE(
            input_features=self.input_features,
            latent_dim=self.z_dim,
            n_blocks=self.n_blocks,
            window_size=self.window_size,
            hidden_layers=self.hidden_layers,
            overlap=self.overlap,
            n_classes=self.n_classes,
            dropout=self.dropout,
            activation=self.activation,
        ).to(self.device)
        result = train_vae(
            self.model,
            train_loader,
            val_loader,
            n_epochs=epochs,
            learning_rate=self.learning_rate,
            device=self.device,
            class_weights=self.class_weights,
            directory=directory,
            n_classes=self.n_classes,
            data_type=self.data_type,
            loss_override=self.loss_override,
            beta=self.beta,
            kl_warmup=self.kl_warmup,
            kl_warmup_epochs=self.kl_warmup_epochs,
            sample_weights=self.sample_weights,
            save_checkpoints=self.save_checkpoints,
        )
        (
            self.model,
            _,
            _,
            mu_train,
            mu_val,
            logvar_train,
            logvar_val,
            self.last_epoch,
            train_history_rec,
            val_history_rec,
        ) = result
        self.latents_train = mu_train
        self.latents_val = mu_val
        self.logvars_train = logvar_train
        self.logvars_val = logvar_val
        self.train_history = {'reconstruction': train_history_rec}
        self.val_history = {'reconstruction': val_history_rec}
        return self

    def transform(self, loader, *, directory: str):
        if self.model is None:
            raise RuntimeError('Call fit before transform.')
        result = test_vae(
            self.model,
            loader,
            device=self.device,
            class_weights=self.class_weights,
            directory=directory,
            n_classes=self.n_classes,
            data_type=self.data_type,
            loss_override=self.loss_override,
            beta=self.beta,
            sample_weights=self.sample_weights,
            save_checkpoints=self.save_checkpoints,
        )
        (
            self.model,
            _,
            mu_test,
            logvar_test,
            test_recon,
            test_kl,
        ) = result
        self.latents_test = mu_test
        self.logvars_test = logvar_test
        self.test_metrics = {
            'reconstruction': test_recon,
            'kl': test_kl,
        }
        return self.latents_test
