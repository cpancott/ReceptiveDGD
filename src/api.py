from __future__ import annotations

import io
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from core.estimators import DGDEstimator
from utils.create_dataset import Create_Dataset, create_dataloaders
from utils.utils import compute_decoder_params, parse_activation, resolve_class_weights


class DGD:
    """Notebook-friendly API for DGD with fit/transform/predict style usage."""

    def __init__(
        self,
        *,
        z_dim: int = 64,
        mixture: int = 5,
        window_size: int = 800,
        overlap: int = 200,
        hidden_layers: int = 2,
        dropout: float = 0.2,
        activation: Optional[str] = None,
        learning_rate: float = 1e-3,
        beta: float = 1.0,
        data_type: str = "binary",
        n_classes: int = 0,
        class_weights="1",
        loss: str = "",
        sample_weights: bool = False,
        save_checkpoints: bool = True,
        device: Optional[str] = None,
    ) -> None:
        self.z_dim = z_dim
        self.mixture = mixture
        self.window_size = window_size
        self.overlap = overlap
        self.hidden_layers = hidden_layers
        self.dropout = dropout
        self.activation = parse_activation(activation)
        self.learning_rate = learning_rate
        self.beta = beta
        self.data_type = data_type
        self.n_classes = n_classes
        self.class_weights = class_weights
        self.loss = loss
        self.sample_weights = sample_weights
        self.save_checkpoints = save_checkpoints
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")

        self.estimator_: Optional[DGDEstimator] = None
        self.output_features_: Optional[int] = None
        self.run_dir_: Optional[Path] = None
        self.is_fitted_: bool = False
        self.train_indices_: Optional[np.ndarray] = None
        self.val_indices_: Optional[np.ndarray] = None
        self.plot_labels_train_: Optional[np.ndarray] = None
        self.plot_labels_val_: Optional[np.ndarray] = None

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(z_dim={self.z_dim}, mixture={self.mixture}, "
            f"window_size={self.window_size}, overlap={self.overlap}, "
            f"hidden_layers={self.hidden_layers}, data_type='{self.data_type}', "
            f"device='{self.device}')"
        )

    def summary(self, output_features: Optional[int] = None, *, print_summary: bool = True) -> str:
        """
        Show the model configuration and, when the number of output features is
        known, the resulting decoder architecture (layer shapes, number of
        receptive blocks, padding). This lets you check what a given set of
        hyperparameters (window_size, overlap, hidden_layers, ...) actually
        builds before spending time on a full training run.

        Parameters
        ----------
        output_features:
            Number of features of the data you plan to fit on (e.g. X.shape[1]).
            If omitted, it falls back to the value learned during a previous
            fit() call (self.output_features_), if any.
        print_summary:
            If True (default), also prints the summary to stdout.
        """
        features = output_features if output_features is not None else self.output_features_
        activation_name = self.activation.__class__.__name__

        lines = []
        lines.append(f"{self.__class__.__name__} configuration")
        lines.append("-" * 42)
        lines.append(f"z_dim (latent dim)   : {self.z_dim}")
        lines.append(f"mixture (GMM comps)  : {self.mixture}")
        lines.append(f"window_size          : {self.window_size}")
        lines.append(f"overlap              : {self.overlap}")
        lines.append(f"hidden_layers        : {self.hidden_layers}")
        lines.append(f"dropout              : {self.dropout}")
        lines.append(f"activation           : {activation_name}")
        lines.append(f"learning_rate        : {self.learning_rate}")
        lines.append(f"beta                 : {self.beta}")
        lines.append(f"data_type            : {self.data_type}")
        lines.append(f"device               : {self.device}")

        if features is None:
            lines.append("")
            lines.append(
                "Decoder architecture: unknown (pass output_features=X.shape[1] to "
                "summary(), or call fit() first, to see the resolved architecture)."
            )
        else:
            n_blocks, padding = compute_decoder_params(features, self.window_size, self.overlap)
            lines.append("")
            lines.append(f"output_features      : {features}")
            lines.append(f"decoder blocks       : {n_blocks} (padding: {padding} extra positions)")
            lines.append("")
            lines.append("Decoder MLP  latent  ->  block weights:")

            in_dim = self.z_dim
            for i in range(self.hidden_layers):
                out_dim = in_dim * 2
                lines.append(
                    f"  [{i}] Linear({in_dim} -> {out_dim})  ->  {activation_name}  ->  Dropout(p={self.dropout})"
                )
                in_dim = out_dim
            lines.append(f"  [out] Linear({in_dim} -> {n_blocks})  ->  {activation_name}")
            lines.append("")
            lines.append(
                f"Receptive expansion: {n_blocks} blocks x window_size={self.window_size} "
                f"(overlap={self.overlap})  ->  {n_blocks * (self.window_size - self.overlap) + self.overlap} "
                f"positions, cropped/padded to {features} output features"
            )

        text = "\n".join(lines)
        if print_summary:
            print(text)
        return text

    @staticmethod
    def _to_frame(X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X.copy()
        return pd.DataFrame(np.asarray(X))

    def _resolve_n_classes(self, X_train: pd.DataFrame) -> int:
        if self.data_type == "categorical":
            if self.n_classes > 1:
                return self.n_classes
            unique_values = np.unique(X_train.values)
            inferred = int(unique_values.size)
            if inferred <= 1:
                raise ValueError("Unable to infer n_classes for categorical data. Set n_classes > 1.")
            return inferred

        if self.n_classes > 1:
            raise ValueError("n_classes > 1 is only valid with data_type='categorical'.")
        return 1

    def fit(
        self,
        X,
        labels=None,
        *,
        val_size: float = 0.2,
        batch_size: int = 32,
        num_workers: int = 0,
        epochs: int = 200,
        directory: str = "Experiments/api/dgd",
        random_state: int = 12,
        log_every: int = 50,
        stratify_by_labels: bool = False,
    ) -> "DGD":
        """
        Fit DGD on feature matrix X.

        Parameters
        ----------
        X:
            Feature matrix.
        labels:
            Optional labels used only for PCA coloring in plot_training_overview.
            Labels are not used by the optimization objective.
        stratify_by_labels:
            If True and labels are provided, split train/val with label stratification.
        """
        print("Starting fit...")
        X_df = self._to_frame(X)
        labels_arr = None if labels is None else np.asarray(labels)

        stratify = labels_arr if (stratify_by_labels and labels_arr is not None) else None
        all_idx = np.arange(len(X_df))
        self.train_indices_, self.val_indices_ = train_test_split(
            all_idx,
            test_size=val_size,
            stratify=stratify,
            random_state=random_state,
        )
        X_train = X_df.iloc[self.train_indices_]
        X_val = X_df.iloc[self.val_indices_]
        if labels_arr is not None:
            self.plot_labels_train_ = labels_arr[self.train_indices_]
            self.plot_labels_val_ = labels_arr[self.val_indices_]
        else:
            self.plot_labels_train_ = None
            self.plot_labels_val_ = None

        self.output_features_ = int(X_train.shape[1])
        n_blocks, _ = compute_decoder_params(self.output_features_, self.window_size, self.overlap)
        resolved_n_classes = self._resolve_n_classes(X_train)
        resolved_class_weights = resolve_class_weights(
            self.class_weights,
            self.data_type,
            X_train,
            resolved_n_classes,
        )

        train_loader, val_loader = create_dataloaders(
            X_train.values,
            X_val.values,
            batch_size=batch_size,
            num_workers=num_workers,
        )

        self.run_dir_ = Path(directory)
        self.run_dir_.mkdir(parents=True, exist_ok=True)

        self.estimator_ = DGDEstimator(
            z_dim=self.z_dim,
            n_blocks=n_blocks,
            window_size=self.window_size,
            overlap=self.overlap,
            hidden_layers=self.hidden_layers,
            dropout=self.dropout,
            activation=self.activation,
            mixture=self.mixture,
            device=self.device,
            learning_rate=self.learning_rate,
            beta=self.beta,
            data_type=self.data_type,
            n_classes=resolved_n_classes,
            class_weights=resolved_class_weights,
            loss_override=self.loss,
            sample_weights=self.sample_weights,
            save_checkpoints=self.save_checkpoints,
            output_features=self.output_features_,
        )

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.estimator_.fit(
                train_loader,
                val_loader,
                directory=str(self.run_dir_),
                epochs=epochs,
                output_features=self.output_features_,
            )

        self._print_train_history(log_every=log_every)
        print("Fit completed.")
        self.is_fitted_ = True
        return self

    def transform(
        self,
        X,
        *,
        batch_size: int = 32,
        num_workers: int = 0,
        rep_epochs: int = 200,
        directory: Optional[str] = None,
        log_every: int = 50,
    ) -> np.ndarray:
        if not self.is_fitted_ or self.estimator_ is None:
            raise RuntimeError("Call fit before transform.")

        print("Starting transform...")

        X_df = self._to_frame(X)
        loader = DataLoader(
            Create_Dataset(X_df.values),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )

        out_dir = directory or str(self.run_dir_ or Path("Experiments/api/dgd"))
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            rep = self.estimator_.transform(loader, directory=out_dir, rep_epochs=rep_epochs)
        print("Transform completed.")
        return rep.z.detach().cpu().numpy()

    def fit_transform(self, X, labels=None, **fit_kwargs) -> np.ndarray:
        self.fit(X, labels=labels, **fit_kwargs)
        return self.transform(
            X,
            **{
                k: v
                for k, v in fit_kwargs.items()
                if k in {"batch_size", "num_workers", "directory", "log_every", "rep_epochs"}
            },
        )

    def predict(
        self,
        X,
        *,
        return_proba: bool = False,
        batch_size: int = 32,
        num_workers: int = 0,
        rep_epochs: int = 200,
        directory: Optional[str] = None,
        log_every: int = 50,
    ):
        if not self.is_fitted_ or self.estimator_ is None or self.estimator_.gmm is None:
            raise RuntimeError("Call fit before predict.")

        z = self.transform(
            X,
            batch_size=batch_size,
            num_workers=num_workers,
            rep_epochs=rep_epochs,
            directory=directory,
            log_every=log_every,
        )
        z_tensor = torch.as_tensor(z, dtype=torch.float32, device=self.device)
        probs = self.estimator_.gmm.sample_probs(z_tensor).detach().cpu().numpy()
        labels = probs.argmax(axis=1)

        if return_proba:
            return labels, probs
        return labels

    def plot_training_overview(self, *, figsize=(14, 5)):
        """Plot training losses and latent-space PCA side by side."""
        if not self.is_fitted_ or self.estimator_ is None:
            raise RuntimeError("Call fit before plotting.")

        train_rep = self.estimator_.train_representation.z.detach().cpu().numpy()
        val_rep = self.estimator_.val_representation.z.detach().cpu().numpy()

        pca = PCA(n_components=2)
        train_pca = pca.fit_transform(train_rep)
        val_pca = pca.transform(val_rep)

        fig, axes = plt.subplots(1, 2, figsize=figsize)

        tr_rec = self.estimator_.train_history.get("reconstruction", [])
        va_rec = self.estimator_.val_history.get("reconstruction", [])
        tr_gmm = self.estimator_.train_history.get("gmm", [])
        va_gmm = self.estimator_.val_history.get("gmm", [])

        axes[0].plot(tr_rec, label="train reconstruction")
        axes[0].plot(va_rec, label="val reconstruction")
        axes[0].plot(tr_gmm, label="train gmm")
        axes[0].plot(va_gmm, label="val gmm")
        axes[0].set_title("Losses")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].grid(True)
        axes[0].legend()

        if self.plot_labels_train_ is None:
            axes[1].scatter(train_pca[:, 0], train_pca[:, 1], s=16, alpha=0.6, label="train")
            axes[1].scatter(val_pca[:, 0], val_pca[:, 1], s=16, alpha=0.8, label="val")
        else:
            tr = np.asarray(self.plot_labels_train_)
            va = np.asarray(self.plot_labels_val_)
            for label in np.unique(tr):
                mask = tr == label
                axes[1].scatter(
                    train_pca[mask, 0],
                    train_pca[mask, 1],
                    s=16,
                    alpha=0.6,
                    label=f"train-{label}",
                )
            for label in np.unique(va):
                mask = va == label
                axes[1].scatter(
                    val_pca[mask, 0],
                    val_pca[mask, 1],
                    s=16,
                    alpha=0.9,
                    marker="x",
                    label=f"val-{label}",
                )

        axes[1].set_title("Latent PCA")
        axes[1].set_xlabel("PC1")
        axes[1].set_ylabel("PC2")
        axes[1].grid(True)
        axes[1].legend(loc="best", fontsize=8)

        plt.tight_layout()
        return fig, axes

    def _print_train_history(self, *, log_every: int) -> None:
        if self.estimator_ is None:
            return
        tr_rec = self.estimator_.train_history.get("reconstruction", [])
        va_rec = self.estimator_.val_history.get("reconstruction", [])
        tr_gmm = self.estimator_.train_history.get("gmm", [])
        va_gmm = self.estimator_.val_history.get("gmm", [])

        total = min(len(tr_rec), len(va_rec), len(tr_gmm), len(va_gmm))
        if total == 0:
            print("No training history available.")
            return

        print(f"Training summary ({total} epochs, early stopping may stop before requested epochs):")
        self._print_history_rows(tr_rec, tr_gmm, va_rec, va_gmm, log_every)

    @staticmethod
    def _selected_epoch_indices(total: int, log_every: int):
        every = max(1, int(log_every))
        selected = [idx for idx in range(total) if ((idx + 1) % every == 0)]
        if 0 not in selected:
            selected = [0] + selected
        if (total - 1) not in selected:
            selected.append(total - 1)
        return selected

    def _print_history_rows(self, tr_rec, tr_gmm, va_rec, va_gmm, log_every: int) -> None:
        total = min(len(tr_rec), len(va_rec), len(tr_gmm), len(va_gmm))
        for idx in self._selected_epoch_indices(total, log_every):
            print(
                "  epoch "
                f"{idx + 1:>4}: "
                f"train_rec={tr_rec[idx]:.4f} | train_gmm={tr_gmm[idx]:.4f} | "
                f"val_rec={va_rec[idx]:.4f} | val_gmm={va_gmm[idx]:.4f}"
            )


ReceptiveDGD = DGD


__all__ = ["DGD", "ReceptiveDGD"]