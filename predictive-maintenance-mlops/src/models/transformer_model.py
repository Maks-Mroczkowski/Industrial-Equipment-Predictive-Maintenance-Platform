"""
Temporal Fusion Transformer Model for Predictive Maintenance (Challenger Model)
Uses PyTorch Lightning and PyTorch Forecasting
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from typing import Dict, Tuple, List
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class TransformerPredictor:
    """
    Temporal Fusion Transformer for failure prediction
    """

    def __init__(
        self,
        max_prediction_length: int = 1,
        max_encoder_length: int = 50,
        hidden_size: int = 64,
        attention_head_size: int = 4,
        dropout: float = 0.1,
        learning_rate: float = 0.001,
        max_epochs: int = 50
    ):
        self.max_prediction_length = max_prediction_length
        self.max_encoder_length = max_encoder_length
        self.hidden_size = hidden_size
        self.attention_head_size = attention_head_size
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs

        self.model = None
        self.training_dataset = None
        self.trainer = None

    def prepare_timeseries_data(
        self,
        df: pd.DataFrame,
        target_col: str = 'failure_label',
        time_varying_known: List[str] = None,
        time_varying_unknown: List[str] = None,
        static_categoricals: List[str] = None
    ) -> TimeSeriesDataSet:
        """
        Prepare data in TimeSeriesDataSet format for Temporal Fusion Transformer
        """
        # Sort by engine and cycle
        df = df.sort_values(['engine_id', 'cycle']).reset_index(drop=True)

        # Add time index (required by PyTorch Forecasting)
        df['time_idx'] = df.groupby('engine_id').cumcount()

        # Select sensor columns as time-varying features
        if time_varying_unknown is None:
            sensor_cols = [col for col in df.columns if col.startswith('sensor_')]
            time_varying_unknown = sensor_cols[:10]  # Use first 10 sensors to avoid too many features

        if time_varying_known is None:
            time_varying_known = ['cycle', 'time_idx']

        if static_categoricals is None:
            static_categoricals = []

        # Create TimeSeriesDataSet
        dataset = TimeSeriesDataSet(
            df,
            time_idx='time_idx',
            target=target_col,
            group_ids=['engine_id'],
            min_encoder_length=self.max_encoder_length // 2,
            max_encoder_length=self.max_encoder_length,
            min_prediction_length=1,
            max_prediction_length=self.max_prediction_length,
            static_categoricals=static_categoricals,
            time_varying_known_reals=time_varying_known,
            time_varying_unknown_reals=time_varying_unknown,
            target_normalizer=GroupNormalizer(groups=['engine_id']),
            add_relative_time_idx=True,
            add_target_scales=True,
            add_encoder_length=True,
        )

        return dataset

    def train(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame = None,
        batch_size: int = 64,
        num_workers: int = 0
    ) -> Dict[str, float]:
        """
        Train Temporal Fusion Transformer
        """
        print("\nPreparing time series datasets...")

        # Prepare training dataset
        self.training_dataset = self.prepare_timeseries_data(train_df)

        # Prepare validation dataset
        if val_df is not None:
            val_dataset = TimeSeriesDataSet.from_dataset(
                self.training_dataset,
                val_df,
                predict=True,
                stop_randomization=True
            )
        else:
            # Use training data for validation if no separate validation set
            val_dataset = self.training_dataset

        # Create dataloaders
        train_dataloader = self.training_dataset.to_dataloader(
            train=True,
            batch_size=batch_size,
            num_workers=num_workers
        )

        val_dataloader = val_dataset.to_dataloader(
            train=False,
            batch_size=batch_size * 2,
            num_workers=num_workers
        )

        print(f"\n✓ Dataset prepared:")
        print(f"  - Training batches: {len(train_dataloader)}")
        print(f"  - Validation batches: {len(val_dataloader)}")

        # Configure model
        print("\nConfiguring Temporal Fusion Transformer...")

        # Note: Using a simplified configuration for binary classification
        # In practice, TFT is designed for quantile regression
        # For binary classification, we'll use a custom approach

        self.model = TemporalFusionTransformer.from_dataset(
            self.training_dataset,
            learning_rate=self.learning_rate,
            hidden_size=self.hidden_size,
            attention_head_size=self.attention_head_size,
            dropout=self.dropout,
            hidden_continuous_size=16,
            output_size=7,  # Quantiles for probabilistic forecasting
            loss=QuantileLoss(),
            log_interval=10,
            reduce_on_plateau_patience=4,
        )

        print(f"  - Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        # Configure trainer
        print("\nStarting training...")

        early_stop_callback = EarlyStopping(
            monitor='val_loss',
            min_delta=1e-4,
            patience=5,
            verbose=True,
            mode='min'
        )

        checkpoint_callback = ModelCheckpoint(
            monitor='val_loss',
            mode='min',
            save_top_k=1
        )

        self.trainer = pl.Trainer(
            max_epochs=self.max_epochs,
            accelerator='auto',
            devices=1,
            gradient_clip_val=0.1,
            callbacks=[early_stop_callback, checkpoint_callback],
            enable_progress_bar=True,
            logger=False  # Disable default logger
        )

        # Train
        self.trainer.fit(
            self.model,
            train_dataloaders=train_dataloader,
            val_dataloaders=val_dataloader
        )

        print("\n✓ Training complete!")

        return {}

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict failure probability
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")

        # Prepare dataset
        test_dataset = TimeSeriesDataSet.from_dataset(
            self.training_dataset,
            X,
            predict=True,
            stop_randomization=True
        )

        # Create dataloader
        test_dataloader = test_dataset.to_dataloader(
            train=False,
            batch_size=128,
            num_workers=0
        )

        # Predict
        predictions = self.model.predict(test_dataloader, mode='prediction', return_x=False)

        # Convert to numpy and take median quantile
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.cpu().numpy()

        # For binary classification, use median of quantile predictions
        if len(predictions.shape) > 1:
            predictions = np.median(predictions, axis=-1)

        # Clip to [0, 1] range for probabilities
        predictions = np.clip(predictions, 0, 1)

        return predictions

    def predict_binary(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Predict binary labels"""
        probabilities = self.predict(X)
        return (probabilities >= threshold).astype(int)

    def evaluate(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        threshold: float = 0.5
    ) -> Dict[str, float]:
        """
        Evaluate model performance
        """
        y_pred_proba = self.predict(X)

        # Handle shape mismatch
        if len(y_pred_proba) != len(y):
            print(f"Warning: Prediction length ({len(y_pred_proba)}) != target length ({len(y)})")
            # Truncate or pad predictions
            min_len = min(len(y_pred_proba), len(y))
            y_pred_proba = y_pred_proba[:min_len]
            y = y[:min_len]

        y_pred = (y_pred_proba >= threshold).astype(int)

        metrics = {
            'precision': precision_score(y, y_pred, zero_division=0),
            'recall': recall_score(y, y_pred, zero_division=0),
            'f1_score': f1_score(y, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y, y_pred_proba) if len(np.unique(y)) > 1 else 0.0,
        }

        return metrics

    def save_model(self, filepath: Path):
        """Save model to disk"""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        # Save PyTorch Lightning checkpoint
        model_path = filepath.with_suffix('.ckpt')
        self.trainer.save_checkpoint(str(model_path))

        print(f"✓ Model saved: {model_path}")

    def load_model(self, filepath: Path):
        """Load model from disk"""
        filepath = Path(filepath)
        model_path = filepath.with_suffix('.ckpt')

        self.model = TemporalFusionTransformer.load_from_checkpoint(str(model_path))

        print(f"✓ Model loaded from {model_path}")


class SimpleLSTMClassifier(pl.LightningModule):
    """
    Simplified LSTM-based classifier as an alternative to TFT
    Better suited for binary classification
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        learning_rate: float = 0.001
    ):
        super().__init__()
        self.save_hyperparameters()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

        self.criterion = nn.BCELoss()
        self.learning_rate = learning_rate

    def forward(self, x):
        # x shape: (batch, seq_len, features)
        lstm_out, (h_n, c_n) = self.lstm(x)

        # Use last hidden state
        last_hidden = h_n[-1]

        # Classification
        output = self.fc(last_hidden)

        return output

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x).squeeze()
        loss = self.criterion(y_hat, y.float())
        self.log('train_loss', loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x).squeeze()
        loss = self.criterion(y_hat, y.float())
        self.log('val_loss', loss)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=3
        )
        return {
            'optimizer': optimizer,
            'lr_scheduler': scheduler,
            'monitor': 'val_loss'
        }


def train_transformer_model(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    max_epochs: int = 30
) -> Tuple[TransformerPredictor, Dict[str, float]]:
    """
    Complete training pipeline for Transformer model
    """
    print("\n" + "="*70)
    print("Temporal Fusion Transformer Training Pipeline")
    print("="*70)

    # Initialize model
    predictor = TransformerPredictor(
        max_prediction_length=1,
        max_encoder_length=50,
        hidden_size=64,
        attention_head_size=4,
        dropout=0.1,
        learning_rate=0.001,
        max_epochs=max_epochs
    )

    # Train model
    print("\nTraining Temporal Fusion Transformer...")
    predictor.train(train_df, val_df=None, batch_size=64)

    # Evaluate on test set
    print("\n" + "-"*70)
    print("Test Set Evaluation")
    print("-"*70)

    test_metrics = predictor.evaluate(test_df, test_df['failure_label'])

    print(f"\n✓ Test Metrics:")
    print(f"  - Precision: {test_metrics['precision']:.4f}")
    print(f"  - Recall: {test_metrics['recall']:.4f}")
    print(f"  - F1-Score: {test_metrics['f1_score']:.4f}")
    print(f"  - ROC-AUC: {test_metrics['roc_auc']:.4f}")

    return predictor, test_metrics


if __name__ == "__main__":
    from pathlib import Path

    data_dir = Path(__file__).parent.parent.parent / "data" / "processed"

    print("Loading processed data...")
    train_df = pd.read_parquet(data_dir / "train_processed.parquet")
    test_df = pd.read_parquet(data_dir / "test_processed.parquet")

    # Use subset for faster training in example
    train_df = train_df[train_df['engine_id'] <= 20]
    test_df = test_df[test_df['engine_id'] <= 10]

    # Train model
    model, metrics = train_transformer_model(
        train_df,
        test_df,
        max_epochs=10
    )

    # Save model
    model_dir = Path(__file__).parent.parent.parent / "models"
    model.save_model(model_dir / "transformer_challenger")

    print("\n" + "="*70)
    print("Transformer training complete!")
    print("="*70)
