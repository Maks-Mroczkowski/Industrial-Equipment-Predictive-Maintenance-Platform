"""
XGBoost Model for Predictive Maintenance (Champion Model)
Includes hyperparameter tuning with Optuna and SHAP interpretability
"""
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.model_selection import train_test_split
import optuna
from typing import Dict, Tuple, Any
import pickle
import json
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns


class XGBoostPredictor:
    """
    XGBoost-based failure prediction model with hyperparameter optimization
    """

    def __init__(
        self,
        params: Dict[str, Any] = None,
        early_stopping_rounds: int = 50
    ):
        self.params = params or self.get_default_params()
        self.early_stopping_rounds = early_stopping_rounds
        self.model = None
        self.feature_names = None
        self.feature_importance = None

    @staticmethod
    def get_default_params() -> Dict[str, Any]:
        """Default XGBoost parameters"""
        return {
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 300,
            'min_child_weight': 1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'gamma': 0,
            'reg_alpha': 0,
            'reg_lambda': 1,
            'random_state': 42,
            'tree_method': 'hist',
            'device': 'cpu',
        }

    def prepare_data(
        self,
        df: pd.DataFrame,
        target_col: str = 'failure_label'
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare features and target from dataframe
        """
        # Remove non-feature columns
        exclude_cols = [
            'engine_id', 'cycle', 'RUL', target_col,
            'operational_setting_1', 'operational_setting_2', 'operational_setting_3'
        ]

        feature_cols = [col for col in df.columns if col not in exclude_cols]

        X = df[feature_cols].copy()
        y = df[target_col].copy()

        self.feature_names = feature_cols

        return X, y

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame = None,
        y_val: pd.Series = None,
        verbose: bool = True
    ) -> Dict[str, float]:
        """
        Train XGBoost model
        """
        # Create DMatrix
        dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=self.feature_names)

        # Evaluation list
        evals = [(dtrain, 'train')]
        if X_val is not None and y_val is not None:
            dval = xgb.DMatrix(X_val, label=y_val, feature_names=self.feature_names)
            evals.append((dval, 'validation'))

        # Train model
        self.model = xgb.train(
            params=self.params,
            dtrain=dtrain,
            num_boost_round=self.params.get('n_estimators', 300),
            evals=evals,
            early_stopping_rounds=self.early_stopping_rounds,
            verbose_eval=verbose
        )

        # Store feature importance
        self.feature_importance = self.model.get_score(importance_type='gain')

        # Evaluate on validation set
        if X_val is not None:
            metrics = self.evaluate(X_val, y_val)
            return metrics

        return {}

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict failure probability"""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")

        dtest = xgb.DMatrix(X, feature_names=self.feature_names)
        predictions = self.model.predict(dtest)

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
        y_pred = (y_pred_proba >= threshold).astype(int)

        metrics = {
            'precision': precision_score(y, y_pred),
            'recall': recall_score(y, y_pred),
            'f1_score': f1_score(y, y_pred),
            'roc_auc': roc_auc_score(y, y_pred_proba),
        }

        return metrics

    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """
        Get top N most important features
        """
        if self.feature_importance is None:
            raise ValueError("Model not trained yet.")

        importance_df = pd.DataFrame({
            'feature': list(self.feature_importance.keys()),
            'importance': list(self.feature_importance.values())
        })

        importance_df = importance_df.sort_values('importance', ascending=False)
        return importance_df.head(top_n)

    def plot_feature_importance(self, top_n: int = 20, figsize: Tuple[int, int] = (10, 8)):
        """
        Plot feature importance
        """
        importance_df = self.get_feature_importance(top_n)

        plt.figure(figsize=figsize)
        sns.barplot(data=importance_df, x='importance', y='feature', palette='viridis')
        plt.title(f'Top {top_n} Feature Importance (XGBoost)', fontsize=14, fontweight='bold')
        plt.xlabel('Importance (Gain)', fontsize=12)
        plt.ylabel('Feature', fontsize=12)
        plt.tight_layout()

        return plt.gcf()

    def save_model(self, filepath: Path):
        """Save model to disk"""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        # Save XGBoost model
        model_path = filepath.with_suffix('.json')
        self.model.save_model(str(model_path))

        # Save metadata
        metadata = {
            'params': self.params,
            'feature_names': self.feature_names,
            'feature_importance': self.feature_importance
        }

        metadata_path = filepath.with_suffix('.metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        print(f"✓ Model saved: {model_path}")
        print(f"✓ Metadata saved: {metadata_path}")

    def load_model(self, filepath: Path):
        """Load model from disk"""
        filepath = Path(filepath)

        # Load XGBoost model
        model_path = filepath.with_suffix('.json')
        self.model = xgb.Booster()
        self.model.load_model(str(model_path))

        # Load metadata
        metadata_path = filepath.with_suffix('.metadata.json')
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)

        self.params = metadata['params']
        self.feature_names = metadata['feature_names']
        self.feature_importance = metadata['feature_importance']

        print(f"✓ Model loaded from {model_path}")


class XGBoostHyperparameterTuner:
    """
    Hyperparameter tuning for XGBoost using Optuna
    """

    def __init__(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series
    ):
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val

    def objective(self, trial: optuna.Trial) -> float:
        """
        Optuna objective function
        """
        # Define hyperparameter search space
        params = {
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'tree_method': 'hist',
            'device': 'cpu',
            'random_state': 42,

            # Tunable hyperparameters
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'n_estimators': trial.suggest_int('n_estimators', 100, 1000, step=100),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'gamma': trial.suggest_float('gamma', 0, 5),
            'reg_alpha': trial.suggest_float('reg_alpha', 0, 10),
            'reg_lambda': trial.suggest_float('reg_lambda', 0, 10),
        }

        # Train model
        model = XGBoostPredictor(params=params, early_stopping_rounds=50)
        model.feature_names = self.X_train.columns.tolist()

        dtrain = xgb.DMatrix(self.X_train, label=self.y_train, feature_names=model.feature_names)
        dval = xgb.DMatrix(self.X_val, label=self.y_val, feature_names=model.feature_names)

        model.model = xgb.train(
            params=params,
            dtrain=dtrain,
            num_boost_round=params['n_estimators'],
            evals=[(dtrain, 'train'), (dval, 'validation')],
            early_stopping_rounds=50,
            verbose_eval=False
        )

        # Evaluate on validation set
        y_pred_proba = model.predict(self.X_val)
        roc_auc = roc_auc_score(self.y_val, y_pred_proba)

        return roc_auc

    def tune(
        self,
        n_trials: int = 50,
        timeout: int = 3600
    ) -> Tuple[Dict[str, Any], optuna.Study]:
        """
        Run hyperparameter optimization
        """
        print(f"Starting hyperparameter tuning with {n_trials} trials...")

        study = optuna.create_study(
            direction='maximize',
            sampler=optuna.samplers.TPESampler(seed=42)
        )

        study.optimize(
            self.objective,
            n_trials=n_trials,
            timeout=timeout,
            show_progress_bar=True
        )

        print(f"\n✓ Tuning complete!")
        print(f"  - Best ROC-AUC: {study.best_value:.4f}")
        print(f"  - Best params: {study.best_params}")

        return study.best_params, study


def train_xgboost_model(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    use_optuna: bool = False,
    n_trials: int = 50
) -> Tuple[XGBoostPredictor, Dict[str, float]]:
    """
    Complete training pipeline for XGBoost model
    """
    print("\n" + "="*70)
    print("XGBoost Training Pipeline")
    print("="*70)

    # Initialize model
    predictor = XGBoostPredictor()

    # Prepare data
    print("\nPreparing training data...")
    X_train_full, y_train_full = predictor.prepare_data(train_df)
    X_test, y_test = predictor.prepare_data(test_df)

    # Split training data for validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full,
        test_size=0.2,
        random_state=42,
        stratify=y_train_full
    )

    print(f"  - Training samples: {len(X_train):,}")
    print(f"  - Validation samples: {len(X_val):,}")
    print(f"  - Test samples: {len(X_test):,}")
    print(f"  - Features: {len(predictor.feature_names)}")

    # Hyperparameter tuning
    if use_optuna:
        print("\n" + "-"*70)
        print("Hyperparameter Tuning with Optuna")
        print("-"*70)

        tuner = XGBoostHyperparameterTuner(X_train, y_train, X_val, y_val)
        best_params, study = tuner.tune(n_trials=n_trials)

        # Update model with best parameters
        predictor.params.update(best_params)

    # Train model
    print("\n" + "-"*70)
    print("Training XGBoost Model")
    print("-"*70)

    predictor.train(X_train, y_train, X_val, y_val, verbose=True)

    # Evaluate on test set
    print("\n" + "-"*70)
    print("Test Set Evaluation")
    print("-"*70)

    test_metrics = predictor.evaluate(X_test, y_test)

    print(f"\n✓ Test Metrics:")
    print(f"  - Precision: {test_metrics['precision']:.4f}")
    print(f"  - Recall: {test_metrics['recall']:.4f}")
    print(f"  - F1-Score: {test_metrics['f1_score']:.4f}")
    print(f"  - ROC-AUC: {test_metrics['roc_auc']:.4f}")

    return predictor, test_metrics


if __name__ == "__main__":
    # Load processed data
    from pathlib import Path
    import sys

    data_dir = Path(__file__).parent.parent.parent / "data" / "processed"

    print("Loading processed data...")
    train_df = pd.read_parquet(data_dir / "train_processed.parquet")
    test_df = pd.read_parquet(data_dir / "test_processed.parquet")

    # Train model
    model, metrics = train_xgboost_model(
        train_df,
        test_df,
        use_optuna=False,  # Set to True for hyperparameter tuning
        n_trials=50
    )

    # Save model
    model_dir = Path(__file__).parent.parent.parent / "models"
    model.save_model(model_dir / "xgboost_champion")

    print("\n" + "="*70)
    print("XGBoost training complete!")
    print("="*70)
