"""
Training orchestration with MLflow experiment tracking
Trains both XGBoost and Transformer models with comprehensive logging
"""
import argparse
import mlflow
import mlflow.sklearn
import mlflow.pytorch
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import sys
import json

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from models.xgboost_model import XGBoostPredictor, train_xgboost_model
from models.transformer_model import TransformerPredictor, train_transformer_model
from sklearn.model_selection import train_test_split


class MLflowTrainingOrchestrator:
    """
    Orchestrates model training with MLflow experiment tracking
    """

    def __init__(
        self,
        experiment_name: str = "predictive-maintenance",
        tracking_uri: str = "http://localhost:5000"
    ):
        self.experiment_name = experiment_name
        self.tracking_uri = tracking_uri

        # Set up MLflow
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

        print(f"✓ MLflow configured:")
        print(f"  - Tracking URI: {tracking_uri}")
        print(f"  - Experiment: {experiment_name}")

    def train_xgboost(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        use_optuna: bool = False,
        n_trials: int = 50,
        params: dict = None
    ) -> tuple:
        """
        Train XGBoost model with MLflow tracking
        """
        with mlflow.start_run(run_name=f"xgboost_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):

            # Log parameters
            mlflow.log_param("model_type", "xgboost")
            mlflow.log_param("use_optuna", use_optuna)
            mlflow.log_param("n_trials", n_trials if use_optuna else 0)
            mlflow.log_param("train_samples", len(train_df))
            mlflow.log_param("test_samples", len(test_df))

            # Initialize predictor
            predictor = XGBoostPredictor(params=params)

            # Prepare data
            X_train_full, y_train_full = predictor.prepare_data(train_df)
            X_test, y_test = predictor.prepare_data(test_df)

            # Split for validation
            X_train, X_val, y_train, y_val = train_test_split(
                X_train_full, y_train_full,
                test_size=0.2,
                random_state=42,
                stratify=y_train_full
            )

            mlflow.log_param("n_features", len(predictor.feature_names))
            mlflow.log_param("validation_size", len(X_val))

            # Log XGBoost parameters
            for key, value in predictor.params.items():
                mlflow.log_param(f"xgb_{key}", value)

            # Train model
            print("\n" + "="*70)
            print("Training XGBoost with MLflow tracking")
            print("="*70)

            val_metrics = predictor.train(X_train, y_train, X_val, y_val, verbose=False)

            # Log validation metrics
            for metric_name, metric_value in val_metrics.items():
                mlflow.log_metric(f"val_{metric_name}", metric_value)

            # Evaluate on test set
            test_metrics = predictor.evaluate(X_test, y_test)

            # Log test metrics
            for metric_name, metric_value in test_metrics.items():
                mlflow.log_metric(f"test_{metric_name}", metric_value)

            print(f"\n✓ Test Metrics:")
            for metric_name, metric_value in test_metrics.items():
                print(f"  - {metric_name}: {metric_value:.4f}")

            # Log feature importance
            importance_df = predictor.get_feature_importance(top_n=20)
            importance_file = Path("feature_importance.csv")
            importance_df.to_csv(importance_file, index=False)
            mlflow.log_artifact(str(importance_file))
            importance_file.unlink()

            # Plot and log feature importance
            fig = predictor.plot_feature_importance(top_n=20)
            fig_file = Path("feature_importance.png")
            fig.savefig(fig_file, dpi=150, bbox_inches='tight')
            mlflow.log_artifact(str(fig_file))
            fig_file.unlink()

            # Save and log model
            model_dir = Path("temp_model")
            model_dir.mkdir(exist_ok=True)
            predictor.save_model(model_dir / "xgboost_model")

            # Log model to MLflow
            mlflow.sklearn.log_model(
                sk_model=predictor.model,
                artifact_path="model",
                registered_model_name="xgboost-champion"
            )

            # Clean up temp directory
            import shutil
            shutil.rmtree(model_dir)

            # Get run ID
            run_id = mlflow.active_run().info.run_id
            print(f"\n✓ MLflow Run ID: {run_id}")

            return predictor, test_metrics, run_id

    def train_transformer(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        max_epochs: int = 30,
        batch_size: int = 64
    ) -> tuple:
        """
        Train Transformer model with MLflow tracking
        """
        with mlflow.start_run(run_name=f"transformer_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):

            # Log parameters
            mlflow.log_param("model_type", "transformer")
            mlflow.log_param("max_epochs", max_epochs)
            mlflow.log_param("batch_size", batch_size)
            mlflow.log_param("train_samples", len(train_df))
            mlflow.log_param("test_samples", len(test_df))

            # Initialize predictor
            predictor = TransformerPredictor(
                max_prediction_length=1,
                max_encoder_length=50,
                hidden_size=64,
                attention_head_size=4,
                dropout=0.1,
                learning_rate=0.001,
                max_epochs=max_epochs
            )

            # Log model hyperparameters
            mlflow.log_param("hidden_size", predictor.hidden_size)
            mlflow.log_param("attention_heads", predictor.attention_head_size)
            mlflow.log_param("dropout", predictor.dropout)
            mlflow.log_param("learning_rate", predictor.learning_rate)

            # Train model
            print("\n" + "="*70)
            print("Training Transformer with MLflow tracking")
            print("="*70)

            predictor.train(train_df, val_df=None, batch_size=batch_size)

            # Evaluate on test set
            test_metrics = predictor.evaluate(test_df, test_df['failure_label'])

            # Log test metrics
            for metric_name, metric_value in test_metrics.items():
                mlflow.log_metric(f"test_{metric_name}", metric_value)

            print(f"\n✓ Test Metrics:")
            for metric_name, metric_value in test_metrics.items():
                print(f"  - {metric_name}: {metric_value:.4f}")

            # Log model to MLflow
            mlflow.pytorch.log_model(
                pytorch_model=predictor.model,
                artifact_path="model",
                registered_model_name="transformer-challenger"
            )

            # Get run ID
            run_id = mlflow.active_run().info.run_id
            print(f"\n✓ MLflow Run ID: {run_id}")

            return predictor, test_metrics, run_id

    def compare_models(self, xgb_metrics: dict, transformer_metrics: dict):
        """
        Compare XGBoost and Transformer models
        """
        print("\n" + "="*70)
        print("Model Comparison")
        print("="*70)

        comparison_df = pd.DataFrame({
            'XGBoost': xgb_metrics,
            'Transformer': transformer_metrics
        }).T

        print(comparison_df.to_string())

        # Determine winner
        print("\n" + "-"*70)
        xgb_f1 = xgb_metrics['f1_score']
        transformer_f1 = transformer_metrics['f1_score']

        if transformer_f1 > xgb_f1:
            improvement = (transformer_f1 - xgb_f1) / xgb_f1 * 100
            print(f"🏆 Transformer outperforms XGBoost by {improvement:.2f}%")
            if improvement > 5:
                print("   → Recommend promoting Transformer to production")
            else:
                print("   → Improvement marginal, continue monitoring")
        else:
            print(f"🏆 XGBoost remains the champion")
            print("   → Keep XGBoost as primary model")

        print("-"*70)

        # Save comparison
        comparison_df.to_csv("model_comparison.csv")
        print("\n✓ Comparison saved to model_comparison.csv")


def main():
    """
    Main training pipeline
    """
    parser = argparse.ArgumentParser(description="Train predictive maintenance models")
    parser.add_argument(
        "--model",
        type=str,
        choices=["xgboost", "transformer", "both"],
        default="both",
        help="Which model to train"
    )
    parser.add_argument(
        "--use-optuna",
        action="store_true",
        help="Use Optuna for XGBoost hyperparameter tuning"
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=50,
        help="Number of Optuna trials"
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=30,
        help="Max epochs for Transformer training"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Directory containing processed data"
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="predictive-maintenance",
        help="MLflow experiment name"
    )

    args = parser.parse_args()

    # Set data directory
    if args.data_dir is None:
        data_dir = Path(__file__).parent.parent.parent / "data" / "processed"
    else:
        data_dir = Path(args.data_dir)

    # Load processed data
    print("\n" + "="*70)
    print("Loading Processed Data")
    print("="*70)

    train_file = data_dir / "train_processed.parquet"
    test_file = data_dir / "test_processed.parquet"

    if not train_file.exists():
        print(f"❌ Error: Training data not found at {train_file}")
        print("   Run feature engineering first: python src/features/engineering.py")
        sys.exit(1)

    train_df = pd.read_parquet(train_file)
    test_df = pd.read_parquet(test_file)

    print(f"✓ Data loaded:")
    print(f"  - Training samples: {len(train_df):,}")
    print(f"  - Test samples: {len(test_df):,}")
    print(f"  - Features: {len(train_df.columns)}")

    # Initialize orchestrator
    orchestrator = MLflowTrainingOrchestrator(experiment_name=args.experiment_name)

    # Train models
    xgb_metrics = None
    transformer_metrics = None

    if args.model in ["xgboost", "both"]:
        xgb_model, xgb_metrics, xgb_run_id = orchestrator.train_xgboost(
            train_df,
            test_df,
            use_optuna=args.use_optuna,
            n_trials=args.n_trials
        )

        # Save model locally
        model_dir = Path(__file__).parent.parent.parent / "models"
        xgb_model.save_model(model_dir / "xgboost_champion")

    if args.model in ["transformer", "both"]:
        # Use subset for Transformer to reduce training time
        print("\n⚠️  Using subset of data for Transformer training (faster)")
        train_subset = train_df[train_df['engine_id'] <= 30]
        test_subset = test_df[test_df['engine_id'] <= 15]

        transformer_model, transformer_metrics, transformer_run_id = orchestrator.train_transformer(
            train_subset,
            test_subset,
            max_epochs=args.max_epochs
        )

        # Save model locally
        model_dir = Path(__file__).parent.parent.parent / "models"
        transformer_model.save_model(model_dir / "transformer_challenger")

    # Compare models
    if args.model == "both" and xgb_metrics and transformer_metrics:
        orchestrator.compare_models(xgb_metrics, transformer_metrics)

    print("\n" + "="*70)
    print("Training Complete!")
    print("="*70)
    print("\nNext steps:")
    print("  1. View experiments: mlflow ui --port 5000")
    print("  2. Compare model performance in MLflow UI")
    print("  3. Deploy best model to production")


if __name__ == "__main__":
    main()
