"""
Feature Engineering Pipeline for Predictive Maintenance
Generates 60+ time-series features from sensor data
"""
import pandas as pd
import numpy as np
from typing import List, Tuple, Dict
from scipy import stats
from scipy.fft import fft
from scipy.signal import welch
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class FeatureEngineer:
    """
    Comprehensive feature engineering for turbofan sensor data

    Feature Categories:
    1. Rolling Statistics (mean, std, min, max, skew, kurtosis)
    2. Trend Features (linear regression slopes)
    3. Lag Features (t-1, t-5, t-10)
    4. Rate of Change Features
    5. Frequency Domain Features (FFT, Power Spectral Density)
    6. Interaction Features
    7. Temporal Features
    """

    def __init__(
        self,
        rolling_windows: List[int] = [10, 50, 100],
        lag_features: List[int] = [1, 5, 10],
        sensor_columns: List[str] = None
    ):
        self.rolling_windows = rolling_windows
        self.lag_features = lag_features

        if sensor_columns is None:
            self.sensor_columns = [f'sensor_{i}' for i in range(1, 22)]
        else:
            self.sensor_columns = sensor_columns

        self.operational_columns = [
            'operational_setting_1',
            'operational_setting_2',
            'operational_setting_3'
        ]

        # Store feature names for later use
        self.feature_names = []

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply all feature engineering transformations"""
        print("Starting feature engineering pipeline...")

        df = df.copy()
        initial_features = len(df.columns)

        # 1. Rolling Statistics
        print("  [1/7] Computing rolling statistics...")
        df = self.add_rolling_statistics(df)

        # 2. Trend Features
        print("  [2/7] Computing trend features...")
        df = self.add_trend_features(df)

        # 3. Lag Features
        print("  [3/7] Computing lag features...")
        df = self.add_lag_features(df)

        # 4. Rate of Change
        print("  [4/7] Computing rate of change features...")
        df = self.add_rate_of_change_features(df)

        # 5. Frequency Domain Features
        print("  [5/7] Computing frequency domain features...")
        df = self.add_frequency_features(df)

        # 6. Interaction Features
        print("  [6/7] Computing interaction features...")
        df = self.add_interaction_features(df)

        # 7. Temporal Features
        print("  [7/7] Computing temporal features...")
        df = self.add_temporal_features(df)

        # Fill NaN values from rolling/lag operations
        df = self.handle_missing_values(df)

        final_features = len(df.columns)
        new_features = final_features - initial_features

        print(f"\n✓ Feature engineering complete!")
        print(f"  - Original features: {initial_features}")
        print(f"  - New features added: {new_features}")
        print(f"  - Total features: {final_features}")

        return df

    def add_rolling_statistics(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add rolling window statistics for each sensor
        - Mean, Std, Min, Max, Skewness, Kurtosis
        """
        df = df.copy()

        for window in self.rolling_windows:
            for sensor in self.sensor_columns:
                # Group by engine to maintain time series integrity
                grouped = df.groupby('engine_id')[sensor]

                # Rolling statistics
                df[f'{sensor}_rolling_mean_{window}'] = grouped.transform(
                    lambda x: x.rolling(window=window, min_periods=1).mean()
                )
                df[f'{sensor}_rolling_std_{window}'] = grouped.transform(
                    lambda x: x.rolling(window=window, min_periods=1).std()
                )
                df[f'{sensor}_rolling_min_{window}'] = grouped.transform(
                    lambda x: x.rolling(window=window, min_periods=1).min()
                )
                df[f'{sensor}_rolling_max_{window}'] = grouped.transform(
                    lambda x: x.rolling(window=window, min_periods=1).max()
                )

                # Advanced statistics for larger windows
                if window >= 50:
                    df[f'{sensor}_rolling_skew_{window}'] = grouped.transform(
                        lambda x: x.rolling(window=window, min_periods=10).skew()
                    )
                    df[f'{sensor}_rolling_kurt_{window}'] = grouped.transform(
                        lambda x: x.rolling(window=window, min_periods=10).kurt()
                    )

        return df

    def add_trend_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add linear regression slopes over rolling windows
        Captures if sensor values are increasing/decreasing
        """
        df = df.copy()

        for window in [50, 100]:  # Use larger windows for trends
            for sensor in self.sensor_columns:
                def calculate_slope(series):
                    if len(series) < 2:
                        return 0
                    x = np.arange(len(series))
                    slope, _, _, _, _ = stats.linregress(x, series)
                    return slope

                grouped = df.groupby('engine_id')[sensor]
                df[f'{sensor}_trend_{window}'] = grouped.transform(
                    lambda x: x.rolling(window=window, min_periods=2).apply(
                        calculate_slope, raw=True
                    )
                )

        return df

    def add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add lagged values (t-1, t-5, t-10)
        Captures historical sensor values
        """
        df = df.copy()

        for lag in self.lag_features:
            for sensor in self.sensor_columns:
                grouped = df.groupby('engine_id')[sensor]
                df[f'{sensor}_lag_{lag}'] = grouped.shift(lag)

        return df

    def add_rate_of_change_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add rate of change (velocity and acceleration)
        velocity = value(t) - value(t-1)
        acceleration = velocity(t) - velocity(t-1)
        """
        df = df.copy()

        for sensor in self.sensor_columns:
            grouped = df.groupby('engine_id')[sensor]

            # First derivative (velocity)
            df[f'{sensor}_velocity'] = grouped.diff()

            # Second derivative (acceleration)
            df[f'{sensor}_acceleration'] = grouped.diff().diff()

            # Rate of change over longer periods
            df[f'{sensor}_roc_5'] = grouped.pct_change(periods=5)

        return df

    def add_frequency_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add frequency domain features using FFT
        Captures periodic patterns in sensor data (especially vibration)
        """
        df = df.copy()

        # Focus on vibration and temperature sensors for frequency analysis
        key_sensors = ['sensor_3', 'sensor_4', 'sensor_8', 'sensor_9', 'sensor_11']

        window = 50

        for sensor in key_sensors:
            def compute_fft_features(series):
                if len(series) < window:
                    return pd.Series({
                        'fft_mean': 0,
                        'fft_max': 0,
                        'fft_std': 0,
                        'dominant_freq': 0
                    })

                # Compute FFT
                fft_vals = np.abs(fft(series))
                fft_vals = fft_vals[:len(fft_vals)//2]  # Take positive frequencies

                return pd.Series({
                    'fft_mean': np.mean(fft_vals),
                    'fft_max': np.max(fft_vals),
                    'fft_std': np.std(fft_vals),
                    'dominant_freq': np.argmax(fft_vals)
                })

            # Apply FFT on rolling window
            grouped = df.groupby('engine_id')[sensor]
            fft_features = grouped.rolling(window=window, min_periods=window).apply(
                lambda x: compute_fft_features(x).iloc[0], raw=False
            )

            df[f'{sensor}_fft_mean'] = fft_features

        return df

    def add_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add interaction features between sensors
        Captures relationships between different measurements
        """
        df = df.copy()

        # Temperature interactions
        df['temp_diff_1_2'] = df['sensor_1'] - df['sensor_2']
        df['temp_ratio_3_4'] = df['sensor_3'] / (df['sensor_4'] + 1e-6)

        # Pressure interactions
        df['pressure_diff_5_6'] = df['sensor_5'] - df['sensor_6']

        # Vibration interactions
        df['vibration_product_8_9'] = df['sensor_8'] * df['sensor_9']
        df['vibration_ratio_8_11'] = df['sensor_8'] / (df['sensor_11'] + 1e-6)

        # Temperature-Pressure relationship
        df['temp_pressure_ratio'] = df['sensor_2'] / (df['sensor_5'] + 1e-6)

        # Operational setting interactions
        df['op_setting_product_1_2'] = (
            df['operational_setting_1'] * df['operational_setting_2']
        )

        return df

    def add_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add temporal features based on cycle information
        """
        df = df.copy()

        # Normalized cycle (0 to 1 for each engine)
        df['cycle_normalized'] = df.groupby('engine_id')['cycle'].transform(
            lambda x: (x - x.min()) / (x.max() - x.min() + 1e-6)
        )

        # Time since start
        df['time_since_start'] = df['cycle']

        # Exponential moving average of cycles (gives more weight to recent cycles)
        df['cycle_ema'] = df.groupby('engine_id')['cycle'].transform(
            lambda x: x.ewm(span=10).mean()
        )

        return df

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values from rolling/lag operations
        Forward fill then backward fill
        """
        df = df.copy()

        # Forward fill within each engine
        df = df.groupby('engine_id').ffill()

        # Backward fill any remaining NaNs
        df = df.groupby('engine_id').bfill()

        # Fill any remaining NaNs with 0
        df = df.fillna(0)

        return df

    def create_failure_labels(
        self,
        df: pd.DataFrame,
        failure_window: int = 30
    ) -> pd.DataFrame:
        """
        Create binary failure labels based on RUL
        Label = 1 if failure will occur within failure_window cycles
        """
        df = df.copy()
        df['failure_label'] = (df['RUL'] <= failure_window).astype(int)

        return df


def prepare_datasets(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    failure_window: int = 30
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Apply feature engineering to both train and test datasets
    """
    print("\n" + "="*70)
    print("Feature Engineering Pipeline")
    print("="*70)

    # Initialize feature engineer
    feature_engineer = FeatureEngineer(
        rolling_windows=[10, 50, 100],
        lag_features=[1, 5, 10]
    )

    # Transform training data
    print("\nProcessing training data...")
    train_processed = feature_engineer.fit_transform(train_df)
    train_processed = feature_engineer.create_failure_labels(
        train_processed,
        failure_window=failure_window
    )

    # Transform test data
    print("\nProcessing test data...")
    test_processed = feature_engineer.fit_transform(test_df)
    test_processed = feature_engineer.create_failure_labels(
        test_processed,
        failure_window=failure_window
    )

    print("\n" + "="*70)
    print("Feature Engineering Complete!")
    print("="*70)

    # Print failure statistics
    print(f"\nTraining set failure distribution:")
    print(f"  - Normal operations: {(train_processed['failure_label']==0).sum():,} samples")
    print(f"  - Near failure: {(train_processed['failure_label']==1).sum():,} samples")
    print(f"  - Failure rate: {train_processed['failure_label'].mean()*100:.2f}%")

    print(f"\nTest set failure distribution:")
    print(f"  - Normal operations: {(test_processed['failure_label']==0).sum():,} samples")
    print(f"  - Near failure: {(test_processed['failure_label']==1).sum():,} samples")
    print(f"  - Failure rate: {test_processed['failure_label'].mean()*100:.2f}%")

    return train_processed, test_processed


def save_processed_data(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path
):
    """Save processed datasets"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_file = output_dir / "train_processed.parquet"
    test_file = output_dir / "test_processed.parquet"

    train_df.to_parquet(train_file, index=False)
    test_df.to_parquet(test_file, index=False)

    print(f"\n✓ Processed data saved:")
    print(f"  - Training: {train_file}")
    print(f"  - Test: {test_file}")

    return train_file, test_file


if __name__ == "__main__":
    # Import data loading functions
    import sys
    sys.path.append(str(Path(__file__).parent.parent))
    from data.download_data import load_cmapss_data

    # Load raw data
    print("Loading raw data...")
    train_df, test_df, rul_df = load_cmapss_data("FD001")

    # Apply feature engineering
    train_processed, test_processed = prepare_datasets(
        train_df,
        test_df,
        failure_window=30
    )

    # Save processed data
    output_dir = Path(__file__).parent.parent.parent / "data" / "processed"
    save_processed_data(train_processed, test_processed, output_dir)

    print("\n" + "="*70)
    print("All feature engineering complete!")
    print(f"Total engineered features: {len(train_processed.columns)}")
    print("="*70)
