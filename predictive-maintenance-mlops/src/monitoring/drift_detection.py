"""
Evidently AI-based drift detection for monitoring data and model performance drift
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple
import json

from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, TargetDriftPreset, DataQualityPreset
from evidently.metrics import *
from evidently.test_suite import TestSuite
from evidently.tests import *


class DriftDetector:
    """
    Drift detection using Evidently AI
    Monitors data drift, target drift, and model performance degradation
    """

    def __init__(
        self,
        reference_data: pd.DataFrame = None,
        drift_threshold: float = 0.15,
        output_dir: Path = None
    ):
        self.reference_data = reference_data
        self.drift_threshold = drift_threshold

        if output_dir is None:
            self.output_dir = Path(__file__).parent.parent.parent / "monitoring" / "evidently_reports"
        else:
            self.output_dir = Path(output_dir)

        self.output_dir.mkdir(parents=True, exist_ok=True)

    def set_reference_data(self, reference_data: pd.DataFrame):
        """Set reference dataset for drift detection"""
        self.reference_data = reference_data
        print(f"✓ Reference data set: {len(reference_data)} samples")

    def detect_data_drift(
        self,
        current_data: pd.DataFrame,
        save_report: bool = True
    ) -> Dict:
        """
        Detect data drift between reference and current data
        """
        if self.reference_data is None:
            raise ValueError("Reference data not set. Call set_reference_data() first.")

        print("\n" + "="*70)
        print("Data Drift Detection")
        print("="*70)

        # Select sensor columns for drift detection
        sensor_cols = [col for col in self.reference_data.columns if col.startswith('sensor_')]

        # Create Evidently report
        data_drift_report = Report(metrics=[
            DataDriftPreset(columns=sensor_cols[:10]),  # Monitor first 10 sensors
        ])

        # Run report
        data_drift_report.run(
            reference_data=self.reference_data,
            current_data=current_data
        )

        # Extract metrics
        report_dict = data_drift_report.as_dict()

        # Parse drift results
        drift_detected = False
        drifted_features = []

        try:
            metrics = report_dict['metrics']
            for metric in metrics:
                if 'result' in metric and 'drift_share' in metric['result']:
                    drift_share = metric['result']['drift_share']
                    if drift_share > self.drift_threshold:
                        drift_detected = True

                    # Get drifted features
                    if 'drift_by_columns' in metric['result']:
                        drift_by_columns = metric['result']['drift_by_columns']
                        for col, details in drift_by_columns.items():
                            if details.get('drift_detected', False):
                                drifted_features.append(col)

        except Exception as e:
            print(f"⚠️  Error parsing drift results: {e}")

        # Save HTML report
        if save_report:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            report_file = self.output_dir / f"data_drift_{timestamp}.html"
            data_drift_report.save_html(str(report_file))
            print(f"\n✓ Report saved: {report_file}")

        # Print results
        print(f"\n{'='*70}")
        print(f"Drift Detection Results")
        print(f"{'='*70}")
        print(f"Drift detected: {'YES' if drift_detected else 'NO'}")
        print(f"Drifted features: {len(drifted_features)}")
        if drifted_features:
            print(f"Features with drift: {', '.join(drifted_features[:10])}")

        return {
            'drift_detected': drift_detected,
            'drifted_features': drifted_features,
            'drift_share': len(drifted_features) / len(sensor_cols) if sensor_cols else 0,
            'timestamp': datetime.now().isoformat()
        }

    def detect_target_drift(
        self,
        current_data: pd.DataFrame,
        target_col: str = 'failure_label',
        save_report: bool = True
    ) -> Dict:
        """
        Detect target drift (changes in failure rate)
        """
        if self.reference_data is None:
            raise ValueError("Reference data not set.")

        if target_col not in self.reference_data.columns:
            raise ValueError(f"Target column {target_col} not found")

        print("\n" + "="*70)
        print("Target Drift Detection")
        print("="*70)

        # Create report
        target_drift_report = Report(metrics=[
            TargetDriftPreset(),
        ])

        # Run report
        target_drift_report.run(
            reference_data=self.reference_data,
            current_data=current_data,
            column_mapping=None
        )

        # Calculate failure rates
        ref_failure_rate = self.reference_data[target_col].mean()
        curr_failure_rate = current_data[target_col].mean()
        rate_change = abs(curr_failure_rate - ref_failure_rate)

        # Detect significant drift (>10% change in failure rate)
        target_drift_detected = rate_change > 0.1

        # Save report
        if save_report:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            report_file = self.output_dir / f"target_drift_{timestamp}.html"
            target_drift_report.save_html(str(report_file))
            print(f"\n✓ Report saved: {report_file}")

        print(f"\n{'='*70}")
        print(f"Target Drift Results")
        print(f"{'='*70}")
        print(f"Reference failure rate: {ref_failure_rate:.4f}")
        print(f"Current failure rate: {curr_failure_rate:.4f}")
        print(f"Change: {rate_change:.4f}")
        print(f"Target drift detected: {'YES' if target_drift_detected else 'NO'}")

        return {
            'target_drift_detected': target_drift_detected,
            'ref_failure_rate': ref_failure_rate,
            'curr_failure_rate': curr_failure_rate,
            'rate_change': rate_change,
            'timestamp': datetime.now().isoformat()
        }

    def detect_data_quality_issues(
        self,
        current_data: pd.DataFrame,
        save_report: bool = True
    ) -> Dict:
        """
        Detect data quality issues (missing values, outliers, etc.)
        """
        print("\n" + "="*70)
        print("Data Quality Check")
        print("="*70)

        # Create report
        data_quality_report = Report(metrics=[
            DataQualityPreset(),
        ])

        # Run report
        data_quality_report.run(
            reference_data=self.reference_data,
            current_data=current_data
        )

        # Check for quality issues
        missing_values = current_data.isnull().sum().sum()
        total_values = current_data.shape[0] * current_data.shape[1]
        missing_percentage = (missing_values / total_values) * 100

        quality_issues = missing_percentage > 5  # More than 5% missing

        # Save report
        if save_report:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            report_file = self.output_dir / f"data_quality_{timestamp}.html"
            data_quality_report.save_html(str(report_file))
            print(f"\n✓ Report saved: {report_file}")

        print(f"\n{'='*70}")
        print(f"Data Quality Results")
        print(f"{'='*70}")
        print(f"Missing values: {missing_values} ({missing_percentage:.2f}%)")
        print(f"Quality issues detected: {'YES' if quality_issues else 'NO'}")

        return {
            'quality_issues_detected': quality_issues,
            'missing_values': int(missing_values),
            'missing_percentage': float(missing_percentage),
            'timestamp': datetime.now().isoformat()
        }

    def comprehensive_drift_check(
        self,
        current_data: pd.DataFrame,
        target_col: str = 'failure_label'
    ) -> Dict:
        """
        Run comprehensive drift detection (data drift + target drift + data quality)
        """
        print("\n" + "="*70)
        print("Comprehensive Drift Check")
        print("="*70)

        results = {}

        # Data drift
        try:
            data_drift_results = self.detect_data_drift(current_data, save_report=True)
            results['data_drift'] = data_drift_results
        except Exception as e:
            print(f"⚠️  Data drift detection failed: {e}")
            results['data_drift'] = {'error': str(e)}

        # Target drift
        try:
            target_drift_results = self.detect_target_drift(current_data, target_col, save_report=True)
            results['target_drift'] = target_drift_results
        except Exception as e:
            print(f"⚠️  Target drift detection failed: {e}")
            results['target_drift'] = {'error': str(e)}

        # Data quality
        try:
            quality_results = self.detect_data_quality_issues(current_data, save_report=True)
            results['data_quality'] = quality_results
        except Exception as e:
            print(f"⚠️  Data quality check failed: {e}")
            results['data_quality'] = {'error': str(e)}

        # Overall recommendation
        needs_retraining = False
        if results.get('data_drift', {}).get('drift_detected', False):
            needs_retraining = True
        if results.get('target_drift', {}).get('target_drift_detected', False):
            needs_retraining = True

        results['needs_retraining'] = needs_retraining
        results['timestamp'] = datetime.now().isoformat()

        # Save summary
        summary_file = self.output_dir / f"drift_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(summary_file, 'w') as f:
            json.dump(results, f, indent=2)

        print(f"\n{'='*70}")
        print(f"Comprehensive Results")
        print(f"{'='*70}")
        print(f"Retraining needed: {'YES' if needs_retraining else 'NO'}")
        print(f"Summary saved: {summary_file}")

        return results


def run_drift_monitoring(
    reference_data_path: Path,
    current_data_path: Path,
    target_col: str = 'failure_label'
):
    """
    Standalone function to run drift monitoring
    """
    print("\n" + "="*70)
    print("Drift Monitoring Pipeline")
    print("="*70)

    # Load data
    print("\nLoading data...")
    reference_df = pd.read_parquet(reference_data_path)
    current_df = pd.read_parquet(current_data_path)

    print(f"✓ Reference data: {len(reference_df)} samples")
    print(f"✓ Current data: {len(current_df)} samples")

    # Initialize detector
    detector = DriftDetector(reference_data=reference_df, drift_threshold=0.15)

    # Run comprehensive check
    results = detector.comprehensive_drift_check(current_df, target_col=target_col)

    return results


if __name__ == "__main__":
    # Example usage
    data_dir = Path(__file__).parent.parent.parent / "data" / "processed"

    reference_path = data_dir / "train_processed.parquet"
    current_path = data_dir / "test_processed.parquet"

    if reference_path.exists() and current_path.exists():
        results = run_drift_monitoring(reference_path, current_path)

        print("\n" + "="*70)
        print("Drift monitoring complete!")
        print("="*70)
    else:
        print("❌ Processed data not found. Run feature engineering first.")
