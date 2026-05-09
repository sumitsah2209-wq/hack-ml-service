"""
Amount variance analyzer for transaction consistency analysis.
Analyzes payment amount patterns to assess stability of recurring payments.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
import pandas as pd


class AmountVarianceAnalyzer:
    """
    Analyzes consistency and variability of transaction amounts.
    Used to determine if payments to a merchant are stable enough to be recurring.
    """
    
    def __init__(self, outlier_threshold: float = 3.0):
        """
        Initialize amount variance analyzer.
        
        Args:
            outlier_threshold: Number of standard deviations to consider as outlier
        """
        self.outlier_threshold = outlier_threshold
        self.analysis_results = {}
    
    def analyze_amounts(self, amounts: List[float]) -> Dict:
        """
        Perform comprehensive analysis on transaction amounts.
        
        Args:
            amounts: List of transaction amounts
        
        Returns:
            Dictionary containing analysis results
        """
        if not amounts or len(amounts) == 0:
            return {
                'status': 'error',
                'message': 'No amounts provided'
            }
        
        amounts_array = np.array(amounts)
        
        # Calculate basic statistics
        mean = np.mean(amounts_array)
        median = np.median(amounts_array)
        std_dev = np.std(amounts_array)
        variance = np.var(amounts_array)
        
        # Calculate range
        min_amount = np.min(amounts_array)
        max_amount = np.max(amounts_array)
        amount_range = max_amount - min_amount
        
        # Coefficient of Variation (CV)
        cv = (std_dev / mean) if mean != 0 else 0
        
        # Identify outliers
        outliers = self._identify_outliers(amounts_array, mean, std_dev)
        
        # Calculate stability score
        stability_score = self._calculate_stability_score(cv, len(amounts))
        
        # Amount consistency level
        consistency_level = self._get_consistency_level(cv)
        
        analysis = {
            'count': len(amounts),
            'mean': round(mean, 2),
            'median': round(median, 2),
            'std_deviation': round(std_dev, 2),
            'variance': round(variance, 2),
            'coefficient_of_variation': round(cv, 4),
            'min_amount': round(min_amount, 2),
            'max_amount': round(max_amount, 2),
            'range': round(amount_range, 2),
            'stability_score': stability_score,
            'consistency_level': consistency_level,
            'outlier_count': len(outliers),
            'outliers': outliers,
            'percentile_25': round(np.percentile(amounts_array, 25), 2),
            'percentile_75': round(np.percentile(amounts_array, 75), 2),
            'iqr': round(np.percentile(amounts_array, 75) - np.percentile(amounts_array, 25), 2)
        }
        
        return analysis
    
    def _identify_outliers(
        self,
        amounts: np.ndarray,
        mean: float,
        std_dev: float
    ) -> List[float]:
        """
        Identify outlier amounts using z-score method.
        
        Args:
            amounts: Array of amounts
            mean: Mean of amounts
            std_dev: Standard deviation
        
        Returns:
            List of outlier amounts
        """
        if std_dev == 0:
            return []
        
        z_scores = np.abs((amounts - mean) / std_dev)
        outlier_mask = z_scores > self.outlier_threshold
        outliers = amounts[outlier_mask].tolist()
        
        return [round(x, 2) for x in outliers]
    
    def _calculate_stability_score(self, cv: float, transaction_count: int) -> float:
        """
        Calculate stability score based on CV and transaction count.
        
        Args:
            cv: Coefficient of variation
            transaction_count: Number of transactions
        
        Returns:
            Stability score (0-1)
        """
        # CV-based scoring
        if cv < 0.05:
            cv_score = 1.0
        elif cv < 0.10:
            cv_score = 0.95
        elif cv < 0.15:
            cv_score = 0.85
        elif cv < 0.25:
            cv_score = 0.70
        elif cv < 0.40:
            cv_score = 0.50
        else:
            cv_score = max(0, 1 - cv)
        
        # Transaction count bonus (more transactions = more confidence)
        count_bonus = min(transaction_count / 10.0, 0.2)
        
        stability = min(cv_score + count_bonus, 1.0)
        
        return round(stability, 3)
    
    def _get_consistency_level(self, cv: float) -> str:
        """
        Get human-readable consistency level.
        
        Args:
            cv: Coefficient of variation
        
        Returns:
            Consistency level string
        """
        if cv < 0.05:
            return "VERY HIGH"
        elif cv < 0.15:
            return "HIGH"
        elif cv < 0.30:
            return "MODERATE"
        elif cv < 0.50:
            return "LOW"
        else:
            return "VERY LOW"
    
    def compare_amounts(
        self,
        recent_amounts: List[float],
        historical_amounts: List[float]
    ) -> Dict:
        """
        Compare recent amounts with historical amounts to detect changes.
        
        Args:
            recent_amounts: Recent transaction amounts (e.g., last 3)
            historical_amounts: Historical transaction amounts
        
        Returns:
            Comparison analysis dictionary
        """
        recent_mean = np.mean(recent_amounts) if recent_amounts else 0
        historical_mean = np.mean(historical_amounts) if historical_amounts else 0
        
        if historical_mean == 0:
            percent_change = 0
        else:
            percent_change = ((recent_mean - historical_mean) / historical_mean) * 100
        
        is_increasing = recent_mean > historical_mean
        
        return {
            'recent_mean': round(recent_mean, 2),
            'historical_mean': round(historical_mean, 2),
            'percent_change': round(percent_change, 2),
            'is_increasing': is_increasing,
            'trend': 'INCREASING' if is_increasing else 'DECREASING',
            'significant_change': abs(percent_change) > 10
        }
    
    def get_expected_amount_range(
        self,
        amounts: List[float],
        confidence_interval: float = 0.95
    ) -> Dict:
        """
        Get expected amount range for next transaction.
        
        Args:
            amounts: Historical amounts
            confidence_interval: CI level (0.95 = 95%)
        
        Returns:
            Expected range with lower and upper bounds
        """
        amounts_array = np.array(amounts)
        mean = np.mean(amounts_array)
        std_dev = np.std(amounts_array)
        
        # For 95% CI, z-score is ~1.96
        z_scores = {0.90: 1.645, 0.95: 1.96, 0.99: 2.576}
        z = z_scores.get(confidence_interval, 1.96)
        
        margin_of_error = z * (std_dev / np.sqrt(len(amounts)))
        
        lower_bound = mean - margin_of_error
        upper_bound = mean + margin_of_error
        
        return {
            'expected_amount': round(mean, 2),
            'lower_bound': round(max(lower_bound, 0), 2),
            'upper_bound': round(upper_bound, 2),
            'margin_of_error': round(margin_of_error, 2),
            'confidence_level': f"{int(confidence_interval * 100)}%"
        }
    
    def detect_amount_anomalies(self, amounts: List[float]) -> Dict:
        """
        Detect anomalies in transaction amounts.
        
        Args:
            amounts: List of transaction amounts
        
        Returns:
            Dictionary with anomaly detection results
        """
        if len(amounts) < 3:
            return {'anomalies_detected': False, 'anomaly_count': 0}
        
        amounts_array = np.array(amounts)
        mean = np.mean(amounts_array)
        std_dev = np.std(amounts_array)
        
        # Calculate z-scores
        z_scores = np.abs((amounts_array - mean) / std_dev) if std_dev > 0 else np.zeros_like(amounts_array)
        
        # Detect anomalies
        anomaly_indices = np.where(z_scores > 2.5)[0].tolist()
        anomalies = [amounts[i] for i in anomaly_indices]
        
        return {
            'anomalies_detected': len(anomalies) > 0,
            'anomaly_count': len(anomalies),
            'anomaly_amounts': [round(a, 2) for a in anomalies],
            'anomaly_positions': anomaly_indices
        }
    
    def categorize_amount_pattern(
        self,
        amounts: List[float]
    ) -> str:
        """
        Categorize the amount payment pattern.
        
        Args:
            amounts: List of transaction amounts
        
        Returns:
            Pattern category string
        """
        analysis = self.analyze_amounts(amounts)
        cv = analysis['coefficient_of_variation']
        
        if cv < 0.08:
            return "FIXED_AMOUNT"
        elif cv < 0.25:
            return "SLIGHTLY_VARIABLE"
        else:
            return "HIGHLY_VARIABLE"
