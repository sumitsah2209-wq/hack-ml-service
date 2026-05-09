"""
Due date estimator for predicting next transaction date.
Analyzes transaction intervals to predict when next payment is likely to occur.
"""

import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional
from collections import Counter


class DueDateEstimator:
    """
    Estimates the next due date for a recurring payment based on historical patterns.
    """
    
    def __init__(self):
        """Initialize due date estimator."""
        self.last_prediction = None
    
    def estimate_next_due_date(
        self,
        transaction_dates: List[datetime],
        method: str = 'median'
    ) -> Dict:
        """
        Estimate the next due date based on transaction history.
        
        Args:
            transaction_dates: List of datetime objects (should be sorted)
            method: Estimation method - 'median', 'mean', or 'mode'
        
        Returns:
            Dictionary with predicted date and confidence
        """
        if not transaction_dates or len(transaction_dates) == 0:
            return {
                'status': 'error',
                'message': 'No transaction dates provided'
            }
        
        # Ensure dates are sorted
        sorted_dates = sorted(transaction_dates)
        
        # Calculate intervals between consecutive transactions
        intervals = self._calculate_intervals(sorted_dates)
        
        if not intervals:
            # Only one transaction, use default 30 days
            predicted_date = sorted_dates[-1] + timedelta(days=30)
            return {
                'predicted_date': predicted_date.strftime('%Y-%m-%d'),
                'confidence': 0.2,
                'method': 'default',
                'reason': 'Single transaction - using 30 day default'
            }
        
        # Calculate predicted interval
        if method == 'median':
            predicted_interval = int(np.median(intervals))
        elif method == 'mean':
            predicted_interval = int(np.mean(intervals))
        elif method == 'mode':
            predicted_interval = self._get_mode_interval(intervals)
        else:
            predicted_interval = int(np.median(intervals))
        
        # Calculate next due date
        last_date = sorted_dates[-1]
        predicted_date = last_date + timedelta(days=predicted_interval)
        
        # Calculate confidence score
        confidence = self._calculate_confidence(intervals, predicted_interval)
        
        # Analyze pattern type
        pattern_type = self._analyze_pattern(intervals)
        
        self.last_prediction = predicted_date
        
        return {
            'predicted_date': predicted_date.strftime('%Y-%m-%d'),
            'predicted_interval_days': predicted_interval,
            'confidence': round(confidence, 3),
            'pattern_type': pattern_type,
            'method': method,
            'last_transaction_date': last_date.strftime('%Y-%m-%d'),
            'intervals_analysis': self._get_intervals_analysis(intervals),
            'interval_consistency': self._calculate_interval_consistency(intervals)
        }
    
    def _calculate_intervals(self, dates: List[datetime]) -> List[int]:
        """
        Calculate days between consecutive transactions.
        
        Args:
            dates: Sorted list of datetime objects
        
        Returns:
            List of intervals in days
        """
        if len(dates) < 2:
            return []
        
        intervals = []
        for i in range(1, len(dates)):
            delta = (dates[i] - dates[i-1]).days
            intervals.append(delta)
        
        return intervals
    
    def _get_mode_interval(self, intervals: List[int]) -> int:
        """
        Get the most frequent interval.
        
        Args:
            intervals: List of intervals
        
        Returns:
            Most common interval
        """
        if not intervals:
            return 30
        
        counter = Counter(intervals)
        mode_interval = counter.most_common(1)[0][0]
        
        return mode_interval
    
    def _calculate_confidence(self, intervals: List[int], predicted_interval: int) -> float:
        """
        Calculate confidence score for the prediction.
        
        Args:
            intervals: List of observed intervals
            predicted_interval: Predicted interval
        
        Returns:
            Confidence score (0-1)
        """
        if len(intervals) < 2:
            return 0.3
        
        intervals_array = np.array(intervals)
        
        # Calculate how close intervals are to the predicted interval
        deviations = np.abs(intervals_array - predicted_interval)
        mean_deviation = np.mean(deviations)
        
        # Normalize deviation (smaller is better)
        deviation_score = max(0, 1 - (mean_deviation / predicted_interval))
        
        # Add bonus for more transactions
        transaction_bonus = min(len(intervals) / 10.0, 0.3)
        
        # Calculate coefficient of variation
        if np.mean(intervals_array) > 0:
            cv = np.std(intervals_array) / np.mean(intervals_array)
        else:
            cv = 1.0
        
        # Lower CV = higher confidence
        cv_score = max(0, 1 - cv)
        
        # Combine scores
        confidence = (deviation_score * 0.4 + cv_score * 0.4 + transaction_bonus * 0.2)
        
        return round(min(max(confidence, 0), 1), 3)
    
    def _analyze_pattern(self, intervals: List[int]) -> str:
        """
        Analyze and categorize the pattern type.
        
        Args:
            intervals: List of intervals
        
        Returns:
            Pattern type string
        """
        if not intervals:
            return "UNKNOWN"
        
        median_interval = int(np.median(intervals))
        std_dev = np.std(intervals)
        
        # Check for specific patterns
        if median_interval <= 7 and std_dev < 3:
            return "WEEKLY"
        elif median_interval <= 14 and std_dev < 4:
            return "BIWEEKLY"
        elif median_interval <= 31 and std_dev < 5:
            return "MONTHLY"
        elif median_interval <= 62 and std_dev < 10:
            return "BIMONTHLY"
        elif median_interval <= 93 and std_dev < 15:
            return "QUARTERLY"
        elif median_interval >= 300:
            return "ANNUAL"
        else:
            return "IRREGULAR"
    
    def _get_intervals_analysis(self, intervals: List[int]) -> Dict:
        """
        Get detailed analysis of intervals.
        
        Args:
            intervals: List of intervals
        
        Returns:
            Analysis dictionary
        """
        if not intervals:
            return {}
        
        intervals_array = np.array(intervals)
        
        return {
            'count': len(intervals),
            'mean': round(np.mean(intervals_array), 1),
            'median': int(np.median(intervals_array)),
            'std_deviation': round(np.std(intervals_array), 2),
            'min': int(np.min(intervals_array)),
            'max': int(np.max(intervals_array))
        }
    
    def _calculate_interval_consistency(self, intervals: List[int]) -> Dict:
        """
        Calculate consistency metrics for intervals.
        
        Args:
            intervals: List of intervals
        
        Returns:
            Consistency metrics
        """
        if len(intervals) < 2:
            return {'consistency_score': 0.0, 'coefficient_of_variation': 0.0}
        
        intervals_array = np.array(intervals)
        mean = np.mean(intervals_array)
        std_dev = np.std(intervals_array)
        
        # Coefficient of variation
        cv = (std_dev / mean) if mean > 0 else 0
        
        # Consistency score (inverse of CV)
        consistency = max(0, 1 - (cv / 0.5))
        consistency = min(consistency, 1.0)
        
        return {
            'consistency_score': round(consistency, 3),
            'coefficient_of_variation': round(cv, 3)
        }
    
    def estimate_date_range(
        self,
        transaction_dates: List[datetime],
        confidence_interval: float = 0.95
    ) -> Dict:
        """
        Estimate a range of probable next due dates.
        
        Args:
            transaction_dates: List of transaction dates
            confidence_interval: CI level (0.95 = 95%)
        
        Returns:
            Dictionary with date range
        """
        if not transaction_dates:
            return {'status': 'error'}
        
        sorted_dates = sorted(transaction_dates)
        intervals = self._calculate_intervals(sorted_dates)
        
        if not intervals:
            return {'status': 'error', 'message': 'Not enough data'}
        
        # Get predicted interval
        median_interval = int(np.median(intervals))
        std_dev = np.std(intervals)
        
        # z-score for 95% CI
        z_scores = {0.90: 1.645, 0.95: 1.96, 0.99: 2.576}
        z = z_scores.get(confidence_interval, 1.96)
        
        margin = int(z * std_dev)
        
        last_date = sorted_dates[-1]
        
        earliest_date = last_date + timedelta(days=max(1, median_interval - margin))
        latest_date = last_date + timedelta(days=median_interval + margin)
        most_likely_date = last_date + timedelta(days=median_interval)
        
        return {
            'most_likely_date': most_likely_date.strftime('%Y-%m-%d'),
            'earliest_possible_date': earliest_date.strftime('%Y-%m-%d'),
            'latest_possible_date': latest_date.strftime('%Y-%m-%d'),
            'confidence_interval': f"{int(confidence_interval * 100)}%",
            'margin_days': margin,
            'predicted_interval_days': median_interval
        }
    
    def detect_missed_payment(
        self,
        transaction_dates: List[datetime],
        current_date: datetime = None
    ) -> Dict:
        """
        Detect if a payment might have been missed based on expected pattern.
        
        Args:
            transaction_dates: List of transaction dates
            current_date: Current date (default: today)
        
        Returns:
            Dictionary with missed payment detection
        """
        if current_date is None:
            current_date = datetime.now()
        
        if not transaction_dates:
            return {'status': 'error'}
        
        sorted_dates = sorted(transaction_dates)
        intervals = self._calculate_intervals(sorted_dates)
        
        if not intervals:
            return {'missed': False, 'reason': 'Insufficient data'}
        
        median_interval = int(np.median(intervals))
        last_date = sorted_dates[-1]
        
        # Calculate expected next date
        expected_date = last_date + timedelta(days=median_interval)
        
        # Calculate how many days late
        days_overdue = (current_date - expected_date).days
        
        is_missed = days_overdue > int(median_interval * 0.2)  # 20% tolerance
        
        return {
            'missed': is_missed,
            'days_overdue': max(0, days_overdue),
            'expected_date': expected_date.strftime('%Y-%m-%d'),
            'last_transaction_date': last_date.strftime('%Y-%m-%d'),
            'expected_interval_days': median_interval
        }
