"""
Utility functions for ML prediction models.
Handles calculations for confidence scoring, date operations, and data formatting.
"""

import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Any


def calculate_confidence_score(
    amount_stability: float,
    interval_consistency: float,
    frequency_count: int,
    date_pattern_strength: float
) -> float:
    """
    Calculate overall confidence score for recurring payment prediction.
    
    Args:
        amount_stability: Score 0-1 indicating amount consistency
        interval_consistency: Score 0-1 indicating regular intervals
        frequency_count: Number of transactions observed
        date_pattern_strength: Score 0-1 indicating predictable date patterns
    
    Returns:
        Confidence score between 0 and 1
    """
    # Weight different factors
    weights = {
        'amount_stability': 0.25,
        'interval_consistency': 0.35,
        'frequency_count': 0.20,
        'pattern_strength': 0.20
    }
    
    # Normalize frequency count (diminishing returns after 6+ transactions)
    frequency_score = min(frequency_count / 6.0, 1.0)
    
    # Calculate weighted confidence
    confidence = (
        weights['amount_stability'] * amount_stability +
        weights['interval_consistency'] * interval_consistency +
        weights['frequency_count'] * frequency_score +
        weights['pattern_strength'] * date_pattern_strength
    )
    
    return round(min(max(confidence, 0), 1), 3)


def calculate_days_between_dates(dates: List[datetime]) -> List[int]:
    """
    Calculate days between consecutive dates.
    
    Args:
        dates: List of datetime objects sorted chronologically
    
    Returns:
        List of day intervals between consecutive dates
    """
    if len(dates) < 2:
        return []
    
    intervals = []
    for i in range(1, len(dates)):
        delta = (dates[i] - dates[i-1]).days
        intervals.append(delta)
    
    return intervals


def calculate_interval_consistency(intervals: List[int]) -> Tuple[float, float, float]:
    """
    Measure consistency of transaction intervals.
    
    Args:
        intervals: List of day intervals
    
    Returns:
        Tuple of (consistency_score, mean_interval, std_deviation)
    """
    if len(intervals) < 2:
        return 0.0, 0, 0
    
    mean_interval = np.mean(intervals)
    std_dev = np.std(intervals)
    
    # Calculate coefficient of variation (CV)
    # Lower CV = more consistent intervals
    cv = std_dev / mean_interval if mean_interval > 0 else float('inf')
    
    # Convert CV to consistency score (0-1)
    # cv < 0.1 is very consistent, cv > 0.5 is very inconsistent
    consistency_score = max(0, 1 - (cv / 0.5))
    consistency_score = min(consistency_score, 1.0)
    
    return round(consistency_score, 3), round(mean_interval, 1), round(std_dev, 2)


def generate_recurrence_label(mean_interval: float) -> str:
    """
    Generate human-readable recurrence label from mean interval.
    
    Args:
        mean_interval: Average days between transactions
    
    Returns:
        Recurrence label string
    """
    if mean_interval < 2:
        return "DAILY"
    elif mean_interval < 8:
        return "WEEKLY"
    elif mean_interval < 20:
        return "BIWEEKLY"
    elif mean_interval < 45:
        return "MONTHLY"
    elif mean_interval < 100:
        return "BIMONTHLY"
    elif mean_interval < 200:
        return "QUARTERLY"
    else:
        return "ANNUAL"


def estimate_next_date(transaction_dates: List[datetime]) -> datetime:
    """
    Estimate next transaction date based on historical intervals.
    
    Args:
        transaction_dates: List of datetime objects (sorted)
    
    Returns:
        Estimated next transaction date
    """
    if not transaction_dates:
        return None
    
    intervals = calculate_days_between_dates(transaction_dates)
    
    if not intervals:
        # If only one transaction, assume 30 days
        return transaction_dates[-1] + timedelta(days=30)
    
    # Use median for robustness against outliers
    median_interval = np.median(intervals)
    next_date = transaction_dates[-1] + timedelta(days=int(median_interval))
    
    return next_date


def calculate_amount_variance(amounts: List[float]) -> Tuple[float, float, float]:
    """
    Calculate statistical measures for transaction amounts.
    
    Args:
        amounts: List of transaction amounts
    
    Returns:
        Tuple of (mean, variance, coefficient_of_variation)
    """
    if not amounts:
        return 0, 0, 0
    
    amounts_array = np.array(amounts)
    mean = np.mean(amounts_array)
    variance = np.var(amounts_array)
    
    # Coefficient of variation
    cv = (np.std(amounts_array) / mean) if mean != 0 else 0
    
    return round(mean, 2), round(variance, 2), round(cv, 3)


def calculate_amount_stability(amounts: List[float]) -> float:
    """
    Calculate stability score for transaction amounts (0-1).
    
    Lower variability = higher stability
    
    Args:
        amounts: List of transaction amounts
    
    Returns:
        Stability score (0-1)
    """
    if len(amounts) < 2:
        return 1.0
    
    _, _, cv = calculate_amount_variance(amounts)
    
    # cv < 0.05 is very stable, cv > 0.3 is unstable
    stability = max(0, 1 - (cv / 0.3))
    stability = min(stability, 1.0)
    
    return round(stability, 3)


def format_transaction_record(
    date: str,
    merchant: str,
    category: str,
    amount: float
) -> Dict[str, Any]:
    """
    Format and validate a transaction record.
    
    Args:
        date: Transaction date as string (YYYY-MM-DD)
        merchant: Merchant name
        category: Transaction category
        amount: Transaction amount
    
    Returns:
        Formatted transaction dictionary
    """
    try:
        transaction_date = datetime.strptime(date, "%Y-%m-%d")
        
        return {
            'date': transaction_date,
            'date_str': date,
            'merchant': merchant.strip().upper(),
            'category': category.strip().upper(),
            'amount': float(amount)
        }
    except (ValueError, AttributeError) as e:
        raise ValueError(f"Invalid transaction record: {e}")


def normalize_merchant_name(merchant_name: str) -> str:
    """
    Normalize merchant name for grouping.
    
    Args:
        merchant_name: Raw merchant name
    
    Returns:
        Normalized merchant name
    """
    return merchant_name.strip().upper().replace("  ", " ")


def calculate_date_pattern_strength(intervals: List[int]) -> float:
    """
    Calculate how predictable the date pattern is.
    
    Args:
        intervals: List of day intervals
    
    Returns:
        Pattern strength score (0-1)
    """
    if len(intervals) < 2:
        return 0.0
    
    # Check for common patterns (multiples of 7, 30, etc.)
    common_patterns = [7, 14, 30, 31]
    
    matches = 0
    for interval in intervals:
        for pattern in common_patterns:
            if abs(interval - pattern) <= 2:  # Allow 2-day tolerance
                matches += 1
                break
    
    pattern_strength = matches / len(intervals)
    return round(pattern_strength, 3)


def get_time_since_last_transaction(last_date: datetime) -> Dict[str, int]:
    """
    Calculate time elapsed since last transaction.
    
    Args:
        last_date: Last transaction date
    
    Returns:
        Dictionary with days, weeks, months ago
    """
    days_ago = (datetime.now() - last_date).days
    
    return {
        'days_ago': days_ago,
        'weeks_ago': days_ago // 7,
        'months_ago': days_ago // 30
    }
