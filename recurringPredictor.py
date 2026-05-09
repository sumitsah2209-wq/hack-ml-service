"""
Main recurring payment prediction model.
Integrates all analysis components to predict recurring payments.
"""

from typing import List, Dict, Optional
from datetime import datetime
import pandas as pd

from merchantClusterModel import MerchantClusterModel
from amountVarianceAnalyzer import AmountVarianceAnalyzer
from dueDateEstimator import DueDateEstimator
import modelUtils as utils


class RecurringPredictor:
    """
    Main model for predicting recurring payments.
    Combines merchant clustering, amount analysis, and date pattern detection.
    """
    
    def __init__(self, min_transactions: int = 3):
        """
        Initialize recurring payment predictor.
        
        Args:
            min_transactions: Minimum transactions needed to consider as recurring
        """
        self.min_transactions = min_transactions
        self.merchant_cluster_model = MerchantClusterModel(similarity_threshold=0.75)
        self.amount_analyzer = AmountVarianceAnalyzer()
        self.date_estimator = DueDateEstimator()
        self.predictions = {}
    
    def predict_recurring_payments(
        self,
        transactions: List[Dict]
    ) -> Dict:
        """
        Predict recurring payments from transaction history.
        
        Args:
            transactions: List of transaction dictionaries
                         Each should have: date, merchant, category, amount
        
        Returns:
            Dictionary with recurring payment predictions
        """
        if not transactions:
            return {
                'success': False,
                'message': 'No transactions provided',
                'recurring_payments': []
            }
        
        # Format and validate transactions
        formatted_transactions = self._format_transactions(transactions)
        
        if not formatted_transactions:
            return {
                'success': False,
                'message': 'Invalid transaction format',
                'recurring_payments': []
            }
        
        # Cluster transactions by merchant
        merchant_clusters = self.merchant_cluster_model.cluster_transactions(
            formatted_transactions
        )
        
        # Analyze each merchant cluster
        recurring_predictions = []
        
        for merchant_name, merchant_transactions in merchant_clusters.items():
            
            # Skip merchants with too few transactions
            if len(merchant_transactions) < self.min_transactions:
                continue
            
            # Analyze this merchant's transactions
            prediction = self._analyze_merchant_recurring(
                merchant_name,
                merchant_transactions
            )
            
            if prediction:
                recurring_predictions.append(prediction)
        
        # Sort by confidence score (descending)
        recurring_predictions.sort(
            key=lambda x: x.get('confidence_score', 0),
            reverse=True
        )
        
        self.predictions = {pred['merchant']: pred for pred in recurring_predictions}
        
        return {
            'success': True,
            'total_recurring_detected': len(recurring_predictions),
            'recurring_payments': recurring_predictions
        }
    
    def _format_transactions(self, transactions: List[Dict]) -> List[Dict]:
        """
        Format and validate transaction records.
        
        Args:
            transactions: Raw transaction list
        
        Returns:
            Formatted transaction list
        """
        formatted = []
        
        for txn in transactions:
            try:
                formatted_txn = utils.format_transaction_record(
                    date=txn.get('date'),
                    merchant=txn.get('merchant'),
                    category=txn.get('category'),
                    amount=txn.get('amount')
                )
                formatted.append(formatted_txn)
            except ValueError:
                # Skip invalid transactions
                continue
        
        # Sort by date
        formatted.sort(key=lambda x: x['date'])
        
        return formatted
    
    def _analyze_merchant_recurring(
        self,
        merchant_name: str,
        transactions: List[Dict]
    ) -> Optional[Dict]:
        """
        Analyze a single merchant's transactions for recurring pattern.
        
        Args:
            merchant_name: Name of merchant
            transactions: List of transactions for this merchant
        
        Returns:
            Prediction dictionary or None if not recurring
        """
        if len(transactions) < self.min_transactions:
            return None
        
        # Extract transaction data
        transaction_dates = [t['date'] for t in transactions]
        amounts = [t['amount'] for t in transactions]
        categories = [t.get('category', 'UNKNOWN') for t in transactions]
        
        # Sort by date
        sorted_indices = sorted(range(len(transaction_dates)), 
                               key=lambda i: transaction_dates[i])
        transaction_dates = [transaction_dates[i] for i in sorted_indices]
        amounts = [amounts[i] for i in sorted_indices]
        
        # === Amount Analysis ===
        amount_analysis = self.amount_analyzer.analyze_amounts(amounts)
        amount_stability = utils.calculate_amount_stability(amounts)
        amount_mean = amount_analysis['mean']
        amount_variance = amount_analysis['variance']
        
        # === Date Pattern Analysis ===
        date_intervals = utils.calculate_days_between_dates(transaction_dates)
        
        if not date_intervals:
            return None
        
        interval_consistency, mean_interval, std_dev = \
            utils.calculate_interval_consistency(date_intervals)
        
        date_pattern_strength = utils.calculate_date_pattern_strength(date_intervals)
        
        # === Recurrence Type ===
        recurrence_type = utils.generate_recurrence_label(mean_interval)
        
        # === Next Due Date ===
        next_due_estimation = self.date_estimator.estimate_next_due_date(
            transaction_dates,
            method='median'
        )
        next_due_date = next_due_estimation.get('predicted_date')
        next_due_confidence = next_due_estimation.get('confidence')
        
        # === Primary Category ===
        primary_category = max(set(categories), key=categories.count) \
            if categories else 'UNKNOWN'
        
        # === Overall Confidence Score ===
        overall_confidence = utils.calculate_confidence_score(
            amount_stability=amount_stability,
            interval_consistency=interval_consistency,
            frequency_count=len(transactions),
            date_pattern_strength=date_pattern_strength
        )
        
        # Check if this is actually a recurring payment
        if overall_confidence < 0.5:
            return None
        
        # === Construct Prediction ===
        prediction = {
            'merchant': merchant_name,
            'category': primary_category,
            'transaction_count': len(transactions),
            'first_transaction': transaction_dates[0].strftime('%Y-%m-%d'),
            'last_transaction': transaction_dates[-1].strftime('%Y-%m-%d'),
            'recurrence_type': recurrence_type,
            'average_amount': round(amount_mean, 2),
            'amount_variance': round(amount_variance, 2),
            'amount_stability': amount_stability,
            'amount_pattern': amount_analysis['consistency_level'],
            'average_interval_days': round(mean_interval, 1),
            'interval_std_deviation': round(std_dev, 2),
            'interval_consistency': interval_consistency,
            'date_pattern_strength': date_pattern_strength,
            'next_due_date': next_due_date,
            'predicted_amount_range': {
                'min': round(amount_analysis['percentile_25'], 2),
                'expected': round(amount_mean, 2),
                'max': round(amount_analysis['percentile_75'], 2)
            },
            'confidence_score': overall_confidence,
            'confidence_reasons': self._get_confidence_reasons(
                amount_stability,
                interval_consistency,
                len(transactions),
                date_pattern_strength
            ),
            'risk_factors': self._identify_risk_factors(
                amount_analysis,
                interval_consistency,
                len(transactions)
            ),
            'last_transactions': self._get_last_transactions(transactions, limit=5)
        }
        
        return prediction
    
    def _get_confidence_reasons(
        self,
        amount_stability: float,
        interval_consistency: float,
        transaction_count: int,
        pattern_strength: float
    ) -> List[str]:
        """
        Generate human-readable reasons for confidence score.
        
        Args:
            amount_stability: Amount stability score
            interval_consistency: Interval consistency score
            transaction_count: Number of transactions
            pattern_strength: Date pattern strength
        
        Returns:
            List of reason strings
        """
        reasons = []
        
        if amount_stability > 0.8:
            reasons.append("Payment amounts are consistent")
        if interval_consistency > 0.8:
            reasons.append("Regular transaction intervals detected")
        if transaction_count >= 6:
            reasons.append("Sufficient transaction history")
        if pattern_strength > 0.7:
            reasons.append("Clear date pattern identified")
        if amount_stability > 0.6 and interval_consistency > 0.6:
            reasons.append("Strong recurring pattern")
        
        return reasons if reasons else ["Potential recurring payment detected"]
    
    def _identify_risk_factors(
        self,
        amount_analysis: Dict,
        interval_consistency: float,
        transaction_count: int
    ) -> List[str]:
        """
        Identify potential risk factors or anomalies.
        
        Args:
            amount_analysis: Amount analysis results
            interval_consistency: Interval consistency score
            transaction_count: Number of transactions
        
        Returns:
            List of risk factor strings
        """
        risk_factors = []
        
        if amount_analysis['outlier_count'] > 0:
            risk_factors.append(f"Detected {amount_analysis['outlier_count']} outlier amount(s)")
        
        if interval_consistency < 0.5:
            risk_factors.append("Irregular transaction intervals")
        
        if transaction_count < 5:
            risk_factors.append("Limited transaction history for prediction")
        
        if amount_analysis['stability_score'] < 0.5:
            risk_factors.append("Highly variable payment amounts")
        
        return risk_factors
    
    def _get_last_transactions(
        self,
        transactions: List[Dict],
        limit: int = 5
    ) -> List[Dict]:
        """
        Get the most recent transactions.
        
        Args:
            transactions: List of transactions
            limit: Maximum number to return
        
        Returns:
            List of recent transactions
        """
        sorted_txns = sorted(transactions, key=lambda x: x['date'], reverse=True)
        
        result = []
        for txn in sorted_txns[:limit]:
            result.append({
                'date': txn['date'].strftime('%Y-%m-%d'),
                'amount': txn['amount'],
                'category': txn.get('category', 'UNKNOWN')
            })
        
        return result
    
    def get_prediction_for_merchant(self, merchant_name: str) -> Optional[Dict]:
        """
        Get prediction for a specific merchant.
        
        Args:
            merchant_name: Merchant name
        
        Returns:
            Prediction dictionary or None
        """
        return self.predictions.get(merchant_name)
    
    def get_all_predictions(self) -> Dict:
        """
        Get all recurring payment predictions.
        
        Returns:
            Dictionary of all predictions
        """
        return self.predictions
    
    def predict_with_confidence_threshold(
        self,
        transactions: List[Dict],
        min_confidence: float = 0.7
    ) -> List[Dict]:
        """
        Get predictions filtered by minimum confidence threshold.
        
        Args:
            transactions: List of transactions
            min_confidence: Minimum confidence score (0-1)
        
        Returns:
            List of high-confidence predictions
        """
        results = self.predict_recurring_payments(transactions)
        
        filtered = [
            pred for pred in results.get('recurring_payments', [])
            if pred.get('confidence_score', 0) >= min_confidence
        ]
        
        return filtered
