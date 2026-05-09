"""
Merchant clustering and grouping model.
Groups transactions by merchant to identify recurring payment patterns.
"""

import pandas as pd
from typing import List, Dict, Tuple
from difflib import SequenceMatcher
import numpy as np


class MerchantClusterModel:
    """
    Model for clustering and grouping transactions by merchant.
    Handles merchant name normalization and similarity matching.
    """
    
    def __init__(self, similarity_threshold: float = 0.75):
        """
        Initialize merchant clustering model.
        
        Args:
            similarity_threshold: Minimum similarity score to group merchants (0-1)
        """
        self.similarity_threshold = similarity_threshold
        self.merchant_clusters = {}
        self.cluster_mapping = {}
    
    def _normalize_merchant_name(self, name: str) -> str:
        """
        Normalize merchant name for comparison.
        
        Args:
            name: Raw merchant name
        
        Returns:
            Normalized name
        """
        # Remove extra spaces, convert to uppercase
        normalized = ' '.join(name.split()).upper()
        
        # Remove common prefixes/suffixes
        common_terms = ['INC', 'LLC', 'LTD', 'CORP', 'COMPANY', 'CO.', 'PVT', 'LLP']
        for term in common_terms:
            normalized = normalized.replace(f" {term}", "").replace(f"{term} ", "")
        
        return normalized.strip()
    
    def _calculate_similarity(self, name1: str, name2: str) -> float:
        """
        Calculate similarity score between two merchant names.
        Uses sequence matching algorithm.
        
        Args:
            name1: First merchant name
            name2: Second merchant name
        
        Returns:
            Similarity score (0-1)
        """
        norm1 = self._normalize_merchant_name(name1)
        norm2 = self._normalize_merchant_name(name2)
        
        if norm1 == norm2:
            return 1.0
        
        # Check if one is substring of other
        if norm1 in norm2 or norm2 in norm1:
            return 0.9
        
        # Use SequenceMatcher for string similarity
        matcher = SequenceMatcher(None, norm1, norm2)
        similarity = matcher.ratio()
        
        return similarity
    
    def cluster_transactions(self, transactions: List[Dict]) -> Dict[str, List[Dict]]:
        """
        Cluster transactions by merchant.
        
        Args:
            transactions: List of transaction records
                         Each record should have 'merchant', 'category', 'amount', 'date'
        
        Returns:
            Dictionary mapping merchant names to their transactions
        """
        self.merchant_clusters = {}
        self.cluster_mapping = {}
        
        if not transactions:
            return self.merchant_clusters
        
        # Create DataFrame for easier manipulation
        df = pd.DataFrame(transactions)
        
        unique_merchants = df['merchant'].unique()
        
        # Map each merchant to a cluster
        for merchant in unique_merchants:
            normalized = self._normalize_merchant_name(merchant)
            
            # Check if this merchant matches any existing cluster
            matched_cluster = None
            
            for existing_merchant, cluster_name in self.cluster_mapping.items():
                similarity = self._calculate_similarity(merchant, existing_merchant)
                
                if similarity >= self.similarity_threshold:
                    matched_cluster = cluster_name
                    break
            
            # Create new cluster or use existing one
            if matched_cluster is None:
                matched_cluster = normalized
                self.cluster_mapping[merchant] = matched_cluster
            else:
                self.cluster_mapping[merchant] = matched_cluster
            
            # Add transactions to cluster
            merchant_transactions = df[df['merchant'] == merchant].to_dict('records')
            
            if matched_cluster not in self.merchant_clusters:
                self.merchant_clusters[matched_cluster] = []
            
            self.merchant_clusters[matched_cluster].extend(merchant_transactions)
        
        return self.merchant_clusters
    
    def get_merchant_transactions(self, cluster_name: str) -> List[Dict]:
        """
        Get all transactions for a specific merchant cluster.
        
        Args:
            cluster_name: Name of the merchant cluster
        
        Returns:
            List of transactions for the merchant
        """
        return self.merchant_clusters.get(cluster_name, [])
    
    def get_cluster_summary(self) -> List[Dict]:
        """
        Get summary statistics for each merchant cluster.
        
        Returns:
            List of cluster summaries with transaction counts
        """
        summaries = []
        
        for merchant, transactions in self.merchant_clusters.items():
            if not transactions:
                continue
            
            amounts = [t['amount'] for t in transactions]
            categories = [t.get('category', 'UNKNOWN') for t in transactions]
            
            summary = {
                'merchant': merchant,
                'transaction_count': len(transactions),
                'total_amount': sum(amounts),
                'average_amount': np.mean(amounts),
                'min_amount': min(amounts),
                'max_amount': max(amounts),
                'primary_category': max(set(categories), key=categories.count),
                'transactions': transactions
            }
            
            summaries.append(summary)
        
        # Sort by transaction count (descending)
        summaries.sort(key=lambda x: x['transaction_count'], reverse=True)
        
        return summaries
    
    def find_similar_merchants(
        self,
        merchant_name: str,
        top_k: int = 5
    ) -> List[Tuple[str, float]]:
        """
        Find merchants similar to a given merchant name.
        
        Args:
            merchant_name: Merchant name to find similarities for
            top_k: Number of top similar merchants to return
        
        Returns:
            List of tuples (merchant_name, similarity_score)
        """
        similarities = []
        
        all_merchants = set(self.cluster_mapping.keys())
        
        for existing_merchant in all_merchants:
            if existing_merchant.upper() == merchant_name.upper():
                continue
            
            similarity = self._calculate_similarity(merchant_name, existing_merchant)
            similarities.append((existing_merchant, similarity))
        
        # Sort by similarity (descending)
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        return similarities[:top_k]
    
    def get_all_clusters(self) -> Dict[str, List[Dict]]:
        """
        Get all merchant clusters.
        
        Returns:
            Dictionary of all merchant clusters
        """
        return self.merchant_clusters
    
    def merge_clusters(self, cluster1: str, cluster2: str) -> None:
        """
        Manually merge two merchant clusters.
        
        Args:
            cluster1: First cluster name
            cluster2: Second cluster name (will be merged into cluster1)
        """
        if cluster1 not in self.merchant_clusters or cluster2 not in self.merchant_clusters:
            return
        
        # Merge transactions
        self.merchant_clusters[cluster1].extend(self.merchant_clusters[cluster2])
        
        # Remove second cluster
        del self.merchant_clusters[cluster2]
        
        # Update mapping
        for merchant, cluster_name in self.cluster_mapping.items():
            if cluster_name == cluster2:
                self.cluster_mapping[merchant] = cluster1
    
    def split_cluster(self, cluster_name: str, category: str = None) -> None:
        """
        Split a merchant cluster by category or create subclusters.
        
        Args:
            cluster_name: Cluster to split
            category: Optional category to separate
        """
        if cluster_name not in self.merchant_clusters:
            return
        
        transactions = self.merchant_clusters[cluster_name]
        
        if not category:
            # Split by category
            categories = {}
            for txn in transactions:
                cat = txn.get('category', 'UNKNOWN')
                if cat not in categories:
                    categories[cat] = []
                categories[cat].append(txn)
            
            self.merchant_clusters[cluster_name] = categories.get(list(categories.keys())[0], [])
        else:
            # Keep only transactions of specified category
            filtered = [t for t in transactions if t.get('category') == category]
            self.merchant_clusters[cluster_name] = filtered
