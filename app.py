"""
Flask API server for eSewa SmartPay AI ML Microservice.
Provides endpoints for recurring payment prediction and health checks.
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import traceback
from datetime import datetime
import logging

from recurringPredictor import RecurringPredictor

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize ML model
predictor = RecurringPredictor(min_transactions=3)


@app.route('/health', methods=['GET'])
def health_check():
    """
    Health check endpoint.
    
    Returns:
        JSON response with service status
    """
    return jsonify({
        'status': 'healthy',
        'service': 'eSewa SmartPay AI - ML Microservice',
        'version': '1.0.0',
        'timestamp': datetime.now().isoformat()
    }), 200


@app.route('/predict-recurring', methods=['POST'])
def predict_recurring():
    """
    Main prediction endpoint.
    Accepts transaction history and returns recurring payment predictions.
    
    Request body:
    {
        "transactions": [
            {
                "date": "2024-01-15",
                "merchant": "WorldLink Internet",
                "category": "Internet",
                "amount": 1500
            },
            ...
        ],
        "min_confidence": 0.5  (optional, defaults to 0.5)
    }
    
    Returns:
        JSON response with recurring payment predictions
    """
    try:
        # Validate request
        if not request.json:
            return jsonify({
                'success': False,
                'error': 'Request body must be JSON'
            }), 400
        
        data = request.json
        transactions = data.get('transactions', [])
        min_confidence = data.get('min_confidence', 0.5)
        
        # Validate transactions
        if not isinstance(transactions, list):
            return jsonify({
                'success': False,
                'error': 'Transactions must be a list'
            }), 400
        
        if len(transactions) == 0:
            return jsonify({
                'success': False,
                'error': 'At least one transaction is required',
                'data': []
            }), 400
        
        # Log incoming request
        logger.info(f"Processing prediction request with {len(transactions)} transactions")
        
        # Validate each transaction
        for txn in transactions:
            required_fields = ['date', 'merchant', 'category', 'amount']
            if not all(field in txn for field in required_fields):
                return jsonify({
                    'success': False,
                    'error': f'Each transaction must have: {", ".join(required_fields)}'
                }), 400
        
        # Run prediction
        predictions = predictor.predict_with_confidence_threshold(
            transactions,
            min_confidence=min_confidence
        )
        
        # Log results
        logger.info(f"Predicted {len(predictions)} recurring payments")
        
        return jsonify({
            'success': True,
            'message': f'Analyzed {len(transactions)} transactions',
            'data': predictions,
            'total_recurring_detected': len(predictions),
            'timestamp': datetime.now().isoformat()
        }), 200
    
    except ValueError as ve:
        logger.error(f"Validation error: {str(ve)}")
        return jsonify({
            'success': False,
            'error': f'Validation error: {str(ve)}'
        }), 400
    
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}\n{traceback.format_exc()}")
        return jsonify({
            'success': False,
            'error': f'Prediction failed: {str(e)}'
        }), 500


@app.route('/predict-recurring/merchant/<merchant_name>', methods=['GET'])
def get_merchant_prediction(merchant_name):
    """
    Get prediction for a specific merchant.
    
    Args:
        merchant_name: Name of merchant
    
    Returns:
        JSON response with merchant prediction
    """
    try:
        prediction = predictor.get_prediction_for_merchant(merchant_name)
        
        if not prediction:
            return jsonify({
                'success': False,
                'error': f'No prediction found for merchant: {merchant_name}'
            }), 404
        
        return jsonify({
            'success': True,
            'data': prediction,
            'timestamp': datetime.now().isoformat()
        }), 200
    
    except Exception as e:
        logger.error(f"Error fetching merchant prediction: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/predict-recurring/all', methods=['GET'])
def get_all_predictions():
    """
    Get all recurring payment predictions from last analysis.
    
    Returns:
        JSON response with all predictions
    """
    try:
        predictions = predictor.get_all_predictions()
        
        if not predictions:
            return jsonify({
                'success': False,
                'message': 'No predictions available. Run /predict-recurring first.',
                'data': []
            }), 200
        
        # Convert to list and sort by confidence
        predictions_list = list(predictions.values())
        predictions_list.sort(
            key=lambda x: x.get('confidence_score', 0),
            reverse=True
        )
        
        return jsonify({
            'success': True,
            'total_predictions': len(predictions_list),
            'data': predictions_list,
            'timestamp': datetime.now().isoformat()
        }), 200
    
    except Exception as e:
        logger.error(f"Error fetching all predictions: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/predict-recurring/high-confidence', methods=['GET'])
def get_high_confidence_predictions():
    """
    Get high-confidence recurring payment predictions.
    Confidence threshold: >= 0.8
    
    Returns:
        JSON response with high-confidence predictions
    """
    try:
        predictions = predictor.get_all_predictions()
        
        high_confidence = [
            pred for pred in predictions.values()
            if pred.get('confidence_score', 0) >= 0.8
        ]
        
        high_confidence.sort(
            key=lambda x: x.get('confidence_score', 0),
            reverse=True
        )
        
        return jsonify({
            'success': True,
            'high_confidence_count': len(high_confidence),
            'data': high_confidence,
            'threshold': 0.8,
            'timestamp': datetime.now().isoformat()
        }), 200
    
    except Exception as e:
        logger.error(f"Error fetching high-confidence predictions: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/info', methods=['GET'])
def service_info():
    """
    Get service information and capabilities.
    
    Returns:
        JSON response with service details
    """
    return jsonify({
        'service': 'eSewa SmartPay AI - ML Microservice',
        'version': '1.0.0',
        'description': 'ML service for recurring payment detection and prediction',
        'capabilities': [
            'Recurring payment detection',
            'Merchant clustering',
            'Amount consistency analysis',
            'Next due date prediction',
            'Confidence scoring'
        ],
        'endpoints': {
            'GET /health': 'Health check',
            'POST /predict-recurring': 'Predict recurring payments',
            'GET /predict-recurring/merchant/<name>': 'Get merchant prediction',
            'GET /predict-recurring/all': 'Get all predictions',
            'GET /predict-recurring/high-confidence': 'Get high-confidence predictions',
            'GET /info': 'Service information'
        },
        'requirements': {
            'min_transactions': 3,
            'required_fields': ['date', 'merchant', 'category', 'amount'],
            'date_format': 'YYYY-MM-DD'
        }
    }), 200


@app.route('/test-prediction', methods=['POST'])
def test_prediction():
    """
    Test endpoint with sample data for quick testing.
    
    Returns:
        JSON response with test prediction
    """
    try:
        # Sample transaction data
        sample_transactions = [
            {
                'date': '2024-01-05',
                'merchant': 'WorldLink Internet',
                'category': 'Internet',
                'amount': 1500
            },
            {
                'date': '2024-02-05',
                'merchant': 'WorldLink Internet',
                'category': 'Internet',
                'amount': 1500
            },
            {
                'date': '2024-03-05',
                'merchant': 'WorldLink Internet',
                'category': 'Internet',
                'amount': 1500
            },
            {
                'date': '2024-01-10',
                'merchant': 'NEA Electricity',
                'category': 'Utilities',
                'amount': 2500
            },
            {
                'date': '2024-02-12',
                'merchant': 'NEA Electricity',
                'category': 'Utilities',
                'amount': 2800
            },
            {
                'date': '2024-03-10',
                'merchant': 'NEA Electricity',
                'category': 'Utilities',
                'amount': 2500
            }
        ]
        
        predictions = predictor.predict_recurring_payments(sample_transactions)
        
        return jsonify({
            'success': True,
            'message': 'Test prediction completed',
            'data': predictions,
            'timestamp': datetime.now().isoformat()
        }), 200
    
    except Exception as e:
        logger.error(f"Test prediction error: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({
        'success': False,
        'error': 'Endpoint not found',
        'available_endpoints': '/info'
    }), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors."""
    logger.error(f"Internal server error: {str(error)}")
    return jsonify({
        'success': False,
        'error': 'Internal server error'
    }), 500


if __name__ == '__main__':
    # Run Flask development server
    logger.info("Starting eSewa SmartPay AI ML Microservice...")
    app.run(
        host='0.0.0.0',
        port=8000,
        debug=True,
        threaded=True
    )
