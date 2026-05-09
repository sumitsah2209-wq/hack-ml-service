# eSewa SmartPay AI - ML Microservice

## Overview

A Python-based machine learning microservice for **recurring payment detection** and prediction in fintech applications. Part of the eSewa SmartPay AI project - a recurring payment automation app.

This service analyzes historical transaction data to:
- 🔍 Detect recurring payment patterns
- 💰 Analyze merchant clustering
- 📊 Assess payment amount consistency
- 📅 Predict next due dates
- 📈 Calculate confidence scores

---

## Features

### 1. **Recurring Payment Detection**
Automatically identifies recurring bills, subscriptions, and periodic payments from transaction history.

**Example Output:**
```json
{
  "merchant": "WORLDLINK INTERNET",
  "recurrence_type": "MONTHLY",
  "average_amount": 1500,
  "next_due_date": "2024-05-05",
  "confidence_score": 0.92
}
```

### 2. **Merchant Clustering**
Groups similar merchants and transaction records to identify unique payment recipients.

### 3. **Amount Variance Analysis**
Calculates payment stability:
- Mean and median amounts
- Variance and standard deviation
- Coefficient of variation
- Stability scores

### 4. **Due Date Estimation**
Predicts next payment date using:
- Median interval calculation
- Pattern analysis (Weekly, Monthly, Quarterly, etc.)
- Confidence scoring

### 5. **Confidence Scoring**
Multi-factor confidence calculation based on:
- Amount stability (25%)
- Interval consistency (35%)
- Transaction frequency (20%)
- Date pattern strength (20%)

---

## Architecture

```
ml-service/
├── app.py                       # Flask API server
├── recurringPredictor.py        # Main prediction logic
├── merchantClusterModel.py      # Merchant grouping
├── amountVarianceAnalyzer.py    # Amount consistency analysis
├── dueDateEstimator.py          # Next due date prediction
├── modelUtils.py                # Utility functions
├── requirements.txt             # Python dependencies
├── sample_transactions.csv      # Sample data
└── README.md                    # Documentation
```

---

## Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Setup Steps

1. **Clone or navigate to the ml-service directory:**
```bash
cd ml-service
```

2. **Create a virtual environment (recommended):**
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Verify installation:**
```bash
python -c "import flask, pandas, numpy, sklearn; print('✓ All dependencies installed')"
```

---

## Usage

### Starting the Service

```bash
python app.py
```

**Expected Output:**
```
 * Serving Flask app 'app'
 * Debug mode: on
 * Running on http://0.0.0.0:8000
```

The service will be available at `http://localhost:8000`

---

## API Endpoints

### 1. Health Check
```
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "service": "eSewa SmartPay AI - ML Microservice",
  "version": "1.0.0",
  "timestamp": "2024-04-28T10:30:00.000Z"
}
```

---

### 2. Predict Recurring Payments ⭐ **Main Endpoint**
```
POST /predict-recurring
```

**Request Body:**
```json
{
  "transactions": [
    {
      "date": "2024-01-05",
      "merchant": "WorldLink Internet",
      "category": "Internet",
      "amount": 1500
    },
    {
      "date": "2024-02-05",
      "merchant": "WorldLink Internet",
      "category": "Internet",
      "amount": 1500
    },
    {
      "date": "2024-03-05",
      "merchant": "WorldLink Internet",
      "category": "Internet",
      "amount": 1500
    }
  ],
  "min_confidence": 0.5
}
```

**Response:**
```json
{
  "success": true,
  "message": "Analyzed 3 transactions",
  "total_recurring_detected": 1,
  "data": [
    {
      "merchant": "WORLDLINK INTERNET",
      "category": "INTERNET",
      "transaction_count": 3,
      "recurrence_type": "MONTHLY",
      "average_amount": 1500,
      "amount_variance": 0,
      "amount_stability": 1.0,
      "average_interval_days": 31.0,
      "interval_consistency": 1.0,
      "next_due_date": "2024-04-05",
      "confidence_score": 0.95,
      "confidence_reasons": [
        "Payment amounts are consistent",
        "Regular transaction intervals detected",
        "Clear date pattern identified"
      ],
      "risk_factors": [],
      "last_transactions": [
        {
          "date": "2024-03-05",
          "amount": 1500,
          "category": "INTERNET"
        }
      ]
    }
  ],
  "timestamp": "2024-04-28T10:30:00.000Z"
}
```

---

### 3. Get All Predictions
```
GET /predict-recurring/all
```

Returns all predictions from the last analysis.

---

### 4. Get High-Confidence Predictions
```
GET /predict-recurring/high-confidence
```

Returns only predictions with confidence >= 0.8

---

### 5. Get Merchant-Specific Prediction
```
GET /predict-recurring/merchant/<merchant_name>
```

Example: `GET /predict-recurring/merchant/WORLDLINK%20INTERNET`

---

### 6. Service Information
```
GET /info
```

Returns service capabilities, endpoints, and requirements.

---

### 7. Test Prediction
```
POST /test-prediction
```

Quick test endpoint with hardcoded sample data. No request body needed.

---

## Data Format

### Transaction Record Format

Each transaction must have:

| Field | Type | Format | Example |
|-------|------|--------|---------|
| `date` | String | YYYY-MM-DD | "2024-01-05" |
| `merchant` | String | Any | "WorldLink Internet" |
| `category` | String | Any | "Internet" |
| `amount` | Number | Float/Int | 1500 |

### Minimum Requirements
- **Minimum 3 transactions** per merchant to detect as recurring
- Transactions should span at least **2+ months** for reliable patterns

---

## Configuration

### Model Parameters

In `recurringPredictor.py`:
```python
predictor = RecurringPredictor(min_transactions=3)
```

- `min_transactions`: Minimum number of transactions to consider for recurring pattern (default: 3)

### Merchant Clustering Threshold

In `merchantClusterModel.py`:
```python
merchant_cluster_model = MerchantClusterModel(similarity_threshold=0.75)
```

- `similarity_threshold`: Name matching score for grouping merchants (0-1, default: 0.75)

---

## Understanding Predictions

### Confidence Score Interpretation

| Score Range | Interpretation |
|------------|----------------|
| 0.90 - 1.0 | **Very Strong** - High certainty of recurring payment |
| 0.75 - 0.89 | **Strong** - Likely recurring payment |
| 0.60 - 0.74 | **Moderate** - Probable recurring payment |
| 0.50 - 0.59 | **Weak** - Possible recurring payment |
| < 0.50 | **Not Recurring** - Filtered out by default |

### Recurrence Types

- **DAILY**: ~1 day interval
- **WEEKLY**: ~7 days interval
- **BIWEEKLY**: ~14 days interval
- **MONTHLY**: ~30 days interval
- **BIMONTHLY**: ~60 days interval
- **QUARTERLY**: ~90 days interval
- **ANNUAL**: ~365 days interval
- **IRREGULAR**: Variable or unpredictable intervals

### Amount Patterns

- **FIXED_AMOUNT**: Low variance (CV < 0.08)
- **SLIGHTLY_VARIABLE**: Moderate variance (CV < 0.25)
- **HIGHLY_VARIABLE**: High variance (CV ≥ 0.25)

---

## Integration with Node.js Backend

### Example Backend Integration

```javascript
// server/services/mlPredictionService.js

async function getRecurringPredictions(transactions) {
  try {
    const response = await axios.post('http://localhost:8000/predict-recurring', {
      transactions: transactions,
      min_confidence: 0.7
    });
    
    return response.data.data;
  } catch (error) {
    console.error('ML Service error:', error);
    throw error;
  }
}

module.exports = { getRecurringPredictions };
```

---

## Sample Data

Sample transactions are included in `sample_transactions.csv`:

```
date,merchant,category,amount
2024-01-05,WorldLink Internet,Internet,1500
2024-02-05,WorldLink Internet,Internet,1500
2024-03-05,WorldLink Internet,Internet,1500
2024-01-10,NEA Electricity,Utilities,2500
2024-02-10,NEA Electricity,Utilities,2800
2024-03-10,NEA Electricity,Utilities,2500
...
```

### Load Sample Data

```python
import pandas as pd

df = pd.read_csv('sample_transactions.csv')
transactions = df.to_dict('records')

# Use with prediction endpoint
response = predictor.predict_recurring_payments(transactions)
```

---

## Troubleshooting

### Issue: `No module named 'flask'`
**Solution:** Install dependencies
```bash
pip install -r requirements.txt
```

### Issue: Port 8000 already in use
**Solution:** Change port in `app.py`
```python
app.run(host='0.0.0.0', port=8001)  # Change to different port
```

### Issue: Invalid transaction date format
**Solution:** Ensure dates are YYYY-MM-DD format
```json
{
  "date": "2024-01-05",  // ✓ Correct
  "merchant": "Example"
}
```

### Issue: No recurring payments detected
**Solution:**
- Ensure minimum 3 transactions per merchant
- Check date range covers multiple months
- Verify amount consistency
- Lower `min_confidence` parameter if needed

---

## Performance

### Processing Speed
- **10-50 transactions**: < 100ms
- **50-200 transactions**: < 500ms
- **200+ transactions**: < 2 seconds

### Memory Usage
- Base service: ~50MB
- Per 1000 transactions: ~10-15MB additional

---

## Dependencies

- **Flask 2.3.3**: Web framework
- **Flask-CORS 4.0.0**: Cross-origin request handling
- **pandas 2.0.3**: Data manipulation
- **numpy 1.24.3**: Numerical computing
- **scikit-learn 1.3.0**: Machine learning utilities
- **python-dateutil 2.8.2**: Date handling
- **joblib 1.3.1**: Serialization

---

## Technology Stack

- **Language**: Python 3.8+
- **Framework**: Flask
- **Data Processing**: Pandas, NumPy
- **ML**: Scikit-learn
- **API**: REST (JSON)
- **Port**: 8000

---

## File Descriptions

| File | Purpose |
|------|---------|
| `app.py` | Flask API server with endpoints |
| `recurringPredictor.py` | Main ML model for predictions |
| `merchantClusterModel.py` | Merchant grouping and clustering |
| `amountVarianceAnalyzer.py` | Statistical amount analysis |
| `dueDateEstimator.py` | Next due date prediction |
| `modelUtils.py` | Utility helper functions |
| `requirements.txt` | Python package dependencies |
| `sample_transactions.csv` | Sample transaction data |

---

## Future Enhancements

- [ ] Advanced ML models (clustering algorithms)
- [ ] Anomaly detection for fraud prevention
- [ ] Seasonal pattern detection
- [ ] Category-based predictions
- [ ] User behavior analysis
- [ ] Model persistence and serialization
- [ ] Batch prediction API
- [ ] Webhook notifications

---

## License

Proprietary - eSewa SmartPay AI Project

---

## Support

For issues or questions about this ML service:
1. Check the troubleshooting section
2. Review API documentation
3. Test with sample data first

---

## Version History

- **v1.0.0** (2024-04-28)
  - Initial release
  - Recurring payment detection
  - Amount and date analysis
  - RESTful API endpoints

---

**Happy Predicting! 🚀**
#   h a c k - m l - s e r v i c e  
 