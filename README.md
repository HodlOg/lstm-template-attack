To run the script download dataset into the working derictory.

### 1. Reduced Templates
- Test set accuracy: 31.04%
- Top-5 accuracy: 66.37%

### 2. Full Templates with PCA
The full template approach tested with different PCA dimensions (f):

| PCA Dimension (f) | Validation Accuracy | Test Accuracy |
|------------------|---------------------|---------------|
| 5                | 41.23%             | -             |
| 10               | 49.91%             | -             |
| 20               | 56.75%             | -             |
| 40               | 58.89%             | 57.90%        |
| 80               | 59.15%             | 58.55%        |

The optimal PCA dimension seems to be f=80, if we consider only accuracy, it achieves 58.55% on the test set.
Though 40 dimentions only marginally less accurate, while giving speed up.

### 3. Trace Aggregation Analysis
We see signinficant improvement in accuracy with multiple traces (we tested with 40 dimentions)

| Number of Traces | Accuracy |
|-----------------|----------|
| 1               | 55.70%   |
| 2               | 78.20%   |
| 3               | 87.30%   |
| 5               | 93.20%   |
| 10              | 98.30%   |
| 15              | 99.00%   |

1. Full templates with PCA outperform reduced templates significantly (57.90% vs 31.04% for single traces).
2. Increasing the PCA dimension from 5 to 40 showed consistent improvement in classification accuracy, with diminishing returns at higher dimensions.
- Using just 2 traces improves accuracy from 55.70% to 78.20%
- With 5 traces, accuracy exceeds 93%
- Using 10 or more traces achieves >98% accuracy
- Maximum accuracy plateaus around 99% with 13-15 traces

### 4. LSTM Results
We trained an LSTM model with attention mechanism.

![Training Curve](training_curve.png)

- **Test Accuracy (1 trace):** 50.43%

#### Multi-Trace Analysis
Aggregating predictions from multiple traces significantly improves performance:

| Number of Traces | Accuracy |
|-----------------|----------|
| 1               | 49.10%   |
| 2               | 71.60%   |
| 5               | 85.80%   |
| 10              | 95.50%   |
| 15              | 96.00%   |

![LSTM Aggregation Plot](lstm_attack_aggregation_plot.png)
