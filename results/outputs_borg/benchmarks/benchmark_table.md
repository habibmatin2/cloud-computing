| Model | RMSE | MAPE % | WAPE % | P90 Coverage % | Params |
|---|---|---|---|---|---|
| DLinear (retrained) | 0.108 | 33.66 | 30.15 | 53.8 | 1,464 |
| LSTM | 0.108 | 34.38 | 30.35 | 56.3 | 202,776 |
| BiLSTM | 0.109 | 33.89 | 30.30 | 54.6 | 536,600 |
| DeepAR (Gaussian likelihood) | 0.109 | 32.86 | 30.18 | 88.7 | 267,780 |
| LSTM-Quantile (q10/q50/q90) | 0.115 | 34.33 | 31.91 | 85.0 | 208,968 |
