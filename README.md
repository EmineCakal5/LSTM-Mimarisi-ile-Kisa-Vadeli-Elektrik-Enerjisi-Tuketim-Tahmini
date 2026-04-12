# Short-Term Electricity Consumption Forecasting using LSTM

This repository features a Deep Learning project focused on predicting hourly electricity demand using **Long Short-Term Memory (LSTM)** networks. Accurate load forecasting is critical for energy grid stability, resource allocation, and operational efficiency in the power industry.

## 🚀 Project Overview
The model leverages historical time-series data from the **PJME (PJM Interconnection)** dataset to capture complex temporal patterns and seasonal fluctuations in energy consumption.

### Key Features:
* **Deep Learning Architecture:** Custom-built LSTM model implemented using **PyTorch**.
* **Robust Preprocessing:** Includes data normalization (MinMaxScaler), sliding window transformation for time-series, and automated train/test splitting.
* **Dynamic Data Handling:** Equipped with a synthetic data generator to ensure functionality even in the absence of the primary dataset.
* **Performance Visualization:** Automatically generates comparison plots (Actual vs. Predicted) to evaluate forecasting accuracy.

## 🛠️ Tech Stack
* **Language:** Python
* **Core Library:** PyTorch (Neural Network design & training)
* **Data Science:** Pandas, NumPy, Scikit-learn
* **Visualization:** Matplotlib

## 📊 Methodology
The model analyzes the consumption data of the previous **24 hours** to predict the electricity load for the **next hour**. 
1.  **Normalization:** Data is scaled between 0 and 1 for optimal neural network convergence.
2.  **Sequence Creation:** Time-series data is converted into sequences suitable for LSTM input.
3.  **Training:** The model is optimized using the Adam optimizer and Mean Squared Error (MSE) loss function.

## 📂 Repository Structure
* `src/train_project.py`: Main script for preprocessing, training, and evaluation.
* `data/`: Directory for the PJME hourly dataset.
* `reports/`: Contains performance charts and visual outputs.

---
*Developed for energy analytics and deep learning research.*
