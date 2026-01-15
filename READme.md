# 📊 Anomaly Detection in Time Series Data

This project implements anomaly detection on time series data using an unsupervised deep learning model – an **Autoencoder**. The dataset used is `data.csv`, which consists of timestamped values. The goal is to detect unusual patterns or spikes that could indicate system failures or irregular behavior.

---

## 🔍 Project Objective

To develop a deep learning model capable of:
- Learning normal time series behavior.
- Identifying data points that deviate significantly.
- Visualizing these anomalies for easier interpretation.

---

## 🛠️ Technologies Used

- **Python**
- **Pandas**: Data manipulation
- **NumPy**: Numerical operations
- **Matplotlib**: Visualization
- **Scikit-learn**: Preprocessing
- **TensorFlow/Keras**: Deep learning (Autoencoder)

---

## 📁 Dataset

- **Name**: `data.csv`
- **Columns** (assumed):
  - `timestamp`: Time of observation.
  - `value`: Numeric value recorded at that time.

---

## 🧠 Model Overview

The Autoencoder:
- Compresses the time series data to a lower-dimensional representation.
- Reconstructs it to match the original input.
- The reconstruction error is used as the **anomaly score**.
- Points with high error are labeled as **anomalies**.

---

## ✅ How to Run

1. **Install Required Libraries**:
   ```bash
   pip install pandas numpy matplotlib scikit-learn tensorflow
