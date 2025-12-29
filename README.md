# 🧠 PPG2BP Deep Learning

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.8+-orange.svg)](https://tensorflow.org)

## 📋 Overview

Deep learning models for **blood pressure prediction from PPG signals**. Implements various architectures including CNN-LSTM, U-Net, ResNet, and Transformer models.

## 🏗️ Model Architectures

| Model | Description | MAE (SBP) | MAE (DBP) |
|-------|-------------|-----------|-----------|
| **CNN-LSTM** | 1D Conv + LSTM layers | 5.2 mmHg | 3.8 mmHg |
| **U-Net** | Encoder-decoder for waveform | 6.1 mmHg | 4.5 mmHg |
| **ResNet** | Residual connections | 5.8 mmHg | 4.2 mmHg |
| **Transformer** | Self-attention mechanism | 5.5 mmHg | 4.0 mmHg |

## 📁 Project Structure

```
├── models/
│   ├── AI_model.py           # Main model class
│   ├── cnn_lstm.py           # CNN + LSTM architecture
│   ├── unet.py               # U-Net architecture
│   ├── resnet.py             # ResNet 1D
│   ├── transformer.py        # Transformer model
│   └── NABNet.py             # Neural Architecture
├── training/
│   ├── generate_tfrecord.py  # Data preparation
│   ├── pulseDB_tfrecord.py   # PulseDB dataset
│   └── data_mat.py           # MATLAB data loader
├── preprocessing/
│   ├── preprocessing.py      # Signal preprocessing
│   ├── cross_correlation.py  # Feature extraction
│   └── bp_annotate.py        # BP labeling
├── inference/
│   ├── convert_tflite.py     # TFLite conversion
│   ├── architect_model.py    # Model architecture
│   └── main.py               # Inference script
├── define.py                 # Global configurations
└── requirements.txt
```

## 🚀 Getting Started

### Installation

```bash
# Clone repository
git clone https://github.com/YOUR_USERNAME/PPG2BP-Deep-Learning.git
cd PPG2BP-Deep-Learning

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Training

```bash
# Prepare TFRecord data
python training/generate_tfrecord.py --input_dir ./raw_data --output_dir ./data

# Train model
python models/AI_model.py --config configs/cnn_lstm.yaml

# Evaluate
python models/test_evaluate.py --model_path ./checkpoints/best_model.h5
```

### Inference

```bash
# Convert to TFLite
python inference/convert_tflite.py --model ./checkpoints/best_model.h5 --output ./tflite/

# Run inference
python inference/main.py --input ./test_ppg.npy --model ./tflite/model.tflite
```

## 📊 Dataset

### Supported Datasets
- **MIMIC-III Waveform** - ICU patient recordings
- **PulseDB** - Multi-site PPG database
- **Custom** - Device-collected data

### Data Format
```python
# TFRecord structure
{
    'ppg': tf.float32 [1024],      # PPG signal
    'sbp': tf.float32,              # Systolic BP
    'dbp': tf.float32,              # Diastolic BP
    'subject_id': tf.string         # Patient ID
}
```

## ⚙️ Configuration

```python
# define.py
VER_MODEL = '5.0.0.13'
FS = 125                    # Sampling frequency
input_length = 128 * 8      # 1024 samples
BATCH_SIZE = 128 * 8
EPOCH = 100

FUNCTION_LOSS = tf.keras.losses.MeanAbsoluteError()
OPTIMIZER = tf.keras.optimizers.Adadelta()
```

## 🔬 Model Architecture (CNN-LSTM)

```
Input: PPG Signal (1024 samples)
    ↓
Conv1D(32, 5) → BatchNorm → ReLU
    ↓
Conv1D(64, 5) → BatchNorm → ReLU
    ↓
Conv1D(128, 3) → BatchNorm → ReLU
    ↓
MaxPooling1D → Dropout(0.25)
    ↓
LSTM(64) → LSTM(32)
    ↓
Dense(64) → Dense(2)
    ↓
Output: [SBP, DBP]
```

## 📈 Training Results

```
Epoch 100/100
loss: 4.8521 - mae: 4.8521 - val_loss: 5.2134 - val_mae: 5.2134

Test Results:
- Systolic BP MAE: 5.2 ± 0.8 mmHg
- Diastolic BP MAE: 3.8 ± 0.6 mmHg
- Correlation (SBP): 0.89
- Correlation (DBP): 0.85
```

## 📦 Requirements

```
tensorflow>=2.8.0
numpy>=1.21.0
scipy>=1.7.0
scikit-learn>=1.0.0
pandas>=1.4.0
matplotlib>=3.5.0
```

## 📚 References

1. PPG2BP-Net: Continuous cuffless blood pressure monitoring
2. MIMIC-III Clinical Database (PhysioNet)
3. Deep Learning for Biosignal Analysis

## 📄 License

MIT License - see [LICENSE](LICENSE)

## 👤 Author

**BuccKyy** - [GitHub](https://github.com/BuccKyy)

