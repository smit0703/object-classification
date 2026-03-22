# 🔍 Object Classification System — Deep Learning

![Python](https://img.shields.io/badge/Python-3.10-green)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13-orange)
![Keras](https://img.shields.io/badge/Keras-ResNet50-red)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

---

## 📌 Overview

A deep learning image classifier that identifies and categorizes objects using **Transfer Learning** on **ResNet50** architecture. Achieves 91% top-1 accuracy.

---

## 📁 Project Structure

```
object-classification/
├── train.py             # Model training script
├── predict.py           # Single image prediction
├── evaluate.py          # Model evaluation & metrics
├── model/
│   └── classifier.py    # Model architecture
├── utils/
│   ├── dataset.py       # Data loading & augmentation
│   └── visualize.py     # Plot confusion matrix, graphs
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
git clone https://github.com/yourusername/object-classification.git
cd object-classification
pip install -r requirements.txt
```

---

## 🚀 Usage

**Train the model:**
```bash
python train.py --data_dir ./dataset --epochs 20 --batch_size 32
```

**Predict on an image:**
```bash
python predict.py --image path/to/image.jpg
```

**Evaluate on test set:**
```bash
python evaluate.py --model_path ./saved_model
```

---

## 📊 Results

| Metric         | Value  |
|----------------|--------|
| Top-1 Accuracy | 91.3%  |
| Top-5 Accuracy | 97.8%  |
| Precision      | 90.7%  |
| Recall         | 91.1%  |

---

## 👤 Author
**Your Name** | M.Tech Robotics & AI, Nirma University  
[LinkedIn](https://linkedin.com/in/yourprofile) | [GitHub](https://github.com/yourusername)
