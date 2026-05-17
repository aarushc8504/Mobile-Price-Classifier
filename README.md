# Mobile Price Classification 📱

> **Author:** Aarush Bansal  
> **Algorithm:** K-Nearest Neighbors (KNN)  
> **Dataset:** [Kaggle — Mobile Price Classification](https://www.kaggle.com/datasets/iabhishekofficial/mobile-price-classification)  
> **Deployment:** [Streamlit Cloud](https://streamlit.io/cloud)

---

## 📌 About

A machine learning project that predicts mobile phone price ranges (**Low-end / Mid-range / Premium / Ultra**) based on 6 key hardware features using the KNN algorithm. Built as a complete end-to-end pipeline — from data preprocessing to model deployment.

## 🚀 Features

- **KNN Classification** with hyperparameter tuning (k = 3, 5, 7)
- **6 Key Features**: RAM, Battery Power, Front Camera, Internal Memory, Pixel Height, Weight
- **StandardScaler** for feature normalization
- **Streamlit Web App** with clean white UI
- **Real-time predictions** via interactive sliders

## 📁 Project Structure

```
mobile-price-classifier/
├── train.csv             ← Kaggle dataset
├── train.ipynb           ← Jupyter Notebook (Phases 1–5)
├── model.pkl             ← Saved KNN model
├── scaler.pkl            ← Saved StandardScaler
├── app.py                ← Streamlit frontend
├── requirements.txt      ← Python dependencies
├── .streamlit/
│   └── config.toml       ← Streamlit theme config
├── .gitignore
└── README.md
```

## ⚙️ Setup & Run Locally

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/mobile-price-classifier.git
cd mobile-price-classifier
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the Model

Open `train.ipynb` in Jupyter and run all cells. This generates `model.pkl` and `scaler.pkl`.

### 4. Launch the App

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| Algorithm | KNN (K-Nearest Neighbors) |
| Best k | Determined via comparison of k=3, 5, 7 |
| Train/Test Split | 80% / 20% |
| Feature Scaling | StandardScaler |
| Expected Accuracy | ~85–92% |

## 🧠 Features Used

| Feature | Column | Why Useful |
|---------|--------|------------|
| RAM | `ram` | Strongest price predictor |
| Battery | `battery_power` | Key hardware spec |
| Camera (front) | `fc` | Quality indicator |
| Internal Storage | `int_memory` | Tier indicator |
| Screen Resolution H | `px_height` | Display quality signal |
| Weight | `mobile_wt` | Build indicator |

## 🌐 Deploy to Streamlit Cloud

1. Push this project to a GitHub repository
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repo → Select `app.py`
4. Deploy → Get a public URL!

> **Free tier. No credit card required. Live in ~2 minutes.**

## 📝 License

This project is for educational purposes only.

---

**Built with ❤️ by Aarush Bansal**
