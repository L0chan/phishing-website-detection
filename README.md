# 🛡️ PhishGuard — AI-Powered Phishing Website Detection

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-2.0+-000000?style=for-the-badge&logo=flask&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

> A multi-layered phishing detection system that combines **heuristic URL analysis**, **machine learning**, and **Google Safe Browsing API** to identify malicious websites in real-time.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🔍 **Multi-Layer Detection** | Heuristic rules + ML model + Google Safe Browsing API |
| 🤖 **AI Chatbot** | Cybersecurity assistant powered by GPT-4o-mini |
| 📊 **Dashboard Analytics** | Visual stats with charts showing scan history |
| 🎤 **Voice Input** | Speech-to-text for hands-free URL scanning |
| 🔐 **User Authentication** | Secure login with hashed passwords |
| 📱 **Responsive Design** | Works on desktop, tablet, and mobile |
| 🎨 **Premium UI** | Dark glassmorphism theme with animations |

---

## 🏗️ Architecture

```
┌──────────────┐     ┌──────────────────────────────────────┐
│   Browser    │────▶│           Flask Server                │
│  (Frontend)  │◀────│                                      │
└──────────────┘     │  ┌────────────┐  ┌──────────────┐   │
                     │  │ Heuristic  │  │  ML Model    │   │
                     │  │  Engine    │  │ (RandomForest│   │
                     │  │ (15+ rules)│  │  50 features)│   │
                     │  └────────────┘  └──────────────┘   │
                     │  ┌────────────┐  ┌──────────────┐   │
                     │  │  Google    │  │   OpenAI     │   │
                     │  │  Safe      │  │   GPT-4o     │   │
                     │  │  Browsing  │  │  (Chatbot)   │   │
                     │  └────────────┘  └──────────────┘   │
                     │  ┌────────────────────────────────┐  │
                     │  │     SQLite (Users + History)   │  │
                     │  └────────────────────────────────┘  │
                     └──────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- pip

### 1. Clone & Setup

```bash
git clone https://github.com/yourusername/phishguard.git
cd phishguard

# Create virtual environment
python -m venv .venv

# Activate (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# Activate (macOS/Linux)
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
# Copy the example env file
cp .env.example .env

# Edit .env and add your API keys (optional)
```

### 3. Train the ML Model (Optional)

```bash
# Download Dataset.csv into the project root, then:
python train.py
```

### 4. Run the App

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

---

## 📂 Project Structure

```
phishguard/
├── app.py                 # Flask application (routes, auth, detection)
├── features.py            # Feature extraction (50 features from URL + page)
├── train.py               # ML model training pipeline
├── requirements.txt       # Python dependencies
├── .env                   # API keys (not tracked by git)
├── .env.example           # Example environment file
│
├── models/                # Trained ML models
│   ├── phishing_model.joblib
│   └── feature_names.json
│
├── templates/             # HTML templates (Jinja2)
│   ├── login.html
│   ├── register.html
│   ├── dashboard.html
│   └── result.html
│
├── static/                # CSS & assets
│   └── style.css
│
├── data/                  # Sample data
│   └── urls.csv
│
└── scripts/               # Helper scripts
    ├── run.bat
    └── run.sh
```

---

## 🔬 Detection Methodology

### Layer 1: Heuristic Analysis (15+ Rules)
- URL structure analysis (length, subdomains, special characters)
- Protocol check (HTTP vs HTTPS)
- Suspicious keyword detection
- IP address detection in domain
- URL shortener detection
- Obfuscation detection (percent-encoding)

### Layer 2: Google Safe Browsing API
- Real-time threat database lookup
- Detects malware, social engineering, and unwanted software

### Layer 3: Machine Learning Model
- **Algorithm**: Random Forest Classifier
- **Features**: 50 numeric features extracted from URL and page content
- **Categories**: URL structure, domain properties, page content, form analysis, resource counts

---

## ⚙️ Configuration

| Environment Variable | Description | Required |
|---------------------|-------------|----------|
| `FLASK_SECRET_KEY` | Session encryption key | Yes |
| `GOOGLE_API_KEY` | Google Safe Browsing API key | No |
| `OPENAI_API_KEY` | OpenAI API key for chatbot | No |
| `FLASK_HOST` | Server host (default: 0.0.0.0) | No |
| `FLASK_PORT` | Server port (default: 5000) | No |

> **Note:** The app works without API keys — heuristic detection and ML model run locally.

---

## 🛠️ Tech Stack

- **Backend**: Python, Flask
- **ML**: scikit-learn (RandomForest), pandas, numpy
- **Database**: SQLite
- **Frontend**: HTML5, CSS3, JavaScript
- **APIs**: Google Safe Browsing, OpenAI GPT-4o-mini
- **Features**: tldextract, requests, werkzeug

---

## 📄 License

This project is licensed under the MIT License.

---

<p align="center">
  Built with ❤️ for cybersecurity
</p>
