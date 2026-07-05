"""
PhishGuard — AI-Powered Phishing Website Detection

Flask web application with:
  - Multi-layer phishing detection (heuristics + ML + Google Safe Browsing)
  - User authentication with password hashing
  - Scan history & statistics
  - AI chatbot assistant (optional, requires OpenAI key)
"""

import os
import sys
import sqlite3
import re
import json
import warnings
from datetime import datetime
from urllib.parse import urlparse

# Force UTF-8 encoding on standard output to prevent errors on Windows console
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


import numpy as np
import requests
from flask import (
    Flask, render_template, request, redirect,
    session, jsonify, flash, url_for,
)
from werkzeug.security import generate_password_hash, check_password_hash
from dotenv import load_dotenv

from features import extract_features

# Suppress warnings from feature extraction (SSL, etc.)
warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════
load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "phishguard-secret-change-in-prod")

# API Keys (from .env)
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# ═══════════════════════════════════════════════════════════════════════
# ML MODEL (load with graceful fallback)
# ═══════════════════════════════════════════════════════════════════════
ml_model = None
ml_feature_names = None

def load_ml_model():
    """Load the ML model and feature names. Returns True on success."""
    global ml_model, ml_feature_names
    try:
        import joblib
        model_path = os.path.join("models", "phishing_model.joblib")
        features_path = os.path.join("models", "feature_names.json")

        if os.path.exists(model_path):
            ml_model = joblib.load(model_path)

            if os.path.exists(features_path):
                with open(features_path, "r") as f:
                    ml_feature_names = json.load(f)

            print("✅ ML model loaded successfully")
            return True
        else:
            # Fallback: try the old model.pkl
            import pickle
            if os.path.exists("model.pkl"):
                ml_model = pickle.load(open("model.pkl", "rb"))
                print("⚠️ Loaded legacy model.pkl (may have feature mismatch)")
                return True

    except Exception as e:
        print(f"⚠️ ML model not loaded: {e}")

    print("ℹ️ Running without ML model — heuristic detection only")
    return False

load_ml_model()

# ═══════════════════════════════════════════════════════════════════════
# OPENAI CLIENT (optional)
# ═══════════════════════════════════════════════════════════════════════
ai_client = None
if OPENAI_API_KEY:
    try:
        from openai import OpenAI
        ai_client = OpenAI(api_key=OPENAI_API_KEY)
        print("✅ OpenAI client initialized")
    except Exception as e:
        print(f"⚠️ OpenAI not available: {e}")

# ═══════════════════════════════════════════════════════════════════════
# DATABASE
# ═══════════════════════════════════════════════════════════════════════
DB_PATH = "users.db"

def get_db():
    """Get a database connection."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initialize database tables."""
    conn = get_db()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            url TEXT NOT NULL,
            result TEXT NOT NULL,
            confidence REAL NOT NULL,
            time TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()

init_db()

# ═══════════════════════════════════════════════════════════════════════
# ROUTES — AUTH
# ═══════════════════════════════════════════════════════════════════════

@app.route("/")
def home():
    """Redirect to dashboard if logged in, otherwise to login."""
    if "user" in session:
        return redirect("/dashboard")
    return redirect("/login")


@app.route("/register", methods=["GET", "POST"])
def register():
    """User registration with password hashing."""
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()

        if not username or not password:
            return render_template("register.html", error="Please fill in all fields")

        if len(password) < 4:
            return render_template("register.html", error="Password must be at least 4 characters")

        conn = get_db()
        cur = conn.cursor()

        # Check if username exists
        cur.execute("SELECT id FROM users WHERE username = ?", (username,))
        if cur.fetchone():
            conn.close()
            return render_template("register.html", error="Username already taken")

        # Create user with hashed password
        hashed = generate_password_hash(password)
        cur.execute(
            "INSERT INTO users (username, password) VALUES (?, ?)",
            (username, hashed),
        )
        conn.commit()
        conn.close()

        flash("Account created! Please sign in.", "success")
        return redirect("/login")

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    """User login with password verification."""
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()

        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT * FROM users WHERE username = ?", (username,))
        user = cur.fetchone()
        conn.close()

        if user:
            stored_hash = user["password"]
            # Support both hashed and legacy plaintext passwords
            if stored_hash.startswith("scrypt:") or stored_hash.startswith("pbkdf2:"):
                valid = check_password_hash(stored_hash, password)
            else:
                # Legacy plaintext comparison (for old accounts)
                valid = (stored_hash == password)

            if valid:
                session["user"] = username
                return redirect("/dashboard")

        return render_template("login.html", error="Invalid username or password")

    return render_template("login.html")


@app.route("/logout")
def logout():
    """Clear session and redirect to login."""
    session.pop("user", None)
    return redirect("/login")

# ═══════════════════════════════════════════════════════════════════════
# ROUTES — DASHBOARD
# ═══════════════════════════════════════════════════════════════════════

@app.route("/dashboard")
def dashboard():
    """Main dashboard with scan history and stats."""
    if "user" not in session:
        return redirect("/login")

    conn = get_db()
    cur = conn.cursor()

    # Recent history
    cur.execute("""
        SELECT id, url, result, confidence, time
        FROM history
        WHERE username = ?
        ORDER BY id DESC
        LIMIT 10
    """, (session["user"],))
    history = cur.fetchall()

    # Statistics
    cur.execute(
        "SELECT COUNT(*) as cnt FROM history WHERE username = ?",
        (session["user"],),
    )
    total_scans = cur.fetchone()["cnt"]

    cur.execute(
        "SELECT COUNT(*) as cnt FROM history WHERE username = ? AND result = 'phishing'",
        (session["user"],),
    )
    phishing_count = cur.fetchone()["cnt"]

    safe_count = total_scans - phishing_count
    conn.close()

    return render_template(
        "dashboard.html",
        user=session["user"],
        history=history,
        total_scans=total_scans,
        phishing_count=phishing_count,
        safe_count=safe_count,
    )

# ═══════════════════════════════════════════════════════════════════════
# ROUTES — URL SCANNING
# ═══════════════════════════════════════════════════════════════════════

@app.route("/check", methods=["POST"])
def check():
    """Multi-layer phishing detection for a submitted URL."""
    if "user" not in session:
        return redirect("/login")

    url = request.form.get("url", "").strip().lower()
    if not url:
        return redirect("/dashboard")

    # Normalize URL
    if not url.startswith("http"):
        url = "http://" + url

    result = "safe"
    confidence = 50
    reasons = []
    score = 0

    try:
        parsed = urlparse(url)
        domain = parsed.netloc or ""

        # ── Layer 1: Heuristic Rules ─────────────────────────────────

        # Invalid domain
        if "." not in domain:
            score += 10
            reasons.append("Invalid domain structure")

        # No HTTPS
        if url.startswith("http://"):
            score += 3
            reasons.append("Using HTTP instead of HTTPS — no encryption")

        # @ symbol (credential injection)
        if "@" in url:
            score += 5
            reasons.append("@ symbol detected — possible credential trick")

        # Excessive hyphens
        if url.count("-") >= 3:
            score += 3
            reasons.append("Excessive hyphens in URL")

        # Very long URL
        if len(url) > 75:
            score += 3
            reasons.append("Unusually long URL")

        # Random-looking characters
        if re.search(r"[a-z]{20,}", url):
            score += 5
            reasons.append("Random suspicious text pattern")

        # IP address as domain
        if re.match(r"^\d{1,3}(\.\d{1,3}){3}$", domain):
            score += 8
            reasons.append("IP address used instead of domain name")

        # Numbers in domain
        if re.search(r"\d{4,}", domain):
            score += 3
            reasons.append("Suspicious numeric sequence in domain")

        # Many subdomains
        if domain.count(".") >= 4:
            score += 4
            reasons.append("Excessive subdomains")

        # Suspicious keywords
        suspicious_words = [
            "login", "verify", "secure", "update", "bank", "paypal",
            "bonus", "gift", "free", "crypto", "wallet", "signin",
            "account", "confirm", "suspend", "alert", "password",
        ]
        found_words = [w for w in suspicious_words if w in url]
        if found_words:
            score += min(len(found_words) * 2, 8)
            reasons.append(f"Suspicious keywords: {', '.join(found_words[:3])}")

        # Shortened URL patterns
        shorteners = ["bit.ly", "tinyurl", "goo.gl", "t.co", "is.gd", "buff.ly"]
        if any(s in domain for s in shorteners):
            score += 5
            reasons.append("URL shortener detected — destination unknown")

        # ── Layer 2: Google Safe Browsing ─────────────────────────────
        if GOOGLE_API_KEY:
            try:
                body = {
                    "client": {
                        "clientId": "phishguard",
                        "clientVersion": "2.0",
                    },
                    "threatInfo": {
                        "threatTypes": [
                            "MALWARE",
                            "SOCIAL_ENGINEERING",
                            "UNWANTED_SOFTWARE",
                        ],
                        "platformTypes": ["ANY_PLATFORM"],
                        "threatEntryTypes": ["URL"],
                        "threatEntries": [{"url": url}],
                    },
                }
                resp = requests.post(
                    f"https://safebrowsing.googleapis.com/v4/threatMatches:find?key={GOOGLE_API_KEY}",
                    json=body,
                    timeout=5,
                )
                data = resp.json()
                if "matches" in data:
                    score += 15
                    reasons.append("⚠️ Google Safe Browsing flagged this URL")
            except Exception as e:
                print(f"Google API error: {e}")

        # ── Layer 3: ML Model ─────────────────────────────────────────
        if ml_model is not None:
            try:
                features = extract_features(url)
                prediction = ml_model.predict(
                    np.array(features).reshape(1, -1)
                )[0]

                if prediction == 1:
                    score += 6
                    reasons.append("ML model flagged URL as suspicious")

                # Try to get prediction probability
                try:
                    proba = ml_model.predict_proba(
                        np.array(features).reshape(1, -1)
                    )[0]
                    phish_prob = proba[1] if len(proba) > 1 else proba[0]
                    if phish_prob > 0.7:
                        score += 4
                        reasons.append(
                            f"ML confidence: {phish_prob*100:.0f}% phishing probability"
                        )
                except Exception:
                    pass

            except Exception as e:
                print(f"ML prediction error: {e}")

        # ── Final Verdict ─────────────────────────────────────────────
        if score >= 8:
            result = "phishing"
            confidence = min(70 + score, 99)
        else:
            result = "safe"
            confidence = max(95 - score * 3, 60)

    except Exception as e:
        print(f"Check error: {e}")
        result = "safe"
        confidence = 50
        reasons.append("Detection system encountered an error")

    # ── Save to History ───────────────────────────────────────────────
    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO history (username, url, result, confidence, time) VALUES (?, ?, ?, ?, ?)",
        (
            session["user"],
            url,
            result,
            confidence,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        ),
    )
    conn.commit()
    conn.close()

    return render_template(
        "result.html",
        result=result,
        confidence=confidence,
        reasons=reasons,
        url=url,
    )

# ═══════════════════════════════════════════════════════════════════════
# ROUTES — HISTORY MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════

@app.route("/delete/<int:id>")
def delete(id):
    """Delete a single scan from history."""
    if "user" not in session:
        return redirect("/login")

    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        "DELETE FROM history WHERE id = ? AND username = ?",
        (id, session["user"]),
    )
    conn.commit()
    conn.close()
    return redirect("/dashboard")


@app.route("/delete_all")
def delete_all():
    """Delete all scan history for the current user."""
    if "user" not in session:
        return redirect("/login")

    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        "DELETE FROM history WHERE username = ?",
        (session["user"],),
    )
    conn.commit()
    conn.close()
    return redirect("/dashboard")

# ═══════════════════════════════════════════════════════════════════════
# ROUTES — AI CHATBOT
# ═══════════════════════════════════════════════════════════════════════

@app.route("/chat", methods=["POST"])
def chat():
    """AI cybersecurity chatbot endpoint."""
    data = request.get_json()
    user_msg = data.get("message", "")

    if not user_msg:
        return jsonify({"reply": "Please type a message."})

    # Try OpenAI
    if ai_client:
        try:
            response = ai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are PhishGuard AI, a cybersecurity assistant. "
                            "Help users understand phishing attacks, online safety, "
                            "and how to protect themselves. Keep answers concise and helpful."
                        ),
                    },
                    {"role": "user", "content": user_msg},
                ],
                max_tokens=300,
            )
            reply = response.choices[0].message.content
            return jsonify({"reply": reply})
        except Exception as e:
            print(f"OpenAI error: {e}")

    # Fallback responses when AI is unavailable
    fallback_responses = {
        "phishing": "Phishing is a type of cyber attack where attackers disguise as trustworthy entities to steal sensitive information like passwords and credit card numbers. Always verify URLs and never click suspicious links!",
        "safe": "To stay safe online: 1) Check URLs carefully before clicking, 2) Look for HTTPS, 3) Don't share personal info on unfamiliar sites, 4) Use strong, unique passwords, 5) Enable two-factor authentication.",
        "how": "PhishGuard uses multiple detection layers: heuristic URL analysis, Google Safe Browsing API, and a machine learning model trained on thousands of URLs to identify phishing websites.",
        "help": "I can help you understand phishing threats and online safety. Try asking: 'What is phishing?', 'How to stay safe?', or 'How does PhishGuard work?'",
    }

    reply = fallback_responses.get("help")
    for key, response in fallback_responses.items():
        if key in user_msg.lower():
            reply = response
            break

    return jsonify({"reply": reply})

# ═══════════════════════════════════════════════════════════════════════
# API ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════

@app.route("/api/stats")
def api_stats():
    """JSON endpoint for dashboard statistics."""
    if "user" not in session:
        return jsonify({"error": "Not authenticated"}), 401

    conn = get_db()
    cur = conn.cursor()

    cur.execute(
        "SELECT COUNT(*) as cnt FROM history WHERE username = ?",
        (session["user"],),
    )
    total = cur.fetchone()["cnt"]

    cur.execute(
        "SELECT COUNT(*) as cnt FROM history WHERE username = ? AND result = 'phishing'",
        (session["user"],),
    )
    phishing = cur.fetchone()["cnt"]

    conn.close()

    return jsonify({
        "total_scans": total,
        "phishing_count": phishing,
        "safe_count": total - phishing,
    })

# ═══════════════════════════════════════════════════════════════════════
# RUN SERVER
# ═══════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    host = os.getenv("FLASK_HOST", "0.0.0.0")
    port = int(os.getenv("FLASK_PORT", 5000))
    debug = os.getenv("FLASK_DEBUG", "True").lower() in ("true", "1", "yes")

    print(f"\n{'='*50}")
    print(f"🛡️  PhishGuard v2.0")
    print(f"🌐 Running on http://127.0.0.1:{port}")
    print(f"{'='*50}\n")

    app.run(host=host, port=port, debug=debug)