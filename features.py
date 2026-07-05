"""
Feature extraction module for phishing URL detection.

Extracts 50 numeric features from a URL to match the training dataset schema.
Features are split into two categories:
  1. URL-based (computed from the URL string — fast, no network)
  2. Page-content (fetched via HTTP — slower, with graceful fallback)
"""

import re
import math
import json
import os
from urllib.parse import urlparse, parse_qs
from collections import Counter

import requests

try:
    import tldextract
except ImportError:
    tldextract = None


# ─── TLD Legitimacy Lookup ────────────────────────────────────────────
# Probability that a TLD belongs to a legitimate site (rough heuristic).
TLD_LEGIT_PROB = {
    "com": 0.55, "org": 0.70, "net": 0.50, "edu": 0.95, "gov": 0.98,
    "mil": 0.99, "int": 0.90, "co": 0.50, "io": 0.45, "ai": 0.45,
    "dev": 0.50, "app": 0.50, "uk": 0.60, "de": 0.65, "fr": 0.60,
    "jp": 0.65, "ca": 0.60, "au": 0.60, "in": 0.50, "br": 0.50,
    "ru": 0.35, "cn": 0.35, "tk": 0.10, "ml": 0.10, "ga": 0.10,
    "cf": 0.10, "gq": 0.10, "xyz": 0.15, "top": 0.15, "pw": 0.10,
    "cc": 0.20, "club": 0.20, "info": 0.30, "biz": 0.25, "us": 0.45,
    "me": 0.35, "pro": 0.40, "site": 0.15, "online": 0.15, "store": 0.20,
    "tech": 0.30, "live": 0.20, "buzz": 0.10, "work": 0.20,
}

# Feature column order (must match training pipeline after dropping text cols)
FEATURE_NAMES = [
    "URLLength", "DomainLength", "IsDomainIP", "URLSimilarityIndex",
    "CharContinuationRate", "TLDLegitimateProb", "URLCharProb", "TLDLength",
    "NoOfSubDomain", "HasObfuscation", "NoOfObfuscatedChar", "ObfuscationRatio",
    "NoOfLettersInURL", "LetterRatioInURL", "NoOfDegitsInURL", "DegitRatioInURL",
    "NoOfEqualsInURL", "NoOfQMarkInURL", "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL", "SpacialCharRatioInURL", "IsHTTPS",
    "LineOfCode", "LargestLineLength", "HasTitle", "DomainTitleMatchScore",
    "URLTitleMatchScore", "HasFavicon", "Robots", "IsResponsive",
    "NoOfURLRedirect", "NoOfSelfRedirect", "HasDescription", "NoOfPopup",
    "NoOfiFrame", "HasExternalFormSubmit", "HasSocialNet", "HasSubmitButton",
    "HasHiddenFields", "HasPasswordField", "Bank", "Pay", "Crypto",
    "HasCopyrightInfo", "NoOfImage", "NoOfCSS", "NoOfJS", "NoOfSelfRef",
    "NoOfEmptyRef", "NoOfExternalRef",
]


def _parse_url(url):
    """Parse URL into components."""
    parsed = urlparse(url)
    domain = parsed.netloc or parsed.path.split("/")[0]
    domain = domain.split(":")[0]  # strip port

    if tldextract:
        ext = tldextract.extract(url)
        tld = ext.suffix
        registered_domain = ext.registered_domain
        subdomain = ext.subdomain
    else:
        parts = domain.split(".")
        tld = parts[-1] if parts else ""
        registered_domain = ".".join(parts[-2:]) if len(parts) >= 2 else domain
        subdomain = ".".join(parts[:-2]) if len(parts) > 2 else ""

    return parsed, domain, tld, registered_domain, subdomain


def _is_ip(domain):
    """Check if domain is an IP address."""
    # IPv4
    if re.match(r"^\d{1,3}(\.\d{1,3}){3}$", domain):
        return 1
    # IPv6 in brackets
    if domain.startswith("[") and domain.endswith("]"):
        return 1
    return 0


def _char_continuation_rate(url):
    """Ratio of max consecutive same-type characters to URL length."""
    if not url:
        return 0
    max_run = 1
    current_run = 1
    for i in range(1, len(url)):
        same_type = (
            (url[i].isalpha() and url[i - 1].isalpha())
            or (url[i].isdigit() and url[i - 1].isdigit())
            or (not url[i].isalnum() and not url[i - 1].isalnum())
        )
        if same_type:
            current_run += 1
            max_run = max(max_run, current_run)
        else:
            current_run = 1
    return round(max_run / len(url), 6) if len(url) > 0 else 0


def _url_char_prob(url):
    """Character probability — measures randomness of URL."""
    if not url:
        return 0
    freq = Counter(url.lower())
    n = len(url)
    probs = [c / n for c in freq.values()]
    # Shannon entropy normalized
    entropy = -sum(p * math.log2(p) for p in probs if p > 0)
    max_entropy = math.log2(n) if n > 1 else 1
    return round(entropy / max_entropy, 6) if max_entropy > 0 else 0


def _count_subdomains(subdomain):
    """Count number of subdomain levels."""
    if not subdomain:
        return 0
    return subdomain.count(".") + 1


def _obfuscation_stats(url):
    """Detect URL obfuscation (percent-encoding, unicode, etc.)."""
    obfuscated = re.findall(r"%[0-9A-Fa-f]{2}", url)
    count = len(obfuscated)
    has = 1 if count > 0 else 0
    ratio = round(count * 3 / len(url), 6) if len(url) > 0 else 0
    return has, count, ratio


def _url_similarity_index(domain):
    """Check similarity to well-known legitimate domains."""
    known = [
        "google", "facebook", "amazon", "apple", "microsoft", "paypal",
        "netflix", "instagram", "twitter", "linkedin", "github", "yahoo",
        "ebay", "dropbox", "chase", "wellsfargo", "bankofamerica",
    ]
    domain_lower = domain.lower()
    max_sim = 0
    for brand in known:
        if brand in domain_lower and brand != domain_lower.split(".")[0]:
            # Brand name appears but domain isn't the real one
            max_sim = max(max_sim, len(brand) / len(domain_lower) * 100)
    return round(max_sim, 2)


def _fetch_page(url, timeout=5):
    """Fetch page HTML with timeout. Returns (html, response) or (None, None)."""
    try:
        resp = requests.get(
            url,
            timeout=timeout,
            headers={"User-Agent": "Mozilla/5.0 PhishGuard/1.0"},
            allow_redirects=True,
            verify=False,
        )
        return resp.text, resp
    except Exception:
        return None, None


def _extract_page_features(url, html, response, domain):
    """Extract features from fetched page HTML."""
    features = {}

    if html is None:
        # Defaults when page can't be fetched
        return {
            "LineOfCode": 0, "LargestLineLength": 0, "HasTitle": 0,
            "DomainTitleMatchScore": 0, "URLTitleMatchScore": 0,
            "HasFavicon": 0, "Robots": 0, "IsResponsive": 0,
            "NoOfURLRedirect": 0, "NoOfSelfRedirect": 0,
            "HasDescription": 0, "NoOfPopup": 0, "NoOfiFrame": 0,
            "HasExternalFormSubmit": 0, "HasSocialNet": 0,
            "HasSubmitButton": 0, "HasHiddenFields": 0,
            "HasPasswordField": 0, "HasCopyrightInfo": 0,
            "NoOfImage": 0, "NoOfCSS": 0, "NoOfJS": 0,
            "NoOfSelfRef": 0, "NoOfEmptyRef": 0, "NoOfExternalRef": 0,
        }

    html_lower = html.lower()
    lines = html.split("\n")

    # Line-based
    features["LineOfCode"] = len(lines)
    features["LargestLineLength"] = max((len(l) for l in lines), default=0)

    # Title
    title_match = re.search(r"<title[^>]*>(.*?)</title>", html_lower, re.DOTALL)
    title = title_match.group(1).strip() if title_match else ""
    features["HasTitle"] = 1 if title else 0

    # Title match scores
    domain_lower = domain.lower().replace("www.", "")
    if title and domain_lower:
        domain_words = set(re.findall(r"\w+", domain_lower))
        title_words = set(re.findall(r"\w+", title))
        if domain_words:
            features["DomainTitleMatchScore"] = round(
                len(domain_words & title_words) / len(domain_words) * 100, 2
            )
        else:
            features["DomainTitleMatchScore"] = 0
        url_words = set(re.findall(r"\w+", url.lower()))
        if url_words:
            features["URLTitleMatchScore"] = round(
                len(url_words & title_words) / len(url_words) * 100, 2
            )
        else:
            features["URLTitleMatchScore"] = 0
    else:
        features["DomainTitleMatchScore"] = 0
        features["URLTitleMatchScore"] = 0

    # Favicon
    features["HasFavicon"] = 1 if re.search(
        r'rel=["\'](?:shortcut )?icon["\']', html_lower
    ) else 0

    # Robots meta
    features["Robots"] = 1 if re.search(
        r'<meta[^>]*name=["\']robots["\']', html_lower
    ) else 0

    # Responsive (viewport meta)
    features["IsResponsive"] = 1 if re.search(
        r'<meta[^>]*name=["\']viewport["\']', html_lower
    ) else 0

    # Redirects
    if response is not None:
        features["NoOfURLRedirect"] = len(response.history)
        features["NoOfSelfRedirect"] = sum(
            1 for r in response.history if domain in (r.headers.get("Location", ""))
        )
    else:
        features["NoOfURLRedirect"] = 0
        features["NoOfSelfRedirect"] = 0

    # Description
    features["HasDescription"] = 1 if re.search(
        r'<meta[^>]*name=["\']description["\']', html_lower
    ) else 0

    # Popups (window.open, alert)
    features["NoOfPopup"] = len(re.findall(r"window\.open\s*\(", html_lower))

    # iFrames
    features["NoOfiFrame"] = len(re.findall(r"<iframe", html_lower))

    # Forms
    forms = re.findall(r'<form[^>]*action=["\']([^"\']*)["\']', html_lower)
    external_forms = [f for f in forms if f.startswith("http") and domain not in f]
    features["HasExternalFormSubmit"] = 1 if external_forms else 0

    # Social networks
    social = ["facebook.com", "twitter.com", "linkedin.com", "instagram.com",
              "youtube.com", "t.me", "x.com"]
    features["HasSocialNet"] = 1 if any(s in html_lower for s in social) else 0

    # Form elements
    features["HasSubmitButton"] = 1 if re.search(
        r'type=["\']submit["\']', html_lower
    ) else 0
    features["HasHiddenFields"] = 1 if re.search(
        r'type=["\']hidden["\']', html_lower
    ) else 0
    features["HasPasswordField"] = 1 if re.search(
        r'type=["\']password["\']', html_lower
    ) else 0

    # Copyright
    features["HasCopyrightInfo"] = 1 if re.search(
        r"copyright|©|&copy;", html_lower
    ) else 0

    # Resource counts
    features["NoOfImage"] = len(re.findall(r"<img", html_lower))
    features["NoOfCSS"] = len(re.findall(r'<link[^>]*stylesheet', html_lower))
    features["NoOfJS"] = len(re.findall(r"<script", html_lower))

    # Link references
    all_links = re.findall(r'(?:href|src)=["\']([^"\']*)["\']', html_lower)
    self_refs = sum(1 for l in all_links if domain in l or l.startswith("/") or l.startswith("./"))
    empty_refs = sum(1 for l in all_links if l in ("", "#", "javascript:void(0)", "javascript:;"))
    external_refs = sum(1 for l in all_links if l.startswith("http") and domain not in l)
    features["NoOfSelfRef"] = self_refs
    features["NoOfEmptyRef"] = empty_refs
    features["NoOfExternalRef"] = external_refs

    return features


def extract_features(url):
    """
    Extract 50 numeric features from a URL.

    Returns a list of floats in the order expected by the trained model.
    Falls back gracefully if page fetch fails — URL-based features are
    always available, page-content features default to 0.
    """
    import warnings
    warnings.filterwarnings("ignore")

    parsed, domain, tld, registered_domain, subdomain = _parse_url(url)

    # ── URL-based features (no network) ──────────────────────────────
    url_length = len(url)
    domain_length = len(domain)
    is_domain_ip = _is_ip(domain)
    url_sim_index = _url_similarity_index(domain)
    char_cont_rate = _char_continuation_rate(url)
    tld_legit_prob = TLD_LEGIT_PROB.get(tld.lower(), 0.30)
    url_char_prob = _url_char_prob(url)
    tld_length = len(tld)
    num_subdomains = _count_subdomains(subdomain)
    has_obf, num_obf, obf_ratio = _obfuscation_stats(url)

    # Character counts
    letters = sum(1 for c in url if c.isalpha())
    digits = sum(1 for c in url if c.isdigit())
    letter_ratio = round(letters / len(url), 6) if url else 0
    digit_ratio = round(digits / len(url), 6) if url else 0

    # Special characters
    num_equals = url.count("=")
    num_qmark = url.count("?")
    num_ampersand = url.count("&")
    special_chars = sum(1 for c in url if not c.isalnum() and c not in ":/.-_?=&#@")
    total_special = num_equals + num_qmark + num_ampersand + special_chars
    special_ratio = round(total_special / len(url), 6) if url else 0

    is_https = 1 if url.lower().startswith("https") else 0

    # ── Page-content features (network) ──────────────────────────────
    html, response = _fetch_page(url)
    page_feats = _extract_page_features(url, html, response, domain)

    # Keyword features (check both URL and page)
    url_lower = url.lower()
    page_text = (html or "").lower()
    bank_kw = 1 if ("bank" in url_lower or "bank" in page_text) else 0
    pay_kw = 1 if ("pay" in url_lower or "paypal" in url_lower or "payment" in page_text) else 0
    crypto_kw = 1 if ("crypto" in url_lower or "bitcoin" in url_lower or "wallet" in page_text) else 0

    # ── Assemble feature vector ──────────────────────────────────────
    feature_vector = [
        url_length,                        # URLLength
        domain_length,                     # DomainLength
        is_domain_ip,                      # IsDomainIP
        url_sim_index,                     # URLSimilarityIndex
        char_cont_rate,                    # CharContinuationRate
        tld_legit_prob,                    # TLDLegitimateProb
        url_char_prob,                     # URLCharProb
        tld_length,                        # TLDLength
        num_subdomains,                    # NoOfSubDomain
        has_obf,                           # HasObfuscation
        num_obf,                           # NoOfObfuscatedChar
        obf_ratio,                         # ObfuscationRatio
        letters,                           # NoOfLettersInURL
        letter_ratio,                      # LetterRatioInURL
        digits,                            # NoOfDegitsInURL
        digit_ratio,                       # DegitRatioInURL
        num_equals,                        # NoOfEqualsInURL
        num_qmark,                         # NoOfQMarkInURL
        num_ampersand,                     # NoOfAmpersandInURL
        special_chars,                     # NoOfOtherSpecialCharsInURL
        special_ratio,                     # SpacialCharRatioInURL
        is_https,                          # IsHTTPS
        page_feats["LineOfCode"],          # LineOfCode
        page_feats["LargestLineLength"],   # LargestLineLength
        page_feats["HasTitle"],            # HasTitle
        page_feats["DomainTitleMatchScore"],  # DomainTitleMatchScore
        page_feats["URLTitleMatchScore"],  # URLTitleMatchScore
        page_feats["HasFavicon"],          # HasFavicon
        page_feats["Robots"],              # Robots
        page_feats["IsResponsive"],        # IsResponsive
        page_feats["NoOfURLRedirect"],     # NoOfURLRedirect
        page_feats["NoOfSelfRedirect"],    # NoOfSelfRedirect
        page_feats["HasDescription"],      # HasDescription
        page_feats["NoOfPopup"],           # NoOfPopup
        page_feats["NoOfiFrame"],          # NoOfiFrame
        page_feats["HasExternalFormSubmit"],  # HasExternalFormSubmit
        page_feats["HasSocialNet"],        # HasSocialNet
        page_feats["HasSubmitButton"],     # HasSubmitButton
        page_feats["HasHiddenFields"],     # HasHiddenFields
        page_feats["HasPasswordField"],    # HasPasswordField
        bank_kw,                           # Bank
        pay_kw,                            # Pay
        crypto_kw,                         # Crypto
        page_feats["HasCopyrightInfo"],    # HasCopyrightInfo
        page_feats["NoOfImage"],           # NoOfImage
        page_feats["NoOfCSS"],             # NoOfCSS
        page_feats["NoOfJS"],              # NoOfJS
        page_feats["NoOfSelfRef"],         # NoOfSelfRef
        page_feats["NoOfEmptyRef"],        # NoOfEmptyRef
        page_feats["NoOfExternalRef"],     # NoOfExternalRef
    ]

    return feature_vector


def get_feature_names():
    """Return the ordered list of feature names."""
    return FEATURE_NAMES