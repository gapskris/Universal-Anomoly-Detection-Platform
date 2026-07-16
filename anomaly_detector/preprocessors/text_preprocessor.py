"""
UADP NLP Text Log Feature Extractor
=====================================
Converts unstructured text logs (syslog, SSH auth, firewall events, etc.)
into numerical feature vectors for anomaly detection.

This enables UADP to detect intrusions hidden in plain-text logs that purely
numerical pipelines would miss entirely.

Approach
--------
1. TF-IDF Vectorisation
   - Converts each log line into a TF-IDF sparse vector
   - Top N components extracted via Truncated SVD (LSA)
   - Fast, lightweight, no neural model needed
   
2. Rule-Based Signal Features
   - Extracts high-signal fields: IP count, error keyword frequency,
     HTTP status codes, port numbers, byte counts
   - These structured signals often contain the clearest anomaly signal

3. Combined Feature Matrix
   - Concatenates TF-IDF LSA features + rule-based signal features
   - Output is a dense float matrix ready for any UADP tabular detector

Usage
-----
>>> prep = TextLogPreprocessor(n_components=20, max_features=500)
>>> X = prep.fit_transform(log_lines)       # list of log strings
>>> df_features = prep.to_dataframe(X)
>>> # Then pass X to IsolationForestDetector, LOFDetector, etc.
"""

import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler


# Common cybersecurity keywords that signal anomalous activity
ANOMALY_KEYWORDS = [
    "error", "fail", "failed", "invalid", "denied", "refused",
    "unauthorized", "forbidden", "attack", "intrusion", "exploit",
    "malware", "suspicious", "blocked", "dropped", "reset",
    "overflow", "injection", "xss", "sqli", "brute", "scan",
    "probe", "flood", "dos", "ddos", "root", "sudo", "privilege",
    "escalation", "shell", "cmd", "exec", "wget", "curl", "nc",
]

# Regex patterns for structured field extraction
_IP_PATTERN       = re.compile(r'\b(?:\d{1,3}\.){3}\d{1,3}\b')
_PORT_PATTERN     = re.compile(r'\bport\s+(\d+)\b', re.IGNORECASE)
_STATUS_PATTERN   = re.compile(r'\b([1-5]\d{2})\b')
_BYTES_PATTERN    = re.compile(r'\b(\d+)\s*bytes?\b', re.IGNORECASE)
_TIMESTAMP_HRS    = re.compile(r'\b(\d{1,2}):\d{2}:\d{2}\b')


class TextLogPreprocessor:
    """
    Converts raw text log lines into a numerical feature matrix suitable
    for UADP tabular anomaly detectors.

    Parameters
    ----------
    n_components : int
        Number of LSA (TF-IDF SVD) dimensions. Default 20.
    max_features : int
        Maximum vocabulary size for TF-IDF. Default 500.
    include_rule_features : bool
        If True, appends rule-based signal features (IP count, error keywords,
        HTTP status codes, byte volumes, port numbers). Default True.
    """

    def __init__(self, n_components: int = 20,
                 max_features: int = 500,
                 include_rule_features: bool = True):
        self.n_components = n_components
        self.max_features = max_features
        self.include_rule_features = include_rule_features

        self._tfidf = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),       # unigrams + bigrams catch "login failed"
            sublinear_tf=True,        # log(1 + tf) — dampens high-frequency terms
            analyzer='word',
            token_pattern=r'[a-zA-Z0-9_/\-\.]{2,}'
        )
        self._svd = TruncatedSVD(n_components=n_components, random_state=42)
        self._scaler = StandardScaler()
        self._fitted = False

    @staticmethod
    def _extract_rule_features(log_lines: list) -> np.ndarray:
        """
        Extract structured numerical signals from each log line.

        Features extracted (8 total):
          0: n_ip_addresses      — unique IPs mentioned (may indicate scanning)
          1: n_error_keywords    — count of ANOMALY_KEYWORDS found
          2: n_http_errors       — count of 4xx/5xx HTTP status codes
          3: max_port_number     — highest port number mentioned (ephemeral = suspicious)
          4: total_bytes         — sum of byte counts mentioned
          5: is_night_time       — 1 if timestamp hour is in [0, 6] (off-hours activity)
          6: n_unique_statuses   — variety of status codes (port scanners vary rapidly)
          7: log_length_chars    — raw length (very long logs may carry payloads)
        """
        rows = []
        for line in log_lines:
            ips = _IP_PATTERN.findall(line)
            n_ips = len(set(ips))

            n_error_kw = sum(1 for kw in ANOMALY_KEYWORDS if kw in line.lower())

            statuses = [int(s) for s in _STATUS_PATTERN.findall(line)
                        if 100 <= int(s) <= 599]
            n_http_errors = sum(1 for s in statuses if s >= 400)
            n_unique_statuses = len(set(statuses))

            ports = [int(p) for p in _PORT_PATTERN.findall(line)]
            max_port = max(ports) if ports else 0

            bytes_vals = [int(b) for b in _BYTES_PATTERN.findall(line)]
            total_bytes = sum(bytes_vals)

            hours = [int(h) for h in _TIMESTAMP_HRS.findall(line)]
            is_night = int(any(h <= 6 for h in hours)) if hours else 0

            log_len = len(line)

            rows.append([n_ips, n_error_kw, n_http_errors, max_port,
                         total_bytes, is_night, n_unique_statuses, log_len])

        return np.array(rows, dtype=float)

    def fit_transform(self, log_lines: list) -> np.ndarray:
        """
        Fit the TF-IDF + SVD pipeline on log_lines and return feature matrix.

        Parameters
        ----------
        log_lines : list of str
            Raw text log lines (one string per event).

        Returns
        -------
        X : np.ndarray, shape (n_logs, n_components + n_rule_features)
        """
        if not log_lines:
            raise ValueError("log_lines must be a non-empty list of strings.")

        # TF-IDF → LSA
        tfidf_matrix = self._tfidf.fit_transform(log_lines)
        n_comp = min(self.n_components, tfidf_matrix.shape[1] - 1)
        self._svd.n_components = n_comp
        lsa_features = self._svd.fit_transform(tfidf_matrix)

        if self.include_rule_features:
            rule_features = self._extract_rule_features(log_lines)
            X = np.hstack([lsa_features, rule_features])
        else:
            X = lsa_features

        X = self._scaler.fit_transform(X)
        self._fitted = True
        self._n_lsa = n_comp
        return X

    def transform(self, log_lines: list) -> np.ndarray:
        """
        Transform new log lines using the fitted pipeline (no refitting).

        Parameters
        ----------
        log_lines : list of str

        Returns
        -------
        X : np.ndarray
        """
        if not self._fitted:
            raise ValueError("TextLogPreprocessor must be fitted first.")

        tfidf_matrix = self._tfidf.transform(log_lines)
        lsa_features = self._svd.transform(tfidf_matrix)

        if self.include_rule_features:
            rule_features = self._extract_rule_features(log_lines)
            X = np.hstack([lsa_features, rule_features])
        else:
            X = lsa_features

        return self._scaler.transform(X)

    def to_dataframe(self, X: np.ndarray) -> pd.DataFrame:
        """
        Convert the feature matrix to a labelled DataFrame.

        Returns
        -------
        pd.DataFrame with columns:
            lsa_0, lsa_1, ..., lsa_{n-1},
            n_ips, n_error_keywords, n_http_errors, max_port,
            total_bytes, is_night_time, n_unique_statuses, log_length
        """
        lsa_cols  = [f"lsa_{i}" for i in range(self._n_lsa)]
        rule_cols = ["n_ips", "n_error_keywords", "n_http_errors", "max_port",
                     "total_bytes", "is_night_time", "n_unique_statuses", "log_length"]

        if self.include_rule_features:
            cols = lsa_cols + rule_cols
        else:
            cols = lsa_cols

        return pd.DataFrame(X, columns=cols)

    @property
    def feature_names(self) -> list:
        """Return the combined list of feature names."""
        lsa_cols  = [f"lsa_{i}" for i in range(self._n_lsa)]
        rule_cols = ["n_ips", "n_error_keywords", "n_http_errors", "max_port",
                     "total_bytes", "is_night_time", "n_unique_statuses", "log_length"]
        return lsa_cols + rule_cols if self.include_rule_features else lsa_cols
