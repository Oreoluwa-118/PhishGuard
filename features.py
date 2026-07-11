import re
import math
from urllib.parse import urlparse
import numpy as np
import tldextract
import whois
from datetime import datetime

class URLExtractor:
    """
    Feature extraction engine for lexical and structural URL analysis.
    Extracts 18 numerical features to build a representation for machine learning.
    """
    def __init__(self):
        # Protected brands for brand spoofing detection
        self.known_brands = [
            "paypal", "google", "microsoft", "amazon", "facebook", "apple", 
            "netflix", "bankofamerica", "chase", "dropbox", "calebuniversity"
        ]
        # Common suspicious words/tokens associated with phishing scams
        self.suspicious_keywords = [
            "login", "verify", "verification", "secure", "update", "account",
            "signin", "confirm", "payment", "bank", "wallet", "password",
            "reset", "authenticate", "security", "ebay", "amazon", "free", 
            "webscr", "cmd", "submit", "recover", "bonus", "crypto", "giftcard"
        ]
        # In-memory WHOIS cache
        self.whois_cache = {}

    def get_entropy(self, text: str) -> float:
        """
        Computes the Shannon Entropy of a given string (measure of randomness).
        """
        if not text:
            return 0.0
        entropy = 0.0
        for char in set(text):
            prob = text.count(char) / len(text)
            entropy -= prob * math.log2(prob)
        return round(entropy, 4)

    def extract_features(self, url: str, skip_whois: bool = False) -> dict:
        """
        Parses a URL and extracts 18 structural and lexical features.
        
        Args:
            url (str): The raw URL to analyze.
            skip_whois (bool): True to bypass WHOIS port 43 lookup.
            
        Returns:
            dict: A dictionary of key-value pairs representing the 18 features.
        """
        url = url.strip()
        
        # Fallback values if parsing completely fails or URL is empty
        fallback_features = {
            "url_length": len(url),
            "hostname_length": 0,
            "num_dots": url.count('.'),
            "num_hyphens": url.count('-'),
            "has_at_symbol": 1 if '@' in url else 0,
            "is_ip": 0,
            "num_subdomains": 0,
            "is_https": 1 if url.lower().startswith('https') else 0,
            "num_slashes": url.count('/'),
            "suspicious_word_count": sum(1 for w in self.suspicious_keywords if w in url.lower()),
            "digit_count": sum(c.isdigit() for c in url),
            "special_char_count": sum(url.count(char) for char in ['-', '_', '@', '?', '=', '&', '%']),
            "entropy": 0.0,
            "brand_mismatch": 0,
            "path_length": 0,
            "num_tokens": len(re.split(r'[-./?=&_]', url)) if url else 0,
            "domain_age_days": 0,
            "has_whois": 0
        }

        if not url:
            return fallback_features

        # Ensure scheme is present for standard urlparse behavior
        url_to_parse = url
        if not re.match(r'^https?://', url, re.IGNORECASE):
            url_to_parse = "http://" + url

        try:
            parsed = urlparse(url_to_parse)
            extracted = tldextract.extract(url_to_parse)
        except Exception:
            return fallback_features

        # 1. URL Length
        url_length = len(url)

        # 2. Hostname Length
        hostname = parsed.netloc or ""
        hostname_length = len(hostname)

        # 3. Number of Dots
        num_dots = url.count('.')

        # 4. Number of Hyphens
        num_hyphens = url.count('-')

        # 5. Presence of '@' symbol
        has_at_symbol = 1 if '@' in url else 0

        # 6. Check if Hostname is a raw IP address (IPv4 or IPv6 format)
        ip_pattern = (
            r'^(?:[0-9]{1,3}\.){3}[0-9]{1,3}$|'  # IPv4
            r'^(?:[A-F0-9]{1,4}:){7}[A-F0-9]{1,4}$'  # IPv6
        )
        is_ip = 1 if re.match(ip_pattern, hostname, re.IGNORECASE) else 0

        # 7. Number of Subdomains
        subdomain = extracted.subdomain
        num_subdomains = len(subdomain.split('.')) if subdomain else 0

        # 8. Protocol Check
        is_https = 1 if url.lower().startswith('https') else 0

        # 9. Number of Directory Slashes
        num_slashes = url.count('/')

        # 10. Suspicious Word Count
        suspicious_word_count = sum(1 for word in self.suspicious_keywords if word in url.lower())

        # 11. Digit Count
        digit_count = sum(c.isdigit() for c in url)

        # 12. Special Character Count
        special_char_count = sum(url.count(char) for char in ['-', '_', '@', '?', '=', '&', '%'])

        # 13. Shannon Entropy of Hostname
        entropy = self.get_entropy(hostname)

        # 14. Brand Mismatch Check
        brand_mismatch = 0
        reg_domain = extracted.registered_domain if extracted else ""
        for brand in self.known_brands:
            if brand in url.lower() and brand not in reg_domain:
                brand_mismatch = 1
                break

        # 15. URL Path Length
        path_length = len(parsed.path) if parsed.path else 0

        # 16. Number of Tokens split by common URL separators
        num_tokens = len(re.split(r'[-./?=&_]', url))

        # 17 & 18. WHOIS Features (domain_age_days and has_whois)
        domain_age_days = 0
        has_whois = 0
        
        registered_domain = extracted.registered_domain if extracted else ""
        if registered_domain and not skip_whois:
            if registered_domain in self.whois_cache:
                domain_age_days, has_whois = self.whois_cache[registered_domain]
            else:
                try:
                    # 3 seconds timeout to avoid blocking FastAPI scan requests
                    w = whois.whois(registered_domain, timeout=3)
                    if w and w.get("creation_date"):
                        creation_date = w.creation_date
                        if isinstance(creation_date, list):
                            creation_date = creation_date[0]
                        
                        if isinstance(creation_date, str):
                            for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S", "%Y.%m.%d"):
                                try:
                                    creation_date = datetime.strptime(creation_date, fmt)
                                    break
                                except ValueError:
                                    continue
                        
                        if isinstance(creation_date, datetime):
                            if creation_date.tzinfo is not None:
                                creation_date = creation_date.replace(tzinfo=None)
                            
                            age_days = (datetime.now() - creation_date).days
                            if age_days < 0:
                                age_days = 0
                            domain_age_days = age_days
                            has_whois = 1
                    self.whois_cache[registered_domain] = (domain_age_days, has_whois)
                except Exception:
                    self.whois_cache[registered_domain] = (0, 0)

        return {
            "url_length": url_length,
            "hostname_length": hostname_length,
            "num_dots": num_dots,
            "num_hyphens": num_hyphens,
            "has_at_symbol": has_at_symbol,
            "is_ip": is_ip,
            "num_subdomains": num_subdomains,
            "is_https": is_https,
            "num_slashes": num_slashes,
            "suspicious_word_count": suspicious_word_count,
            "digit_count": digit_count,
            "special_char_count": special_char_count,
            "entropy": entropy,
            "brand_mismatch": brand_mismatch,
            "path_length": path_length,
            "num_tokens": num_tokens,
            "domain_age_days": domain_age_days,
            "has_whois": has_whois
        }

    def transform(self, url: str, skip_whois: bool = False) -> np.ndarray:
        """
        Extracts features and formats them as a 2D numpy array suitable for model inference.
        """
        features_dict = self.extract_features(url, skip_whois=skip_whois)
        feature_keys = [
            "url_length", "hostname_length", "num_dots", "num_hyphens", 
            "has_at_symbol", "is_ip", "num_subdomains", "is_https", 
            "num_slashes", "suspicious_word_count", "digit_count", 
            "special_char_count", "entropy", "brand_mismatch", 
            "path_length", "num_tokens", "domain_age_days", "has_whois"
        ]
        feature_vector = [features_dict[k] for k in feature_keys]
        return np.array(feature_vector).reshape(1, -1)
