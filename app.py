import os
import time
import joblib
import shutil
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from features import URLExtractor

from fastapi.middleware.cors import CORSMiddleware

# Initialize FastAPI App
app = FastAPI(
    title="PhishGuard API", 
    description="Real-Time Machine Learning Phishing Detection API Service",
    version="1.0.0"
)

# Enable CORS for Chrome Extension requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows browser extensions to call the API
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Load machine learning artifacts
MODEL_PATH = "model.joblib"
model = None
scaler = None
model_name = "Unknown"
extractor = URLExtractor()

@app.on_event("startup")
def startup_event():
    """
    Startup handler to load the ML model, scaler, and dynamic model name.
    Ensures they are loaded once and reside in memory for low-latency inference.
    Also packages the extension directory as a ZIP file for hosted downloading.
    """
    global model, scaler, model_name
    if os.path.exists(MODEL_PATH):
        try:
            artifacts = joblib.load(MODEL_PATH)
            if isinstance(artifacts, tuple) and len(artifacts) == 3:
                model, scaler, model_name = artifacts
            elif isinstance(artifacts, tuple) and len(artifacts) == 2:
                model, scaler = artifacts
                model_name = "Random Forest"
            else:
                model = artifacts
                model_name = "Unknown"
            
            print("====================================================")
            print(f"[INFO] PhishGuard ML Engine ({model_name}) Loaded Successfully")
            print("====================================================")
        except Exception as e:
            print(f"[ERROR] Error loading model artifacts: {e}")
            # Do not raise to allow app startup but endpoints will report degraded status
    else:
        print("[WARNING] model.joblib not found. Run train.py first to create the model.")
        
    # Zip the extension folder for static client downloading
    try:
        shutil.make_archive("phishguard-extension", "zip", "extension")
        print("[INFO] Extension package successfully zipped for hosted download.")
    except Exception as e:
        print(f"[WARNING] Could not package extension directory to ZIP: {e}")

# Setup Jinja2 templates
templates = Jinja2Templates(directory="templates")

# Settings store for live threshold configuration
active_settings = {
    "threshold": 0.65
}

# Request / Response Schemas
class SettingsModel(BaseModel):
    threshold: float = Field(0.65, ge=0.0, le=1.0, description="The threat score classification threshold.")

class ScanRequest(BaseModel):
    url: str = Field(..., description="The raw URL to analyze for phishing risks.")

class FeatureBreakdown(BaseModel):
    url_length: int
    hostname_length: int
    num_dots: int
    num_hyphens: int
    has_at_symbol: int
    is_ip: int
    num_subdomains: int
    is_https: int
    num_slashes: int
    suspicious_word_count: int
    digit_count: int
    special_char_count: int
    entropy: float
    brand_mismatch: int
    path_length: int
    num_tokens: int
    domain_age_days: int
    has_whois: int

class ScanResponse(BaseModel):
    url: str
    risk_score: float = Field(..., description="Probability score between 0.0 (Safe) and 1.0 (Phishing).")
    label: str = Field(..., description="Classification label: Safe or Phishing.")
    features: FeatureBreakdown
    latency_ms: float = Field(..., description="Model inference latency in milliseconds.")

# Endpoints
@app.get("/", response_class=HTMLResponse)
async def serve_home(request: Request):
    """
    Serves the beautiful dark-themed dashboard client.
    """
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/api/v1/download-extension")
async def download_extension():
    """
    Serves the packaged Chrome Extension as a ZIP file.
    """
    zip_path = "phishguard-extension.zip"
    if os.path.exists(zip_path):
        return FileResponse(
            path=zip_path, 
            filename="phishguard-extension.zip", 
            media_type="application/zip"
        )
    raise HTTPException(status_code=404, detail="Extension bundle not found.")

@app.get("/api/v1/settings")
async def get_settings():
    """
    Returns the current in-memory API settings (including decision threshold and model name).
    """
    return {
        "threshold": active_settings["threshold"],
        "model_name": model_name
    }

@app.post("/api/v1/settings")
async def update_settings(settings: SettingsModel):
    """
    Updates the decision threshold in-memory.
    """
    active_settings["threshold"] = settings.threshold
    return active_settings

@app.post("/api/v1/scan", response_model=ScanResponse)
async def scan_url(request: ScanRequest):
    """
    Analyzes a raw URL, extracts structural/lexical features, scales the input,
    runs a Random Forest Classifier, and returns safety classification and features.
    """
    global model, scaler
    if model is None or scaler is None:
        raise HTTPException(
            status_code=503, 
            detail="Machine learning model is currently unavailable. Run train.py to initialize."
        )
    
    url = request.url.strip()
    if not url:
        raise HTTPException(status_code=400, detail="URL cannot be empty.")
    
    start_time = time.perf_counter()
    
    try:
        # 1. Extract 10 structural features
        features_dict = extractor.extract_features(url)
        
        # 2. Arrange features in the exact training schema order
        feature_order = [
            "url_length", "hostname_length", "num_dots", "num_hyphens", 
            "has_at_symbol", "is_ip", "num_subdomains", "is_https", 
            "num_slashes", "suspicious_word_count", "digit_count", 
            "special_char_count", "entropy", "brand_mismatch", 
            "path_length", "num_tokens", "domain_age_days", "has_whois"
        ]
        feature_vector = [features_dict[k] for k in feature_order]
        
        # 3. Standardize/scale inputs using raw numpy arrays to suppress feature name warnings
        import numpy as np
        scaled_vector = scaler.transform(np.array([feature_vector]))
        
        # 4. Predict probabilities (class 0: safe, class 1: phishing)
        probabilities = model.predict_proba(scaled_vector)[0]
        risk_score = float(probabilities[1])  # Phishing class probability
        
        # Heuristic Rule 1: Brand Spoofing Check (Deceptive brand keywords in subdomain/path)
        brand_keywords = ["bankofamerica", "paypal", "microsoft", "amazon", "netflix", "apple", "calebuniversity"]
        url_lower = url.lower()
        import tldextract
        extracted = tldextract.extract(url_lower)
        reg_domain = extracted.registered_domain
        
        for brand in brand_keywords:
            if brand in url_lower and brand not in reg_domain:
                # Elevate risk score if deceptive brand name is used on an unrelated parent domain
                risk_score = max(risk_score, 0.95)
                break
                
        # Heuristic Rule 2: Typosquatting / Brand Mimicry Check (Edit Distance & Homoglyphs)
        def get_levenshtein(s1, s2):
            if len(s1) > len(s2):
                s1, s2 = s2, s1
            distances = range(len(s1) + 1)
            for i2, c2 in enumerate(s2):
                distances_ = [i2+1]
                for i1, c1 in enumerate(s1):
                    if c1 == c2:
                        distances_.append(distances[i1])
                    else:
                        distances_.append(1 + min((distances[i1], distances[i1 + 1], distances_[-1])))
                distances = distances_
            return distances[-1]

        def normalize_homoglyphs(s):
            mapping = {
                '0': 'o',
                '1': 'l',
                '3': 'e',
                '4': 'a',
                '5': 's',
                '8': 'b',
            }
            normalized = s.lower()
            for key, val in mapping.items():
                normalized = normalized.replace(key, val)
            # Handle double v -> w
            normalized = normalized.replace('vv', 'w')
            return normalized

        brand_domains = ["google", "facebook", "twitter", "paypal", "microsoft", "amazon", "netflix", "apple", "calebuniversity"]
        domain_without_tld = extracted.domain
        
        is_typo = False
        for brand in brand_domains:
            if domain_without_tld != brand:
                # Check 1: Edit distance check (e.g. gogle vs google)
                dist = get_levenshtein(domain_without_tld, brand)
                max_dist = 1 if len(brand) <= 6 else 2
                if dist <= max_dist:
                    is_typo = True
                    break
                
                # Check 2: Look-alike homoglyph check (e.g. g00gle -> google)
                if normalize_homoglyphs(domain_without_tld) == brand:
                    is_typo = True
                    break
                    
        if is_typo:
            risk_score = max(risk_score, 0.90)
            
        # Heuristic Rule 3: Keyword Stuffing / Deceptive Subdomain Check
        suspicious_words = ['login', 'verify', 'update', 'security', 'account', 'banking', 'secure', 'signin', 'confirm', 'payment']
        matched_words = [w for w in suspicious_words if w in url_lower]
        hostname_hyphens = url_lower.split('/')[2].count('-') if len(url_lower.split('/')) > 2 else 0
        
        if len(matched_words) >= 2 and hostname_hyphens >= 2:
            # Overrule ML because this is a classic keyword-stuffed phishing subdomain
            risk_score = max(risk_score, 0.98)
                
        # 5. Classify based on a dynamic decision threshold loaded from system settings
        threshold = active_settings["threshold"]
        label = "Phishing" if risk_score >= threshold else "Safe"
        
        latency_ms = (time.perf_counter() - start_time) * 1000
        
        return ScanResponse(
            url=url,
            risk_score=risk_score,
            label=label,
            features=FeatureBreakdown(**features_dict),
            latency_ms=round(latency_ms, 3)
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500, 
            detail=f"Inference pipeline execution error: {str(e)}"
        )

# Trigger reload for extension package update
