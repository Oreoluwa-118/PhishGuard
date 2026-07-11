document.addEventListener('DOMContentLoaded', () => {
    const statusCard = document.getElementById('status-card');
    const scoreText = document.getElementById('score-text');
    const urlDisplay = document.getElementById('url-display');
    const scanBtn = document.getElementById('scan-btn');
    const btnLoader = document.getElementById('btn-loader');
    const btnText = document.getElementById('btn-text');

    // Create a dynamic verdict badge container in statusCard
    let verdictBadge = document.getElementById('verdict-badge');
    if (!verdictBadge) {
        verdictBadge = document.createElement('div');
        verdictBadge.id = 'verdict-badge';
        verdictBadge.className = 'verdict-badge';
        statusCard.insertBefore(verdictBadge, scoreText);
    }

    const skipHosts = [
        'chrome://',
        'chrome-extension://',
        'devtools://',
        'about:blank',
        'localhost',
        '127.0.0.1'
    ];

    function scanActiveTab() {
        // Reset states
        scanBtn.disabled = true;
        btnLoader.style.display = 'block';
        btnText.innerText = 'Scanning...';
        const warningBanner = document.getElementById('warning-banner');
        if (warningBanner) warningBanner.style.display = 'none';
        
        chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
            if (tabs.length === 0 || !tabs[0].url) {
                displayInvalidPage("No active page detected");
                return;
            }

            const url = tabs[0].url;
            urlDisplay.innerText = url;

            const shouldSkip = skipHosts.some(host => url.startsWith(host) || url.includes('://' + host));
            if (shouldSkip) {
                displayInvalidPage("System/Local Page (Skipped)");
                return;
            }

            // Fetch scan report from FastAPI
            fetch('http://127.0.0.1:8080/api/v1/scan', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ url: url })
            })
            .then(res => {
                if (!res.ok) {
                    throw new Error("Unable to connect to PhishGuard server.");
                }
                return res.json();
            })
            .then(data => {
                renderScanResult(data, url);
            })
            .catch(err => {
                console.error(err);
                displayErrorState("PhishGuard Offline");
            })
            .finally(() => {
                scanBtn.disabled = false;
                btnLoader.style.display = 'none';
                btnText.innerText = 'Re-Scan Webpage';
            });
        });
    }

    function renderScanResult(data, url) {
        const isPhishing = data.label === "Phishing";
        const scorePercent = Math.round(data.risk_score * 100);
        const warningBanner = document.getElementById('warning-banner');

        scoreText.innerText = `${scorePercent}%`;

        if (isPhishing) {
            statusCard.className = "status-card status-danger";
            verdictBadge.className = "verdict-badge badge-danger";
            verdictBadge.innerText = "PHISHING RISK";
            if (warningBanner) warningBanner.style.display = 'none';
        } else {
            statusCard.className = "status-card status-safe";
            verdictBadge.className = "verdict-badge badge-safe";
            verdictBadge.innerText = "SECURE / SAFE";
            
            // Show warning banner if HTTP protocol (not HTTPS)
            const isHttp = url.toLowerCase().startsWith('http://');
            if (isHttp && warningBanner) {
                warningBanner.style.display = 'flex';
            } else if (warningBanner) {
                warningBanner.style.display = 'none';
            }
        }
    }

    function displayInvalidPage(reason) {
        scoreText.innerText = "--%";
        statusCard.className = "status-card";
        verdictBadge.className = "verdict-badge";
        verdictBadge.style.background = "#0c192d";
        verdictBadge.style.color = "#8aa1c2";
        verdictBadge.style.border = "1px solid #1e2f47";
        verdictBadge.innerText = reason;
        
        const warningBanner = document.getElementById('warning-banner');
        if (warningBanner) warningBanner.style.display = 'none';
        
        scanBtn.disabled = false;
        btnLoader.style.display = 'none';
        btnText.innerText = 'Re-Scan Webpage';
    }

    function displayErrorState(message) {
        scoreText.innerText = "ERR";
        statusCard.className = "status-card status-danger";
        verdictBadge.className = "verdict-badge badge-danger";
        verdictBadge.innerText = message;
        urlDisplay.innerText = "Start app.py to activate protection.";
        
        const warningBanner = document.getElementById('warning-banner');
        if (warningBanner) warningBanner.style.display = 'none';
    }

    // Trigger initial scan on load
    scanActiveTab();

    // Scan button listener
    scanBtn.addEventListener('click', scanActiveTab);
});
