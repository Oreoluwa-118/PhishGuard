// Import configuration
importScripts('config.js');

// In-memory cache to prevent redundant scans and API spamming
const urlCache = new Map();

// Allowed hostnames or protocols to skip scanning (security loop protection)
const skipHosts = [
  'localhost',
  '127.0.0.1',
  'chrome://',
  'chrome-extension://',
  'devtools://',
  'about:blank'
];

chrome.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
  // Only trigger scan when the URL update is confirmed and complete
  if (changeInfo.status === 'complete' && tab.url) {
    const url = tab.url;
    
    // Check if the URL should be ignored
    const shouldSkip = skipHosts.some(host => url.startsWith(host) || url.includes('://' + host));
    if (shouldSkip) {
      return;
    }

    // Check if the user opted to bypass warning
    if (url.includes('bypass=true')) {
      console.log("[PhishGuard] User bypassed warning for:", url);
      // Cache as safe to prevent infinite redirect loops
      urlCache.set(url, { label: "Safe", risk_score: 0.0 });
      return;
    }

    // Check if cached
    if (urlCache.has(url)) {
      handleScanResult(tabId, url, urlCache.get(url));
      return;
    }

    console.log("[PhishGuard] Scanning URL:", url);

    // Call scanning API
    fetch(`${API_BASE_URL}/api/v1/scan`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({ url: url })
    })
    .then(response => {
      if (!response.ok) {
        throw new Error("Backend API unavailable or reported error");
      }
      return response.json();
    })
    .then(data => {
      // Cache the result
      urlCache.set(url, data);
      handleScanResult(tabId, url, data);
    })
    .catch(error => {
      console.error("[PhishGuard] Scan failed:", error);
    });
  }
});

function handleScanResult(tabId, originalUrl, result) {
  if (result.label === "Phishing") {
    console.warn(`[PhishGuard] PHISHING FLAG: ${originalUrl} (Risk: ${result.risk_score})`);
    
    // Redirect to custom warning page inside the extension
    const blockPageUrl = chrome.runtime.getURL("blocked.html") + 
      "?url=" + encodeURIComponent(originalUrl) + 
      "&score=" + encodeURIComponent(result.risk_score * 100);
      
    chrome.tabs.update(tabId, { url: blockPageUrl });
  } else {
    console.log(`[PhishGuard] Safe URL: ${originalUrl}`);
    // Show a desktop notification warning if the safe site uses HTTP protocol
    if (originalUrl.toLowerCase().startsWith("http://")) {
      chrome.notifications.create({
        type: "basic",
        iconUrl: "icon.png",
        title: "Connection Unsecured",
        message: "This site does not support encryption. Do not submit passwords or credit cards on this page.",
        priority: 1
      });
    }
  }
}
