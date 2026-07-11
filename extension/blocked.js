// Parse blocked URL and Threat Score from URL query parameters
const urlParams = new URLSearchParams(window.location.search);
const blockedUrl = urlParams.get('url') || 'Unknown URL';
const score = urlParams.get('score') || '0';

// Render the URL and risk threat score percentage on the warning page
document.getElementById('url-box').innerText = blockedUrl;
document.getElementById('risk-badge').innerText = `Threat Intercepted (${Math.round(score)}%)`;

// Button Event Listeners
document.getElementById('safety-btn').addEventListener('click', () => {
    // Attempt to navigate back, otherwise fallback redirect to Google
    if (window.history.length > 1) {
        window.history.back();
    } else {
        window.location.href = "https://google.com";
    }
});

document.getElementById('bypass-btn').addEventListener('click', () => {
    // Append bypass flag parameter to original URL to notify background.js
    const bypassUrl = blockedUrl.includes('?') 
        ? blockedUrl + '&bypass=true' 
        : blockedUrl + '?bypass=true';
    window.location.href = bypassUrl;
});
