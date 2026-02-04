let isProc = false;
const get = id => document.getElementById(id);

async function load() {
    const url = get('url').value.trim();
    if (!url || isProc) return showStatus(url ? 'Processing...' : 'Enter URL', 'error');
    isProc = true;
    get('lb').querySelector('.btn-text').style.display = 'none';
    get('lb').querySelector('.loader-spinner').style.display = 'block';
    showStatus('Processing...', 'loading');
    try {
        const res = await fetch('/process', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({url})});
        if (res.ok) {
            showStatus('Loaded! Ask now.', 'success');
            get('q').disabled = get('ab').disabled = false;
            document.querySelector('.welcome-message')?.remove();
        } else showStatus('Error loading', 'error');
    } catch { showStatus('Network error', 'error'); }
    isProc = false;
    get('lb').querySelector('.btn-text').style.display = 'block';
    get('lb').querySelector('.loader-spinner').style.display = 'none';
}

async function ask() {
    const q = get('q').value.trim();
    if (!q || isProc) return;
    isProc = true;
    addMsg('user', q);
    get('q').value = '';
    const tid = addMsg('assistant', 'Thinking...');
    try {
        const res = await fetch('/ask', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({question: q})});
        const d = await res.json();
        get(tid).remove();
        addMsg('assistant', d.answer || 'Error');
    } catch { addMsg('assistant', 'Error'); }
    isProc = false;
}

function addMsg(type, text) {
    const id = 'm' + Date.now();
    get('chat').insertAdjacentHTML('beforeend', `<div class="message ${type}-message" id="${id}"><div class="message-content">${text}</div></div>`);
    get('chat').scrollTop = get('chat').scrollHeight;
    return id;
}

const showStatus = (m, t) => { const s = get('stat'); s.innerText = m; s.className = `status-message status-${t}`; s.style.display = 'block'; };
const clearChat = () => get('chat').innerHTML = '';