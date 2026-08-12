const chatBox = document.getElementById('chat-box');
const form = document.getElementById('chat-form');
const input = document.getElementById('chat-input');
const sessionId = 's-' + Math.random().toString(36).slice(2);

function addMessage(role, text) {
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  div.textContent = text;
  chatBox.appendChild(div);
  chatBox.scrollTop = chatBox.scrollHeight;
}

async function init() {
  try {
    const resp = await fetch('/api/config');
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const cfg = await resp.json();
    document.getElementById('name').textContent = cfg.name || '未命名';
    document.getElementById('tagline').textContent = cfg.tagline || '';
    const contact = cfg.contact || {};
    const parts = [];
    if (contact.wechat) parts.push('微信：' + contact.wechat);
    if (contact.email) parts.push('邮箱：' + contact.email);
    if (contact.phone) parts.push('电话：' + contact.phone);
    document.getElementById('contact').textContent = parts.join(' · ');
    if (cfg.name) {
      addMessage('assistant', `你好，我是 ${cfg.name}。${cfg.tagline}。可以告诉我你是想了解我的工作经历、项目合作，还是其他方面吗？`);
    }
  } catch (e) {
    addMessage('assistant', '页面初始化失败，请刷新重试。');
  }
}

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const text = input.value.trim();
  if (!text) return;
  input.value = '';
  addMessage('user', text);
  const placeholder = addTyping();
  try {
    const resp = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId, message: text }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      placeholder.textContent = (data && data.reply) ? data.reply : '暂时无法回答，请稍后再试。';
      placeholder.classList.remove('typing');
      return;
    }
    placeholder.textContent = data.reply;
    placeholder.classList.remove('typing');
  } catch (err) {
    placeholder.textContent = '暂时无法回答，请稍后再试。';
    placeholder.classList.remove('typing');
  }
});

function addTyping() {
  const div = document.createElement('div');
  div.className = 'msg assistant typing';
  div.textContent = '思考中…';
  chatBox.appendChild(div);
  chatBox.scrollTop = chatBox.scrollHeight;
  return div;
}

init();
