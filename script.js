const $ = id => document.getElementById(id);
const words = t => (t.trim().match(/\S+/g) || []).length;

function toast(msg, type = '') {
  const t = document.createElement('div');
  t.className = 'toast ' + type; t.textContent = msg;
  $('toasts').appendChild(t); setTimeout(() => t.remove(), 3500);
}

// mobile menu
$('burger').onclick = () => $('menu').classList.toggle('open');

// home page: neural network illustration
if ($('nn-nodes')) {
  const layers = [[60, 4], [150, 3], [210, 1], [270, 3], [360, 4]];
  const pts = layers.map(([x, n]) => Array.from({length: n}, (_, i) => [x, 170 + (i - (n - 1) / 2) * 62]));
  let lines = '', nodes = '';
  pts.forEach((L, li) => {
    L.forEach(([x, y], i) => {
      nodes += `<circle cx="${x}" cy="${y}" r="7" style="animation-delay:${(li * .4 + i * .2).toFixed(1)}s"/>`;
      (pts[li + 1] || []).forEach(([x2, y2]) => lines += `<line x1="${x}" y1="${y}" x2="${x2}" y2="${y2}"/>`);
    });
  });
  $('nn-lines').innerHTML = lines; $('nn-nodes').innerHTML = nodes;
}

// summarizer page
if ($('input')) {
  const input = $('input');
  const EXAMPLE = `Artificial intelligence is transforming the way students learn and teachers teach. Adaptive learning platforms now analyse how each student answers questions and adjust the difficulty of the next lesson in real time. This personalised approach helps learners who struggle to receive extra practice, while advanced students are challenged with more complex material. Universities are also using AI tools to grade assignments, detect plagiarism and answer common questions through chatbots, which frees teachers to spend more time on mentoring. However, experts warn that these technologies raise important concerns about data privacy, algorithmic bias and the risk that students may depend too heavily on automated answers. Schools must therefore create clear policies, train teachers to use AI responsibly and teach students how to question and verify what an AI system produces. If implemented carefully, AI can make education more accessible, especially in remote regions where qualified teachers are scarce. Researchers believe that the most successful classrooms of the future will combine human creativity and empathy with the speed and scale of intelligent software.`;
  let lastSummary = '';

  const update = () => { $('chars').textContent = input.value.length.toLocaleString(); $('words').textContent = words(input.value).toLocaleString(); };
  input.addEventListener('input', update);

  fetch('/status').then(r => r.json()).then(s => {
    const e = $('engine');
    e.textContent = s.model_loaded ? 'Seq2Seq model active' : 'Demo mode (no trained model)';
    e.classList.add(s.model_loaded ? 'ok' : 'warn');
  }).catch(() => { $('engine').textContent = 'Server unreachable'; });

  $('exampleBtn').onclick = () => { input.value = EXAMPLE; update(); toast('Example loaded', 'ok'); };
  $('clearBtn').onclick = () => { input.value = ''; update(); $('result').classList.add('hidden'); lastSummary = ''; input.focus(); };

  $('sumBtn').onclick = async () => {
    const text = input.value.trim();
    if (!text) return toast('Please enter some text first.', 'err');
    const btn = $('sumBtn');
    btn.disabled = true; $('result').classList.add('hidden'); $('loading').classList.remove('hidden');
    try {
      const res = await fetch('/summarize', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({text})});
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || 'Server error. Please try again.');
      lastSummary = data.summary;
      const o = words(text), s = words(data.summary);
      $('summary').textContent = data.summary;
      $('sWords').textContent = s; $('oWords').textContent = o;
      $('ratio').textContent = Math.max(0, Math.round((1 - s / o) * 100)) + '% shorter';
      $('result').classList.remove('hidden'); $('result').scrollIntoView({behavior: 'smooth', block: 'center'});
      toast('Summary ready', 'ok');
    } catch (e) {
      toast(e.message.includes('fetch') ? 'Cannot reach the server. Is Flask running?' : e.message, 'err');
    } finally { btn.disabled = false; $('loading').classList.add('hidden'); }
  };

  $('copyBtn').onclick = async () => {
    try { await navigator.clipboard.writeText(lastSummary); toast('Summary copied', 'ok'); }
    catch { const r = document.createRange(); r.selectNode($('summary')); getSelection().removeAllRanges(); getSelection().addRange(r); toast('Press Ctrl+C to copy'); }
  };
  $('dlBtn').onclick = () => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([lastSummary], {type: 'text/plain'}));
    a.download = 'summary.txt'; a.click(); URL.revokeObjectURL(a.href); toast('Downloaded summary.txt', 'ok');
  };
}
