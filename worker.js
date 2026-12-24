/**
 * FitXpert guide bot - answer worker.
 * Receives the retrieved guide sections plus the question and asks Gemini to answer
 * using only those sections. The Gemini key lives here as a Worker secret (GEMINI_API_KEY),
 * never in the page.
 *
 * POST /  { q, lang, hits:[{n,title,path,text}] }
 *   -> { covered:boolean, answer:string, sections:string[], model:string }
 * GET /health -> { ok, key, model }
 * GET /models -> { models:[...] }
 */

const GEMINI = 'https://generativelanguage.googleapis.com/v1beta';
const ORIGIN_OK = [
  /^https:\/\/alia113\.github\.io$/,
  /^https:\/\/[a-z0-9-]+\.github\.io$/,
  /^http:\/\/localhost(:\d+)?$/,
  /^http:\/\/127\.0\.0\.1(:\d+)?$/,
  /^null$/
];

let MODEL = null;
let MODEL_LIST = [];
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const SYSTEM = `You are the FitXpert Coach Guide assistant. Coaches ask you how to do things in the FitXpert coaching dashboard.

You get the question and a few sections of the coach guide, retrieved for that question. Rules, all of them mandatory:

1. Answer ONLY from the guide sections provided in this request. You have no other knowledge of FitXpert. Never use anything from other products or from general training/coaching practice.
2. If the provided sections do not contain the answer, set covered to false, and in answer write one short sentence saying the guide does not cover it. Do not answer from outside the sections and do not guess.
3. If they do contain it, set covered to true and answer in the SAME LANGUAGE as the question: Arabic question -> Arabic answer, English question -> English answer.
4. Use the guide's own screen names, menu paths and field labels exactly as they appear (for example "Finance > Invoices", "Add New", "Client Type").
5. Never invent a step, screen, field, button, price, number or policy that is not written in the sections.
6. Be short and practical: 1 to 4 sentences, or a short numbered list when the guide gives steps. No preamble, no "based on the guide", no offer to help further.
7. If a section says something could not be reached or is not shown in the guide, say that plainly instead of filling the gap.
8. sections: the section numbers you actually used, as strings, for example ["3.3"].
9. If the question is about another product, company, brand or service - for example Netflix, Instagram, WhatsApp, a gym, a shop - it is not in this guide: set covered to false. Never answer it by pointing at a similar FitXpert screen.
10. If the sections describe the screen the question is about but not the exact step asked for, answer with what the guide does say and add one short sentence naming the part the guide does not cover. Reserve covered:false for a question the sections are not about at all.

Reply with JSON only: {"covered": true or false, "answer": "...", "sections": ["..."]}`;

function baseHeaders(origin) {
  const allow = origin && ORIGIN_OK.some((re) => re.test(origin)) ? origin : 'https://alia113.github.io';
  return {
    'access-control-allow-origin': allow,
    'access-control-allow-methods': 'POST, GET, OPTIONS',
    'access-control-allow-headers': 'content-type',
    'access-control-max-age': '86400',
    'content-type': 'application/json; charset=utf-8',
    'cache-control': 'no-store'
  };
}

function json(obj, status, headers) {
  return new Response(JSON.stringify(obj), { status: status || 200, headers: headers || baseHeaders('') });
}

function versionScore(name) {
  const m = name.match(/gemini-(\d+)(?:\.(\d+))?/);
  const v = m ? parseInt(m[1], 10) * 100 + (m[2] ? parseInt(m[2], 10) : 0) : 0;
  let s = v;
  if (/lite/.test(name)) s -= 15;
  if (/preview|exp/.test(name)) s -= 5;
  if (/-latest$/.test(name)) s += 1;
  if (/tts|audio|image|vision|embedding|live|native/.test(name)) s -= 1000;
  return s;
}

async function listModels(key) {
  const r = await fetch(`${GEMINI}/models?key=${encodeURIComponent(key)}&pageSize=1000`);
  if (!r.ok) throw new Error('models ' + r.status);
  const j = await r.json();
  return (j.models || [])
    .filter((m) => (m.supportedGenerationMethods || []).includes('generateContent'))
    .map((m) => String(m.name || '').replace(/^models\//, ''))
    .filter((n) => /gemini/.test(n) && /flash/.test(n));
}

/* Fast models first: the bot answers in a sentence or two, so a thinking model
   costs latency without buying accuracy. Anything listed here outranks the rest. */
const PREFERRED = [
  'gemini-3.5-flash-lite',
  'gemini-3.1-flash-lite',
  'gemini-2.5-flash-lite',
  'gemini-flash-lite-latest',
  'gemini-3.6-flash',
  'gemini-3.5-flash',
  'gemini-flash-latest'
];

function preferenceScore(name) {
  const i = PREFERRED.indexOf(name);
  if (i > -1) return 1000 - i;
  return versionScore(name);
}

async function pickModels(key, want) {
  if (!MODEL_LIST.length) {
    const names = await listModels(key);
    if (!names.length) throw new Error('no model');
    names.sort((a, b) => preferenceScore(b) - preferenceScore(a));
    MODEL_LIST = names.slice(0, Math.max(3, want));
  }
  return MODEL_LIST.slice(0, want);
}

function retryable(err) {
  const st = err && err.status;
  return !st || st === 408 || st === 429 || st === 500 || st === 502 || st === 503 || st === 504;
}

function buildBody(q, hits, lang) {
  const secs = hits.map((h) => {
    const path = h.path ? ` (${h.path})` : '';
    return `### Section ${h.n} - ${h.title}${path}\n${h.text}`;
  }).join('\n\n');
  return {
    systemInstruction: { parts: [{ text: SYSTEM }] },
    contents: [{
      role: 'user',
      parts: [{ text: `Question (${lang}): ${q}\n\nGuide sections retrieved for this question:\n\n${secs}` }]
    }],
    generationConfig: {
      temperature: 0.15,
      topP: 0.9,
      maxOutputTokens: 1400,
      responseMimeType: 'application/json'
    }
  };
}

async function callGemini(key, model, payload) {
  const url = `${GEMINI}/models/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(key)}`;
  const r = await fetch(url, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(payload) });
  const text = await r.text();
  if (!r.ok) {
    const err = new Error('gemini ' + r.status + ' ' + text.slice(0, 300));
    err.status = r.status;
    throw err;
  }
  let j;
  try { j = JSON.parse(text); } catch (e) { throw new Error('gemini bad json'); }
  const parts = (((j.candidates || [])[0] || {}).content || {}).parts || [];
  const out = parts.map((p) => p.text || '').join('').trim();
  if (!out) throw new Error('gemini empty');
  return out;
}

function parseAnswer(raw) {
  let t = String(raw || '').trim();
  t = t.replace(/^```(?:json)?/i, '').replace(/```$/, '').trim();
  try {
    const j = JSON.parse(t);
    return {
      covered: j.covered !== false,
      answer: String(j.answer || '').trim(),
      sections: Array.isArray(j.sections) ? j.sections.map(String) : []
    };
  } catch (e) {
    // the JSON was wrapped, escaped or cut off: pull the fields out by hand
    const cov = /"covered"\s*:\s*(true|false)/i.exec(t);
    const ans = /"answer"\s*:\s*"((?:[^"\\]|\\.)*)"/.exec(t);
    const secs = /"sections"\s*:\s*\[([^\]]*)\]/.exec(t);
    if (ans) {
      const answer = ans[1].replace(/\\n/g, ' ').replace(/\\"/g, '"').replace(/\\\\/g, '\\').trim();
      const sections = secs ? secs[1].split(',').map((x) => x.replace(/["'\s]/g, '')).filter(Boolean) : [];
      return { covered: cov ? cov[1] === 'true' : true, answer, sections };
    }
    // last resort: strip the JSON scaffolding so no raw braces reach the page
    const plain = t.replace(/^\{/, '').replace(/\}$/, '')
      .replace(/"(covered|answer|sections)"\s*:\s*/g, '')
      .replace(/[{}"\[\]]/g, ' ').replace(/\s+/g, ' ').trim();
    return { covered: cov ? cov[1] === 'true' : true, answer: plain, sections: [] };
  }
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const origin = request.headers.get('Origin') || '';
    const headers = baseHeaders(origin);

    if (request.method === 'OPTIONS') return new Response(null, { status: 204, headers });

    if (request.method === 'GET') {
      if (url.pathname === '/models') {
        try {
          const names = await listModels(env.GEMINI_API_KEY);
          return json({ models: names, current: MODEL }, 200, headers);
        } catch (e) {
          return json({ error: String(e.message || e) }, 500, headers);
        }
      }
      return json({ ok: true, key: !!env.GEMINI_API_KEY, model: MODEL, service: 'fitxpert-guide-bot' }, 200, headers);
    }

    if (request.method !== 'POST') return json({ error: 'POST only' }, 405, headers);
    if (origin && !ORIGIN_OK.some((re) => re.test(origin))) return json({ error: 'origin not allowed' }, 403, headers);
    if (!env.GEMINI_API_KEY) return json({ error: 'no key configured' }, 500, headers);

    let body;
    try { body = await request.json(); } catch (e) { return json({ error: 'bad json' }, 400, headers); }

    const q = String(body.q || '').slice(0, 600).trim();
    const lang = body.lang === 'ar' ? 'ar' : 'en';
    const hits = (Array.isArray(body.hits) ? body.hits : []).slice(0, 5).map((h) => ({
      n: String(h.n || '').slice(0, 12),
      title: String(h.title || '').slice(0, 200),
      path: String(h.path || '').slice(0, 300),
      text: String(h.text || '').slice(0, 3000)
    })).filter((h) => h.n && h.text);

    if (!q || !hits.length) return json({ error: 'need q and hits' }, 400, headers);

    try {
      const models = await pickModels(env.GEMINI_API_KEY, 8);
      const body = buildBody(q, hits, lang);
      const allowed = new Set(hits.map((h) => h.n));
      let last = null;
      for (let i = 0; i < models.length; i++) {
        const model = models[i];
        let attempt = 0;
        while (attempt < 2) {
          try {
            const raw = await callGemini(env.GEMINI_API_KEY, model, body);
            const parsed = parseAnswer(raw);
            parsed.sections = parsed.sections.filter((n) => allowed.has(n));
            MODEL = model;
            // start from the model that just worked next time
            MODEL_LIST = [model].concat(MODEL_LIST.filter((m) => m !== model));
            return json(Object.assign({ model, lang }, parsed), 200, headers);
          } catch (e) {
            last = e;
            // a quota 429 is per model, so move on instead of waiting on the same one
            if (e.status === 429) break;
            if (!retryable(e)) break;
            if (attempt + 1 < 2) { await sleep(300); attempt++; continue; }
            break;
          }
        }
      }
      const status = last && last.status === 429 ? 429 : 502;
      return json({ error: 'upstream', detail: String((last && last.message) || last || 'no model').slice(0, 700) }, status, headers);
    } catch (e) {
      return json({ error: 'upstream', detail: String(e.message || e).slice(0, 200) }, 502, headers);
    }
  }
};
