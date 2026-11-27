/**
 * RecapAI • မြန်မာ — Fullstack Backend Server
 * -----------------------------------------------------------------------------
 * - Serves the Single-File Frontend (ai_recap_translate.html) on PORT 1000
 * - Securely proxies Gemini AI requests (Recap, Translate, YT Risk Scan, Rewrite, Metadata)
 * - Persists History & YouTube Pre-Upload Checklist in an atomic JSON datastore (/app/data/database.json)
 * - Includes built-in IP rate limiting, security headers, retry logic, and healthcheck endpoint
 */

'use strict';

require('dotenv').config();

const express = require('express');
const fs = require('fs');
const fsp = require('fs/promises');
const path = require('path');
const crypto = require('crypto');

// =============================================================================
// 1. CONFIGURATION
// =============================================================================
const PORT = Number(process.env.PORT) || 1000;
const HOST = process.env.HOST || '0.0.0.0';
const SERVER_GEMINI_API_KEY = (process.env.GEMINI_API_KEY || '').trim();
const GEMINI_MODEL = (process.env.GEMINI_MODEL || 'gemini-2.5-flash').trim();
const DATA_DIR = path.resolve(process.env.DATA_DIR || path.join(__dirname, 'data'));
const DB_FILE = path.join(DATA_DIR, 'database.json');
const FRONTEND_FILE = path.join(__dirname, 'ai_recap_translate.html');
const MAX_HISTORY_ITEMS = 100;

const app = express();
app.disable('x-powered-by');
app.set('trust proxy', 1);

// =============================================================================
// 2. SECURITY HEADERS, BODY PARSER & REQUEST LOGGER
// =============================================================================
app.use((req, res, next) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('X-Frame-Options', 'SAMEORIGIN');
    res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
    next();
});

app.use(express.json({ limit: '2mb' }));

app.use((req, res, next) => {
    if (req.path.startsWith('/api/')) {
        const start = Date.now();
        res.on('finish', () => {
            const ms = Date.now() - start;
            console.log(`[${new Date().toISOString()}] ${req.method} ${req.originalUrl} -> ${res.statusCode} (${ms}ms)`);
        });
    }
    next();
});

// =============================================================================
// 3. SIMPLE SLIDING-WINDOW RATE LIMITER FOR AI ENDPOINTS
// =============================================================================
const rateLimitStore = new Map();
const RATE_LIMIT_WINDOW_MS = 60 * 1000; // 1 minute
const RATE_LIMIT_MAX_REQUESTS = 40;

function aiRateLimiter(req, res, next) {
    const ip = req.ip || req.socket.remoteAddress || 'unknown';
    const now = Date.now();
    const record = rateLimitStore.get(ip) || { count: 0, resetAt: now + RATE_LIMIT_WINDOW_MS };

    if (now > record.resetAt) {
        record.count = 0;
        record.resetAt = now + RATE_LIMIT_WINDOW_MS;
    }

    record.count += 1;
    rateLimitStore.set(ip, record);

    if (record.count > RATE_LIMIT_MAX_REQUESTS) {
        return res.status(429).json({
            error: 'RATE_LIMITED',
            message: 'တောင်းဆိုမှု အကြိမ်ရေ များနေပါသည်။ ၁ မိနစ်ခန့် စောင့်ဆိုင်းပြီး ထပ်မံကြိုးစားပါ။'
        });
    }
    next();
}

setInterval(() => {
    const now = Date.now();
    for (const [ip, record] of rateLimitStore.entries()) {
        if (now > record.resetAt) {
            rateLimitStore.delete(ip);
        }
    }
}, 5 * 60 * 1000).unref();

// =============================================================================
// 4. ATOMIC PERSISTENT DATABASE (JSON FILE STORAGE IN /app/data)
// =============================================================================
const DEFAULT_DB = {
    history: [],
    checklist: {},
    stats: {
        totalAiRequests: 0
    }
};

let dbState = structuredClone(DEFAULT_DB);
let writeQueue = Promise.resolve();

function initDatabaseSync() {
    fs.mkdirSync(DATA_DIR, { recursive: true });
    if (!fs.existsSync(DB_FILE)) {
        fs.writeFileSync(DB_FILE, JSON.stringify(DEFAULT_DB, null, 2), 'utf8');
        dbState = structuredClone(DEFAULT_DB);
        return;
    }

    try {
        const raw = fs.readFileSync(DB_FILE, 'utf8');
        const parsed = JSON.parse(raw);
        dbState = {
            history: Array.isArray(parsed.history) ? parsed.history : [],
            checklist: parsed.checklist && typeof parsed.checklist === 'object' ? parsed.checklist : {},
            stats: {
                totalAiRequests: Number(parsed?.stats?.totalAiRequests) || 0
            }
        };
    } catch (err) {
        console.error('Database read error, reinitializing clean DB:', err.message);
        dbState = structuredClone(DEFAULT_DB);
        fs.writeFileSync(DB_FILE, JSON.stringify(DEFAULT_DB, null, 2), 'utf8');
    }
}

function persistDatabase() {
    const snapshot = JSON.stringify(dbState, null, 2);
    writeQueue = writeQueue
        .then(async () => {
            const tempFile = `${DB_FILE}.tmp`;
            await fsp.writeFile(tempFile, snapshot, 'utf8');
            await fsp.rename(tempFile, DB_FILE);
        })
        .catch((err) => {
            console.error('Failed to persist database:', err);
        });
    return writeQueue;
}

initDatabaseSync();

// =============================================================================
// 5. GEMINI AI CLIENT & PROMPT BUILDERS (SERVER-SIDE)
// =============================================================================
function resolveApiKey(req) {
    const headerKey = String(req.headers['x-api-key'] || '').trim();
    return headerKey || SERVER_GEMINI_API_KEY;
}

async function callGeminiServer({ apiKey, systemPrompt, userPrompt, responseMimeType = null }) {
    if (!apiKey) {
        const err = new Error('Missing Gemini API Key');
        err.code = 'AUTH_ERROR';
        err.status = 401;
        throw err;
    }

    const endpoint = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(GEMINI_MODEL)}:generateContent?key=${encodeURIComponent(apiKey)}`;
    const payload = {
        contents: [{ role: 'user', parts: [{ text: userPrompt }] }],
        generationConfig: {
            temperature: responseMimeType === 'application/json' ? 0.3 : 0.65
        }
    };

    if (systemPrompt) {
        payload.systemInstruction = { parts: [{ text: systemPrompt }] };
    }
    if (responseMimeType) {
        payload.generationConfig.responseMimeType = responseMimeType;
    }

    const maxRetries = 2;
    let lastError = null;

    for (let attempt = 0; attempt <= maxRetries; attempt++) {
        try {
            const response = await fetch(endpoint, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            if (!response.ok) {
                const shouldRetry = response.status === 429 || response.status >= 500;
                if (shouldRetry && attempt < maxRetries) {
                    await new Promise((resolve) => setTimeout(resolve, 1000 * Math.pow(2, attempt)));
                    continue;
                }

                let errDetail = '';
                try {
                    const errJson = await response.json();
                    errDetail = errJson?.error?.message || '';
                } catch (_) {}

                const err = new Error(errDetail || `Gemini API returned HTTP ${response.status}`);
                if (response.status === 400 || response.status === 401 || response.status === 403) {
                    err.code = 'AUTH_ERROR';
                    err.status = 401;
                } else {
                    err.code = 'UPSTREAM_ERROR';
                    err.status = 502;
                }
                throw err;
            }

            const data = await response.json();
            const text = data?.candidates?.[0]?.content?.parts
                ?.map((p) => p.text || '')
                .join('')
                .trim();

            if (!text) {
                const err = new Error('AI returned an empty response');
                err.code = 'EMPTY_RESPONSE';
                err.status = 502;
                throw err;
            }

            dbState.stats.totalAiRequests += 1;
            return text;
        } catch (err) {
            lastError = err;
            const nonRetryable = err.code === 'AUTH_ERROR' || err.code === 'EMPTY_RESPONSE';
            if (attempt < maxRetries && !nonRetryable) {
                await new Promise((resolve) => setTimeout(resolve, 1000 * Math.pow(2, attempt)));
                continue;
            }
            break;
        }
    }

    throw lastError || new Error('Gemini API request failed');
}

function buildStandardPrompts(body) {
    const mode = body.mode || 'recap_translate';
    const inputText = String(body.inputText || '').trim();
    const options = body.options || {};
    const ytSafe = body.ytSafe || {};

    const lengthMap = {
        short: 'Keep it concise and punchy (about 1–2 short paragraphs or 3–5 concise bullets).',
        medium: 'Provide a balanced, well-structured medium-length response.',
        detailed: 'Provide a thorough, detailed breakdown covering all key moments and nuances.'
    };

    const styleMap = {
        bullets: 'Format with a clear title/overview followed by clean bullet points highlighting the core ideas.',
        movie_recap: 'Write in an engaging, suspenseful YouTube Movie/Story Recap storytelling tone that hooks viewers from the first sentence.',
        executive: 'Write a crisp executive summary with an overview paragraph and 3 key highlights.',
        takeaways: 'Focus on actionable key lessons and takeaways using clear headings and bullet points.',
        script: 'Write a smooth, natural Voiceover Narration Script formatted in short spoken paragraphs suitable for reading aloud on YouTube.'
    };

    let fairUseBlock = '';
    if (ytSafe.enabled && mode !== 'translate') {
        const lines = ['\nYOUTUBE COPYRIGHT-SAFE (FAIR USE) REQUIREMENTS:'];
        if (ytSafe.commentary !== false) {
            lines.push('- Add engaging transformative elements: an original Intro Hook, brief personal commentary/analysis, and a concluding takeaway so the script clearly qualifies as transformative Fair Use commentary rather than plain plot duplication.');
        }
        if (ytSafe.editCues !== false) {
            lines.push('- Insert practical inline video editing cues in square brackets where appropriate, such as [Cut 3-5s], [Zoom 110% / Mirror], [Mute Original Audio], [Add Reaction / B-Roll].');
        }
        if (ytSafe.safeWords !== false) {
            lines.push('- Avoid YouTube demonetization ("Yellow Dollar") trigger words related to graphic violence, gore, self-harm, profanity, or explicit acts. Replace them with advertiser-friendly phrasing.');
        }
        fairUseBlock = lines.join('\n');
    }

    let systemPrompt = '';
    let userPrompt = '';
    let metaLabel = '';
    let outputLang = 'Burmese';

    if (mode === 'recap_translate') {
        outputLang = options.targetLang || 'Burmese';
        const style = options.style || 'bullets';
        const length = options.length || 'medium';
        metaLabel = `Recap + ${outputLang}${ytSafe.enabled ? ' • YT Safe' : ''}`;

        systemPrompt = `You are RecapAI, an expert multilingual summarizer, Burmese content writer, and translator.
Summarize the user's input text and deliver the final output fluently in ${outputLang}.
- Style: ${styleMap[style] || styleMap.bullets}
- Length: ${lengthMap[length] || lengthMap.medium}
- If the target language is Burmese, write in natural, modern, smooth spoken/editorial Myanmar Unicode (not stiff machine translation).
- Do not include meta-chatter like "Here is your summary". Output the content directly.${fairUseBlock}`;

        userPrompt = `Please recap and translate the following content into ${outputLang}:\n\n${inputText}`;
    } else if (mode === 'recap') {
        const langChoice = options.outputLang || 'same';
        outputLang = langChoice === 'same' ? 'the same language as the input' : langChoice;
        const style = options.style || 'bullets';
        const length = options.length || 'medium';
        metaLabel = `Recap (${langChoice === 'same' ? 'Original' : langChoice})${ytSafe.enabled ? ' • YT Safe' : ''}`;

        systemPrompt = `You are RecapAI, an expert summarizer and YouTube scriptwriter.
Summarize the user's input text in ${outputLang}.
- Style: ${styleMap[style] || styleMap.bullets}
- Length: ${lengthMap[length] || lengthMap.medium}
- If writing in Burmese, use natural, fluent Myanmar Unicode.
- Output only the summary directly without introductory filler.${fairUseBlock}`;

        userPrompt = `Please summarize the following text:\n\n${inputText}`;
    } else {
        const srcLang = options.sourceLang || 'Auto';
        outputLang = options.targetLang || 'Burmese';
        const tone = options.tone || 'natural';
        const toneDesc = {
            natural: 'natural, idiomatic, and smooth for native readers',
            formal: 'polite, formal, and professional',
            casual: 'friendly, conversational, and relaxed'
        }[tone] || 'natural, idiomatic, and smooth for native readers';

        metaLabel = `${srcLang === 'Auto' ? 'Auto' : srcLang} → ${outputLang}`;

        systemPrompt = `You are an expert professional translator.
Translate the user's text ${srcLang === 'Auto' ? 'from its detected language' : `from ${srcLang}`} into ${outputLang}.
- Tone: ${toneDesc}.
- Preserve paragraph structure, formatting, and meaning accurately.
- If translating to Burmese, ensure crisp, natural Myanmar Unicode phrasing.
- Output ONLY the translation without extra commentary.`;

        userPrompt = inputText;
    }

    return { systemPrompt, userPrompt, metaLabel, outputLang };
}

function sendAiError(res, err) {
    if (err.code === 'AUTH_ERROR') {
        return res.status(401).json({
            error: 'AUTH_ERROR',
            message: 'Gemini API Key မထည့်ရသေးခြင်း သို့မဟုတ် မမှန်ကန်ခြင်း ဖြစ်နိုင်ပါသည်။ Server (.env) သို့မဟုတ် အပေါ်ညာဘက် "API Key" ခလုတ်တွင် သင့် Gemini API Key ကို ထည့်သွင်းပေးပါ။'
        });
    }
    console.error('AI Endpoint Error:', err.message);
    return res.status(err.status || 500).json({
        error: err.code || 'INTERNAL_ERROR',
        message: 'AI နှင့် ချိတ်ဆက်ရာတွင် အခက်အခဲ ဖြစ်ပေါ်နေပါသည်။ ခဏအကြာတွင် ထပ်မံကြိုးစားကြည့်ပါ။'
    });
}

// =============================================================================
// 6. REST API ROUTES
// =============================================================================
app.get('/api/health', (req, res) => {
    res.json({
        status: 'ok',
        uptimeSeconds: Math.round(process.uptime()),
        aiConfigured: Boolean(SERVER_GEMINI_API_KEY),
        model: GEMINI_MODEL,
        totalHistory: dbState.history.length,
        totalAiRequests: dbState.stats.totalAiRequests
    });
});

app.get('/api/config', (req, res) => {
    res.json({
        fullstack: true,
        serverKeyConfigured: Boolean(SERVER_GEMINI_API_KEY),
        model: GEMINI_MODEL
    });
});

app.post('/api/ai/generate', aiRateLimiter, async (req, res) => {
    try {
        const inputText = String(req.body?.inputText || '').trim();
        if (!inputText) {
            return res.status(400).json({
                error: 'VALIDATION_ERROR',
                message: 'ကျေးဇူးပြု၍ စာသားတစ်ခုခု ထည့်သွင်းပါ။'
            });
        }

        const apiKey = resolveApiKey(req);
        const { systemPrompt, userPrompt, metaLabel, outputLang } = buildStandardPrompts(req.body);
        const result = await callGeminiServer({ apiKey, systemPrompt, userPrompt });

        const historyItem = {
            id: crypto.randomUUID(),
            mode: req.body?.mode || 'recap_translate',
            metaLabel,
            outputLang,
            input: inputText,
            output: result,
            createdAt: new Date().toISOString()
        };

        dbState.history.unshift(historyItem);
        if (dbState.history.length > MAX_HISTORY_ITEMS) {
            dbState.history = dbState.history.slice(0, MAX_HISTORY_ITEMS);
        }
        await persistDatabase();

        res.json({ result, metaLabel, outputLang, historyItem });
    } catch (err) {
        sendAiError(res, err);
    }
});

app.post('/api/ai/scan-risk', aiRateLimiter, async (req, res) => {
    try {
        const scriptText = String(req.body?.scriptText || '').trim();
        if (!scriptText) {
            return res.status(400).json({
                error: 'VALIDATION_ERROR',
                message: 'စစ်ဆေးလိုသော Script စာသားကို အရင်ထည့်သွင်းပါ။'
            });
        }

        const apiKey = resolveApiKey(req);
        const systemPrompt = `You are a YouTube Copyright, Fair Use (17 U.S.C. § 107), Content ID, and Advertiser-Friendly Guidelines (Monetization / Yellow Dollar) expert.
Analyze the user's video script and respond ONLY with a valid JSON object matching this exact schema (write all human-readable notes and summaries in natural Burmese):
{
  "safetyScore": number (0 to 100),
  "fairUseScore": number (0 to 100, measuring transformative commentary vs plain plot summary),
  "summary": "1-2 sentence overall assessment in Burmese",
  "fairUseNotes": "Brief Burmese feedback on how transformative the script is and how to improve Fair Use",
  "contentIdRisks": ["Burmese bullet note 1", "Burmese bullet note 2", "Burmese bullet note 3"],
  "yellowDollarTriggers": [
    { "word": "exact risky phrase from script", "replacement": "safe advertiser-friendly replacement", "reason": "short Burmese reason" }
  ]
}`;

        const rawJson = await callGeminiServer({
            apiKey,
            systemPrompt,
            userPrompt: `Analyze this YouTube script:\n\n${scriptText}`,
            responseMimeType: 'application/json'
        });

        await persistDatabase();

        const cleaned = rawJson.replace(/^```json\s*/i, '').replace(/```$/i, '').trim();
        const report = JSON.parse(cleaned);
        res.json({ report });
    } catch (err) {
        sendAiError(res, err);
    }
});

app.post('/api/ai/rewrite-safe', aiRateLimiter, async (req, res) => {
    try {
        const scriptText = String(req.body?.scriptText || '').trim();
        if (!scriptText) {
            return res.status(400).json({
                error: 'VALIDATION_ERROR',
                message: 'ပြင်ဆင်လိုသော Script စာသားကို အရင်ထည့်သွင်းပါ။'
            });
        }

        const apiKey = resolveApiKey(req);
        const systemPrompt = `You are an expert YouTube Movie Recap & Fair Use script doctor.
Rewrite the user's script in the same language (primarily natural Burmese if the input is Burmese) so it is highly YouTube Copyright-Safe and Advertiser-Friendly:
1. Add an engaging Intro Hook, personal transformative commentary/critique, and a thoughtful Outro takeaway.
2. Replace ALL Yellow Dollar / demonetization trigger words (graphic violence, suicide, gore, profanity, etc.) with safe, advertiser-friendly phrasing.
3. Add helpful inline video editing cues in square brackets like [Cut 3-5s], [Zoom 110% / Mirror], [Mute Original Audio], [Add Reaction / B-Roll].
Output ONLY the improved script cleanly formatted in Markdown.`;

        const result = await callGeminiServer({
            apiKey,
            systemPrompt,
            userPrompt: `Rewrite this script to be Copyright-Safe and Monetization-Safe:\n\n${scriptText}`
        });

        await persistDatabase();
        res.json({ result });
    } catch (err) {
        sendAiError(res, err);
    }
});

app.post('/api/ai/metadata', aiRateLimiter, async (req, res) => {
    try {
        const title = String(req.body?.title || '').trim();
        if (!title) {
            return res.status(400).json({
                error: 'VALIDATION_ERROR',
                message: 'ဗီဒီယို သို့မဟုတ် ဇာတ်ကား ခေါင်းစဉ်ကို အရင်ထည့်သွင်းပါ။'
            });
        }

        const channel = String(req.body?.channel || '').trim() || 'Our Channel';
        const owner = String(req.body?.owner || '').trim() || 'Respective Copyright Owners';
        const apiKey = resolveApiKey(req);

        const systemPrompt = `You are a YouTube SEO & Copyright-Safe metadata specialist for Myanmar creators.
Generate a clean, ready-to-paste YouTube Description block that includes:
1. A catchy, advertiser-friendly Burmese + English title suggestion (avoiding Yellow Dollar trigger words).
2. A short engaging Burmese description emphasizing commentary/review.
3. Official Section 107 Fair Use Disclaimer in both English and Burmese crediting the original owner.
4. 6–8 safe hashtags.
Output plain text ready to paste directly into YouTube Studio.`;

        const result = await callGeminiServer({
            apiKey,
            systemPrompt,
            userPrompt: `Video/Movie Title: ${title}\nChannel Name: ${channel}\nOriginal Owner/Studio: ${owner}`
        });

        await persistDatabase();
        res.json({ result });
    } catch (err) {
        sendAiError(res, err);
    }
});

app.get('/api/history', (req, res) => {
    const q = String(req.query.q || '').trim().toLowerCase();
    const items = q
        ? dbState.history.filter(
            (item) =>
                (item.output || '').toLowerCase().includes(q) ||
                (item.input || '').toLowerCase().includes(q) ||
                (item.metaLabel || '').toLowerCase().includes(q)
        )
        : dbState.history;
    res.json({ items });
});

app.delete('/api/history/:id', async (req, res) => {
    const id = String(req.params.id || '');
    const before = dbState.history.length;
    dbState.history = dbState.history.filter((item) => item.id !== id);
    if (dbState.history.length !== before) {
        await persistDatabase();
    }
    res.json({ deleted: true, id });
});

app.delete('/api/history', async (req, res) => {
    dbState.history = [];
    await persistDatabase();
    res.json({ cleared: true });
});

app.get('/api/checklist', (req, res) => {
    res.json({ checklist: dbState.checklist });
});

app.put('/api/checklist', async (req, res) => {
    const incoming = req.body?.checklist;
    if (!incoming || typeof incoming !== 'object' || Array.isArray(incoming)) {
        return res.status(400).json({ error: 'VALIDATION_ERROR', message: 'Invalid checklist payload' });
    }
    const sanitized = {};
    for (const [k, v] of Object.entries(incoming)) {
        sanitized[String(k)] = Boolean(v);
    }
    dbState.checklist = sanitized;
    await persistDatabase();
    res.json({ checklist: dbState.checklist });
});

// =============================================================================
// 7. SERVE FRONTEND & FALLBACK ERROR HANDLER
// =============================================================================
app.get('/', (req, res) => {
    res.sendFile(FRONTEND_FILE);
});

app.use('/api', (req, res) => {
    res.status(404).json({ error: 'NOT_FOUND', message: 'API endpoint not found' });
});

app.use((err, req, res, next) => {
    console.error('Unhandled Server Error:', err);
    res.status(500).json({
        error: 'INTERNAL_ERROR',
        message: 'Server တွင် မမျှော်လင့်သော Error တစ်ခု ဖြစ်ပေါ်ခဲ့ပါသည်။'
    });
});

// =============================================================================
// 8. START SERVER & GRACEFUL SHUTDOWN
// =============================================================================
const server = app.listen(PORT, HOST, () => {
    console.log(`========================================================`);
    console.log(` RecapAI • မြန်မာ Fullstack Server is running!`);
    console.log(` URL:        http://${HOST}:${PORT}`);
    console.log(` Model:      ${GEMINI_MODEL}`);
    console.log(` Server Key: ${SERVER_GEMINI_API_KEY ? 'Configured (.env)' : 'Not set (Browser API Key fallback active)'}`);
    console.log(` Database:   ${DB_FILE}`);
    console.log(`========================================================`);
});

function shutdown(signal) {
    console.log(`\nReceived ${signal}. Shutting down gracefully...`);
    server.close(() => {
        writeQueue.finally(() => process.exit(0));
    });
}

process.on('SIGINT', () => shutdown('SIGINT'));
process.on('SIGTERM', () => shutdown('SIGTERM'));