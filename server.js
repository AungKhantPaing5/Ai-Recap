'use strict';

require('dotenv').config();

const express = require('express');
const multer = require('multer');
const fs = require('fs');
const fsp = require('fs/promises');
const path = require('path');
const crypto = require('crypto');
const { execFile, spawn } = require('child_process');
const { promisify } = require('util');

const execFileAsync = promisify(execFile);

const PORT = Number(process.env.PORT) || 1000;
const HOST = process.env.HOST || '0.0.0.0';
const SERVER_GEMINI_API_KEY = (process.env.GEMINI_API_KEY || '').trim();
const GEMINI_MODEL = (process.env.GEMINI_MODEL || 'gemini-3.5-flash-lite').trim();
const FALLBACK_MODELS = [...new Set([
    GEMINI_MODEL,
    'gemini-3.8-flash',
    'gemini-3.6-flash',
    'gemini-3.5-flash-lite',
    'gemini-3.1-flash-lite'
])];

const DATA_DIR = path.resolve(process.env.DATA_DIR || path.join(__dirname, 'data'));
const UPLOADS_DIR = path.join(DATA_DIR, 'uploads');
const OUTPUTS_DIR = path.join(DATA_DIR, 'outputs');
const DB_FILE = path.join(DATA_DIR, 'database.json');
const FRONTEND_FILE = path.join(__dirname, 'ai_recap_translate.html');
const TTS_SCRIPT = path.join(__dirname, 'tts_engine.py');
const WHISPER_SCRIPT = path.join(__dirname, 'whisper_align.py');
const MAX_HISTORY_ITEMS = 100;
const MAX_VIDEO_JOBS = 25;
const MAX_UPLOAD_GB = null; // Unlimited
const MAX_UPLOAD_BYTES = MAX_UPLOAD_GB * 1024 * 1024 * 1024;

fs.mkdirSync(UPLOADS_DIR, { recursive: true });
fs.mkdirSync(OUTPUTS_DIR, { recursive: true });

const app = express();
app.disable('x-powered-by');
app.set('trust proxy', 1);

app.use((req, res, next) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('X-Frame-Options', 'SAMEORIGIN');
    res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
    next();
});

app.use(express.json({ limit: '15mb' }));

app.use((req, res, next) => {
    if (req.path.startsWith('/api/')) {
        const start = Date.now();
        res.on('finish', () => {
            console.log(`[${new Date().toISOString()}] ${req.method} ${req.originalUrl} -> ${res.statusCode} (${Date.now() - start}ms)`);
        });
    }
    next();
});

const videoStorage = multer.diskStorage({
    destination: (req, file, cb) => cb(null, UPLOADS_DIR),
    filename: (req, file, cb) => {
        const id = crypto.randomUUID();
        const ext = (path.extname(file.originalname || '.mp4') || '.mp4').toLowerCase().replace(/[^a-z0-9.]/g, '');
        cb(null, `${id}${ext || '.mp4'}`);
    }
});

const uploadVideo = multer({
    storage: videoStorage,
    limits: {}, // Unlimited upload size
    fileFilter: (req, file, cb) => {
        const allowed = /\.(mp4|mov|mkv|webm|avi|m4v|ts|flv)$/i;
        if (file.mimetype.startsWith('video/') || allowed.test(file.originalname || '')) {
            cb(null, true);
        } else {
            cb(new Error('ဗီဒီယိုဖိုင် (.mp4, .mov, .mkv, .webm) များသာ တင်နိုင်ပါသည်။'));
        }
    }
});

function runFfmpeg(args, onProgress = null, totalDurationSec = 0) {
    return new Promise((resolve, reject) => {
        const logArgs = onProgress ? ['-nostdin', '-hide_banner', '-loglevel', 'error', '-stats'] : ['-nostdin', '-hide_banner', '-loglevel', 'error'];
        const fullArgs = [...logArgs, ...args];
        const proc = spawn('ffmpeg', fullArgs, { stdio: ['ignore', 'ignore', 'pipe'] });
        let stderrTail = '';
        let lastPct = -1;
        proc.stderr.on('data', (chunk) => {
            const txt = chunk.toString('utf8');
            stderrTail = (stderrTail + txt).slice(-4000);
            if (onProgress && totalDurationSec > 0) {
                const matches = txt.match(/time=(\d+):(\d+):(\d+(?:\.\d+)?)/g);
                if (matches && matches.length) {
                    const last = matches[matches.length - 1];
                    const m = last.match(/time=(\d+):(\d+):(\d+(?:\.\d+)?)/);
                    if (m) {
                        const sec = Number(m[1]) * 3600 + Number(m[2]) * 60 + Number(m[3]);
                        const pct = Math.max(0, Math.min(99, Math.round((sec / totalDurationSec) * 100)));
                        if (pct >= lastPct + 3) {
                            lastPct = pct;
                            onProgress(pct);
                        }
                    }
                }
            }
        });
        proc.on('error', reject);
        proc.on('close', (code) => {
            if (code === 0) resolve();
            else reject(new Error(`FFmpeg failed (code ${code}): ${stderrTail.trim() || 'Unknown error'}`));
        });
    });
}

const rateLimitStore = new Map();
function aiRateLimiter(req, res, next) {
    const ip = req.ip || req.socket.remoteAddress || 'unknown';
    const now = Date.now();
    const record = rateLimitStore.get(ip) || { count: 0, resetAt: now + 60000 };
    if (now > record.resetAt) {
        record.count = 0;
        record.resetAt = now + 60000;
    }
    record.count += 1;
    rateLimitStore.set(ip, record);
    if (record.count > 45) {
        return res.status(429).json({
            error: 'RATE_LIMITED',
            message: 'တောင်းဆိုမှု အကြိမ်ရေ များနေပါသည်။ ၁ မိနစ်ခန့် စောင့်ဆိုင်းပြီး ထပ်မံကြိုးစားပါ။'
        });
    }
    next();
}

const DEFAULT_DB = {
    history: [],
    checklist: {},
    videoJobs: [],
    stats: { totalAiRequests: 0, totalVideosRendered: 0 }
};

let dbState = structuredClone(DEFAULT_DB);
let writeQueue = Promise.resolve();
const activeJobs = new Map();

function initDatabaseSync() {
    fs.mkdirSync(DATA_DIR, { recursive: true });
    if (!fs.existsSync(DB_FILE)) {
        fs.writeFileSync(DB_FILE, JSON.stringify(DEFAULT_DB, null, 2), 'utf8');
        dbState = structuredClone(DEFAULT_DB);
        return;
    }
    try {
        const parsed = JSON.parse(fs.readFileSync(DB_FILE, 'utf8'));
        dbState = {
            history: Array.isArray(parsed.history) ? parsed.history : [],
            checklist: parsed.checklist && typeof parsed.checklist === 'object' ? parsed.checklist : {},
            videoJobs: Array.isArray(parsed.videoJobs) ? parsed.videoJobs : [],
            stats: {
                totalAiRequests: Number(parsed?.stats?.totalAiRequests) || 0,
                totalVideosRendered: Number(parsed?.stats?.totalVideosRendered) || 0
            }
        };
        for (const job of dbState.videoJobs) {
            if (job.status === 'processing') {
                job.status = 'failed';
                job.error = 'Server restarted during processing';
            }
            activeJobs.set(job.id, job);
        }
    } catch (err) {
        console.error('Database read error, reinitializing:', err.message);
        dbState = structuredClone(DEFAULT_DB);
        fs.writeFileSync(DB_FILE, JSON.stringify(DEFAULT_DB, null, 2), 'utf8');
    }
}

function persistDatabase() {
    dbState.videoJobs = Array.from(activeJobs.values())
        .sort((a, b) => new Date(b.createdAt) - new Date(a.createdAt))
        .slice(0, MAX_VIDEO_JOBS);
    const snapshot = JSON.stringify(dbState, null, 2);
    writeQueue = writeQueue
        .then(async () => {
            const tempFile = `${DB_FILE}.tmp`;
            await fsp.writeFile(tempFile, snapshot, 'utf8');
            await fsp.rename(tempFile, DB_FILE);
        })
        .catch((err) => console.error('Failed to persist DB:', err));
    return writeQueue;
}

initDatabaseSync();

function stripJsonFence(rawText) {
    const startFence = new RegExp('^' + '`'.repeat(3) + 'json\\s*', 'i');
    const endFence = new RegExp('`'.repeat(3) + '$', 'i');
    return String(rawText || '').replace(startFence, '').replace(endFence, '').trim();
}

function resolveApiKey(req) {
    const headerKey = String(req.headers['x-api-key'] || '').trim();
    return headerKey || SERVER_GEMINI_API_KEY;
}

const modelCooldowns = new Map();

async function callGeminiServer({ apiKey, systemPrompt, userPrompt, filePart = null, responseMimeType = null }) {
    if (!apiKey) {
        const err = new Error('Missing Gemini API Key');
        err.code = 'AUTH_ERROR';
        err.status = 401;
        throw err;
    }

    const parts = [];
    if (filePart) parts.push(filePart);
    parts.push({ text: userPrompt });

    const payload = {
        contents: [{ role: 'user', parts }],
        generationConfig: {
            temperature: responseMimeType === 'application/json' ? 0.15 : 0.65
        }
    };
    if (systemPrompt) payload.systemInstruction = { parts: [{ text: systemPrompt }] };
    if (responseMimeType) payload.generationConfig.responseMimeType = responseMimeType;

    // Smart Circuit-Breaker: try healthy models FIRST so batches never waste 14s on a 503 model
    const now = Date.now();
    const healthyModels = FALLBACK_MODELS.filter((m) => (modelCooldowns.get(m) || 0) <= now);
    const cooledModels = FALLBACK_MODELS.filter((m) => (modelCooldowns.get(m) || 0) > now);
    const orderedModels = [...healthyModels, ...cooledModels];

    let lastError = null;

    for (let idx = 0; idx < orderedModels.length; idx++) {
        const modelName = orderedModels[idx];
        const endpoint = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(modelName)}:generateContent?key=${encodeURIComponent(apiKey)}`;

        try {
            const response = await fetch(endpoint, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
                signal: AbortSignal.timeout(45000)
            });

            if (!response.ok) {
                let errDetail = '';
                try {
                    const errJson = await response.json();
                    errDetail = errJson?.error?.message || '';
                } catch (_) {}

                const isAuth = response.status === 401 || response.status === 403;
                const isOverloaded = response.status === 404 || response.status === 429 || response.status >= 500 || /no longer available|high demand|overloaded/i.test(errDetail);

                if (isOverloaded) {
                    modelCooldowns.set(modelName, Date.now() + 180000); // 3-min cooldown
                    if (idx < orderedModels.length - 1) {
                        console.warn(`Model ${modelName} busy (${response.status}), cooling 3m -> trying ${orderedModels[idx + 1]}`);
                        await new Promise((r) => setTimeout(r, 350));
                        continue;
                    }
                }

                const err = new Error(errDetail || `Gemini API returned HTTP ${response.status}`);
                err.code = isAuth ? 'AUTH_ERROR' : 'UPSTREAM_ERROR';
                err.status = isAuth ? 401 : 502;
                throw err;
            }

            const data = await response.json();
            const text = data?.candidates?.[0]?.content?.parts
                ?.map((p) => p.text || '')
                .join('')
                .trim();

            if (!text) {
                if (idx < orderedModels.length - 1) continue;
                const err = new Error('AI returned an empty response');
                err.code = 'EMPTY_RESPONSE';
                err.status = 502;
                throw err;
            }

            modelCooldowns.delete(modelName);
            dbState.stats.totalAiRequests += 1;
            return text;
        } catch (err) {
            lastError = err;
            if (err.code === 'AUTH_ERROR') break;
            if (err.name === 'TimeoutError') {
                modelCooldowns.set(modelName, Date.now() + 120000);
            }
            if (idx < orderedModels.length - 1) {
                await new Promise((r) => setTimeout(r, 350));
                continue;
            }
            break;
        }
    }
    throw lastError || new Error('Gemini API request failed');
}

async function uploadMediaToGeminiFiles(filePath, mimeType, apiKey) {
    const stat = await fsp.stat(filePath);
    const startRes = await fetch(
        `https://generativelanguage.googleapis.com/upload/v1beta/files?key=${encodeURIComponent(apiKey)}`,
        {
            method: 'POST',
            headers: {
                'X-Goog-Upload-Protocol': 'resumable',
                'X-Goog-Upload-Command': 'start',
                'X-Goog-Upload-Header-Content-Length': String(stat.size),
                'X-Goog-Upload-Header-Content-Type': mimeType,
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ file: { display_name: path.basename(filePath) } })
        }
    );

    if (!startRes.ok) {
        const msg = await startRes.text().catch(() => '');
        const err = new Error(`Gemini File Upload init failed (${startRes.status}): ${msg}`);
        if (startRes.status === 400 || startRes.status === 401 || startRes.status === 403) err.code = 'AUTH_ERROR';
        throw err;
    }

    const uploadUrl = startRes.headers.get('x-goog-upload-url');
    if (!uploadUrl) throw new Error('Missing Gemini upload URL header');

    const fileBytes = await fsp.readFile(filePath);
    const uploadRes = await fetch(uploadUrl, {
        method: 'POST',
        headers: {
            'Content-Length': String(fileBytes.length),
            'X-Goog-Upload-Offset': '0',
            'X-Goog-Upload-Command': 'upload, finalize'
        },
        body: fileBytes
    });

    if (!uploadRes.ok) {
        const msg = await uploadRes.text().catch(() => '');
        throw new Error(`Gemini File Upload failed (${uploadRes.status}): ${msg}`);
    }

    const uploaded = await uploadRes.json();
    let fileMeta = uploaded.file || uploaded;

    for (let i = 0; i < 60; i++) {
        if (fileMeta.state === 'ACTIVE') return fileMeta;
        if (fileMeta.state === 'FAILED') throw new Error('Gemini failed to process uploaded media file');
        await new Promise((r) => setTimeout(r, 1500));
        const pollRes = await fetch(
            `https://generativelanguage.googleapis.com/v1beta/${fileMeta.name}?key=${encodeURIComponent(apiKey)}`
        );
        if (pollRes.ok) fileMeta = await pollRes.json();
    }
    throw new Error('Gemini media processing timed out');
}

async function deleteGeminiFileQuietly(fileName, apiKey) {
    if (!fileName || !apiKey) return;
    try {
        await fetch(
            `https://generativelanguage.googleapis.com/v1beta/${fileName}?key=${encodeURIComponent(apiKey)}`,
            { method: 'DELETE' }
        );
    } catch (_) {}
}

async function probeVideoInfo(videoPath) {
    const { stdout } = await execFileAsync('ffprobe', [
        '-v', 'error',
        '-show_entries', 'format=duration:stream=codec_type,width,height',
        '-of', 'json',
        videoPath
    ]);
    const parsed = JSON.parse(stdout || '{}');
    const streams = Array.isArray(parsed.streams) ? parsed.streams : [];
    const videoStream = streams.find((s) => s.codec_type === 'video') || {};
    const hasAudio = streams.some((s) => s.codec_type === 'audio');
    return {
        duration: Number(parsed?.format?.duration) || 10,
        width: Number(videoStream.width) || 1280,
        height: Number(videoStream.height) || 720,
        hasAudio
    };
}

function parseTimestampSec(val, fallback = 0) {
    if (typeof val === 'number' && Number.isFinite(val)) return Math.max(0, val);
    if (typeof val === 'string') {
        const s = val.trim().replace(',', '.');
        if (/^\d+(\.\d+)?$/.test(s)) return Math.max(0, Number(s));
        const parts = s.split(':').map(Number);
        if (parts.every(Number.isFinite)) {
            if (parts.length === 2) return parts[0] * 60 + parts[1];
            if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
        }
    }
    return fallback;
}

function fmtShortClock(sec) {
    const s = Math.max(0, Number(sec) || 0);
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const rem = (s % 60).toFixed(1).padStart(4, '0');
    if (h > 0) return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${rem}`;
    return `${String(m).padStart(2, '0')}:${rem}`;
}

function formatCuesForEditor(cues) {
    return cues
        .map((c) => `[${fmtShortClock(c.start)} - ${fmtShortClock(c.end)}] ${c.text}`)
        .join('\n');
}

function parseEditedSubtitleScript(text) {
    const lines = String(text || '').split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    const cues = [];
    const lineRe = /^\[([0-9:.]+)\s*[-–>to]+\s*([0-9:.]+)\]\s*(.+)$/i;

    for (const line of lines) {
        const m = line.match(lineRe);
        if (m) {
            const start = parseTimestampSec(m[1], 0);
            const end = Math.max(start + 0.5, parseTimestampSec(m[2], start + 3));
            const txt = m[3].trim();
            if (txt) cues.push({ start, end, text: txt });
        }
    }
    return cues;
}

function splitScriptIntoSegments(text) {
    const cleaned = String(text || '')
        .replace(/\[[^\]]+\]/g, '')
        .replace(/[*#`]/g, '')
        .trim();
    if (!cleaned) return [];

    const rawParts = cleaned
        .split(/(?:\r?\n+|(?<=[။.!?])\s*)/)
        .map((s) => s.trim())
        .filter(Boolean);

    const segments = [];
    for (const part of rawParts) {
        if (part.length <= 95) {
            segments.push({ text: part, start: null, end: null });
        } else {
            const subParts = part.split(/(?<=[၊,;])\s*/).filter(Boolean);
            let buf = '';
            for (const sp of subParts) {
                if (buf && (buf.length + sp.length) > 85) {
                    segments.push({ text: buf.trim(), start: null, end: null });
                    buf = sp;
                } else {
                    buf = buf ? `${buf} ${sp}` : sp;
                }
            }
            if (buf.trim()) segments.push({ text: buf.trim(), start: null, end: null });
        }
    }
    return segments;
}

function runWhisperAlign({ wavPath, outJsonPath, modelSize, sourceLang, onProgress }) {
    return new Promise((resolve, reject) => {
        const args = [WHISPER_SCRIPT, wavPath, outJsonPath, modelSize || 'base', sourceLang || 'auto'];
        const proc = spawn('python3', args, { stdio: ['ignore', 'pipe', 'pipe'] });
        let stderrTail = '';
        let stdoutBuf = '';

        proc.stdout.on('data', (chunk) => {
            stdoutBuf += chunk.toString('utf8');
            const lines = stdoutBuf.split(/\r?\n/);
            stdoutBuf = lines.pop() || '';
            for (const line of lines) {
                const m = line.match(/^PROGRESS\s+(\d+)/);
                if (m && onProgress) onProgress(Number(m[1]));
            }
        });
        proc.stderr.on('data', (chunk) => {
            stderrTail = (stderrTail + chunk.toString('utf8')).slice(-3000);
        });
        proc.on('error', reject);
        proc.on('close', (code) => {
            if (code === 0) resolve();
            else reject(new Error(`Whisper failed (code ${code}): ${stderrTail.trim() || 'Unknown error'}`));
        });
    });
}

function sanitizeSubtitleLine(text) {
    return String(text || '')
        .replace(/[\uFFFD\u2600-\u27BF]|[\uD800-\uDBFF][\uDC00-\uDFFF]/g, '')
        .replace(/\s+/g, ' ')
        .trim();
}

function isValidTranslatedSubtitle(translated, src, targetLang) {
    const clean = sanitizeSubtitleLine(translated);
    if (!clean) return false;
    if (targetLang !== 'Burmese') return true;

    const FORBIDDEN_SCRIPTS_RE = /[\u0900-\u0DFF\u0E00-\u0EFF\u1780-\u17FF\u0400-\u04FF\u0600-\u06FF\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF\u00C0-\u024F\u1E00-\u1EFF]/;
    if (FORBIDDEN_SCRIPTS_RE.test(clean)) return false;

    const myanmarChars = (clean.match(/[\u1000-\u109F]/g) || []).length;
    const latinChars = (clean.match(/[a-zA-Z]/g) || []).length;
    const srcHasWords = /[a-zA-Z]{2,}/.test(String(src || ''));

    if (srcHasWords && myanmarChars === 0) return false;
    if (latinChars >= 6 && latinChars > myanmarChars * 0.8) return false;

    return true;
}

async function analyzeMovieAudioForSubtitles({ sourcePath, origDuration, options, apiKey, workDir, updateJob }) {
    const targetLang = options.targetLang || 'Burmese';
    const whisperModel = options.whisperModel || 'base';
    const sourceLang = options.sourceLang || 'auto';

    await updateJob({
        progress: 10,
        stepLabel: 'ရုပ်ရှင်အသံကို ကြည်လင်အောင် အမြန်ထုတ်ယူနေသည်...'
    });

    const wavPath = path.join(workDir, 'movie_16k.wav');
    const whisperJsonPath = path.join(workDir, 'whisper_cues.json');

    await runFfmpeg([
        '-y',
        '-i', sourcePath,
        '-vn',
        '-af', 'highpass=f=80,lowpass=f=7800,dynaudnorm=f=150:g=15',
        '-ac', '1',
        '-ar', '16000',
        '-c:a', 'pcm_s16le',
        wavPath
    ]);

    await updateJob({
        progress: 14,
        stepLabel: `⚡ Turbo Whisper AI (${whisperModel}) ဖြင့် စကားပြောအားလုံး ဖမ်းယူနေသည်...`
    });

    let lastPctUpdate = 0;
    try {
        await runWhisperAlign({
            wavPath,
            outJsonPath: whisperJsonPath,
            modelSize: whisperModel,
            sourceLang,
            onProgress: (pct) => {
                if (pct >= lastPctUpdate + 5) {
                    lastPctUpdate = pct;
                    const overall = 14 + Math.round(pct * 0.34);
                    updateJob({
                        progress: overall,
                        stepLabel: `⚡ Turbo Whisper AI ဖြင့် စကားပြောအားလုံး ဖမ်းယူနေသည် (${pct}%)...`
                    }).catch(() => {});
                }
            }
        });
    } finally {
        fsp.unlink(wavPath).catch(() => {});
    }

    const whisperData = JSON.parse(await fsp.readFile(whisperJsonPath, 'utf8'));
    const rawCues = Array.isArray(whisperData.cues) ? whisperData.cues : [];
    fsp.unlink(whisperJsonPath).catch(() => {});

    if (!rawCues.length) {
        return [];
    }

    const detectedLang = String(whisperData.language || '').toLowerCase();
    if (targetLang === 'English' && detectedLang === 'en') {
        return rawCues.map((c) => ({ start: c.start, end: c.end, text: c.src }));
    }

    const translateBatchOnce = async (itemsToTranslate, contextSrcLines, strictRepairMode = false) => {
        const contextHint = contextSrcLines.length
            ? `Previous English lines for story context ONLY (DO NOT include in output):\n${contextSrcLines.join('\n')}\n\n`
            : '';

        const burmeseRules = targetLang === 'Burmese'
            ? `- OUTPUT LANGUAGE MUST BE 100% PURE BURMESE (MYANMAR UNICODE SCRIPT ONLY: မြန်မာဘာသာ, U+1000–U+109F).
- ABSOLUTELY FORBIDDEN: NEVER output Malayalam, Bengali, Hindi, Devanagari, Tamil, Thai, Vietnamese, Chinese, emojis, or untranslated English sentences!
- Transliterate names naturally into Burmese script (e.g., Ash -> အက်ရှ်, Pikachu -> ပီကာချူး, Pokemon -> ပိုကီမွန်) so there are NO English words or broken glyphs.`
            : `- Translate cleanly into natural ${targetLang} without emojis or broken symbols.`;

        const repairWarning = strictRepairMode
            ? '\nWARNING: A previous attempt returned missing, untranslated English, or non-Burmese foreign script! Double-check EVERY character is pure valid Burmese Unicode!'
            : '';

        const systemPrompt = `You are a professional cinema/anime subtitle translator translating from ${detectedLang || 'English'} into natural ${targetLang}.
You will receive a JSON array of dialogue lines with exact "id" numbers.
Translate EVERY SINGLE item accurately into concise, natural conversational ${targetLang} movie subtitles.
Output ONLY a valid JSON object matching this exact schema:
{
  "items": [
    { "id": 0, "text": "Natural ${targetLang} subtitle" }
  ]
}
STRICT RULES:
- Return the EXACT same count (${itemsToTranslate.length} items) and preserve EVERY "id" 1-to-1.
- Never skip, drop, merge, or leave any item untranslated.
${burmeseRules}${repairWarning}`;

        const payloadList = itemsToTranslate.map((c) => ({ id: c.id, src: c.src }));
        const rawJson = await callGeminiServer({
            apiKey,
            systemPrompt,
            userPrompt: `${contextHint}Translate ALL ${payloadList.length} lines into pure ${targetLang} JSON:\n${JSON.stringify(payloadList)}`,
            responseMimeType: 'application/json'
        });

        const parsed = JSON.parse(stripJsonFence(rawJson));
        const arr = Array.isArray(parsed.items) ? parsed.items : (Array.isArray(parsed) ? parsed : []);
        const srcById = new Map(itemsToTranslate.map((c) => [c.id, c.src]));
        const validMap = new Map();

        for (const it of arr) {
            const idNum = Number(it?.id);
            if (!Number.isFinite(idNum) || !srcById.has(idNum)) continue;
            const cleanedText = sanitizeSubtitleLine(it?.text || '');
            if (isValidTranslatedSubtitle(cleanedText, srcById.get(idNum), targetLang)) {
                validMap.set(idNum, cleanedText);
            }
        }
        return validMap;
    };

    const translateWithRepair = async (items, contextSrcLines) => {
        const resultMap = new Map();
        let remaining = [...items];

        for (let pass = 0; pass < 3 && remaining.length > 0; pass++) {
            const subChunkSize = pass === 0 ? remaining.length : Math.min(12, remaining.length);
            const nextRemaining = [];

            for (let offset = 0; offset < remaining.length; offset += subChunkSize) {
                const sub = remaining.slice(offset, offset + subChunkSize);
                try {
                    const got = await translateBatchOnce(sub, contextSrcLines, pass > 0);
                    for (const [k, v] of got.entries()) resultMap.set(k, v);
                    for (const c of sub) {
                        if (!resultMap.has(c.id)) nextRemaining.push(c);
                    }
                } catch (err) {
                    if (err.code === 'AUTH_ERROR') throw err;
                    console.warn(`Subtitle batch pass ${pass + 1} retry (${sub.length} lines):`, err.message);
                    nextRemaining.push(...sub);
                    await new Promise((r) => setTimeout(r, 800 * (pass + 1)));
                }
            }
            remaining = nextRemaining;
        }
        return resultMap;
    };

    // 3x Parallel Worker Pool with batchSize = 35 (4x-5x faster!)
    const batchSize = 35;
    const batches = [];
    for (let startIdx = 0; startIdx < rawCues.length; startIdx += batchSize) {
        const contextSrc = rawCues.slice(Math.max(0, startIdx - 2), startIdx).map((x) => x.src);
        batches.push({
            index: batches.length,
            items: rawCues.slice(startIdx, startIdx + batchSize),
            contextSrc
        });
    }

    const totalBatches = batches.length;
    const batchResults = new Array(totalBatches);
    let completedBatches = 0;
    let nextBatchIdx = 0;

    await updateJob({
        progress: 50,
        stepLabel: `⚡ မြန်မာစာတန်း 3x ပြိုင်တူ ဘာသာပြန်နေသည် (0/${totalBatches} အပိုင်း — ${rawCues.length} ကြောင်း)...`
    });

    const CONCURRENCY = Math.min(3, totalBatches);
    const workers = Array.from({ length: CONCURRENCY }, async () => {
        while (true) {
            const current = nextBatchIdx++;
            if (current >= totalBatches) break;
            const b = batches[current];
            const mapById = await translateWithRepair(b.items, b.contextSrc);
            batchResults[current] = b.items.map((c) => ({
                start: c.start,
                end: c.end,
                text: mapById.get(c.id) || sanitizeSubtitleLine(c.src)
            }));
            completedBatches += 1;
            const progressVal = 50 + Math.round((completedBatches / totalBatches) * 24);
            await updateJob({
                progress: progressVal,
                stepLabel: `⚡ မြန်မာစာတန်း 3x ပြိုင်တူ ဘာသာပြန်နေသည် (${completedBatches}/${totalBatches} အပိုင်း — ${rawCues.length} ကြောင်း)...`
            });
        }
    });

    await Promise.all(workers);
    return batchResults.flat();
}

function buildRatioFilter(aspectRatio, preFilter, subSuffix) {
    if (aspectRatio === '9:16') {
        return `[0:v]${preFilter},split=2[bg][fg];[bg]scale=720:1280:force_original_aspect_ratio=increase,crop=720:1280,boxblur=20:5[bg2];[fg]scale=720:1280:force_original_aspect_ratio=decrease[fg2];[bg2][fg2]overlay=(W-w)/2:(H-h)/2,setsar=1${subSuffix}[vout]`;
    }
    if (aspectRatio === '9:16_crop') {
        return `[0:v]${preFilter},scale=720:1280:force_original_aspect_ratio=increase,crop=720:1280,setsar=1${subSuffix}[vout]`;
    }
    if (aspectRatio === '1:1') {
        return `[0:v]${preFilter},split=2[bg][fg];[bg]scale=1080:1080:force_original_aspect_ratio=increase,crop=1080:1080,boxblur=20:5[bg2];[fg]scale=1080:1080:force_original_aspect_ratio=decrease[fg2];[bg2][fg2]overlay=(W-w)/2:(H-h)/2,setsar=1${subSuffix}[vout]`;
    }
    if (aspectRatio === '16:9') {
        return `[0:v]${preFilter},scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2:black,setsar=1${subSuffix}[vout]`;
    }
    return `[0:v]${preFilter},scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1${subSuffix}[vout]`;
}

async function processSubtitleOnlyJob(job, options, info, apiKey, workDir, updateJob) {
    if (!info.hasAudio && !options.customScript) {
        throw new Error('ဤဗီဒီယိုဖိုင်ထဲတွင် အသံ (Audio Track) မပါဝင်ပါ။');
    }

    let cues = [];
    if (options.customScript && options.customScript.trim()) {
        await updateJob({ progress: 45, stepLabel: 'ပြင်ဆင်ထားသော စာတန်းအချိန်များကို ဖတ်နေသည်...' });
        cues = parseEditedSubtitleScript(options.customScript);
        if (!cues.length) {
            throw new Error('စာတန်း Format မမှန်ကန်ပါ ([00:01.2 - 00:04.5] စာသား ပုံစံဖြင့် ရှိရပါမည်)။');
        }
    } else {
        if (!apiKey) {
            throw new Error('AUTH_ERROR:ရုပ်ရှင်စာတန်း ဘာသာပြန်ရန် Gemini API Key ထည့်သွင်းပေးပါ။');
        }
        cues = await analyzeMovieAudioForSubtitles({
            sourcePath: job.sourcePath,
            origDuration: info.duration,
            options,
            apiKey,
            workDir,
            updateJob
        });
    }

    if (!cues.length) {
        throw new Error('ဤဗီဒီယိုထဲတွင် ဘာသာပြန်ရန် စကားပြောသံ (Dialogue) မတွေ့ရှိပါ။');
    }

    const offsetSec = Number(options.subtitleOffsetSec) || 0;
    if (offsetSec !== 0) {
        cues = cues.map((c) => {
            const s = Math.max(0, Number((c.start + offsetSec).toFixed(2)));
            const e = Math.max(s + 0.25, Number((c.end + offsetSec).toFixed(2)));
            return { ...c, start: s, end: e };
        });
    }
    job.sceneSegments = cues;
    job.script = formatCuesForEditor(cues);

    await updateJob({
        progress: 74,
        stepLabel: `မြန်မာစာတန်း (${cues.length} ကြောင်း) ဖိုင် (.srt / .ass) ဖန်တီးနေသည်...`,
        script: job.script
    });

    await fsp.writeFile(path.join(workDir, 'segments.json'), JSON.stringify(cues, null, 2), 'utf8');

    const aspectRatio = options.aspectRatio || 'original';
    await execFileAsync('python3', [
        TTS_SCRIPT,
        workDir,
        '__SUBS_ONLY__',
        '+0%',
        aspectRatio,
        String(info.width),
        String(info.height),
        String(options.subtitleFontScale || 1.35),
        String(options.subtitleColor || 'white')
    ], { maxBuffer: 25 * 1024 * 1024 });

    const subOutputType = options.subOutputType || (options.burnSubtitles ? 'hardsub' : 'srt_only');

    if (subOutputType === 'srt_only') {
        dbState.stats.totalVideosRendered += 1;
        await updateJob({
            status: 'completed',
            isSubtitleOnly: true,
            fastSrtOnly: true,
            softsubMp4: false,
            progress: 100,
            stepLabel: `မြန်မာစာတန်း (${cues.length} ကြောင်း) အမြန်ထုတ်ပြီးပါပြီ! (Soft Subtitle / SRT)`,
            outputDuration: Math.round(info.duration),
            aspectRatio: 'original',
            voice: 'Original Audio',
            outputVideoUrl: `/api/video/files/${job.id}/source`,
            srtUrl: `/api/video/files/${job.id}/subs.srt`,
            vttUrl: `/api/video/files/${job.id}/subs.vtt`,
            audioUrl: null,
            error: null
        });
        return;
    }

    // 5-Second Softsub MP4: embeds Myanmar subtitles directly into MP4 with ZERO video re-encoding!
    if (subOutputType === 'softsub_mp4') {
        await updateJob({
            progress: 86,
            stepLabel: '⚡ Softsub MP4 (Video မချုံ့ဘဲ ၅ စက္ကန့်အတွင်း) စာတန်းထည့်သွင်းနေသည်...'
        });
        const srtPath = path.join(workDir, 'subs.srt');
        const finalVideoPath = path.join(workDir, 'final.mp4');
        await runFfmpeg([
            '-y',
            '-i', job.sourcePath,
            '-i', srtPath,
            '-map', '0:v:0',
            '-map', '0:a:0?',
            '-map', '1:0',
            '-c:v', 'copy',
            '-c:a', 'aac', '-b:a', '128k',
            '-c:s', 'mov_text',
            '-metadata:s:s:0', 'language=mya',
            '-metadata:s:s:0', 'title=Myanmar',
            '-movflags', '+faststart',
            finalVideoPath
        ]);
        dbState.stats.totalVideosRendered += 1;
        await updateJob({
            status: 'completed',
            isSubtitleOnly: true,
            fastSrtOnly: false,
            softsubMp4: true,
            progress: 100,
            stepLabel: `⚡ Softsub MP4 + မြန်မာစာတန်း (${cues.length} ကြောင်း) အမြန်ပြီးပါပြီ!`,
            outputDuration: Math.round(info.duration),
            aspectRatio: 'original',
            voice: 'Original Audio',
            outputVideoUrl: `/api/video/files/${job.id}/final.mp4`,
            srtUrl: `/api/video/files/${job.id}/subs.srt`,
            vttUrl: `/api/video/files/${job.id}/subs.vtt`,
            audioUrl: null,
            error: null
        });
        return;
    }

    await updateJob({
        progress: 78,
        stepLabel: '⚡ Turbo Hardsub MP4 Render ဆွဲနေသည် (0%)...'
    });

    const assPath = path.join(workDir, 'subs.ass');
    const finalVideoPath = path.join(workDir, 'final.mp4');

    let ffArgs;
    if (aspectRatio === 'original' && !options.copyrightSafe && info.width % 2 === 0 && info.height % 2 === 0) {
        // Fastest direct ASS burn without extra scale filter overhead
        ffArgs = [
            '-y',
            '-i', job.sourcePath,
            '-vf', `ass=${assPath}`,
            '-map', '0:v:0',
            '-map', '0:a:0?',
            '-c:v', 'libx264', '-preset', 'ultrafast', '-tune', 'fastdecode', '-crf', '25', '-threads', '0', '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-b:a', '128k',
            '-movflags', '+faststart',
            finalVideoPath
        ];
    } else {
        const preFilter = options.copyrightSafe
            ? 'hflip,scale=trunc(iw*1.04/2)*2:trunc(ih*1.04/2)*2,crop=trunc(iw/1.04/2)*2:trunc(ih/1.04/2)*2'
            : 'setsar=1';
        const filterComplex = buildRatioFilter(aspectRatio, preFilter, `,ass=${assPath}`);
        ffArgs = [
            '-y',
            '-i', job.sourcePath,
            '-filter_complex', filterComplex,
            '-map', '[vout]',
            '-map', '0:a:0?',
            '-c:v', 'libx264', '-preset', 'ultrafast', '-tune', 'fastdecode', '-crf', '25', '-threads', '0', '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-b:a', '128k',
            '-movflags', '+faststart',
            finalVideoPath
        ];
    }

    await runFfmpeg(ffArgs, (renderPct) => {
        const overall = 78 + Math.round(renderPct * 0.21);
        updateJob({
            progress: overall,
            stepLabel: `⚡ Turbo Hardsub MP4 Render ဆွဲနေသည် (${renderPct}%)...`
        }).catch(() => {});
    }, info.duration);
    dbState.stats.totalVideosRendered += 1;

    await updateJob({
        status: 'completed',
        isSubtitleOnly: true,
        fastSrtOnly: false,
        progress: 100,
        stepLabel: `မူရင်းအသံ + မြန်မာစာတန်းထိုး (${cues.length} ကြောင်း) အောင်မြင်စွာ ပြီးပါပြီ!`,
        outputDuration: Math.round(info.duration),
        aspectRatio,
        voice: 'Original Audio',
        outputVideoUrl: `/api/video/files/${job.id}/final.mp4`,
        srtUrl: `/api/video/files/${job.id}/subs.srt`,
        vttUrl: `/api/video/files/${job.id}/subs.vtt`,
        audioUrl: null,
        error: null
    });
}

async function analyzeVideoWithTimestamps({ sourcePath, origDuration, options, apiKey, workDir, updateJob }) {
    const maxAnalyzeDuration = Math.min(origDuration, 7200);
    const chunkLengthSec = 600;
    const totalChunks = Math.max(1, Math.ceil(maxAnalyzeDuration / chunkLengthSec));

    const targetLang = options.targetLang || 'Burmese';
    const recapLength = options.recapLength || 'auto';

    let totalTargetSentences;
    if (recapLength === 'short') {
        totalTargetSentences = 10;
    } else if (recapLength === 'medium') {
        totalTargetSentences = Math.max(18, Math.min(45, Math.round(maxAnalyzeDuration / 15)));
    } else if (recapLength === 'long') {
        totalTargetSentences = Math.max(35, Math.min(110, Math.round(maxAnalyzeDuration / 10)));
    } else {
        if (maxAnalyzeDuration <= 180) totalTargetSentences = Math.max(8, Math.min(16, Math.round(maxAnalyzeDuration / 10)));
        else if (maxAnalyzeDuration <= 900) totalTargetSentences = Math.max(16, Math.min(36, Math.round(maxAnalyzeDuration / 18)));
        else totalTargetSentences = Math.max(30, Math.min(90, Math.round(maxAnalyzeDuration / 25)));
    }

    const sentencesPerChunk = Math.max(5, Math.round(totalTargetSentences / totalChunks));

    const styleDescMap = {
        movie_recap: 'Write an engaging, suspenseful YouTube Movie/Story Recap narration with natural personal commentary (Fair Use transformative style).',
        short_viral: 'Write a fast-paced, high-retention TikTok / YouTube Shorts viral recap with a gripping hook.',
        informative: 'Summarize the key visual events and spoken points clearly and naturally.',
        translate_dub: 'Listen closely to the dialogue/speech and translate/adapt it chronologically as a smooth narration.'
    };

    const safeNote = options.copyrightSafe
        ? 'Avoid YouTube Yellow Dollar / demonetization trigger words (graphic violence, gore, suicide, profanity) and use advertiser-friendly phrasing.'
        : '';

    const allSegments = [];
    let finalTitle = options.title || '';
    let prevContext = '';

    for (let c = 0; c < totalChunks; c++) {
        const chunkStart = c * chunkLengthSec;
        const chunkDur = Math.min(chunkLengthSec, maxAnalyzeDuration - chunkStart);
        if (chunkDur < 2) break;

        const progressBase = 15 + Math.round((c / totalChunks) * 35);
        await updateJob({
            progress: progressBase,
            stepLabel: totalChunks > 1
                ? `ဗီဒီယို အပိုင်း (${c + 1}/${totalChunks}) ကို AI ကြည့်ရှုခွဲခြမ်းနေသည်...`
                : 'AI ဖတ်ရှုနိုင်ရန် ဗီဒီယိုကို ချုံ့ပြင်ဆင်နေသည်...'
        });

        const proxyPath = path.join(workDir, `ai_proxy_${c}.mp4`);
        const proxyFps = chunkDur > 300 ? '0.5' : '1';
        await runFfmpeg([
            '-y',
            '-ss', chunkStart.toFixed(2),
            '-i', sourcePath,
            '-t', chunkDur.toFixed(2),
            '-vf', `scale=-2:240,fps=${proxyFps}`,
            '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '35',
            '-c:a', 'aac', '-b:a', '32k', '-ac', '1',
            proxyPath
        ]);

        let uploadedFile = null;
        try {
            await updateJob({
                progress: progressBase + Math.round(15 / totalChunks),
                stepLabel: totalChunks > 1
                    ? `Gemini AI မှ အပိုင်း (${c + 1}/${totalChunks}) အတွက် ဇာတ်ဝင်ခန်းအလိုက် Script ရေးနေသည်...`
                    : 'Gemini AI မှ ဇာတ်ဝင်ခန်းအလိုက် Script နှင့် Timestamp ဖန်တီးနေသည်...'
            });

            uploadedFile = await uploadMediaToGeminiFiles(proxyPath, 'video/mp4', apiKey);

            const continuityHint = prevContext
                ? `Previous part ended with: "${prevContext}". Continue the story smoothly without repeating an intro.`
                : (c === 0 ? 'Start with a natural engaging hook.' : '');
            const endingHint = (c === totalChunks - 1)
                ? 'End with a satisfying closing line.'
                : 'Do not conclude the whole movie yet because more parts follow.';

            const systemPrompt = `You are a professional Myanmar video recap scriptwriter and video editor.
Watch and listen to this ${Math.round(chunkDur)}-second video clip carefully.
Output ONLY a valid JSON object matching this exact schema:
{
  "title": "Catchy short title in ${targetLang}",
  "segments": [
    { "start": 0, "end": 12, "text": "Short natural spoken sentence describing what happens in 0s-12s" }
  ]
}
CRITICAL SYNC RULES:
- Generate approximately ${sentencesPerChunk} segments covering the ENTIRE clip chronologically from 0s to ${Math.round(chunkDur)}s.
- "start" and "end" MUST be accurate numbers in SECONDS within [0, ${Math.round(chunkDur)}] pointing to the EXACT visual scene that "text" is talking about!
- Keep "start" strictly increasing in chronological order.
- Each "text" MUST be 1 crisp, natural spoken sentence (15–30 words) in ${targetLang}.
- ${styleDescMap[options.style] || styleDescMap.movie_recap}
- ${safeNote}
- ${continuityHint} ${endingHint}
- If ${targetLang} is Burmese, write smooth modern spoken Myanmar Unicode. Do NOT include [brackets] or markdown symbols.`;

            const rawJson = await callGeminiServer({
                apiKey,
                systemPrompt,
                userPrompt: `Analyze this ${Math.round(chunkDur)}s video clip and output the scene-synced ${targetLang} JSON now.`,
                filePart: { fileData: { mimeType: 'video/mp4', fileUri: uploadedFile.uri } },
                responseMimeType: 'application/json'
            });

            const parsed = JSON.parse(stripJsonFence(rawJson));
            if (!finalTitle && parsed.title) finalTitle = String(parsed.title).trim();

            const rawSegs = Array.isArray(parsed.segments) ? parsed.segments : [];
            const chunkSegs = [];
            for (let i = 0; i < rawSegs.length; i++) {
                const item = rawSegs[i];
                const txt = typeof item === 'string' ? item.trim() : String(item?.text || '').trim();
                if (!txt) continue;

                const defaultStart = (chunkDur * i) / Math.max(1, rawSegs.length);
                const defaultEnd = (chunkDur * (i + 1)) / Math.max(1, rawSegs.length);
                let s = parseTimestampSec(item?.start, defaultStart);
                let e = parseTimestampSec(item?.end, defaultEnd);

                s = Math.max(0, Math.min(chunkDur - 0.5, s));
                e = Math.max(s + 1.0, Math.min(chunkDur, e));

                chunkSegs.push({
                    text: txt,
                    start: Number((chunkStart + s).toFixed(2)),
                    end: Number((chunkStart + e).toFixed(2))
                });
            }

            if (chunkSegs.length) {
                allSegments.push(...chunkSegs);
                prevContext = chunkSegs.slice(-2).map((x) => x.text).join(' ');
            }
        } finally {
            fsp.unlink(proxyPath).catch(() => {});
            if (uploadedFile?.name) {
                await deleteGeminiFileQuietly(uploadedFile.name, apiKey);
            }
        }
    }

    return { title: finalTitle, segments: allSegments };
}

async function buildSceneSyncedVisualTrack({ sourcePath, origDuration, timeline, durationMode, workDir }) {
    const visualPath = path.join(workDir, 'visual_synced.mp4');
    const clipPaths = [];
    const totalSegs = timeline.length;
    const baseScale = 'fps=30,scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1';
    let fallbackCursor = 0;

    for (let i = 0; i < totalSegs; i++) {
        const seg = timeline[i];
        const audioDur = Math.max(0.4, Number(seg.audioDur) || 3.0);

        let sceneStart = seg.sceneStart;
        let sceneEnd = seg.sceneEnd;

        if (sceneStart === null || sceneStart === undefined || !Number.isFinite(sceneStart)) {
            if (durationMode === 'trim_start') {
                sceneStart = fallbackCursor % Math.max(1, origDuration);
                sceneEnd = Math.min(origDuration, sceneStart + audioDur);
                fallbackCursor += audioDur;
            } else {
                const sliceSpan = origDuration / Math.max(1, totalSegs);
                sceneStart = sliceSpan * i;
                sceneEnd = Math.min(origDuration, sliceSpan * (i + 1));
            }
        }

        sceneStart = Math.max(0, Math.min(Math.max(0, origDuration - 0.5), sceneStart));
        sceneEnd = Math.max(sceneStart + 0.5, Math.min(origDuration, sceneEnd || (sceneStart + audioDur)));
        let sceneDur = sceneEnd - sceneStart;

        if (durationMode === 'auto_cuts' && sceneDur > audioDur * 1.45 && audioDur >= 2.2) {
            const subCount = audioDur >= 6.5 ? 3 : 2;
            const subLen = audioDur / subCount;
            const span = Math.max(0.2, sceneDur - subLen);

            for (let k = 0; k < subCount; k++) {
                const subStart = sceneStart + (subCount === 1 ? 0 : (span * k) / (subCount - 1));
                const clipFile = path.join(workDir, `sc_${String(i).padStart(4, '0')}_${k}.mp4`);
                await runFfmpeg([
                    '-y',
                    '-ss', subStart.toFixed(3),
                    '-i', sourcePath,
                    '-t', subLen.toFixed(3),
                    '-an',
                    '-vf', baseScale,
                    '-r', '30',
                    '-video_track_timescale', '30000',
                    '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '22', '-pix_fmt', 'yuv420p',
                    clipFile
                ]);
                clipPaths.push(clipFile);
            }
        } else {
            if (sceneDur < audioDur && sceneStart + audioDur <= origDuration) {
                sceneEnd = sceneStart + audioDur;
                sceneDur = audioDur;
            }

            const clipFile = path.join(workDir, `sc_${String(i).padStart(4, '0')}.mp4`);
            const ptsFactor = Math.max(0.65, Math.min(1.8, audioDur / Math.max(0.3, sceneDur)));
            const needsPts = Math.abs(ptsFactor - 1.0) > 0.04;
            const vf = needsPts ? `setpts=${ptsFactor.toFixed(4)}*PTS,${baseScale}` : baseScale;
            const readDur = needsPts ? sceneDur : audioDur;

            if (sceneDur * 1.8 < audioDur) {
                await runFfmpeg([
                    '-y',
                    '-stream_loop', '-1',
                    '-ss', sceneStart.toFixed(3),
                    '-i', sourcePath,
                    '-t', audioDur.toFixed(3),
                    '-an',
                    '-vf', baseScale,
                    '-r', '30',
                    '-video_track_timescale', '30000',
                    '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '22', '-pix_fmt', 'yuv420p',
                    clipFile
                ]);
            } else {
                await runFfmpeg([
                    '-y',
                    '-ss', sceneStart.toFixed(3),
                    '-i', sourcePath,
                    '-t', readDur.toFixed(3),
                    '-an',
                    '-vf', vf,
                    '-t', audioDur.toFixed(3),
                    '-r', '30',
                    '-video_track_timescale', '30000',
                    '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '22', '-pix_fmt', 'yuv420p',
                    clipFile
                ]);
            }
            clipPaths.push(clipFile);
        }
    }

    const listPath = path.join(workDir, 'clips_concat.txt');
    await fsp.writeFile(
        listPath,
        clipPaths.map((p) => `file '${p.replace(/'/g, "'\\''")}'`).join('\n'),
        'utf8'
    );

    await runFfmpeg(['-y', '-f', 'concat', '-safe', '0', '-i', listPath, '-c', 'copy', visualPath]);
    for (const p of clipPaths) fsp.unlink(p).catch(() => {});
    return visualPath;
}

async function processVideoJob(job, options, apiKey) {
    const workDir = path.join(OUTPUTS_DIR, job.id);
    await fsp.mkdir(workDir, { recursive: true });

    const updateJob = async (patch) => {
        Object.assign(job, patch, { updatedAt: new Date().toISOString() });
        activeJobs.set(job.id, job);
        await persistDatabase();
    };

    try {
        await updateJob({ progress: 6, stepLabel: 'ဗီဒီယို အချက်အလက် စစ်ဆေးနေသည်...' });
        const info = await probeVideoInfo(job.sourcePath);
        job.sourceDuration = Math.round(info.duration);

        if (options.style === 'subtitle_only') {
            await processSubtitleOnlyJob(job, options, info, apiKey, workDir, updateJob);
            return;
        }

        let segments = [];
        let scriptTitle = options.title || path.parse(job.originalName).name;

        if (options.customScript && options.customScript.trim()) {
            await updateJob({ progress: 35, stepLabel: 'ကိုယ်ပိုင် Script ကို ပြင်ဆင်နေသည်...' });
            const editedLines = splitScriptIntoSegments(options.customScript);
            const prevSegs = Array.isArray(job.sceneSegments) ? job.sceneSegments : [];
            segments = editedLines.map((seg, idx) => ({
                text: seg.text,
                start: prevSegs[idx]?.start ?? null,
                end: prevSegs[idx]?.end ?? null
            }));
            job.script = segments.map((s) => s.text).join('\n');
        } else {
            if (!apiKey) {
                throw new Error('AUTH_ERROR:Gemini API Key မထည့်ရသေးပါ။ API Key ထည့်ပါ (သို့မဟုတ် "ကိုယ်ပိုင် Script ထည့်မည်" ရွေးပြီး API Key မလိုဘဲ AI အသံ+စာတန်း လုပ်နိုင်ပါသည်)။');
            }

            const analyzed = await analyzeVideoWithTimestamps({
                sourcePath: job.sourcePath,
                origDuration: info.duration,
                options,
                apiKey,
                workDir,
                updateJob
            });

            segments = analyzed.segments;
            if (analyzed.title) scriptTitle = analyzed.title;
            if (!segments.length) {
                throw new Error('AI မှ Script ထုတ်ပေးရာတွင် စာသားမပါဝင်ပါ။ ထပ်မံကြိုးစားကြည့်ပါ။');
            }

            job.sceneSegments = segments;
            job.script = segments.map((s) => s.text).join('\n');
            job.title = scriptTitle;
        }

        await updateJob({
            progress: 55,
            stepLabel: `AI အသံ (${segments.length} ပိုဒ်) နှင့် စာတန်းအချိန်ကိုက် ဖန်တီးနေသည်...`,
            script: job.script,
            title: scriptTitle
        });

        await fsp.writeFile(path.join(workDir, 'segments.json'), JSON.stringify(segments, null, 2), 'utf8');

        const voice = options.voice || 'my-MM-NilarNeural';
        const voiceRate = options.voiceRate || '+8%';
        const aspectRatio = options.aspectRatio || '9:16';

        const { stdout: ttsOut } = await execFileAsync('python3', [
            TTS_SCRIPT, workDir, voice, voiceRate, aspectRatio, String(info.width), String(info.height),
            String(options.subtitleFontScale || 1.35), String(options.subtitleColor || 'white')
        ], { maxBuffer: 25 * 1024 * 1024 });

        const ttsInfo = JSON.parse(ttsOut.trim());
        const voiceDuration = Number(ttsInfo.totalDuration) || 10;
        const timeline = Array.isArray(ttsInfo.timeline) ? ttsInfo.timeline : [];
        const masterWav = ttsInfo.masterWav || path.join(workDir, 'voice.mp3');

        await updateJob({
            progress: 70,
            stepLabel: 'ဇာတ်ဝင်ခန်းများကို စကားပြောအချိန်နှင့် ကွက်တိဖြတ်ဆက်နေသည်...'
        });

        const syncedVisual = await buildSceneSyncedVisualTrack({
            sourcePath: job.sourcePath,
            origDuration: info.duration,
            timeline,
            durationMode: options.durationMode || 'auto_cuts',
            workDir
        });

        await updateJob({
            progress: 85,
            stepLabel: `နောက်ဆုံးဗီဒီယို Render ဆွဲနေသည် (${aspectRatio} Ratio${options.burnSubtitles ? ' + မြန်မာစာတန်း' : ''})...`
        });

        const assPath = path.join(workDir, 'subs.ass');
        const finalVideoPath = path.join(workDir, 'final.mp4');
        const preFilter = options.copyrightSafe
            ? 'hflip,scale=trunc(iw*1.06/2)*2:trunc(ih*1.06/2)*2,crop=trunc(iw/1.06/2)*2:trunc(ih/1.06/2)*2,eq=contrast=1.04:saturation=1.08'
            : 'setsar=1';

        const subSuffix = options.burnSubtitles ? `,ass=${assPath}` : '';
        const filterComplex = buildRatioFilter(aspectRatio, preFilter, subSuffix);

        await runFfmpeg([
            '-y',
            '-i', syncedVisual,
            '-i', masterWav,
            '-filter_complex', filterComplex,
            '-map', '[vout]',
            '-map', '1:a:0',
            '-t', voiceDuration.toFixed(3),
            '-c:v', 'libx264', '-preset', 'superfast', '-crf', '26', '-maxrate', '1800k', '-bufsize', '3600k', '-threads', '0', '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-b:a', '128k',
            '-movflags', '+faststart',
            finalVideoPath
        ]);

        fsp.unlink(syncedVisual).catch(() => {});
        if (masterWav.endsWith('.wav')) fsp.unlink(masterWav).catch(() => {});

        dbState.stats.totalVideosRendered += 1;

        await updateJob({
            status: 'completed',
            isSubtitleOnly: false,
            fastSrtOnly: false,
            progress: 100,
            stepLabel: 'ဗီဒီယို အောင်မြင်စွာ ဖန်တီးပြီးပါပြီ! (Scene-Synced)',
            outputDuration: Math.round(voiceDuration),
            aspectRatio,
            voice,
            outputVideoUrl: `/api/video/files/${job.id}/final.mp4`,
            srtUrl: `/api/video/files/${job.id}/subs.srt`,
            vttUrl: `/api/video/files/${job.id}/subs.vtt`,
            audioUrl: `/api/video/files/${job.id}/voice.mp3`,
            error: null
        });
    } catch (err) {
        console.error(`Video Job ${job.id} failed:`, err);
        fsp.unlink(path.join(workDir, 'final.mp4')).catch(() => {});
        const msg = err.code === 'AUTH_ERROR' || String(err.message || '').startsWith('AUTH_ERROR:')
            ? String(err.message).replace(/^AUTH_ERROR:/, '') || 'Gemini API Key မမှန်ကန်ပါ။'
            : `ဗီဒီယိုလုပ်ဆောင်ရာတွင် Error ဖြစ်ပေါ်ခဲ့ပါသည်: ${err.message}`;
        await updateJob({ status: 'failed', stepLabel: 'မအောင်မြင်ပါ', error: msg });
    }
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
        bullets: 'Format with a clear title/overview followed by clean bullet points.',
        movie_recap: 'Write in an engaging, suspenseful YouTube Movie/Story Recap storytelling tone.',
        executive: 'Write a crisp executive summary with an overview paragraph and 3 key highlights.',
        takeaways: 'Focus on actionable key lessons and takeaways.',
        script: 'Write a smooth, natural Voiceover Narration Script in short spoken paragraphs.'
    };

    let fairUseBlock = '';
    if (ytSafe.enabled && mode !== 'translate') {
        fairUseBlock = '\nYOUTUBE FAIR USE REQUIREMENTS:\n- Add transformative commentary, hook, and conclusion.\n- Avoid YouTube demonetization (Yellow Dollar) trigger words.';
    }

    let systemPrompt = '', userPrompt = '', metaLabel = '', outputLang = 'Burmese';
    if (mode === 'recap_translate') {
        outputLang = options.targetLang || 'Burmese';
        metaLabel = `Recap + ${outputLang}${ytSafe.enabled ? ' • YT Safe' : ''}`;
        systemPrompt = `You are RecapAI. Summarize and translate into fluent ${outputLang}. Style: ${styleMap[options.style] || styleMap.bullets} Length: ${lengthMap[options.length] || lengthMap.medium}${fairUseBlock}`;
        userPrompt = `Recap and translate into ${outputLang}:\n\n${inputText}`;
    } else if (mode === 'recap') {
        const langChoice = options.outputLang || 'same';
        outputLang = langChoice === 'same' ? 'the same language as the input' : langChoice;
        metaLabel = `Recap (${langChoice === 'same' ? 'Original' : langChoice})${ytSafe.enabled ? ' • YT Safe' : ''}`;
        systemPrompt = `You are RecapAI. Summarize in ${outputLang}. Style: ${styleMap[options.style] || styleMap.bullets} Length: ${lengthMap[options.length] || lengthMap.medium}${fairUseBlock}`;
        userPrompt = `Summarize:\n\n${inputText}`;
    } else {
        const srcLang = options.sourceLang || 'Auto';
        outputLang = options.targetLang || 'Burmese';
        metaLabel = `${srcLang === 'Auto' ? 'Auto' : srcLang} → ${outputLang}`;
        systemPrompt = `Translate ${srcLang === 'Auto' ? 'from detected language' : `from ${srcLang}`} into ${outputLang} with a ${options.tone || 'natural'} tone. Output ONLY the translation.`;
        userPrompt = inputText;
    }
    return { systemPrompt, userPrompt, metaLabel, outputLang };
}

function sendAiError(res, err) {
    if (err.code === 'AUTH_ERROR') {
        return res.status(401).json({
            error: 'AUTH_ERROR',
            message: 'Gemini API Key မထည့်ရသေးခြင်း သို့မဟုတ် မမှန်ကန်ခြင်း ဖြစ်နိုင်ပါသည်။ Server (.env) သို့မဟုတ် "API Key" ခလုတ်တွင် ထည့်သွင်းပေးပါ။'
        });
    }
    console.error('AI Endpoint Error:', err.message);
    return res.status(err.status || 500).json({
        error: err.code || 'INTERNAL_ERROR',
        message: 'AI နှင့် ချိတ်ဆက်ရာတွင် အခက်အခဲ ဖြစ်ပေါ်နေပါသည်။ ခဏအကြာတွင် ထပ်မံကြိုးစားကြည့်ပါ။'
    });
}

function getDiskFreeGB() {
    try {
        const st = fs.statfsSync(DATA_DIR);
        return Number(((st.bavail * st.bsize) / (1024 ** 3)).toFixed(2));
    } catch (_) { return null; }
}

app.get('/api/health', (req, res) => {
    res.json({
        status: 'ok',
        videoStudio: true,
        sceneSync: true,
        subtitleOnlyMode: true,
        whisperSync: true,
        customFontSize: true,
        burmeseValidator: true,
        turboSpeed: true,
        unlimitedUpload: true,
        maxUploadGB: null,
        diskFreeGB: getDiskFreeGB(),
        unlimitedUpload: true,
        uptimeSeconds: Math.round(process.uptime()),
        aiConfigured: Boolean(SERVER_GEMINI_API_KEY),
        model: GEMINI_MODEL,
        fallbackModels: FALLBACK_MODELS,
        totalHistory: dbState.history.length,
        totalVideosRendered: dbState.stats.totalVideosRendered
    });
});

app.get('/api/config', (req, res) => {
    res.json({
        fullstack: true,
        videoStudio: true,
        sceneSync: true,
        subtitleOnlyMode: true,
        whisperSync: true,
        customFontSize: true,
        burmeseValidator: true,
        turboSpeed: true,
        unlimitedUpload: true,
        maxUploadGB: null,
        diskFreeGB: getDiskFreeGB(),
        unlimitedUpload: true,
        serverKeyConfigured: Boolean(SERVER_GEMINI_API_KEY),
        model: GEMINI_MODEL
    });
});


// Unlimited Resumable Chunked Upload (8MB chunks, idempotent offset writes)
app.post('/api/video/upload/init', async (req, res) => {
    try {
        const originalName = String(req.body?.originalName || 'video.mp4');
        const sizeBytes = Number(req.body?.sizeBytes) || 0;
        const jobId = crypto.randomUUID();
        const ext = (path.extname(originalName) || '.mp4').toLowerCase().replace(/[^a-z0-9.]/g, '') || '.mp4';
        const filePath = path.join(UPLOADS_DIR, `${jobId}${ext}`);
        await fsp.writeFile(filePath, Buffer.alloc(0));

        const job = {
            id: jobId,
            originalName,
            sourcePath: filePath,
            sizeBytes,
            status: 'uploading',
            isSubtitleOnly: false,
            fastSrtOnly: false,
            softsubMp4: false,
            progress: 0,
            stepLabel: 'ဗီဒီယို Upload တင်နေသည်...',
            title: path.parse(originalName).name,
            script: '',
            sceneSegments: [],
            aspectRatio: '9:16',
            voice: 'my-MM-NilarNeural',
            outputVideoUrl: null,
            srtUrl: null,
            vttUrl: null,
            audioUrl: null,
            error: null,
            createdAt: new Date().toISOString(),
            updatedAt: new Date().toISOString()
        };
        activeJobs.set(jobId, job);
        res.json({ jobId, originalName, sizeBytes });
    } catch (err) {
        res.status(500).json({ error: 'UPLOAD_INIT_ERROR', message: err.message });
    }
});

app.post('/api/video/upload/chunk', express.raw({ type: 'application/octet-stream', limit: '30mb' }), async (req, res) => {
    try {
        const jobId = String(req.headers['x-job-id'] || '').replace(/[^a-zA-Z0-9-]/g, '');
        const offset = Number(req.headers['x-chunk-offset']);
        const job = activeJobs.get(jobId);
        if (!job || !job.sourcePath) {
            return res.status(404).json({ error: 'NOT_FOUND', message: 'Upload session not found' });
        }
        if (!Number.isFinite(offset) || offset < 0) {
            return res.status(400).json({ error: 'BAD_OFFSET', message: 'Invalid chunk offset' });
        }
        const buf = Buffer.isBuffer(req.body) ? req.body : Buffer.from(req.body || '');
        const fh = await fsp.open(job.sourcePath, 'r+');
        try {
            await fh.write(buf, 0, buf.length, offset);
        } finally {
            await fh.close();
        }
        res.json({ ok: true, written: buf.length, offset });
    } catch (err) {
        res.status(500).json({ error: 'CHUNK_ERROR', message: err.message });
    }
});

app.post('/api/video/upload/complete', async (req, res) => {
    try {
        const jobId = String(req.body?.jobId || '').replace(/[^a-zA-Z0-9-]/g, '');
        const job = activeJobs.get(jobId);
        if (!job || !fs.existsSync(job.sourcePath)) {
            return res.status(404).json({ error: 'NOT_FOUND', message: 'Uploaded file not found' });
        }
        const stat = await fsp.stat(job.sourcePath);
        job.sizeBytes = stat.size;
        job.status = 'uploaded';
        job.stepLabel = 'ဗီဒီယို တင်ပြီးပါပြီ';
        job.updatedAt = new Date().toISOString();
        await persistDatabase();
        res.json({ jobId: job.id, originalName: job.originalName, sizeBytes: job.sizeBytes });
    } catch (err) {
        res.status(500).json({ error: 'UPLOAD_COMPLETE_ERROR', message: err.message });
    }
});

app.post('/api/video/upload', (req, res) => {
    uploadVideo.single('video')(req, res, async (err) => {
        if (err) {
            const msg = err.code === 'LIMIT_FILE_SIZE'
                ? `ဗီဒီယိုဖိုင်အရွယ်အစားသည် ${MAX_UPLOAD_GB}GB ထက် မကျော်ရပါ။`
                : err.message;
            return res.status(400).json({ error: 'UPLOAD_ERROR', message: msg });
        }
        if (!req.file) return res.status(400).json({ error: 'UPLOAD_ERROR', message: 'ဗီဒီယိုဖိုင် ရွေးချယ်ပေးပါ။' });

        const jobId = path.parse(req.file.filename).name;
        const job = {
            id: jobId,
            originalName: req.file.originalname,
            sourcePath: req.file.path,
            sizeBytes: req.file.size,
            status: 'uploaded',
            isSubtitleOnly: false,
            fastSrtOnly: false,
            progress: 0,
            stepLabel: 'ဗီဒီယို တင်ပြီးပါပြီ',
            title: path.parse(req.file.originalname).name,
            script: '',
            sceneSegments: [],
            aspectRatio: '9:16',
            voice: 'my-MM-NilarNeural',
            outputVideoUrl: null,
            srtUrl: null,
            vttUrl: null,
            audioUrl: null,
            error: null,
            createdAt: new Date().toISOString(),
            updatedAt: new Date().toISOString()
        };
        activeJobs.set(jobId, job);
        await persistDatabase();
        res.json({ jobId, originalName: job.originalName, sizeBytes: job.sizeBytes });
    });
});

app.post('/api/video/process', aiRateLimiter, async (req, res) => {
    const jobId = String(req.body?.jobId || '').trim();
    const job = activeJobs.get(jobId);
    if (!job || !fs.existsSync(job.sourcePath)) {
        return res.status(404).json({ error: 'NOT_FOUND', message: 'ဗီဒီယိုဖိုင် မတွေ့ပါ။ ပြန်လည် Upload တင်ပေးပါ။' });
    }
    if (job.status === 'processing') {
        return res.status(409).json({ error: 'ALREADY_PROCESSING', message: 'ဤဗီဒီယိုကို လုပ်ဆောင်နေဆဲ ဖြစ်ပါသည်။' });
    }

    const style = req.body?.style || 'movie_recap';
    const options = {
        targetLang: req.body?.targetLang || 'Burmese',
        voice: req.body?.voice || 'my-MM-NilarNeural',
        voiceRate: req.body?.voiceRate || '+8%',
        aspectRatio: req.body?.aspectRatio || (style === 'subtitle_only' ? 'original' : '9:16'),
        style,
        recapLength: req.body?.recapLength || 'auto',
        durationMode: req.body?.durationMode || 'auto_cuts',
        copyrightSafe: req.body?.copyrightSafe !== false,
        burnSubtitles: req.body?.burnSubtitles !== false,
        subOutputType: String(req.body?.subOutputType || (req.body?.burnSubtitles === false ? 'srt_only' : 'hardsub')),
        whisperModel: req.body?.whisperModel || 'base',
        sourceLang: req.body?.sourceLang || 'auto',
        subtitleOffsetSec: Number(req.body?.subtitleOffsetSec) || 0,
        subtitleFontScale: Math.max(0.6, Math.min(2.4, Number(req.body?.subtitleFontScale) || 1.35)),
        subtitleColor: ['white', 'yellow'].includes(req.body?.subtitleColor) ? req.body.subtitleColor : 'white',
        customScript: String(req.body?.customScript || '').trim()
    };

    const apiKey = resolveApiKey(req);
    if (!options.customScript && !apiKey) {
        return res.status(401).json({
            error: 'AUTH_ERROR',
            message: 'AI ဖြင့် လုပ်ဆောင်ရန် Gemini API Key လိုအပ်ပါသည်။ API Key ထည့်ပါ (သို့မဟုတ် "ကိုယ်ပိုင် Script ထည့်မည်" ကိုရွေးပြီး API Key မလိုဘဲ သုံးနိုင်ပါသည်)။'
        });
    }

    job.status = 'processing';
    job.isSubtitleOnly = style === 'subtitle_only';
    job.progress = 5;
    job.stepLabel = 'စတင်လုပ်ဆောင်နေပါသည်...';
    job.error = null;
    job.updatedAt = new Date().toISOString();
    await persistDatabase();

    processVideoJob(job, options, apiKey);
    res.json({ jobId: job.id, status: 'processing' });
});

app.get('/api/video/jobs/:id', (req, res) => {
    const job = activeJobs.get(String(req.params.id || ''));
    if (!job) return res.status(404).json({ error: 'NOT_FOUND', message: 'Job not found' });
    const { sourcePath, ...safeJob } = job;
    res.json({ job: safeJob });
});

app.get('/api/video/jobs', (req, res) => {
    const jobs = Array.from(activeJobs.values())
        .sort((a, b) => new Date(b.createdAt) - new Date(a.createdAt))
        .slice(0, MAX_VIDEO_JOBS)
        .map(({ sourcePath, ...safe }) => safe);
    res.json({ jobs });
});

app.get('/api/video/files/:jobId/:filename', (req, res) => {
    const jobId = String(req.params.jobId || '').replace(/[^a-zA-Z0-9-]/g, '');
    const filename = String(req.params.filename || '');

    if (filename === 'source') {
        const job = activeJobs.get(jobId);
        if (!job || !job.sourcePath || !fs.existsSync(job.sourcePath)) {
            return res.status(404).json({ error: 'NOT_FOUND', message: 'Source video not found' });
        }
        if (req.query.download === '1') return res.download(job.sourcePath, job.originalName || 'movie.mp4');
        return res.sendFile(job.sourcePath);
    }

    const allowedFiles = new Set(['final.mp4', 'subs.srt', 'subs.vtt', 'voice.mp3']);
    if (!allowedFiles.has(filename)) return res.status(403).json({ error: 'FORBIDDEN', message: 'File not allowed' });

    const filePath = path.join(OUTPUTS_DIR, jobId, filename);
    if (!fs.existsSync(filePath)) return res.status(404).json({ error: 'NOT_FOUND', message: 'Rendered file not found' });

    if (filename === 'subs.vtt') {
        res.setHeader('Content-Type', 'text/vtt; charset=utf-8');
    }

    if (req.query.download === '1') res.download(filePath, `recapai-${jobId.slice(0, 8)}-${filename}`);
    else res.sendFile(filePath);
});

app.delete('/api/video/jobs/:id', async (req, res) => {
    const id = String(req.params.id || '').replace(/[^a-zA-Z0-9-]/g, '');
    const job = activeJobs.get(id);
    if (job) {
        if (job.sourcePath && fs.existsSync(job.sourcePath)) fsp.unlink(job.sourcePath).catch(() => {});
        const outDir = path.join(OUTPUTS_DIR, id);
        if (fs.existsSync(outDir)) fsp.rm(outDir, { recursive: true, force: true }).catch(() => {});
        activeJobs.delete(id);
        await persistDatabase();
    }
    res.json({ deleted: true, id });
});

app.post('/api/ai/generate', aiRateLimiter, async (req, res) => {
    try {
        const inputText = String(req.body?.inputText || '').trim();
        if (!inputText) return res.status(400).json({ error: 'VALIDATION_ERROR', message: 'ကျေးဇူးပြု၍ စာသားတစ်ခုခု ထည့်သွင်းပါ။' });
        const apiKey = resolveApiKey(req);
        const { systemPrompt, userPrompt, metaLabel, outputLang } = buildStandardPrompts(req.body);
        const result = await callGeminiServer({ apiKey, systemPrompt, userPrompt });
        const historyItem = {
            id: crypto.randomUUID(),
            mode: req.body?.mode || 'recap_translate',
            metaLabel, outputLang, input: inputText, output: result,
            createdAt: new Date().toISOString()
        };
        dbState.history.unshift(historyItem);
        if (dbState.history.length > MAX_HISTORY_ITEMS) dbState.history = dbState.history.slice(0, MAX_HISTORY_ITEMS);
        await persistDatabase();
        res.json({ result, metaLabel, outputLang, historyItem });
    } catch (err) { sendAiError(res, err); }
});

app.post('/api/ai/scan-risk', aiRateLimiter, async (req, res) => {
    try {
        const scriptText = String(req.body?.scriptText || '').trim();
        if (!scriptText) return res.status(400).json({ error: 'VALIDATION_ERROR', message: 'Script စာသား ထည့်သွင်းပါ။' });
        const apiKey = resolveApiKey(req);
        const systemPrompt = `Analyze this YouTube script for Fair Use, Content ID, and Yellow Dollar risks. Respond ONLY with JSON (notes in natural Burmese): {"safetyScore":0,"fairUseScore":0,"summary":"","fairUseNotes":"","contentIdRisks":[],"yellowDollarTriggers":[]}`;
        const rawJson = await callGeminiServer({ apiKey, systemPrompt, userPrompt: scriptText, responseMimeType: 'application/json' });
        await persistDatabase();
        res.json({ report: JSON.parse(stripJsonFence(rawJson)) });
    } catch (err) { sendAiError(res, err); }
});

app.post('/api/ai/rewrite-safe', aiRateLimiter, async (req, res) => {
    try {
        const scriptText = String(req.body?.scriptText || '').trim();
        if (!scriptText) return res.status(400).json({ error: 'VALIDATION_ERROR', message: 'Script စာသား ထည့်သွင်းပါ။' });
        const apiKey = resolveApiKey(req);
        const systemPrompt = `Rewrite the script in natural Burmese so it is YouTube Fair Use Copyright-Safe and Advertiser-Friendly, adding a hook, commentary, and inline [Cut 3-5s] cues.`;
        const result = await callGeminiServer({ apiKey, systemPrompt, userPrompt: scriptText });
        await persistDatabase();
        res.json({ result });
    } catch (err) { sendAiError(res, err); }
});

app.get('/api/history', (req, res) => res.json({ items: dbState.history }));
app.delete('/api/history/:id', async (req, res) => {
    dbState.history = dbState.history.filter((i) => i.id !== String(req.params.id || ''));
    await persistDatabase();
    res.json({ deleted: true });
});
app.delete('/api/history', async (req, res) => {
    dbState.history = [];
    await persistDatabase();
    res.json({ cleared: true });
});

app.get('/api/checklist', (req, res) => res.json({ checklist: dbState.checklist }));
app.put('/api/checklist', async (req, res) => {
    const incoming = req.body?.checklist;
    if (!incoming || typeof incoming !== 'object' || Array.isArray(incoming)) {
        return res.status(400).json({ error: 'VALIDATION_ERROR', message: 'Invalid checklist payload' });
    }
    const sanitized = {};
    for (const [k, v] of Object.entries(incoming)) sanitized[String(k)] = Boolean(v);
    dbState.checklist = sanitized;
    await persistDatabase();
    res.json({ checklist: dbState.checklist });
});

app.get('/', (req, res) => res.sendFile(FRONTEND_FILE));
app.use('/api', (req, res) => res.status(404).json({ error: 'NOT_FOUND', message: 'API endpoint not found' }));
app.use((err, req, res, next) => {
    console.error('Unhandled Server Error:', err);
    res.status(500).json({ error: 'INTERNAL_ERROR', message: 'Server Error ဖြစ်ပေါ်ခဲ့ပါသည်။' });
});

const server = app.listen(PORT, HOST, () => {
    console.log(`========================================================`);
    console.log(` RecapAI • မြန်မာ Video Studio Server v4.0 Running!`);
    console.log(` URL:          http://${HOST}:${PORT}`);
    console.log(` Features:     3GB Upload + Movie Myanmar Subtitles + Scene-Sync`);
    console.log(` Models:       ${FALLBACK_MODELS.join(' -> ')}`);
    console.log(` Server Key:   ${SERVER_GEMINI_API_KEY ? 'Configured (.env)' : 'Not set (Browser Key / Custom Script)'}`);
    console.log(`========================================================`);
});

server.requestTimeout = 0;
server.headersTimeout = 0;
server.keepAliveTimeout = 120000;

function shutdown(signal) {
    console.log(`\nReceived ${signal}. Shutting down gracefully...`);
    server.close(() => writeQueue.finally(() => process.exit(0)));
}
process.on('SIGINT', () => shutdown('SIGINT'));
process.on('SIGTERM', () => shutdown('SIGTERM'));
