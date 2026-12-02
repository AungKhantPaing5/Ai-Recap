FROM node:22-bookworm-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    python3 \
    python3-pip \
    fonts-noto-core \
    fonts-sil-padauk \
    fontconfig \
    wget \
    ca-certificates \
    && fc-cache -fv \
    && pip3 install --no-cache-dir --break-system-packages edge-tts faster-whisper \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

COPY package.json ./
RUN npm install --omit=dev

COPY server.js ./
COPY tts_engine.py ./
COPY whisper_align.py ./
COPY ai_recap_translate.html ./

RUN mkdir -p /app/data/uploads /app/data/outputs /app/data/whisper_cache

ENV NODE_ENV=production
ENV PORT=1000
ENV DATA_DIR=/app/data
ENV WHISPER_CACHE_DIR=/app/data/whisper_cache

EXPOSE 1000

CMD ["node", "server.js"]
