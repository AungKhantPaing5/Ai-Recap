FROM node:22-alpine

WORKDIR /app

COPY package.json ./
RUN npm install --omit=dev

COPY server.js ./
COPY ai_recap_translate.html ./

RUN mkdir -p /app/data

ENV NODE_ENV=production
ENV PORT=1000
ENV DATA_DIR=/app/data

EXPOSE 1000

CMD ["node", "server.js"]