# Studio graphics: HyperFrames (pinned) + headless Chrome + ffmpeg, CPU only. See RULES.md.
FROM node:22-bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg fonts-noto-core \
      libnss3 libnspr4 libatk1.0-0 libatk-bridge2.0-0 libcups2 libdrm2 libxkbcommon0 libatspi2.0-0 \
      libxcomposite1 libxdamage1 libxfixes3 libxrandr2 libgbm1 libpango-1.0-0 libcairo2 libasound2 \
      libglib2.0-0 libdbus-1-3 libx11-6 libxext6 libexpat1 libxcb1 \
    && rm -rf /var/lib/apt/lists/*
ENV HOME=/home/node HYPERFRAMES_NO_TELEMETRY=1 DO_NOT_TRACK=1 HYPERFRAMES_SKIP_SKILLS=1 NODE_ENV=production
WORKDIR /graphics
RUN chown node:node /graphics
USER node
COPY --chown=node:node package.json ./
RUN npm install --omit=dev --no-audit --no-fund && npm cache clean --force
COPY --chown=node:node server.mjs RULES.md NOTICE ./
COPY --chown=node:node templates ./templates
# Fetch the pinned headless Chrome now, so the first real render does not download it.
RUN mkdir -p /tmp/warm/assets && cp node_modules/gsap/dist/gsap.min.js /tmp/warm/assets/ && \
    printf '%s' '<!doctype html><html><head><script src="assets/gsap.min.js"></script></head><body><div id="root" data-composition-id="main" data-start="0" data-duration="1" data-width="64" data-height="64"><div class="clip" data-start="0" data-duration="1" data-track-index="0">.</div></div><script>const tl=gsap.timeline({paused:true});window.__timelines["main"]=tl;</script></body></html>' > /tmp/warm/index.html && \
    cd /tmp/warm && /graphics/node_modules/.bin/hyperframes render . -o /tmp/warm/w.mp4 --quiet && rm -rf /tmp/warm
EXPOSE 8100
CMD ["node", "server.mjs"]
