# ACE Music V1 Flash v0.1.2 (github.com/ACE-Music/ACE-Music-V1-Flash @ tag v0.1.2, d51f48d) for the
# studio's optional "flash" music model. bin/acemusic = the release's acemusic-linux-x86_64.tar.gz,
# sha256 6e7826040cf6b85bb810f7f261d9a38a6b4dfa59ba76ff07538d1d09a931f714. Built 2026-12-13 as
# acemusic-eval:0.1.2 and tagged studio-music-flash:0.1.2. The studio runs it through ../shim.py.
FROM ghcr.io/astral-sh/uv:python3.13-bookworm
ENV UV_LINK_MODE=copy HOME=/data XDG_CONFIG_HOME=/data/.config
WORKDIR /app
COPY flash/ /app/
RUN uv sync --frozen --no-dev --extra pytorch --extra vllm && rm -rf /root/.cache/uv
COPY bin/acemusic /usr/local/bin/acemusic
ENV ACEMUSIC_PYTHON=/app/.venv/bin/python PATH=/app/.venv/bin:$PATH
CMD ["acemusic", "serve", "--models", "/models", "--out", "/data/out"]
