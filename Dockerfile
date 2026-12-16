FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY hina_llm.py hina_torch.py hina_pro_engine.py hina_hermes.py hina_gateways.py hina_auth.py hina_oauth.py hina_browser.py hina_docs.py hina_plugins.py hina_agents.py hina_jarvis.py hina_keys.py hina_mcp.py hina_policy.py hina_providers.py hina_scheduler.py hina_scraper.py hina_tts.py hina_voice_calls.py hina_server.py hina_studio.html ./
COPY models/ ./models/
COPY datasets/ ./datasets/
COPY assets/ ./assets/

ENV HINA_HOST=0.0.0.0
ENV HINA_PORT=8787
EXPOSE 8787

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD sh -c "python -c \"import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT','8787') + '/health', timeout=3)\""

CMD ["sh", "-c", "python -u hina_server.py --host 0.0.0.0 --port ${PORT:-8787}"]
