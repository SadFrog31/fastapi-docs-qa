FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 QA_ENGINE=bm25
COPY pyproject.toml answer.py evaluation.py exercise.py feedback.py hybrid.py nomic.py qa_metrics.py retrieval.py service.py ./
COPY webui/ ./webui/
ARG DENSE=0
RUN if [ "$DENSE" = "1" ]; then \
        python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.13.0 && \
        python -m pip install --no-cache-dir '.[service,dense]'; \
    else python -m pip install --no-cache-dir '.[service]'; fi
COPY data/sources.json data/FASTAPI-LICENSE ./data/
COPY --chown=10001:10001 .cache/tutorial/ ./.cache/tutorial/
RUN mkdir -p /var/lib/qa && chown 10001:10001 /var/lib/qa
ENV QA_FEEDBACK_DIR=/var/lib/qa
USER 10001:10001
RUN python retrieval.py inspect --layout context
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=4s --start-period=120s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/ready',timeout=3).close()"]
CMD ["python", "-m", "uvicorn", "service:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
