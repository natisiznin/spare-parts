FROM python:3.12-slim
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the BM25 model at BUILD time (see docs/12) so the container
# never has to fetch it from HuggingFace on a cold start.
RUN python -c "from fastembed import SparseTextEmbedding; SparseTextEmbedding(model_name='Qdrant/bm25')"

COPY plant_assistant/ ./plant_assistant/
COPY data/ ./data/
COPY assets/ ./assets/
COPY .streamlit/config.toml ./.streamlit/config.toml
COPY app.py ingest.py evaluate.py main.py demo_reliability.py redteam_test.py ./

ENV PORT=8080
ENV PYTHONUNBUFFERED=1
EXPOSE 8080

# Default command: the Streamlit app. docker-compose / `docker compose run`
# override this to run evaluate.py etc.
CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true "]
