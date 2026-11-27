FROM python:3.11-slim

# Hugging Face Spaces non-root user chalata hai
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
WORKDIR $HOME/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .

# Build ke time PDF se FAISS DB bana do
RUN python ingest.py

EXPOSE 7860
CMD ["gunicorn", "-b", "0.0.0.0:7860", "--timeout", "180", "--workers", "1", "app:app"]
