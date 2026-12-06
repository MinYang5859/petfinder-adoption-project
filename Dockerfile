# Optional bonus extension: runs the review-list API with the saved model.
#   docker build -t petfinder-api .
#   docker run --rm -p 8000:8000 petfinder-api               (API at http://127.0.0.1:8000)
#   docker run --rm petfinder-api python src/load_and_test.py   (reproducible test: RESULT: PASS)
# The saved model is copied from artifacts/ at build time; the Dockerfile itself holds no weights.
FROM python:3.13-slim
WORKDIR /app
RUN pip install --no-cache-dir numpy pandas scikit-learn==1.9.1 joblib==1.6.0 \
        "fastapi>=0.115" "uvicorn>=0.30"
COPY src/ src/
COPY api/ api/
COPY artifacts/ artifacts/
COPY data/sample/ data/sample/
EXPOSE 8000
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]