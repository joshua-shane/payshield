FROM python:3.11-slim
WORKDIR /srv/payshield
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
COPY requirements.txt ./
RUN pip install pandas numpy scikit-learn xgboost joblib "fastapi>=0.110" "uvicorn[standard]" pydantic
COPY src ./src
EXPOSE 8000
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
