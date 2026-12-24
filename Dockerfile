FROM python:3.13-slim

WORKDIR /app

# сначала только зависимости: этот слой кэшируется, пока requirements.txt не меняется
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY tests/ tests/

CMD ["sh", "-c", "python -m src.train && python -m src.predict"]
