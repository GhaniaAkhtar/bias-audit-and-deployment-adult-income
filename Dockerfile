FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY model_mitigated.pkl .
COPY fairness_report.json .

EXPOSE 5000

CMD ["python", "app.py"]