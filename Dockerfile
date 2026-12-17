FROM python:3.13-slim
WORKDIR /app
COPY requirements-demo.txt .
RUN pip install --no-cache-dir -r requirements-demo.txt
COPY server.py demo.html ./
RUN useradd --system --uid 10001 visionflow
USER visionflow
ENV VISIONFLOW_RUN=/data
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--ws-max-size", "4096", "--ws-max-queue", "4"]
