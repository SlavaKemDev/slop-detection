FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY aic/ ./aic/
COPY demo/ ./demo/
EXPOSE 8765
ENTRYPOINT ["python", "-m", "demo.server", "--host", "0.0.0.0"]
CMD ["--checkpoint", "/weights/best.pth", "--device", "cpu"]
