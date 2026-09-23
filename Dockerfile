FROM python:3.12-slim

# Dependências de sistema exigidas pelo OpenCV/ffmpeg para decodificar RTSP.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Baixa o YOLOv8-seg padrão (COCO, ~7MB) em tempo de build para não depender
# do GitHub ficar acessível toda vez que o container reiniciar em produção.
# Se um modelo customizado for treinado depois, essa etapa fica sem efeito
# (o arquivo baixado aqui simplesmente não é usado — ver config.yaml).
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n-seg.pt')"

COPY . .

CMD ["python", "main.py"]
