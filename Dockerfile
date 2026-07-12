FROM python:3.11-slim

WORKDIR /app

# CPU-only torch, pinned. Installed separately from requirements.txt and from
# PyTorch's own CPU wheel index so pip never resolves the default CUDA build
# (which pulls in several GB of nvidia-* packages this container never uses --
# inference here is one small DistilBERT forward pass on CPU).
RUN pip install --no-cache-dir torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY fireworks_client.py baseline_router.py agent.py ./
COPY router/ ./router/
COPY routing_model/ ./routing_model/

ENV ROUTER_MODE=finetuned

CMD ["python3", "agent.py"]
