FROM ubuntu:latest

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

# -----------------------------
# System dependencies
# -----------------------------
RUN apt-get update && \
    apt-get install -y \
        python3 \
        python3-pip \
        python3-venv \
        git \
        curl && \
    rm -rf /var/lib/apt/lists/*

# -----------------------------
# Virtual environment
# -----------------------------
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# -----------------------------
# Upgrade pip
# -----------------------------
RUN pip install --upgrade pip

# -----------------------------
# Install Python dependencies
# -----------------------------
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# -----------------------------
# Copy training code
# -----------------------------
COPY train/ train/

# So Python can resolve imports like `from model import ...`
ENV PYTHONPATH=/app/train

# -----------------------------
# Run Ray-based training
# -----------------------------
CMD ["python", "train/train_ray.py"]
