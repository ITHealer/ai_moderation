# Dockerfile
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for caching
COPY src/requirements.txt /app/requirements.txt

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy entire src directory (includes api, scripts, configs, etc.)
COPY src/ /app/src/

# Create necessary directories
RUN mkdir -p /app/config /app/data /app/logs /app/outputs

# Set Python path
ENV PYTHONPATH=/app

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8999/health || exit 1

# Default command
# CMD ["python", "-m", "uvicorn", "src.api.v1.content_moderation:app", "--host", "0.0.0.0", "--port", "8999"]