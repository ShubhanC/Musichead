# Dockerfile for Musichead - Redis-free batch pipeline
# Based on nvidia/cuda for GPU support with Ubuntu 22.04 and Python 3.11

FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.11 \
    python3.11-venv \
    python3.11-distutils \
    ffmpeg \
    libsndfile1 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libglib2.0-0 \
    wget \
    git \
    && rm -rf /var/lib/apt/lists/*

# Create a non-root user
RUN useradd -m -u 1000 user
USER user
WORKDIR /home/user

# Install pip for Python 3.11
RUN wget https://bootstrap.pypa.io/get-pip.py && \
    python3.11 get-pip.py && \
    rm get-pip.py

# Copy only requirements first for better caching
COPY --chown=user:user requirements.txt pyproject.toml ./

# Install Python dependencies
# Note: essentia-tensorflow is available on PyPI for Linux
# torch/torchaudio need CUDA-specific wheels
RUN pip install --upgrade pip && \
    pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124 && \
    pip install -r requirements.txt

# Copy the rest of the application
COPY --chown=user:user . .

# Create necessary directories
RUN mkdir -p audio_data separated

# Set proper permissions
RUN chown -R user:user /home/user

# Expose port if needed (not currently used)
# EXPOSE 8000

# Default command
CMD ["bash"]