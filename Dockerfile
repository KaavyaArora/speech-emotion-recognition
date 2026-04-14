FROM python:3.11-slim

# Install system libraries needed for audio processing
RUN apt-get update && apt-get install -y \
    libsndfile1 \
    ffmpeg \
    git \
    && rm -rf /var/lib/apt/lists/*

# Set working directory inside container
WORKDIR /app

# Copy requirements first
COPY requirements.txt .

# Install Python packages
RUN pip install --no-cache-dir -r requirements.txt

# Copy all project files
COPY . .

# Create necessary folders
RUN mkdir -p checkpoints hf_cache

# HuggingFace port
EXPOSE 7860

# Run Flask app
CMD ["python", "app.py"]