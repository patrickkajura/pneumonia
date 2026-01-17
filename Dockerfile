FROM python:3.9-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application code
COPY web_service.py .

# Expose the port
EXPOSE $PORT

# Run the application with gunicorn
CMD ["gunicorn", "-w", "1", "-b", "0.0.0.0:$PORT", "web_service:app"]