#!/bin/bash
# Startup script for pneumonia detection web service

# Install dependencies
pip install -r requirements.txt

# Run the web service using gunicorn for production
gunicorn -w 1 -b 0.0.0.0:$PORT web_service:app