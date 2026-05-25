FROM python:3.9-slim

WORKDIR /app

# Install essential system utilities
RUN apt-get update && apt-get install -y \
    awscli \
    && rm -rf /var/lib/apt/lists/*

# Copy workspace content
COPY . /app

# Install python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Install the project itself to ensure imports work correctly
RUN pip install .

# Expose server port matching app.py settings
EXPOSE 8080

# Execute server process
CMD ["python", "app.py"]
