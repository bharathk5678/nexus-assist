FROM python:3.12-slim

WORKDIR /app

# 1. install the code and its libraries
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

# 2. sample data (invented) that the app reads from ./data
COPY data ./data

# 3. OpenShift runs pods as a random user, so give group 0 access
RUN mkdir -p reports && chgrp -R 0 /app && chmod -R g=u /app

ENV NEXUS_HOST=0.0.0.0 \
    NEXUS_PORT=8080 \
    PYTHONUNBUFFERED=1

USER 1001
EXPOSE 8080
CMD ["python", "-m", "nexus"]
