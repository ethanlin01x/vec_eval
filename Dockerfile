FROM python:3.12-slim

WORKDIR /app

# Install kubectl for K8s Metrics API (kubectl top) CPU/Memory monitoring
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates && \
    ARCH=$(dpkg --print-architecture) && \
    curl -fsSL "https://dl.k8s.io/release/$(curl -fsSL https://dl.k8s.io/release/stable.txt)/bin/linux/${ARCH}/kubectl" -o /usr/local/bin/kubectl && \
    chmod +x /usr/local/bin/kubectl && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml README.md ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY configs ./configs
RUN pip install --no-cache-dir --no-deps -e .

ENTRYPOINT ["vec-eval"]
CMD ["--help"]
