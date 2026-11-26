# x86_64 + NVIDIA GPU (training / evaluation)
ARG BASE=ultralytics/ultralytics:latest
FROM ${BASE}
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
RUN pip install --no-cache-dir -e ".[geo,complex,download]"
WORKDIR /work
ENTRYPOINT ["sarvd"]
