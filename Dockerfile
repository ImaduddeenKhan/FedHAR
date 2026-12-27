FROM python:3.12-slim
WORKDIR /opt/fedhar
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir . && useradd --create-home runner
USER runner
WORKDIR /home/runner
ENTRYPOINT ["fedhar"]
CMD ["--help"]
