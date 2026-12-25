FROM python:3.12-slim AS build
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_NO_CACHE=1
WORKDIR /opt/streetops
RUN python -m pip install --no-cache-dir uv==0.12.18
COPY pyproject.toml uv.lock LICENSE ./
RUN uv sync --frozen --no-dev --no-install-project
COPY streetops/ ./streetops/
RUN uv sync --frozen --no-dev --no-editable

FROM python:3.12-slim
ENV PATH="/opt/streetops/.venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 STREETOPS_DATA=/var/lib/streetops STREETOPS_PORT=8797
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 streetops \
    && useradd --no-create-home --uid 10001 --gid streetops streetops \
    && install -d -m 700 -o streetops -g streetops /var/lib/streetops
COPY --from=build /opt/streetops/.venv /opt/streetops/.venv
USER 10001:10001
WORKDIR /var/lib/streetops
EXPOSE 8797
ENTRYPOINT ["streetops"]
CMD ["serve","--no-worker"]
