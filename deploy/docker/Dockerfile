# syntax=docker/dockerfile:1
#
# One image for every agent-trader process; the command picks the role:
#   trader    python -u unified_market_agent.py           (default)
#   watchers  python -u watch_free_sources_modular.py
#   backend   python -m market_agent.backend
#
# Build from the repository root:
#   docker build -f deploy/docker/Dockerfile -t agent-trader:dev .
#
# No secrets are baked in: .dockerignore excludes .env*, and the signing key is
# mounted at run time as a file (HL_SECRET_KEY_FILE), never passed as a variable.
# The image runs with a read-only root filesystem; everything the processes
# write lives under the /app/runtime, /app/logs and /app/data volumes and /tmp.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/home/agent \
    MPLCONFIGDIR=/tmp/matplotlib

ARG APP_UID=10001
ARG APP_GID=10001
# SAFE-03 signer: its own user, and a group shared with the trader user for
# the signer socket (mode 0660) and the safety directory (halt file, read-only
# to the signer). The signer refuses a peer uid not in HL_SIGNER_ALLOWED_UIDS
# (compose sets it to APP_UID).
ARG SIGNER_UID=10002
ARG SIGN_GID=10003

RUN groupadd --system --gid "${APP_GID}" agent \
    && groupadd --system --gid "${SIGN_GID}" agent-trader-sign \
    && useradd --system --uid "${APP_UID}" --gid agent --groups agent-trader-sign \
       --home-dir /home/agent --create-home --shell /usr/sbin/nologin agent \
    && useradd --system --uid "${SIGNER_UID}" --gid agent-trader-sign --no-create-home \
       --home-dir /nonexistent --shell /usr/sbin/nologin signer

WORKDIR /app

# Dependencies first so code changes do not invalidate the pip layer.
# Install the fully resolved, hash-locked set: any package whose hash does not
# match requirements.lock (or any unpinned transitive dependency) fails the build.
COPY requirements.lock /app/requirements.lock
RUN pip install --no-cache-dir --require-hashes -r /app/requirements.lock

# Code is owned by root and read-only to the runtime user.
COPY . /app

RUN mkdir -p /app/runtime /app/logs /app/data /app/journal-ship \
    && chown agent:agent /app/runtime /app/logs /app/data \
    && chmod 0750 /app/runtime /app/logs /app/data \
    # The off-host journal sink: the trader ships the order journal and the
    # signer-journal-ship service (signer user) the signer journal into it.
    && chown agent:agent-trader-sign /app/journal-ship && chmod 2770 /app/journal-ship \
    # Mount points of the staging/production volumes. An empty named volume
    # takes the owner and mode of the image directory it is mounted on.
    && mkdir -p /app/safety /run/agent-trader-signer /var/lib/agent-trader-signer \
    && chown agent:agent-trader-sign /app/safety && chmod 2750 /app/safety \
    && chown signer:agent-trader-sign /run/agent-trader-signer && chmod 0750 /run/agent-trader-signer \
    && chown signer:agent-trader-sign /var/lib/agent-trader-signer && chmod 0700 /var/lib/agent-trader-signer

USER agent

VOLUME ["/app/runtime", "/app/logs", "/app/data"]

# 8080 backend API, 9310 trader /healthz, 9311 watchers /healthz
EXPOSE 8080 9310 9311

# The trader stops at its next loop boundary on SIGTERM; give it time
# (compose stop_grace_period / systemd TimeoutStopSec).
STOPSIGNAL SIGTERM

CMD ["python", "-u", "unified_market_agent.py"]
