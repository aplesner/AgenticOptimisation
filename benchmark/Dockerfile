# Benchmark image: agent environment + verifier environment.
# Build with the REPO ROOT as context:  podman build -f benchmark/Dockerfile .
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl ca-certificates git ripgrep procps \
    && rm -rf /var/lib/apt/lists/*

# Node.js LTS (root-level install) — needed for the Codex CLI harness, which
# ships as an npm package (@openai/codex) wrapping a prebuilt binary.
RUN curl -fsSL https://deb.nodesource.com/setup_20.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*

# Codex CLI, installed globally as root so the `codex` binary lands on the
# default PATH (/usr/local/bin) for every user, including the non-root
# `agent` user created below — avoids per-user npm prefix/permission issues.
# TODO: pin a specific @openai/codex version once one is chosen for the benchmark.
RUN npm install -g @openai/codex

# Scientific stack for both the agent and the verifier.
# scipy >= 1.18 is required: the verifier executes the pinned multivariate.py
# against scipy's internal modules.
RUN pip install --no-cache-dir "numpy>=2.2" "scipy>=1.18" psutil pytest && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Benchmark code baked into the image (agent workspace is a mounted volume).
COPY benchmark/harness /bench/harness
COPY benchmark/verifier /bench/verifier
COPY original/multivariate.py /bench/original/multivariate.py
RUN chmod -R a+rX /bench

# Non-root user for the agent (claude --dangerously-skip-permissions refuses root).
RUN useradd -m agent
USER agent
RUN curl -fsSL https://claude.ai/install.sh | bash
# /usr/local/bin (npm's global bin dir, via NodeSource's nodejs package, and
# also where `codex` lands) is already on PATH by default in this base image;
# it's listed explicitly here for clarity/robustness across base image changes.
ENV PATH="/home/agent/.local/bin:/usr/local/bin:${PATH}"

# --- Not-yet-wired harnesses: placeholders only, install commands unknown. ---
# TODO(zcode): add root-level install for the `zcode` harness here, before
#   USER agent, once its install method is known.
# RUN <zcode install command>
#
# TODO(pi): add root-level install for the `pi` harness here, before
#   USER agent, once its install method is known.
# RUN <pi install command>
#
# TODO(cline): Cline is normally a VS Code extension; figure out whether a
#   headless/CLI mode exists before wiring it in here.
# RUN <cline install command>
# --- end placeholders ---

# Provider auth is NOT baked into the image. Pass credentials at `podman run`
# time via -e, e.g.:
#   -e ANTHROPIC_API_KEY=... -e CLAUDE_CODE_OAUTH_TOKEN=...
#   -e OPENAI_API_KEY=...    -e OPENROUTER_API_KEY=...
#   -e ZHIPUAI_API_KEY=...

WORKDIR /workspace
