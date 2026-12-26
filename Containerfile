# vim: set filetype=dockerfile
# Release (Konflux) builds select the trimmed RHOAI base by passing the stage
# name `rhoai-flat` as BUILDER_BASE_IMAGE/RUNTIME_BASE_IMAGE from
# .konflux/build.args. Developer/CI builds use the defaults below and never
# build the rhoai-* stages (unreferenced stages are skipped), so they keep
# their original builder and minimal runtime images untouched.
# RHOAI_BASE_IMAGE defaults to the builder image so development and OpenShift
# CI builds never need access to the private RHOAI image, even when the
# builder eagerly resolves every stage's base. Hermetic builds set the pinned
# RHOAI image explicitly via .konflux/build.args.
ARG RHOAI_BASE_IMAGE=registry.redhat.io/rhel9/python-312@sha256:46f883684d02cef2a7abb0c4124f18308ad920018d76c5c56f130dae02bfed05
ARG BUILDER_BASE_IMAGE=registry.redhat.io/rhel9/python-312@sha256:46f883684d02cef2a7abb0c4124f18308ad920018d76c5c56f130dae02bfed05
ARG RUNTIME_BASE_IMAGE=registry.redhat.io/rhel9/python-312-minimal@sha256:804b928fd278fa03c2edf0352378eca73c8efcf665c6e0180e074340b9f22a50

FROM --platform=$BUILDPLATFORM registry.redhat.io/rust-builder-image/rust-rhel9:1.99.1@sha256:064c6dba006564ec348e5e2bf77da09992721e3e9c3406d14db4486e35f379cd AS rust-toolchain

# Trim RHOAI base content that OLS does not use — PROJ cartographic datasets,
# the gcc-toolset-14 parallel toolchain, and software GL drivers, roughly
# 1 GiB installed — and flatten to a single layer so the removed bytes do not
# stay in the base layer. dnf also removes packages that depend on the named
# groups (e.g. the PROJ and GDAL libraries, FFmpeg components, and GL-related
# libraries) — intentional, since nothing else in the image requires them.
# The removal is a no-op on bases without those packages. Referenced only by
# release builds (see the stage selection note at the top of this file).
FROM ${RHOAI_BASE_IMAGE} AS rhoai-base
USER 0
RUN set -eu; \
    if rpm -q proj-data >/dev/null 2>&1; then \
        dnf remove -y --setopt=clean_requirements_on_remove=False \
            "proj-data*" "gcc-toolset*" mesa-dri-drivers ; \
        dnf clean all ; \
    fi ; \
    # Preload jemalloc via /etc/ld.so.preload only where it exists (the RHOAI \
    # base); developer UBI bases lack it and ENV LD_PRELOAD would warn. \
    if [ -f /usr/lib64/libjemalloc.so.2 ]; then \
        printf '/usr/lib64/libjemalloc.so.2\n' > /etc/ld.so.preload ; \
    fi

FROM scratch AS rhoai-flat
COPY --from=rhoai-base / /
# FROM scratch drops the base image config. Mirror the RHOAI cpu-el9.8
# environment and user minus: the removed gcc-toolset PATH/PKG_CONFIG_PATH
# entries (their target directories no longer exist); UV_CONFIG_FILE (hermetic
# builds invoke uv fully explicitly with --no-index/--find-links, and the
# link-mode/compile-bytecode settings it carried are set via UV_* below in the
# stages that use them); and LD_PRELOAD (replaced by the conditional
# /etc/ld.so.preload written in the rhoai-base stage).
ENV container=oci \
    PYTHON=python3.12 \
    MPI_HOME=/usr/lib64/openmpi \
    APP_ROOT=/opt/app-root \
    HOME=/opt/app-root/src \
    PATH=/opt/app-root/src/bin:/opt/app-root/src/.local/bin:/opt/app-root/bin:/usr/local/sbin:/usr/local/bin:/usr/lib64/openmpi/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    VIRTUAL_ENV=/opt/app-root \
    PIP_NO_CACHE_DIR=off \
    UV_NO_CACHE=true \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    LANG=en_US.UTF-8 \
    LC_ALL=en_US.UTF-8 \
    PS1="(app-root) \w$ " \
    NEMO_TELEMETRY_ENABLED=false \
    CNB_USER_ID=1001 \
    CNB_GROUP_ID=0 \
    PIP_CONFIG_FILE=/opt/app-root/pip.conf
# Restore the base image labels that FROM scratch drops (keep in sync
# with the pinned base image; product stages below override their own).
# Source-revision metadata (vcs-ref, org.opencontainers.image.revision,
# git.commit, git.url, build-date) is deliberately NOT restored: those
# belong to the upstream wheels repo, and the Konflux build stamps the
# product's own revision and build date on release images.
LABEL authoritative-source-url="registry.redhat.io" \
      com.redhat.aiplatform.accelerator="cpu" \
      com.redhat.aiplatform.base_image="registry.redhat.io/rhel9-8-els/rhel:9.8-1795196789" \
      com.redhat.aiplatform.index_url="https://packages.redhat.com/api/pypi/public-rhai/rhoai/3.6/cpu-ubi9/simple/" \
      com.redhat.aiplatform.index_version="3.6" \
      com.redhat.aiplatform.legacy_image_version="3.6.0" \
      com.redhat.aiplatform.python="3.12" \
      com.redhat.aiplatform.repo_version="3.7" \
      com.redhat.component="rhai/base-image-cpu-rhel9-container" \
      com.redhat.license_terms="https://www.redhat.com/en/about/eulas#RHELAI" \
      cpe="cpe:/a:redhat:openshift_ai:3.6::el9" \
      description="Red Hat AI Base Image for CPU with index cpu-ubi9, Python 3.12, and AI repo 3.7" \
      distribution-scope="authoritative-source-only" \
      io.k8s.description="Red Hat AI Base Image for CPU with index cpu-ubi9, Python 3.12, and AI repo 3.7" \
      io.k8s.display-name="Red Hat AI Base Image for CPU" \
      io.openshift.tags="rhel9 cpu rhai/base-image-cpu-rhel9" \
      maintainer="Red Hat, Inc." \
      name="rhai/base-image-cpu-rhel9" \
      release="1797591642" \
      summary="Red Hat AI Base Image for CPU" \
      url="https://gitlab.com/redhat/rhel-ai/wheels/fondue" \
      vendor="Red Hat, Inc." \
      version="9.8"
USER 1001:0
WORKDIR /opt/app-root

FROM --platform=$BUILDPLATFORM ${BUILDER_BASE_IMAGE} AS builder
ARG BUILDER_DNF_COMMAND=dnf
ARG APP_ROOT=/app-root
ARG HERMETIC_BUILD=false

USER root

RUN ${BUILDER_DNF_COMMAND} install -y --nodocs --setopt=keepcache=0 --setopt=tsflags=nodocs \
    gcc gcc-c++ cmake

# UV_PYTHON_DOWNLOADS=0 : Disable Python interpreter downloads and use the system interpreter.
# UV_COMPILE_BYTECODE=0 : Disable bytecode compilation.
# UV_LINK_MODE=copy : Use copy mode for linking.
# MATURIN_NO_INSTALL_RUST=1 : Disable Rust installation.
ENV UV_COMPILE_BYTECODE=0 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    MATURIN_NO_INSTALL_RUST=1

# Build-only toolchain for Rust-backed Python wheels.
COPY --from=rust-toolchain /usr/local/share/rust/ /usr/local/share/rust/
ENV PATH="/usr/local/share/rust/bin:${PATH}"
RUN rustc --version && cargo --version

WORKDIR /app-root

# Step 1: Copy only dependency metadata (not source code).
# LICENSE and README.md are needed by hatchling for metadata resolution.
COPY pyproject.toml uv.lock .konflux/requirements.hashes.wheel.txt .konflux/requirements.hashes.source.txt .konflux/requirements.hermetic.txt .konflux/rank_bm25_version.py LICENSE README.md ./

# Step 2: Install dependencies only (cached unless pyproject.toml/uv.lock change).
# In hermetic builds PIP_FIND_LINKS and PIP_NO_INDEX are injected by Konflux.
RUN if [ "${HERMETIC_BUILD}" = "true" ]; then \
    pip install --no-cache-dir --no-index --find-links ${PIP_FIND_LINKS} uv && \
    uv venv && \
    for f in requirements.hashes.wheel.txt requirements.hashes.source.txt; do \
        sed -i '/^--index-url /d' "$f"; \
    done && \
    for sdist in ${PIP_FIND_LINKS}/rank_bm25-*.tar.gz; do \
        if [ -f "$sdist" ]; then \
            tmpdir=$(mktemp -d) && \
            tar -xzf "$sdist" -C "$tmpdir" && \
            setupdir=$(find "$tmpdir" -name setup.py -exec dirname {} \;) && \
            cp rank_bm25_version.py "$setupdir/version.py" && \
            (cd "$tmpdir" && tar -czf "$sdist" *) && \
            rm -rf "$tmpdir"; \
        fi; \
    done && \
    sed -i '/^rank-bm25/,/^[^ ]/{ /^rank-bm25/d; /^    --hash/d; }' requirements.hashes.source.txt && \
    uv pip install --python .venv/bin/python --no-cache --no-index --find-links ${PIP_FIND_LINKS} --no-deps -r requirements.hashes.wheel.txt -r requirements.hashes.source.txt rank-bm25 ;\
    else \
    pip install "uv>=0.8.15" && \
    uv sync --locked --no-dev --no-cache --no-install-project ;\
    fi

# Step 3: Copy source code (only this layer rebuilds on code changes).
COPY runner.py ./
COPY ols ./ols
COPY skills ./skills

# Step 4: Install the project package itself (non-hermetic only).
RUN if [ "${HERMETIC_BUILD}" != "true" ]; then \
    uv sync --locked --no-dev --no-cache ;\
    fi

# Add executables from .venv to system PATH
ENV PATH="/app-root/.venv/bin:$PATH"

# Pre-warm tiktoken encoding cache to a stable, version-agnostic location.
RUN src=$(find .venv/lib -path "*tiktoken_cache" -type d | head -1) && \
    mkdir -p /app-root/.tiktoken_cache && \
    if [ -n "$src" ]; then cp "$src"/[0-9a-f]* /app-root/.tiktoken_cache/; fi

# Verify all dependencies are installed correctly
RUN echo "Verifying dependencies installation..." && \
    pip check && \
    python -c "import yaml, fastapi, langchain, llama_index, uvicorn, pydantic" && \
    TIKTOKEN_CACHE_DIR=/app-root/.tiktoken_cache python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')" && \
    echo "All dependencies installed and verified successfully!"

# Step 5: Reassemble the BYOK embedding model safetensors from compressed chunks and validate.
COPY --chmod=775 embeddings_model ./embeddings_model
RUN cat embeddings_model/all-mpnet-base-v2/model.safetensors.tar.gz.* | \
      tar xzf - --no-same-owner -C embeddings_model/all-mpnet-base-v2 || \
    { echo "ERROR: failed to extract the BYOK embedding model" ; exit 1 ; } && \
    rm -f embeddings_model/all-mpnet-base-v2/model.safetensors.tar.gz.* && \
    python3 -c "import safetensors; safetensors.safe_open('embeddings_model/all-mpnet-base-v2/model.safetensors', framework='pt'); print('OK: all-mpnet-base-v2')" || \
    { echo "ERROR: corrupt BYOK embedding model safetensors file" ; exit 1 ; }

FROM ${RUNTIME_BASE_IMAGE}
ARG RUNTIME_DNF_COMMAND=microdnf
ARG APP_ROOT=/app-root

WORKDIR /app-root

USER root
RUN ${RUNTIME_DNF_COMMAND} update -y --nodocs && \
    ${RUNTIME_DNF_COMMAND} clean all

# PYTHONDONTWRITEBYTECODE 1 : disable the generation of .pyc
# PYTHONUNBUFFERED 1 : force the stdout and stderr streams to be unbuffered
# PYTHONCOERCECLOCALE 0, PYTHONUTF8 1 : skip legacy locales and use UTF-8 mode
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONCOERCECLOCALE=0 \
    PYTHONUTF8=1 \
    PYTHONIOENCODING=UTF-8 \
    LANG=en_US.UTF-8 \
    LLAMA_INDEX_CACHE_DIR=/app-root/.cache/llama_index \
    TIKTOKEN_CACHE_DIR=/app-root/.tiktoken_cache \
    HF_HOME=/app-root/.cache/huggingface \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

COPY --from=builder /app-root/.venv .venv
COPY --from=builder /app-root/.tiktoken_cache .tiktoken_cache
COPY ols ./ols
COPY skills ./skills
COPY runner.py /app-root/runner.py
COPY --chmod=775 --from=builder /app-root/embeddings_model ./embeddings_model

# Pre-populate HuggingFace cache so models can be loaded by ID with TRANSFORMERS_OFFLINE=1.
# Two cache trees are needed: the standard HF hub cache (used by huggingface_hub and
# transformers when no cache_dir override is given) and the llama_index cache (passed as
# cache_folder to SentenceTransformer by llama_index's HuggingFaceEmbedding wrapper).
RUN for cache_root in /app-root/.cache/huggingface/hub /app-root/.cache/llama_index; do \
      repo_dir="${cache_root}/models--sentence-transformers--all-mpnet-base-v2" && \
      mkdir -p "$repo_dir/snapshots/local" "$repo_dir/refs" && \
      printf '%s' "local" > "$repo_dir/refs/main" && \
      ln -sf /app-root/embeddings_model/all-mpnet-base-v2/* "$repo_dir/snapshots/local/" ; \
    done && \
    chown -R 1001:0 /app-root/.cache

# this directory is checked by ecosystem-cert-preflight-checks task in Konflux
COPY LICENSE /licenses/

# Add executables from .venv to system PATH
ENV PATH="/app-root/.venv/bin:$PATH"

# Run the application
EXPOSE 8080
EXPOSE 8443
ENTRYPOINT ["python", "runner.py"]

LABEL io.k8s.display-name="OpenShift LightSpeed Service" \
    io.k8s.description="AI-powered OpenShift Assistant Service." \
    io.openshift.tags="openshift-lightspeed,ols" \
    description="Red Hat OpenShift Lightspeed Service" \
    summary="Red Hat OpenShift Lightspeed Service" \
    com.redhat.component=openshift-lightspeed-service \
    name="openshift-lightspeed/lightspeed-service-api-rhel9" \
    cpe="cpe:/a:redhat:openshift_lightspeed:2::el9" \
    vendor="Red Hat, Inc."


# no-root user is checked in Konflux
USER 1001
