#!/bin/bash
# Verify that Konflux hermetic build hash files are in sync with uv.lock.
# Catches PRs that update pyproject.toml/uv.lock without updating hash files.
set -euo pipefail

SOURCE_HASH_FILE=".konflux/requirements.hashes.source.txt"
WHEEL_HASH_FILE=".konflux/requirements.hashes.wheel.txt"

# Packages in uv.lock runtime that are legitimately absent from hash files.
# Keep this list minimal — a growing allowlist is a red flag.
EXPECTED_MISSING=(
    # Platform-specific (not built for linux x86_64)
    pywin32

    # Transitive deps resolved differently by uv export vs uv pip compile
    # (extras, conditional markers, RHOAI overrides)
    cloudpickle
    httpx2_jsfetch
)

log() { echo "==> $*"; }

# PEP 503 normalization: lowercase, collapse [-_.]+ to single underscore
normalize_names() {
    sed 's/ *==.*//' | tr '[:upper:]' '[:lower:]' | sed 's/[-_.]\{1,\}/_/g' | sort -u
}

# --- Extract runtime packages from uv.lock ---
log "Exporting runtime dependencies from uv.lock"
UV_REQUIREMENTS=$(uv export --locked --no-dev --no-editable --no-header --no-annotate --format requirements.txt)
# Base must be prefetched from the exact sdist pinned in uv.lock.
BASE_PIN=$(uv run --no-sync python scripts/core_pin.py)
read -r _ BASE_HASH BASE_FILE <<< "$BASE_PIN"
BASE_VERSION=${BASE_FILE#lightspeed_agent_base-}
BASE_VERSION=${BASE_VERSION%.tar.gz}
BASE_SOURCE=$(awk '/^lightspeed-agent-base==/ { in_pin=1 } in_pin { sub(/ *\\$/, ""); for(i=1;i<=NF;i++) print $i; if ($0 !~ /^ / && NF>1) in_pin=0; else if ($1 ~ /^--hash=/) in_pin=0 }' "$SOURCE_HASH_FILE" | paste -sd ' ' -)
if [[ "$BASE_SOURCE" != "lightspeed-agent-base==$BASE_VERSION --hash=$BASE_HASH" ]]; then
    echo "ERROR: Hermeto Base sdist pin differs from uv.lock." >&2
    exit 1
fi
UV_RUNTIME=$(grep -E '^[a-zA-Z0-9]' <<< "$UV_REQUIREMENTS" | normalize_names)
UV_COUNT=$(echo "$UV_RUNTIME" | wc -l | tr -d ' ')

# --- Validate hash files exist ---
for hash_file in "$SOURCE_HASH_FILE" "$WHEEL_HASH_FILE"; do
    if [[ ! -r "$hash_file" ]]; then
        echo "ERROR: required hash file is missing or unreadable: $hash_file" >&2
        exit 1
    fi
done

# --- requirements-build.txt must stay PyPI-only (no leaked RHOAI --index-url) ---
BUILD_REQ_FILE=".konflux/requirements-build.txt"
if [[ -r "$BUILD_REQ_FILE" ]] && grep -qE '^--index-url ' "$BUILD_REQ_FILE"; then
    echo "ERROR: $BUILD_REQ_FILE must not contain --index-url." >&2
    echo "Build deps come from public PyPI; the resolver writes this file index-free." >&2
    echo "Fix: rerun 'make bump' — it scrubs the uv index configuration itself." >&2
    echo "See docs/update-requirements.md." >&2
    grep -E '^--index-url ' "$BUILD_REQ_FILE" | sed 's/^/  /' >&2
    exit 1
fi

# --- Extract packages from all three hash files ---
log "Parsing hash files"
HASH_PKGS=$( {
    grep -E '^[a-zA-Z0-9]' "$SOURCE_HASH_FILE"
    grep -E '^[a-zA-Z0-9]' "$WHEEL_HASH_FILE"
} | normalize_names)
HASH_COUNT=$(echo "$HASH_PKGS" | grep -c . || true)

# Hermeto's binary.packages setting applies across *all* requirements files.
# Listing a PyPI source package there makes Hermeto fetch its wheel instead,
# even when it is listed in requirements.hashes.source.txt.
SOURCE_PKGS=$(grep -E '^[a-zA-Z0-9]' "$SOURCE_HASH_FILE" | normalize_names)
for tekton_file in .tekton/lightspeed-service-pull-request.yaml .tekton/lightspeed-service-push.yaml; do
    if [[ ! -r "$tekton_file" ]]; then
        echo "ERROR: required pipeline is missing or unreadable: $tekton_file" >&2
        exit 1
    fi
    BINARY_PKGS=$(grep -oE '"packages": "[^"]+"' "$tekton_file" \
        | sed -E 's/^"packages": "//; s/"$//' | tr ',' '\n' | normalize_names)
    SOURCE_AS_BINARY=$(comm -12 <(echo "$SOURCE_PKGS") <(echo "$BINARY_PKGS"))
    if [[ -n "$SOURCE_AS_BINARY" ]]; then
        echo "ERROR: $tekton_file requests PyPI source packages as binary wheels:" >&2
        echo "$SOURCE_AS_BINARY" | sed 's/^/  - /' >&2
        echo "Remove these from binary.packages (or rerun 'make bump')." >&2
        exit 1
    fi
done

# --- Build allowlist set ---
ALLOW_SET=$(printf '%s\n' "${EXPECTED_MISSING[@]}" | normalize_names)
ALLOW_COUNT=$(echo "$ALLOW_SET" | grep -c . || true)

# --- Compute missing = (uv_runtime - hash_pkgs - allowlist) ---
MISSING=$(comm -23 <(echo "$UV_RUNTIME") <(echo "$HASH_PKGS") \
    | comm -23 - <(echo "$ALLOW_SET"))
MISSING_COUNT=$(echo "$MISSING" | grep -c . || true)
COVERED=$((HASH_COUNT + ALLOW_COUNT))

# --- Check for stale allowlist entries ---
STALE=$(
    {
        comm -23 <(echo "$ALLOW_SET") <(echo "$UV_RUNTIME")
        comm -12 <(echo "$ALLOW_SET") <(echo "$HASH_PKGS")
    } | sed '/^$/d' | sort -u
)
STALE_COUNT=$(echo "$STALE" | grep -c . || true)

# --- Report ---
log "$UV_COUNT runtime packages in uv.lock, $ALLOW_COUNT allowlisted, $HASH_COUNT in hash files"

EXIT_CODE=0

if [[ $MISSING_COUNT -gt 0 ]]; then
    echo ""
    echo "ERROR: $MISSING_COUNT package(s) in uv.lock but NOT in any hash file or allowlist:"
    echo "$MISSING" | sed 's/^/  - /'
    echo ""
    echo "Fix: run 'make bump' or surgically add the missing packages."
    echo "See CLAUDE.md for the surgical approach."
    EXIT_CODE=1
fi

if [[ $STALE_COUNT -gt 0 ]]; then
    echo ""
    echo "ERROR: $STALE_COUNT allowlist entry/entries no longer in uv.lock (stale):"
    echo "$STALE" | sed 's/^/  - /'
    echo ""
    echo "Fix: remove stale entries from EXPECTED_MISSING in this script."
    EXIT_CODE=1
fi

if [[ $EXIT_CODE -eq 0 ]]; then
    log "All runtime packages accounted for."
fi

exit $EXIT_CODE
