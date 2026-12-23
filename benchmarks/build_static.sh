#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_BIN="${SEFFLE_STATIC_OUT:-$HOME/.local/bin/seffle-musl}"

# Auto-detect working Docker socket if DOCKER_HOST is not set
if [ -z "${DOCKER_HOST:-}" ]; then
  for sock in \
    /var/run/docker.sock \
    /mnt/wsl/docker-desktop/shared-sockets/guest-services/docker.proxy.sock \
    /mnt/wsl/docker-desktop/shared-sockets/host-services/docker.proxy.sock; do
    if [ -S "$sock" ] && DOCKER_HOST="unix://$sock" docker info >/dev/null 2>&1; then
      export DOCKER_HOST="unix://$sock"
      echo "Using DOCKER_HOST=$DOCKER_HOST"
      break
    fi
  done
fi

if ! docker info >/dev/null 2>&1; then
  echo "ERROR: Could not connect to a working Docker daemon" >&2
  exit 1
fi

echo "=== Building static musl seffle binary (--cpus=2 --memory=3g) ==="
mkdir -p "$(dirname "$OUT_BIN")"
docker run --rm \
  --cpus=2 \
  --memory=3g \
  -e CARGO_BUILD_JOBS=2 \
  -e CARGO_TARGET_DIR=/cache/target \
  -e RUSTFLAGS="-C target-feature=+crt-static" \
  -v "$REPO:/src:ro" \
  -v seffle-musl-cache:/cache \
  -v "$(dirname "$OUT_BIN"):/out" \
  rust:1-alpine \
  sh -c '
    set -eu
    apk add --no-cache musl-dev >/dev/null
    mkdir -p /build
    cp -r /src/Cargo.toml /src/Cargo.lock /src/src /build/
    cd /build
    cargo build --release --locked --bin seffle
    cp /cache/target/release/seffle /out/seffle-musl
    chmod +x /out/seffle-musl
  '

mkdir -p "$REPO/benchmarks/bin"
cp "$OUT_BIN" "$REPO/benchmarks/bin/seffle-musl"
chmod +x "$REPO/benchmarks/bin/seffle-musl"
sha256sum "$OUT_BIN" "$REPO/benchmarks/bin/seffle-musl" || true
file "$OUT_BIN" || true
ls -lh "$OUT_BIN"
