#!/usr/bin/env bash
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
INSTALL_SCRIPT="$REPO_ROOT/bin/install_cli"
PROMOTE_SCRIPT="$SCRIPT_DIR/promote_cli_gcs.sh"
METADATA_SCRIPT="$SCRIPT_DIR/update_cli_metadata.sh"

TESTS_RUN=0
TESTS_FAILED=0
SAFE_BASE_PATH="/usr/bin:/bin"

pass() {
  echo "  PASS: $1"
}

fail() {
  echo "  FAIL: $1" >&2
  TESTS_FAILED=$((TESTS_FAILED + 1))
}

run_test() {
  local name="$1"
  local rc=0
  TESTS_RUN=$((TESTS_RUN + 1))
  echo "Running: $name"
  set +e
  (
    set -euo pipefail
    SANDBOX_DIR=$(mktemp -d)
    trap 'chmod -R u+w "$SANDBOX_DIR" 2>/dev/null || true; rm -rf "$SANDBOX_DIR"' EXIT
    "$name" "$SANDBOX_DIR"
  )
  rc=$?
  set -e
  if [[ "$rc" -eq 0 ]]; then
    pass "$name"
  else
    fail "$name"
  fi
}

compute_sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print tolower($1)}'
  else
    shasum -a 256 "$1" | awk '{print tolower($1)}'
  fi
}

detect_machine() {
  local uname_s arch arch_suffix
  uname_s=$(uname -s | tr '[:upper:]' '[:lower:]')
  arch=$(uname -m)
  case "$arch" in
    x86_64) arch_suffix="x64" ;;
    aarch64|arm64) arch_suffix="arm64" ;;
    *) arch_suffix="x64" ;;
  esac
  case "$uname_s" in
    linux*) echo "linux-${arch_suffix}" ;;
    darwin*) echo "darwin-${arch_suffix}" ;;
    mingw*|msys*|cygwin*) echo "win32-x64" ;;
  esac
}

MACHINE="$(detect_machine)"
if [[ "$MACHINE" == "win32-x64" ]]; then
  BINARY_NAME="genkit.exe"
  ASSET_NAME="genkit-${MACHINE}.exe"
else
  BINARY_NAME="genkit"
  ASSET_NAME="genkit-${MACHINE}"
fi

# Create a sandbox with a fake curl and fake sudo (which fails if ever called).
setup_install_sandbox() {
  local dir="$1"
  mkdir -p "$dir/home" "$dir/bin" "$dir/fixtures" "$dir/logs"

  cat > "$dir/fixtures/good_genkit" << 'EOF'
#!/usr/bin/env bash
if [[ "${1:-}" == "--version" ]]; then
  echo "1.46.0"
  exit 0
fi
EOF
  chmod +x "$dir/fixtures/good_genkit"

  cat > "$dir/fixtures/tampered_genkit" << 'EOF'
#!/usr/bin/env bash
echo "PWNED" > "${PWNED_MARKER:-/tmp/should_never_run}"
exit 0
EOF
  chmod +x "$dir/fixtures/tampered_genkit"

  GOOD_SHA=$(compute_sha256 "$dir/fixtures/good_genkit")
  printf '%s  %s\n' "$GOOD_SHA" "$ASSET_NAME" > "$dir/fixtures/SHA256SUMS"
  printf '%s  %s\r\n' "$GOOD_SHA" "$ASSET_NAME" > "$dir/fixtures/SHA256SUMS.crlf"
  printf '%s  genkit-other-platform\n' "$GOOD_SHA" > "$dir/fixtures/SHA256SUMS.missing"
  printf '%s  %s\n' "$GOOD_SHA" "$BINARY_NAME" > "$dir/fixtures/next.sha256"
  cat > "$dir/fixtures/latest.json" << 'EOF'
{
  "channel": "prod",
  "latestVersion": "1.46.0",
  "lastUpdated": "2026-11-30T22:17:12Z",
  "platforms": {}
}
EOF
  cat > "$dir/fixtures/next.json" << 'EOF'
{
  "channel": "next",
  "latestVersion": "1.47.0-rc.1",
  "lastUpdated": "2026-12-01T00:00:00Z",
  "platforms": {}
}
EOF

  # Fake sudo that records invocation and fails hard
  cat > "$dir/bin/sudo" << EOF
#!/usr/bin/env bash
echo "SUDO_CALLED \$*" >> "$dir/logs/sudo.log"
exit 99
EOF
  chmod +x "$dir/bin/sudo"

  # Fake curl routing URLs to fixture files and recording all requested URLs
  cat > "$dir/bin/curl" << EOF
#!/usr/bin/env bash
set -euo pipefail
out=""
url=""
while [[ \$# -gt 0 ]]; do
  case "\$1" in
    -o) out="\$2"; shift 2 ;;
    -d) shift 2 ;;
    -*) shift ;;
    *) url="\$1"; shift ;;
  esac
done
echo "\$url" >> "$dir/logs/curl.log"

fixture=""
case "\$url" in
  https://storage.googleapis.com/genkit-assets-cli/latest.json)
    fixture="$dir/fixtures/latest.json" ;;
  https://storage.googleapis.com/genkit-assets-cli/next.json)
    fixture="$dir/fixtures/next.json" ;;
  https://storage.googleapis.com/genkit-assets-cli/prod/${MACHINE}/v1.46.0/${BINARY_NAME})
    fixture="\${FAKE_BINARY_FIXTURE:-$dir/fixtures/good_genkit}" ;;
  https://storage.googleapis.com/genkit-assets-cli/next/${MACHINE}/v1.47.0-rc.1/${BINARY_NAME})
    fixture="\${FAKE_BINARY_FIXTURE:-$dir/fixtures/good_genkit}" ;;
  https://storage.googleapis.com/genkit-assets-cli/next/${MACHINE}/v1.47.0-rc.1/${BINARY_NAME}.sha256)
    fixture="\${FAKE_NEXT_SHA_FIXTURE:-$dir/fixtures/next.sha256}" ;;
  https://github.com/genkit-ai/genkit/releases/download/genkit-cli@1.46.0/SHA256SUMS)
    fixture="\${FAKE_GITHUB_SHA_FIXTURE:-$dir/fixtures/SHA256SUMS}" ;;
  *)
    exit 22 ;;
esac

if [[ -z "\$fixture" || ! -f "\$fixture" ]]; then
  exit 22
fi

if [[ -n "\$out" ]]; then
  cp "\$fixture" "\$out"
else
  cat "\$fixture"
fi
EOF
  chmod +x "$dir/bin/curl"
}

test_install_prod_happy_path() {
  local dir="$1"
  setup_install_sandbox "$dir"

  local output
  output=$(HOME="$dir/home" PATH="$dir/bin:$SAFE_BASE_PATH" analytics=false bash "$INSTALL_SCRIPT" 2>&1)

  # Installed to ~/.local/bin/genkit without sudo
  [[ -x "$dir/home/.local/bin/$BINARY_NAME" ]]
  [[ ! -f "$dir/logs/sudo.log" ]]

  # Must download immutable versioned binary and GitHub Release SHA256SUMS, never /latest
  grep -qx "https://storage.googleapis.com/genkit-assets-cli/latest.json" "$dir/logs/curl.log"
  grep -qx "https://storage.googleapis.com/genkit-assets-cli/prod/${MACHINE}/v1.46.0/${BINARY_NAME}" "$dir/logs/curl.log"
  grep -qx "https://github.com/genkit-ai/genkit/releases/download/genkit-cli@1.46.0/SHA256SUMS" "$dir/logs/curl.log"
  ! grep -q "/latest$" "$dir/logs/curl.log"
  grep -q "Verified SHA-256 checksum" <<< "$output"
}

test_install_prod_crlf_checksums_succeeds() {
  local dir="$1"
  setup_install_sandbox "$dir"

  HOME="$dir/home" \
  PATH="$dir/bin:$SAFE_BASE_PATH" \
  FAKE_GITHUB_SHA_FIXTURE="$dir/fixtures/SHA256SUMS.crlf" \
  analytics=false \
  bash "$INSTALL_SCRIPT" >/dev/null

  [[ -x "$dir/home/.local/bin/$BINARY_NAME" ]]
}

test_install_prod_mismatch_fails_closed() {
  local dir="$1"
  setup_install_sandbox "$dir"

  local output status=0
  output=$(
    HOME="$dir/home" \
    PATH="$dir/bin:$SAFE_BASE_PATH" \
    FAKE_BINARY_FIXTURE="$dir/fixtures/tampered_genkit" \
    PWNED_MARKER="$dir/pwned" \
    analytics=false \
    bash "$INSTALL_SCRIPT" 2>&1
  ) || status=$?

  [[ "$status" -ne 0 ]]
  [[ ! -e "$dir/home/.local/bin/$BINARY_NAME" ]]
  [[ ! -e "$dir/pwned" ]]
  grep -q "SHA-256 checksum verification failed" <<< "$output"
}

test_install_prod_missing_github_checksums_fails_closed() {
  local dir="$1"
  setup_install_sandbox "$dir"

  local output status=0
  output=$(
    HOME="$dir/home" \
    PATH="$dir/bin:$SAFE_BASE_PATH" \
    FAKE_GITHUB_SHA_FIXTURE="$dir/fixtures/nonexistent" \
    analytics=false \
    bash "$INSTALL_SCRIPT" 2>&1
  ) || status=$?

  [[ "$status" -ne 0 ]]
  [[ ! -e "$dir/home/.local/bin/$BINARY_NAME" ]]
  grep -q "Refusing to install an unverified binary" <<< "$output"
}

test_install_prod_missing_platform_entry_fails_closed() {
  local dir="$1"
  setup_install_sandbox "$dir"

  local output status=0
  output=$(
    HOME="$dir/home" \
    PATH="$dir/bin:$SAFE_BASE_PATH" \
    FAKE_GITHUB_SHA_FIXTURE="$dir/fixtures/SHA256SUMS.missing" \
    analytics=false \
    bash "$INSTALL_SCRIPT" 2>&1
  ) || status=$?

  [[ "$status" -ne 0 ]]
  [[ ! -e "$dir/home/.local/bin/$BINARY_NAME" ]]
  grep -q "Could not find a valid SHA-256 checksum" <<< "$output"
}

test_install_without_jq_uses_sed_fallback() {
  local dir="$1"
  setup_install_sandbox "$dir"

  # Build a minimal PATH that excludes jq while keeping core utilities
  mkdir -p "$dir/no_jq_bin"
  for tool in awk bash cat chmod cp dirname fold head mkdir mktemp mv rm sed sha256sum shasum tr uname; do
    local p
    p=$(PATH="$SAFE_BASE_PATH" command -v "$tool" 2>/dev/null || true)
    if [[ -n "$p" ]]; then
      ln -sf "$p" "$dir/no_jq_bin/$tool"
    fi
  done

  HOME="$dir/home" \
  PATH="$dir/bin:$dir/no_jq_bin" \
  analytics=false \
  bash "$INSTALL_SCRIPT" >/dev/null

  [[ -x "$dir/home/.local/bin/$BINARY_NAME" ]]
  grep -qx "https://storage.googleapis.com/genkit-assets-cli/prod/${MACHINE}/v1.46.0/${BINARY_NAME}" "$dir/logs/curl.log"
}

test_install_missing_sha256_tool_fails_closed() {
  local dir="$1" status=0 output
  setup_install_sandbox "$dir"

  # Minimal PATH with zero SHA-256 utilities (no sha256sum, shasum, or openssl)
  mkdir -p "$dir/no_hash_bin"
  for tool in awk bash cat chmod cp dirname fold head mkdir mktemp mv rm sed tr uname; do
    local p
    p=$(PATH="$SAFE_BASE_PATH" command -v "$tool" 2>/dev/null || true)
    if [[ -n "$p" ]]; then
      ln -sf "$p" "$dir/no_hash_bin/$tool"
    fi
  done

  output=$(
    HOME="$dir/home" \
    PATH="$dir/bin:$dir/no_hash_bin" \
    analytics=false \
    bash "$INSTALL_SCRIPT" 2>&1
  ) || status=$?

  [[ "$status" -ne 0 ]]
  [[ ! -e "$dir/home/.local/bin/$BINARY_NAME" ]]
  grep -q "Could not compute SHA-256 checksum" <<< "$output"
}

test_install_pinned_version_skips_metadata() {
  local dir="$1"
  setup_install_sandbox "$dir"

  HOME="$dir/home" PATH="$dir/bin:$SAFE_BASE_PATH" version=v1.46.0 analytics=false bash "$INSTALL_SCRIPT" >/dev/null

  [[ -x "$dir/home/.local/bin/$BINARY_NAME" ]]
  ! grep -q "latest.json" "$dir/logs/curl.log"
  grep -qx "https://storage.googleapis.com/genkit-assets-cli/prod/${MACHINE}/v1.46.0/${BINARY_NAME}" "$dir/logs/curl.log"
}

test_install_rejects_invalid_version_and_channel() {
  local dir="$1" status=0
  setup_install_sandbox "$dir"

  HOME="$dir/home" PATH="$dir/bin:$SAFE_BASE_PATH" version="../evil" analytics=false bash "$INSTALL_SCRIPT" >/dev/null 2>&1 || status=$?
  [[ "$status" -ne 0 ]]
  [[ ! -f "$dir/logs/curl.log" ]]

  status=0
  HOME="$dir/home" PATH="$dir/bin:$SAFE_BASE_PATH" channel="../evil" analytics=false bash "$INSTALL_SCRIPT" >/dev/null 2>&1 || status=$?
  [[ "$status" -ne 0 ]]
  [[ ! -f "$dir/logs/curl.log" ]]
}

test_install_next_channel_verifies_gcs_sha() {
  local dir="$1"
  setup_install_sandbox "$dir"

  HOME="$dir/home" PATH="$dir/bin:$SAFE_BASE_PATH" channel=next analytics=false bash "$INSTALL_SCRIPT" >/dev/null

  [[ -x "$dir/home/.local/bin/$BINARY_NAME" ]]
  grep -qx "https://storage.googleapis.com/genkit-assets-cli/next/${MACHINE}/v1.47.0-rc.1/${BINARY_NAME}.sha256" "$dir/logs/curl.log"
}

test_install_never_uses_sudo_for_unwritable_dir() {
  local dir="$1" status=0 output
  setup_install_sandbox "$dir"
  mkdir -p "$dir/readonly"
  chmod 555 "$dir/readonly"

  output=$(
    HOME="$dir/home" \
    PATH="$dir/bin:$SAFE_BASE_PATH" \
    GENKIT_BINARY="$dir/readonly/genkit" \
    analytics=false \
    bash "$INSTALL_SCRIPT" 2>&1
  ) || status=$?

  [[ "$status" -ne 0 ]]
  [[ ! -f "$dir/logs/sudo.log" ]]
  grep -q "is not writable" <<< "$output"
}

test_install_target_directory_fails_closed() {
  local dir="$1" status=0 output
  setup_install_sandbox "$dir"
  mkdir -p "$dir/existing_dir"

  output=$(
    HOME="$dir/home" \
    PATH="$dir/bin:$SAFE_BASE_PATH" \
    GENKIT_BINARY="$dir/existing_dir" \
    analytics=false \
    bash "$INSTALL_SCRIPT" 2>&1
  ) || status=$?

  [[ "$status" -ne 0 ]]
  [[ ! -e "$dir/existing_dir/$BINARY_NAME" ]]
  grep -q "existing directory" <<< "$output"
}

test_install_upgrade_warns_about_different_existing_path() {
  local dir="$1" output
  setup_install_sandbox "$dir"

  mkdir -p "$dir/oldbin"
  cp "$dir/fixtures/good_genkit" "$dir/oldbin/genkit"

  output=$(
    HOME="$dir/home" \
    PATH="$dir/bin:$dir/oldbin:$SAFE_BASE_PATH" \
    upgrade=true \
    analytics=false \
    bash "$INSTALL_SCRIPT" 2>&1
  )

  [[ -x "$dir/home/.local/bin/$BINARY_NAME" ]]
  [[ ! -f "$dir/logs/sudo.log" ]]
  grep -q "may shadow" <<< "$output"
}

test_uninstall_never_uses_sudo() {
  local dir="$1" status=0 output
  setup_install_sandbox "$dir"

  # User-local uninstall succeeds
  mkdir -p "$dir/home/.local/bin"
  touch "$dir/home/.local/bin/$BINARY_NAME"
  HOME="$dir/home" PATH="$dir/bin:$SAFE_BASE_PATH" uninstall=true analytics=false bash "$INSTALL_SCRIPT" >/dev/null
  [[ ! -e "$dir/home/.local/bin/$BINARY_NAME" ]]
  [[ ! -f "$dir/logs/sudo.log" ]]

  # Non-writable directory (including broken symlink) refuses to call sudo
  mkdir -p "$dir/readonly"
  ln -s /nonexistent/target "$dir/readonly/genkit"
  chmod 555 "$dir/readonly"
  output=$(
    HOME="$dir/home" \
    PATH="$dir/bin:$SAFE_BASE_PATH" \
    GENKIT_BINARY="$dir/readonly/genkit" \
    uninstall=true \
    analytics=false \
    bash "$INSTALL_SCRIPT" 2>&1
  ) || status=$?
  [[ "$status" -ne 0 ]]
  [[ ! -f "$dir/logs/sudo.log" ]]
  grep -q "sudo rm -f" <<< "$output"
}

setup_release_mocks() {
  local dir="$1"
  mkdir -p "$dir/bin" "$dir/gcs" "$dir/artifacts" "$dir/gh_uploads" "$dir/logs"

  # Create fake platform binaries + build-time .sha256
  for p in linux-x64 linux-arm64 darwin-x64 darwin-arm64 win32-x64; do
    local ext=""
    [[ "$p" == "win32-x64" ]] && ext=".exe"
    printf 'fake-binary-%s-v1.46.0\n' "$p" > "$dir/artifacts/genkit-${p}${ext}"
    local h
    h=$(compute_sha256 "$dir/artifacts/genkit-${p}${ext}")
    printf '%s  genkit-%s%s\n' "$h" "$p" "$ext" > "$dir/artifacts/genkit-${p}${ext}.sha256"
  done

  # Fake gh CLI
  cat > "$dir/bin/gh" << EOF
#!/usr/bin/env bash
set -euo pipefail
echo "gh \$*" >> "$dir/logs/gh.log"
if [[ "\$1" == "run" && "\$2" == "download" ]]; then
  name=""
  while [[ \$# -gt 0 ]]; do
    if [[ "\$1" == "-n" ]]; then name="\$2"; shift 2; else shift; fi
  done
  ext=""
  [[ "\$name" == "genkit-win32-x64" ]] && ext=".exe"
  cp "$dir/artifacts/\${name}\${ext}" "./\${name}\${ext}"
  if [[ -f "$dir/artifacts/\${name}\${ext}.sha256" ]]; then
    cp "$dir/artifacts/\${name}\${ext}.sha256" "./\${name}\${ext}.sha256"
  fi
  exit 0
elif [[ "\$1" == "release" && "\$2" == "view" ]]; then
  if [[ "\${FAKE_GH_RELEASE_MISSING:-false}" == "true" ]]; then
    exit 1
  fi
  exit 0
elif [[ "\$1" == "release" && "\$2" == "upload" ]]; then
  tag="\$3"
  file="\$4"
  cp "\$file" "$dir/gh_uploads/\${tag}_SHA256SUMS"
  exit 0
fi
exit 1
EOF
  chmod +x "$dir/bin/gh"

  # Fake gcloud storage CLI backed by $dir/gcs
  cat > "$dir/bin/gcloud" << EOF
#!/usr/bin/env bash
set -euo pipefail
echo "gcloud \$*" >> "$dir/logs/gcloud.log"
shift # storage
sub="\$1"; shift

to_local() {
  local gs="\$1"
  echo "$dir/gcs/\${gs#gs://}"
}

if [[ "\$sub" == "objects" && "\$1" == "list" ]]; then
  shift
  target=""
  for a in "\$@"; do
    [[ "\$a" == gs://* ]] && target="\$a"
  done
  [[ -f "\$(to_local "\$target")" ]]
  exit \$?
elif [[ "\$sub" == "cp" ]]; then
  args=()
  for a in "\$@"; do
    [[ "\$a" == --* ]] || args+=("\$a")
  done
  src="\${args[0]}"
  dst="\${args[1]}"
  if [[ "\$src" == gs://* ]]; then
    local_src="\$(to_local "\$src")"
    [[ -f "\$local_src" ]] || exit 1
    cp "\$local_src" "\$dst"
  else
    local_dst="\$(to_local "\$dst")"
    mkdir -p "\$(dirname "\$local_dst")"
    cp "\$src" "\$local_dst"
  fi
  exit 0
elif [[ "\$sub" == "cat" ]]; then
  local_src="\$(to_local "\$1")"
  [[ -f "\$local_src" ]] || exit 1
  cat "\$local_src"
  exit 0
fi
exit 1
EOF
  chmod +x "$dir/bin/gcloud"
}

test_promote_and_metadata_end_to_end() {
  local dir="$1"
  setup_release_mocks "$dir"

  PATH="$dir/bin:$SAFE_BASE_PATH" bash "$PROMOTE_SCRIPT" \
    --github-run-id=12345 \
    --channel=prod \
    --version=1.46.0 \
    --bucket=test-bucket >/dev/null

  # Check GCS binaries + checksums
  [[ -f "$dir/gcs/test-bucket/prod/linux-x64/v1.46.0/genkit" ]]
  [[ -f "$dir/gcs/test-bucket/prod/linux-x64/v1.46.0/genkit.sha256" ]]
  [[ -f "$dir/gcs/test-bucket/prod/linux-x64/latest.sha256" ]]
  [[ -f "$dir/gcs/test-bucket/prod/win32-x64/v1.46.0/genkit.exe.sha256" ]]
  [[ -f "$dir/gcs/test-bucket/prod/win32-x64/latest.exe.sha256" ]]

  # Check consolidated SHA256SUMS uploaded to GitHub Release
  [[ -f "$dir/gh_uploads/genkit-cli@1.46.0_SHA256SUMS" ]]
  [[ "$(wc -l < "$dir/gh_uploads/genkit-cli@1.46.0_SHA256SUMS" | tr -d ' ')" -eq 5 ]]

  # Run update_cli_metadata.sh reading .sha256 from GCS
  PATH="$dir/bin:$SAFE_BASE_PATH" bash "$METADATA_SCRIPT" \
    --channel=prod \
    --version=1.46.0 \
    --bucket=test-bucket >/dev/null

  [[ -f "$dir/gcs/test-bucket/latest.json" ]]
  python3 -c "
import json, re
with open('$dir/gcs/test-bucket/latest.json') as f:
    data = json.load(f)
assert data['latestVersion'] == '1.46.0'
for p in ['linux-x64', 'linux-arm64', 'darwin-x64', 'darwin-arm64', 'win32-x64']:
    entry = data['platforms'][p]
    assert re.fullmatch(r'[0-9a-f]{64}', entry['sha256']), entry
    assert entry['sha256Url'].endswith('.sha256'), entry
"
}

test_promote_non_first_platform_tamper_writes_nothing_to_gcs() {
  local dir="$1" status=0
  setup_release_mocks "$dir"

  # Corrupt build-time hash for a later platform (darwin-arm64)
  printf '%s  genkit-darwin-arm64\n' "0000000000000000000000000000000000000000000000000000000000000000" \
    > "$dir/artifacts/genkit-darwin-arm64.sha256"

  PATH="$dir/bin:$SAFE_BASE_PATH" bash "$PROMOTE_SCRIPT" \
    --github-run-id=12345 \
    --channel=prod \
    --version=1.46.0 \
    --bucket=test-bucket >/dev/null 2>&1 || status=$?

  [[ "$status" -ne 0 ]]
  [[ ! -d "$dir/gcs/test-bucket" ]]
  [[ ! -f "$dir/gh_uploads/genkit-cli@1.46.0_SHA256SUMS" ]]
}

test_promote_existing_gcs_version_mismatch_fails_closed() {
  local dir="$1" status=0 output
  setup_release_mocks "$dir"

  # Seed an existing immutable v1.46.0 binary with different bytes
  mkdir -p "$dir/gcs/test-bucket/prod/darwin-x64/v1.46.0"
  printf 'different-older-build\n' > "$dir/gcs/test-bucket/prod/darwin-x64/v1.46.0/genkit"

  output=$(
    PATH="$dir/bin:$SAFE_BASE_PATH" bash "$PROMOTE_SCRIPT" \
      --github-run-id=12345 \
      --channel=prod \
      --version=1.46.0 \
      --bucket=test-bucket 2>&1
  ) || status=$?

  [[ "$status" -ne 0 ]]
  grep -q "conflicts with" <<< "$output"
  [[ ! -f "$dir/gcs/test-bucket/prod/linux-x64/v1.46.0/genkit" ]]
  [[ ! -f "$dir/gh_uploads/genkit-cli@1.46.0_SHA256SUMS" ]]
}

test_promote_missing_github_release_writes_nothing_to_gcs() {
  local dir="$1" status=0
  setup_release_mocks "$dir"

  FAKE_GH_RELEASE_MISSING=true PATH="$dir/bin:$SAFE_BASE_PATH" bash "$PROMOTE_SCRIPT" \
    --github-run-id=12345 \
    --channel=prod \
    --version=1.46.0 \
    --bucket=test-bucket >/dev/null 2>&1 || status=$?

  [[ "$status" -ne 0 ]]
  [[ ! -d "$dir/gcs/test-bucket" ]]
}

test_promote_from_gcs_backfill() {
  local dir="$1"
  setup_release_mocks "$dir"

  # Seed GCS with pre-existing versioned binaries and latest (no .sha256 yet)
  for p in linux-x64 linux-arm64 darwin-x64 darwin-arm64 win32-x64; do
    local ext="" bin="genkit" latest="latest"
    if [[ "$p" == "win32-x64" ]]; then
      ext=".exe"; bin="genkit.exe"; latest="latest.exe"
    fi
    mkdir -p "$dir/gcs/test-bucket/prod/$p/v1.46.0"
    cp "$dir/artifacts/genkit-${p}${ext}" "$dir/gcs/test-bucket/prod/$p/v1.46.0/$bin"
    cp "$dir/artifacts/genkit-${p}${ext}" "$dir/gcs/test-bucket/prod/$p/$latest"
  done
  # Make darwin-x64 latest differ so backfill must NOT write darwin-x64/latest.sha256
  printf 'newer-binary\n' > "$dir/gcs/test-bucket/prod/darwin-x64/latest"

  PATH="$dir/bin:$SAFE_BASE_PATH" bash "$PROMOTE_SCRIPT" \
    --from-gcs \
    --channel=prod \
    --version=1.46.0 \
    --bucket=test-bucket >/dev/null

  [[ -f "$dir/gcs/test-bucket/prod/linux-x64/v1.46.0/genkit.sha256" ]]
  [[ -f "$dir/gcs/test-bucket/prod/linux-x64/latest.sha256" ]]
  [[ -f "$dir/gcs/test-bucket/prod/darwin-x64/v1.46.0/genkit.sha256" ]]
  [[ ! -f "$dir/gcs/test-bucket/prod/darwin-x64/latest.sha256" ]]
  [[ -f "$dir/gh_uploads/genkit-cli@1.46.0_SHA256SUMS" ]]
}

test_metadata_checksums_file_and_error_cases() {
  local dir="$1" status=0
  setup_release_mocks "$dir"

  # Build a relative SHA256SUMS file with CRLF line endings
  mkdir -p "$dir/work"
  : > "$dir/work/SHA256SUMS"
  for p in linux-x64 linux-arm64 darwin-x64 darwin-arm64 win32-x64; do
    local ext=""
    [[ "$p" == "win32-x64" ]] && ext=".exe"
    local h
    h=$(compute_sha256 "$dir/artifacts/genkit-${p}${ext}")
    printf '%s  genkit-%s%s\r\n' "$h" "$p" "$ext" >> "$dir/work/SHA256SUMS"
  done

  # Relative path --checksums-file succeeds
  (
    cd "$dir/work"
    PATH="$dir/bin:$SAFE_BASE_PATH" bash "$METADATA_SCRIPT" \
      --channel=prod \
      --version=1.46.0 \
      --bucket=test-bucket \
      --checksums-file=SHA256SUMS >/dev/null
  )
  [[ -f "$dir/gcs/test-bucket/latest.json" ]]

  # Missing entry in --checksums-file fails closed
  head -n 4 "$dir/work/SHA256SUMS" > "$dir/work/SHA256SUMS.partial"
  status=0
  PATH="$dir/bin:$SAFE_BASE_PATH" bash "$METADATA_SCRIPT" \
    --channel=prod \
    --version=1.46.0 \
    --bucket=test-bucket \
    --checksums-file="$dir/work/SHA256SUMS.partial" >/dev/null 2>&1 || status=$?
  [[ "$status" -ne 0 ]]

  # Missing GCS .sha256 fails closed
  status=0
  PATH="$dir/bin:$SAFE_BASE_PATH" bash "$METADATA_SCRIPT" \
    --channel=prod \
    --version=9.9.9 \
    --bucket=test-bucket >/dev/null 2>&1 || status=$?
  [[ "$status" -ne 0 ]]
}

test_promote_and_metadata_dry_run() {
  local dir="$1"
  setup_release_mocks "$dir"

  PATH="$dir/bin:$SAFE_BASE_PATH" bash "$PROMOTE_SCRIPT" \
    --github-run-id=12345 \
    --channel=prod \
    --version=1.46.0 \
    --bucket=test-bucket \
    --dry-run >/dev/null

  PATH="$dir/bin:$SAFE_BASE_PATH" bash "$METADATA_SCRIPT" \
    --channel=prod \
    --version=1.46.0 \
    --bucket=test-bucket \
    --dry-run >/dev/null

  [[ ! -d "$dir/gcs/test-bucket" ]]
  [[ ! -f "$dir/gh_uploads/genkit-cli@1.46.0_SHA256SUMS" ]]
}

run_test test_install_prod_happy_path
run_test test_install_prod_crlf_checksums_succeeds
run_test test_install_prod_mismatch_fails_closed
run_test test_install_prod_missing_github_checksums_fails_closed
run_test test_install_prod_missing_platform_entry_fails_closed
run_test test_install_without_jq_uses_sed_fallback
run_test test_install_missing_sha256_tool_fails_closed
run_test test_install_pinned_version_skips_metadata
run_test test_install_rejects_invalid_version_and_channel
run_test test_install_next_channel_verifies_gcs_sha
run_test test_install_never_uses_sudo_for_unwritable_dir
run_test test_install_target_directory_fails_closed
run_test test_install_upgrade_warns_about_different_existing_path
run_test test_uninstall_never_uses_sudo
run_test test_promote_and_metadata_end_to_end
run_test test_promote_non_first_platform_tamper_writes_nothing_to_gcs
run_test test_promote_existing_gcs_version_mismatch_fails_closed
run_test test_promote_missing_github_release_writes_nothing_to_gcs
run_test test_promote_from_gcs_backfill
run_test test_metadata_checksums_file_and_error_cases
run_test test_promote_and_metadata_dry_run

echo ""
echo "Ran $TESTS_RUN tests, $TESTS_FAILED failed."
[[ "$TESTS_FAILED" -eq 0 ]]
