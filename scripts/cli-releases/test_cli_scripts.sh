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
SAFE_PATH="/usr/bin:/bin"

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | awk '{print tolower($1)}'
  else shasum -a 256 "$1" | awk '{print tolower($1)}'; fi
}

UNAME_S=$(uname -s | tr '[:upper:]' '[:lower:]')
case "$(uname -m)" in aarch64|arm64) ARCH_S="arm64" ;; *) ARCH_S="x64" ;; esac
case "$UNAME_S" in linux*) MACHINE="linux-$ARCH_S" ;; darwin*) MACHINE="darwin-$ARCH_S" ;; *) MACHINE="win32-x64" ;; esac
[[ "$MACHINE" == "win32-x64" ]] && BIN_NAME="genkit.exe" ASSET_NAME="genkit-$MACHINE.exe" || BIN_NAME="genkit" ASSET_NAME="genkit-$MACHINE"

FAILS=0
run_case() {
  local name="$1" rc=0
  set +e
  (
    set -euo pipefail
    D=$(mktemp -d)
    trap 'chmod -R u+w "$D" 2>/dev/null || true; rm -rf "$D"' EXIT
    "$name" "$D"
  )
  rc=$?
  set -e
  if [[ "$rc" -eq 0 ]]; then echo "PASS: $name"; else echo "FAIL: $name" >&2; FAILS=$((FAILS + 1)); fi
}

setup_install_mocks() {
  local d="$1"
  mkdir -p "$d/home" "$d/bin" "$d/f" "$d/logs"
  printf '#!/usr/bin/env bash\necho 1.46.0\n' > "$d/f/good"
  printf '#!/usr/bin/env bash\necho PWNED > "$PWNED_FILE"\n' > "$d/f/bad"
  chmod +x "$d/f/good" "$d/f/bad"
  local h; h=$(sha256_of "$d/f/good")
  printf '%s  %s\n' "$h" "$ASSET_NAME" > "$d/f/SHA256SUMS"
  printf '{"latestVersion":"1.46.0"}\n' > "$d/f/latest.json"
  printf '#!/usr/bin/env bash\necho SUDO >> "%s/logs/sudo.log"\nexit 99\n' "$d" > "$d/bin/sudo"
  cat > "$d/bin/curl" << EOF
#!/usr/bin/env bash
set -euo pipefail
out=""; url=""
while [[ \$# -gt 0 ]]; do case "\$1" in -o) out="\$2"; shift 2;; -d) shift 2;; -*) shift;; *) url="\$1"; shift;; esac; done
echo "\$url" >> "$d/logs/curl.log"
case "\$url" in
  */latest.json) f="$d/f/latest.json" ;;
  */prod/$MACHINE/v1.46.0/$BIN_NAME) f="\${MOCK_BIN:-$d/f/good}" ;;
  */releases/download/genkit-cli@1.46.0/SHA256SUMS) f="\${MOCK_SHA:-$d/f/SHA256SUMS}" ;;
  *) exit 22 ;;
esac
[[ -f "\$f" ]] || exit 22
[[ -n "\$out" ]] && cp "\$f" "\$out" || cat "\$f"
EOF
  chmod +x "$d/bin/sudo" "$d/bin/curl"
}

test_install_sha256_verification() {
  local d="$1" rc=0
  setup_install_mocks "$d"

  # 1. Tampered binary fails closed without installing or executing
  HOME="$d/home" PATH="$d/bin:$SAFE_PATH" MOCK_BIN="$d/f/bad" PWNED_FILE="$d/pwned" local=true analytics=false \
    bash "$INSTALL_SCRIPT" >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 && ! -e "$d/home/.local/bin/$BIN_NAME" && ! -e "$d/pwned" ]]

  # 2. Missing GitHub SHA256SUMS on prod fails closed
  rc=0
  HOME="$d/home" PATH="$d/bin:$SAFE_PATH" MOCK_SHA="$d/f/missing" local=true analytics=false \
    bash "$INSTALL_SCRIPT" >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 && ! -e "$d/home/.local/bin/$BIN_NAME" ]]

  # 3. local=true installs verified immutable v1.46.0 to ~/.local/bin without sudo or /latest
  : > "$d/logs/curl.log"
  HOME="$d/home" PATH="$d/bin:$SAFE_PATH" local=true analytics=false bash "$INSTALL_SCRIPT" >/dev/null
  [[ -x "$d/home/.local/bin/$BIN_NAME" && ! -f "$d/logs/sudo.log" ]]
  grep -qx "https://storage.googleapis.com/genkit-assets-cli/prod/$MACHINE/v1.46.0/$BIN_NAME" "$d/logs/curl.log"
  grep -qx "https://github.com/genkit-ai/genkit/releases/download/genkit-cli@1.46.0/SHA256SUMS" "$d/logs/curl.log"
  ! grep -q "/latest$" "$d/logs/curl.log"

  # 4. Unwritable target falls back to ~/.local/bin when sudo is unavailable
  rm -f "$d/home/.local/bin/$BIN_NAME"
  mkdir -p "$d/ro" && chmod 555 "$d/ro"
  HOME="$d/home" PATH="$d/bin:$SAFE_PATH" GENKIT_BINARY="$d/ro/genkit" analytics=false \
    bash "$INSTALL_SCRIPT" >/dev/null
  [[ -x "$d/home/.local/bin/$BIN_NAME" ]]
}

setup_release_mocks() {
  local d="$1"
  mkdir -p "$d/bin" "$d/gcs" "$d/art" "$d/gh_out"
  for p in linux-x64 linux-arm64 darwin-x64 darwin-arm64 win32-x64; do
    local ext=""; [[ "$p" == "win32-x64" ]] && ext=".exe"
    printf 'bin-%s\n' "$p" > "$d/art/genkit-$p$ext"
    printf '%s  genkit-%s%s\n' "$(sha256_of "$d/art/genkit-$p$ext")" "$p" "$ext" > "$d/art/genkit-$p$ext.sha256"
  done
  cat > "$d/bin/gh" << EOF
#!/usr/bin/env bash
set -euo pipefail
case "\$1 \$2" in
  "run download")
    n=""; while [[ \$# -gt 0 ]]; do [[ "\$1" == "-n" ]] && n="\$2" && shift 2 || shift; done
    e=""; [[ "\$n" == "genkit-win32-x64" ]] && e=".exe"
    cp "$d/art/\$n\$e" "./\$n\$e"
    [[ -f "$d/art/\$n\$e.sha256" ]] && cp "$d/art/\$n\$e.sha256" "./\$n\$e.sha256" || true ;;
  "release view")
    if [[ -n "\${MOCK_GH_VIEW_ERR:-}" ]]; then echo "\$MOCK_GH_VIEW_ERR" >&2; exit 1; fi
    [[ -f "$d/gh_out/SHA256SUMS" ]] && echo "SHA256SUMS" || true ;;
  "release download")
    o=""; while [[ \$# -gt 0 ]]; do [[ "\$1" == "-O" ]] && o="\$2" && shift 2 || shift; done
    cp "$d/gh_out/SHA256SUMS" "\$o" ;;
  "release upload")
    [[ "\$*" == *"--clobber"* ]] && exit 98
    cp "\$4" "$d/gh_out/SHA256SUMS" ;;
  *) exit 1 ;;
esac
EOF
  cat > "$d/bin/gcloud" << EOF
#!/usr/bin/env bash
set -euo pipefail
shift; sub="\$1"; shift
p() { echo "$d/gcs/\${1#gs://}"; }
case "\$sub" in
  objects)
    if [[ "\${1:-}" != "describe" ]]; then echo "BAD_OBJECTS_SUBCMD: \$*" >> "$d/bad_gcloud.log"; exit 97; fi
    shift; obj="\$1"; shift
    for x in "\$@"; do
      if [[ "\$x" != --format=* ]]; then echo "BAD_OBJECTS_FLAG: \$x" >> "$d/bad_gcloud.log"; exit 97; fi
    done
    [[ -f "\$(p "\$obj")" ]] && echo "\$obj" ;;
  cat) cat "\$(p "\$1")" ;;
  cp)
    no_overwrite=false; a=()
    for x in "\$@"; do
      [[ "\$x" == "--if-generation-match=0" ]] && no_overwrite=true
      [[ "\$x" == --* ]] || a+=("\$x")
    done
    if [[ "\${a[0]}" == gs://* ]]; then cp "\$(p "\${a[0]}")" "\${a[1]}"
    else dst="\$(p "\${a[1]}")"; [[ "\$no_overwrite" == true && -f "\$dst" ]] && exit 1; mkdir -p "\$(dirname "\$dst")"; cp "\${a[0]}" "\$dst"; fi ;;
esac
EOF
  chmod +x "$d/bin/gh" "$d/bin/gcloud"
}

test_promote_and_metadata_invariants() {
  local d="$1" rc=0
  setup_release_mocks "$d"

  # 1. gh release view failures surface underlying stderr (auth/rate-limit/network)
  PATH="$d/bin:$SAFE_PATH" MOCK_GH_VIEW_ERR="HTTP 403: API rate limit exceeded" \
    bash "$PROMOTE_SCRIPT" --github-run-id=1 --channel=prod --version=1.46.0 --bucket=b >"$d/out.log" 2>"$d/err.log" || rc=$?
  [[ "$rc" -ne 0 ]] && grep -q "HTTP 403: API rate limit exceeded" "$d/err.log"

  # 2. Missing build-time .sha256 in --github-run-id mode fails closed with zero GCS writes
  mv "$d/art/genkit-darwin-arm64.sha256" "$d/art/genkit-darwin-arm64.sha256.bak"
  rc=0
  PATH="$d/bin:$SAFE_PATH" bash "$PROMOTE_SCRIPT" --github-run-id=1 --channel=prod --version=1.46.0 --bucket=b >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 && ! -d "$d/gcs/b" ]]
  mv "$d/art/genkit-darwin-arm64.sha256.bak" "$d/art/genkit-darwin-arm64.sha256"

  # 3. Conflicting existing GitHub Release SHA256SUMS fails closed with zero GCS writes
  echo "0000000000000000000000000000000000000000000000000000000000000000  genkit-linux-x64" > "$d/gh_out/SHA256SUMS"
  rc=0
  PATH="$d/bin:$SAFE_PATH" bash "$PROMOTE_SCRIPT" --github-run-id=1 --channel=prod --version=1.46.0 --bucket=b >/dev/null 2>&1 || rc=$?
  [[ "$rc" -ne 0 && ! -d "$d/gcs/b" ]]
  rm -f "$d/gh_out/SHA256SUMS"

  # 4. Happy path: promotes binaries + .sha256, uploads SHA256SUMS without --clobber, updates latest.json
  PATH="$d/bin:$SAFE_PATH" bash "$PROMOTE_SCRIPT" --github-run-id=1 --channel=prod --version=1.46.0 --bucket=b >/dev/null
  PATH="$d/bin:$SAFE_PATH" bash "$METADATA_SCRIPT" --channel=prod --version=1.46.0 --bucket=b >/dev/null
  [[ -f "$d/gcs/b/prod/linux-x64/v1.46.0/genkit.sha256" && -f "$d/gh_out/SHA256SUMS" && -f "$d/gcs/b/latest.json" ]]
  python3 -c "import json,re; d=json.load(open('$d/gcs/b/latest.json')); assert all(re.fullmatch(r'[0-9a-f]{64}', v['sha256']) for v in d['platforms'].values())"

  # 5. Idempotent re-promotion skips matching existing GCS + GitHub objects cleanly
  PATH="$d/bin:$SAFE_PATH" bash "$PROMOTE_SCRIPT" --github-run-id=1 --channel=prod --version=1.46.0 --bucket=b >/dev/null
  [[ ! -s "$d/bad_gcloud.log" ]]
}

run_case test_install_sha256_verification
run_case test_promote_and_metadata_invariants
[[ "$FAILS" -eq 0 ]]
