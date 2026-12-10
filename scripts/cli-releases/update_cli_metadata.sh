#!/bin/bash
# Copyright 2025 Google LLC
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

# Script to update CLI metadata in GCS with version and SHA-256 checksum information
# Usage: update_cli_metadata.sh [options]
#
# Options:
#   --channel=CHANNEL          Target channel (prod/next, default: next)
#   --version=VERSION          Version to mark as latest (e.g. 1.46.0)
#   --bucket=BUCKET            GCS bucket name (default: genkit-assets-cli)
#   --checksums-file=PATH      Optional local SHA256SUMS file (defaults to reading .sha256 from GCS)
#   --dry-run                  Show what would be done without uploading anything

# Default values
CHANNEL="next"
VERSION=""
BUCKET="genkit-assets-cli"
CHECKSUMS_FILE=""
DRY_RUN=false

# Parse command line arguments
for arg in "$@"; do
  case $arg in
    --channel=*)
      CHANNEL="${arg#*=}"
      shift
      ;;
    --version=*)
      VERSION="${arg#*=}"
      shift
      ;;
    --bucket=*)
      BUCKET="${arg#*=}"
      shift
      ;;
    --checksums-file=*)
      CHECKSUMS_FILE="${arg#*=}"
      shift
      ;;
    --dry-run)
      DRY_RUN=true
      shift
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

# Validate inputs
VERSION="${VERSION#v}"
if [[ -z "$VERSION" ]]; then
  echo "Error: --version must be specified" >&2
  exit 1
fi

if [[ ! "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z._-]+)?$ ]]; then
  echo "Error: Invalid --version '$VERSION' (expected semver like 1.46.0)" >&2
  exit 1
fi

if [[ "$CHANNEL" != "prod" && "$CHANNEL" != "next" ]]; then
  echo "Error: --channel must be either 'prod' or 'next'" >&2
  exit 1
fi

if [[ -n "$CHECKSUMS_FILE" ]]; then
  if [[ ! -f "$CHECKSUMS_FILE" ]]; then
    echo "Error: Checksums file not found: $CHECKSUMS_FILE" >&2
    exit 1
  fi
  # Resolve to absolute path before cd into TMP_DIR
  CHECKSUMS_FILE="$(cd "$(dirname -- "$CHECKSUMS_FILE")" && pwd)/$(basename -- "$CHECKSUMS_FILE")"
fi

is_valid_sha256() {
  [[ "$1" =~ ^[0-9a-f]{64}$ ]]
}

lookup_sha256_from_file() {
  local file="$1"
  local target="$2"
  awk -v target="$target" '
    NF >= 2 {
      name = $2
      sub(/\r$/, "", name)
      sub(/^\*/, "", name)
      if (name == target) {
        print tolower($1)
        exit
      }
    }
  ' "$file"
}

# Platform list
PLATFORMS=(
  "linux-x64"
  "linux-arm64"
  "darwin-x64"
  "darwin-arm64"
  "win32-x64"
)

echo "=== CLI Metadata Update ==="
echo "Channel: $CHANNEL"
echo "Version: $VERSION"
echo "Bucket: $BUCKET"
echo "Checksums file: ${CHECKSUMS_FILE:-<GCS .sha256 objects>}"
echo "Dry run: $DRY_RUN"
echo ""

# Create temporary directory
TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT
trap 'rm -rf "$TMP_DIR"; exit 130' INT
trap 'rm -rf "$TMP_DIR"; exit 143' TERM

if [[ -z "$TMP_DIR" || ! -d "$TMP_DIR" || ! -w "$TMP_DIR" ]]; then
  echo "Error: Failed to create a writable temporary directory." >&2
  exit 1
fi

cd "$TMP_DIR"

# Get current timestamp
TIMESTAMP=$(date -u +"%Y-%m-%dT%H:%M:%SZ")

# Create metadata JSON
if [[ "$CHANNEL" == "prod" ]]; then
  METADATA_FILE="latest.json"
else
  METADATA_FILE="$CHANNEL.json"
fi
echo "Generating metadata file: $METADATA_FILE"

# Start building the JSON
cat > "$METADATA_FILE" << EOF
{
  "channel": "$CHANNEL",
  "latestVersion": "$VERSION",
  "lastUpdated": "$TIMESTAMP",
  "platforms": {
EOF

# Add platform entries
first=true
for platform in "${PLATFORMS[@]}"; do
  if [[ "$first" == "true" ]]; then
    first=false
  else
    printf ',\n' >> "$METADATA_FILE"
  fi

  # Determine binary names
  if [[ "$platform" == "win32-x64" ]]; then
    binary_name="latest.exe"
    versioned_binary_name="genkit.exe"
    asset_name="genkit-$platform.exe"
  else
    binary_name="latest"
    versioned_binary_name="genkit"
    asset_name="genkit-$platform"
  fi

  versioned_url="https://storage.googleapis.com/$BUCKET/$CHANNEL/$platform/v$VERSION/$versioned_binary_name"
  sha256_url="${versioned_url}.sha256"
  gcs_sha_path="gs://$BUCKET/$CHANNEL/$platform/v$VERSION/$versioned_binary_name.sha256"

  sha256=""
  if [[ -n "$CHECKSUMS_FILE" ]]; then
    sha256=$(lookup_sha256_from_file "$CHECKSUMS_FILE" "$asset_name")
  elif [[ "$DRY_RUN" == "true" ]]; then
    if gcloud storage cat "$gcs_sha_path" > "${platform}.sha256" 2>/dev/null; then
      sha256=$(awk 'NF {print tolower($1); exit}' "${platform}.sha256")
    else
      sha256="0000000000000000000000000000000000000000000000000000000000000000"
    fi
  else
    if ! gcloud storage cat "$gcs_sha_path" > "${platform}.sha256"; then
      echo "Error: Failed to read checksum from $gcs_sha_path" >&2
      echo "Run promote_cli_gcs.sh first so .sha256 files exist in GCS." >&2
      exit 1
    fi
    sha256=$(awk 'NF {print tolower($1); exit}' "${platform}.sha256")
  fi

  if ! is_valid_sha256 "$sha256"; then
    echo "Error: Invalid or missing SHA-256 checksum for $platform (got '$sha256')" >&2
    exit 1
  fi

  printf '    "%s": {\n      "url": "https://storage.googleapis.com/%s/%s/%s/%s",\n      "version": "%s",\n      "versionedUrl": "%s",\n      "sha256": "%s",\n      "sha256Url": "%s"\n    }' \
    "$platform" "$BUCKET" "$CHANNEL" "$platform" "$binary_name" "$VERSION" "$versioned_url" "$sha256" "$sha256_url" >> "$METADATA_FILE"
done

# Close the JSON
cat >> "$METADATA_FILE" << EOF

  }
}
EOF

# Pretty print the JSON if jq is installed
if command -v jq >/dev/null 2>&1; then
  jq . "$METADATA_FILE" > "$METADATA_FILE.tmp"
  mv "$METADATA_FILE.tmp" "$METADATA_FILE"
fi

# Show the metadata
echo ""
echo "Generated metadata:"
cat "$METADATA_FILE"
echo ""

# Upload to GCS
METADATA_PATH="gs://$BUCKET/$METADATA_FILE"
echo "Uploading metadata to: $METADATA_PATH"

if [[ "$DRY_RUN" == "false" ]]; then
  gcloud storage cp \
    --cache-control="public, max-age=60" \
    --content-type="application/json" \
    "$METADATA_FILE" "$METADATA_PATH"

  echo ""
  echo "Metadata uploaded successfully!"
else
  echo "[DRY RUN] Would upload to: $METADATA_PATH"
fi

echo ""
echo "=== Metadata update complete ==="
echo ""
echo "Metadata is now available at:"
echo "  https://storage.googleapis.com/$BUCKET/$METADATA_FILE"
