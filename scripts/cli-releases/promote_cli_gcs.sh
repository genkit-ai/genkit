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

# Script to promote CLI binaries and SHA-256 checksums from GitHub artifacts to GCS
# and publish a consolidated SHA256SUMS asset to the GitHub Release.
#
# Usage: promote_cli_gcs.sh [options]
#
# Options:
#   --github-run-id=ID         GitHub Actions run ID to download artifacts from
#   --github-tag=TAG           GitHub release tag to download binary assets from
#   --from-gcs                 Backfill .sha256 files and GitHub SHA256SUMS from existing GCS binaries
#   --channel=CHANNEL          Target channel (prod/next, default: next)
#   --version=VERSION          Version string for GCS paths (e.g. 1.46.0)
#   --bucket=BUCKET            GCS bucket name (default: genkit-assets-cli)
#   --github-release-tag=TAG   GitHub Release tag for SHA256SUMS upload (default: genkit-cli@<VERSION>)
#   --skip-github-release      Skip uploading SHA256SUMS to the GitHub Release
#   --dry-run                  Show what would be done without uploading anything

# Default values
GITHUB_RUN_ID=""
GITHUB_TAG=""
FROM_GCS=false
CHANNEL="next"
VERSION=""
BUCKET="genkit-assets-cli"
GITHUB_RELEASE_TAG=""
SKIP_GITHUB_RELEASE=false
DRY_RUN=false

# Parse command line arguments
for arg in "$@"; do
  case $arg in
    --github-run-id=*)
      GITHUB_RUN_ID="${arg#*=}"
      shift
      ;;
    --github-tag=*)
      GITHUB_TAG="${arg#*=}"
      shift
      ;;
    --from-gcs)
      FROM_GCS=true
      shift
      ;;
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
    --github-release-tag=*)
      GITHUB_RELEASE_TAG="${arg#*=}"
      shift
      ;;
    --skip-github-release)
      SKIP_GITHUB_RELEASE=true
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
source_modes=0
[[ -n "$GITHUB_RUN_ID" ]] && source_modes=$((source_modes + 1))
[[ -n "$GITHUB_TAG" ]] && source_modes=$((source_modes + 1))
[[ "$FROM_GCS" == "true" ]] && source_modes=$((source_modes + 1))

if [[ "$source_modes" -ne 1 ]]; then
  echo "Error: Exactly one of --github-run-id, --github-tag, or --from-gcs must be specified" >&2
  exit 1
fi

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

if [[ -z "$GITHUB_RELEASE_TAG" ]]; then
  GITHUB_RELEASE_TAG="genkit-cli@$VERSION"
fi

compute_sha256() {
  local file="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$file" | awk '{print tolower($1)}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$file" | awk '{print tolower($1)}'
  elif command -v openssl >/dev/null 2>&1; then
    openssl dgst -sha256 "$file" | awk '{print tolower($NF)}'
  else
    echo "Error: No SHA-256 tool found (need sha256sum, shasum, or openssl)" >&2
    return 1
  fi
}

is_valid_sha256() {
  [[ "$1" =~ ^[0-9a-f]{64}$ ]]
}

# Platform list matching build-cli-binaries.yml
PLATFORMS=(
  "linux-x64"
  "linux-arm64"
  "darwin-x64"
  "darwin-arm64"
  "win32-x64"
)

echo "=== CLI Binary Promotion to GCS ==="
echo "Channel: $CHANNEL"
echo "Version: $VERSION"
echo "Bucket: $BUCKET"
echo "From GCS backfill: $FROM_GCS"
echo "GitHub Release tag: $GITHUB_RELEASE_TAG"
echo "Dry run: $DRY_RUN"
echo ""

# Create temporary directory for downloads and error logs
TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT
trap 'rm -rf "$TMP_DIR"; exit 130' INT
trap 'rm -rf "$TMP_DIR"; exit 143' TERM

if [[ -z "$TMP_DIR" || ! -d "$TMP_DIR" || ! -w "$TMP_DIR" ]]; then
  echo "Error: Failed to create a writable temporary directory." >&2
  exit 1
fi

# Pre-flight: verify GitHub Release readiness before mutating GCS
RELEASE_ASSETS=""
if [[ "$CHANNEL" == "prod" && "$SKIP_GITHUB_RELEASE" == "false" && "$DRY_RUN" == "false" ]]; then
  if ! command -v gh >/dev/null 2>&1; then
    echo "Error: GitHub CLI (gh) is required to upload SHA256SUMS to GitHub Release $GITHUB_RELEASE_TAG" >&2
    echo "Pass --skip-github-release to bypass GitHub Release upload." >&2
    exit 1
  fi
  if ! RELEASE_ASSETS=$(gh release view "$GITHUB_RELEASE_TAG" --json assets --jq '.assets[].name' -R genkit-ai/genkit 2>"$TMP_DIR/gh_release_view.err"); then
    echo "Error: Failed to inspect GitHub Release '$GITHUB_RELEASE_TAG' in genkit-ai/genkit:" >&2
    cat "$TMP_DIR/gh_release_view.err" >&2
    echo "Create the release first or pass --github-release-tag=<tag> / --skip-github-release." >&2
    exit 1
  fi
fi

cd "$TMP_DIR"

# Download artifacts
if [[ -n "$GITHUB_RUN_ID" ]]; then
  echo "Downloading artifacts from GitHub run ID: $GITHUB_RUN_ID"

  if ! command -v gh >/dev/null 2>&1; then
    echo "Error: GitHub CLI (gh) is not installed" >&2
    echo "Please install it from: https://cli.github.com/" >&2
    exit 1
  fi

  for platform in "${PLATFORMS[@]}"; do
    echo "Downloading artifact: genkit-$platform"
    if [[ "$DRY_RUN" == "false" ]]; then
      if ! gh run download "$GITHUB_RUN_ID" -n "genkit-$platform" -R genkit-ai/genkit; then
        echo "Error: Failed to download genkit-$platform" >&2
        exit 1
      fi
    else
      echo "[DRY RUN] Would download: genkit-$platform"
    fi
  done
elif [[ -n "$GITHUB_TAG" ]]; then
  echo "Downloading artifacts from GitHub release tag: $GITHUB_TAG"

  if ! command -v gh >/dev/null 2>&1; then
    echo "Error: GitHub CLI (gh) is not installed" >&2
    exit 1
  fi

  for platform in "${PLATFORMS[@]}"; do
    if [[ "$platform" == "win32-x64" ]]; then
      ext=".exe"
    else
      ext=""
    fi

    echo "Downloading release asset: genkit-$platform$ext"
    if [[ "$DRY_RUN" == "false" ]]; then
      if ! gh release download "$GITHUB_TAG" -p "genkit-$platform$ext" -R genkit-ai/genkit; then
        echo "Error: Failed to download genkit-$platform$ext" >&2
        exit 1
      fi
      # Download optional build-time .sha256 if attached to the tag
      gh release download "$GITHUB_TAG" -p "genkit-$platform$ext.sha256" -R genkit-ai/genkit 2>/dev/null || true
    else
      echo "[DRY RUN] Would download: genkit-$platform$ext"
    fi
  done
elif [[ "$FROM_GCS" == "true" ]]; then
  echo "Downloading existing versioned binaries from GCS for checksum backfill..."

  for platform in "${PLATFORMS[@]}"; do
    if [[ "$platform" == "win32-x64" ]]; then
      ext=".exe"
      binary_name="genkit.exe"
    else
      ext=""
      binary_name="genkit"
    fi

    versioned_path="gs://$BUCKET/$CHANNEL/$platform/v$VERSION/$binary_name"
    source_file="genkit-$platform$ext"
    echo "Downloading $versioned_path -> $source_file"
    if [[ "$DRY_RUN" == "false" ]]; then
      if ! gcloud storage cp "$versioned_path" "$source_file"; then
        echo "Error: Failed to download $versioned_path" >&2
        exit 1
      fi
    else
      echo "[DRY RUN] Would download: $versioned_path"
    fi
  done
fi

# Pass 1: Verify all platforms, check any existing GCS versioned objects for consistency,
# and assemble SHA256SUMS BEFORE performing any GCS or GitHub writes.
echo ""
echo "Verifying binaries and computing SHA-256 checksums for all platforms..."
: > SHA256SUMS

for platform in "${PLATFORMS[@]}"; do
  if [[ "$platform" == "win32-x64" ]]; then
    ext=".exe"
    binary_name="genkit.exe"
    latest_name="latest.exe"
  else
    ext=""
    binary_name="genkit"
    latest_name="latest"
  fi

  source_file="genkit-$platform$ext"
  versioned_path="gs://$BUCKET/$CHANNEL/$platform/v$VERSION/$binary_name"
  versioned_sha_path="${versioned_path}.sha256"

  if [[ "$DRY_RUN" == "true" ]]; then
    echo "[DRY RUN] Would verify/compute SHA-256 for $source_file"
    continue
  fi

  if [[ ! -f "$source_file" ]]; then
    echo "Error: $source_file not found" >&2
    exit 1
  fi

  actual_hash=$(compute_sha256 "$source_file")
  if ! is_valid_sha256 "$actual_hash"; then
    echo "Error: Computed invalid SHA-256 '$actual_hash' for $source_file" >&2
    exit 1
  fi

  # Verify against build-time .sha256 (required for --github-run-id artifacts)
  if [[ -f "${source_file}.sha256" ]]; then
    expected_hash=$(awk 'NF {print tolower($1); exit}' "${source_file}.sha256")
    if ! is_valid_sha256 "$expected_hash" || [[ "$expected_hash" != "$actual_hash" ]]; then
      echo "Error: Build-time SHA-256 mismatch for $source_file (expected=$expected_hash, actual=$actual_hash)" >&2
      exit 1
    fi
    echo "Verified build-time SHA-256 for $source_file: $actual_hash"
  elif [[ -n "$GITHUB_RUN_ID" ]]; then
    echo "Error: Missing build-time checksum '${source_file}.sha256' in GitHub Actions artifact for $source_file" >&2
    exit 1
  else
    echo "Computed SHA-256 for $source_file: $actual_hash"
  fi

  # If immutable versioned binary already exists in GCS (non-backfill mode), verify it matches
  # so re-promotion never publishes a conflicting SHA256SUMS for an existing version.
  if [[ "$FROM_GCS" == "false" ]] && gcloud storage objects describe "$versioned_path" --format="value(name)" >/dev/null 2>&1; then
    existing_bin="existing-$source_file"
    if ! gcloud storage cp "$versioned_path" "$existing_bin" >/dev/null 2>"$TMP_DIR/gcloud.err"; then
      echo "Error: Failed to download existing $versioned_path for integrity verification:" >&2
      cat "$TMP_DIR/gcloud.err" >&2
      exit 1
    fi
    existing_hash=$(compute_sha256 "$existing_bin")
    if [[ "$existing_hash" != "$actual_hash" ]]; then
      echo "Error: Existing GCS binary at $versioned_path has SHA-256 $existing_hash, which conflicts with $actual_hash" >&2
      echo "Refusing to overwrite checksums or latest for an immutable version with mismatched bytes." >&2
      exit 1
    fi
    echo "Confirmed existing GCS binary at $versioned_path matches $actual_hash"
    touch "${source_file}.gcs_bin_exists"
  fi

  # If immutable versioned .sha256 already exists in GCS, verify it matches actual_hash
  if gcloud storage objects describe "$versioned_sha_path" --format="value(name)" >/dev/null 2>&1; then
    if ! existing_sha_content=$(gcloud storage cat "$versioned_sha_path" 2>"$TMP_DIR/gcloud.err"); then
      echo "Error: Failed to read existing GCS checksum at $versioned_sha_path:" >&2
      cat "$TMP_DIR/gcloud.err" >&2
      exit 1
    fi
    existing_sha=$(printf '%s\n' "$existing_sha_content" | awk 'NF {print tolower($1); exit}')
    if [[ "$existing_sha" != "$actual_hash" ]]; then
      echo "Error: Existing GCS checksum at $versioned_sha_path ($existing_sha) conflicts with $actual_hash" >&2
      exit 1
    fi
    touch "${source_file}.gcs_sha_exists"
  fi

  printf '%s  %s\n' "$actual_hash" "$source_file" >> SHA256SUMS
  printf '%s' "$actual_hash" > "${source_file}.hash"
  printf '%s  %s\n' "$actual_hash" "$binary_name" > "${source_file}.versioned.sha256"
  printf '%s  %s\n' "$actual_hash" "$latest_name" > "${source_file}.latest.sha256"
done

# If GitHub Release already has a SHA256SUMS asset, verify it matches before mutating GCS
if [[ "$CHANNEL" == "prod" && "$SKIP_GITHUB_RELEASE" == "false" && "$DRY_RUN" == "false" ]]; then
  if printf '%s\n' "$RELEASE_ASSETS" | grep -qx "SHA256SUMS"; then
    if ! gh release download "$GITHUB_RELEASE_TAG" -p "SHA256SUMS" -O existing-SHA256SUMS -R genkit-ai/genkit; then
      echo "Error: Failed to download existing SHA256SUMS from GitHub Release '$GITHUB_RELEASE_TAG'." >&2
      exit 1
    fi
    if ! cmp -s existing-SHA256SUMS SHA256SUMS; then
      echo "Error: Existing GitHub Release SHA256SUMS on '$GITHUB_RELEASE_TAG' differs from computed checksums." >&2
      echo "Refusing to overwrite SHA256SUMS for an existing release." >&2
      exit 1
    fi
    echo "Confirmed existing GitHub Release SHA256SUMS on $GITHUB_RELEASE_TAG matches."
    touch gh_sha256sums_exists
  fi
fi

# Pass 2: Upload verified binaries and checksums to GCS
echo ""
echo "Uploading binaries and SHA-256 checksums to GCS..."

for platform in "${PLATFORMS[@]}"; do
  if [[ "$platform" == "win32-x64" ]]; then
    ext=".exe"
    binary_name="genkit.exe"
    latest_name="latest.exe"
  else
    ext=""
    binary_name="genkit"
    latest_name="latest"
  fi

  source_file="genkit-$platform$ext"
  versioned_path="gs://$BUCKET/$CHANNEL/$platform/v$VERSION/$binary_name"
  versioned_sha_path="${versioned_path}.sha256"
  latest_path="gs://$BUCKET/$CHANNEL/$platform/$latest_name"
  latest_sha_path="${latest_path}.sha256"

  if [[ "$DRY_RUN" == "true" ]]; then
    if [[ "$FROM_GCS" == "false" ]]; then
      echo "[DRY RUN] Would upload binary to: $versioned_path"
    fi
    echo "[DRY RUN] Would upload checksum to: $versioned_sha_path"
    if [[ "$FROM_GCS" == "false" ]]; then
      echo "[DRY RUN] Would copy binary to: $latest_path (overwriting)"
      echo "[DRY RUN] Would upload checksum to: $latest_sha_path (overwriting)"
    else
      echo "[DRY RUN] Would upload $latest_sha_path if $latest_path matches v$VERSION"
    fi
    echo ""
    continue
  fi

  actual_hash=$(cat "${source_file}.hash")

  if [[ "$FROM_GCS" == "false" ]]; then
    if [[ -f "${source_file}.gcs_bin_exists" ]]; then
      echo "Version $VERSION binary for $platform already exists in GCS (verified matching), skipping upload."
    else
      echo "Uploading $source_file to $versioned_path"
      gcloud storage cp --if-generation-match=0 --cache-control="public, max-age=3600" "$source_file" "$versioned_path"
    fi
  fi

  if [[ -f "${source_file}.gcs_sha_exists" ]]; then
    echo "Version $VERSION checksum for $platform already exists in GCS (verified matching), skipping upload."
  else
    echo "Uploading versioned checksum to $versioned_sha_path"
    gcloud storage cp \
      --if-generation-match=0 \
      --cache-control="public, max-age=3600" \
      --content-type="text/plain; charset=utf-8" \
      "${source_file}.versioned.sha256" "$versioned_sha_path"
  fi

  if [[ "$FROM_GCS" == "false" ]]; then
    echo "Copying binary to $latest_path"
    gcloud storage cp --cache-control="public, max-age=300" "$source_file" "$latest_path"

    echo "Uploading latest checksum to $latest_sha_path"
    gcloud storage cp \
      --cache-control="public, max-age=300" \
      --content-type="text/plain; charset=utf-8" \
      "${source_file}.latest.sha256" "$latest_sha_path"
  else
    # In --from-gcs backfill mode, only update latest.sha256 if latest matches v$VERSION
    latest_tmp="latest-$platform$ext"
    if gcloud storage cp "$latest_path" "$latest_tmp" >/dev/null 2>&1; then
      latest_hash=$(compute_sha256 "$latest_tmp")
      if [[ "$latest_hash" == "$actual_hash" ]]; then
        echo "Latest binary matches v$VERSION for $platform; uploading $latest_sha_path"
        gcloud storage cp \
          --cache-control="public, max-age=300" \
          --content-type="text/plain; charset=utf-8" \
          "${source_file}.latest.sha256" "$latest_sha_path"
      else
        echo "Latest binary for $platform differs from v$VERSION; leaving $latest_sha_path untouched."
      fi
    fi
  fi

  echo ""
done

# Publish consolidated SHA256SUMS to the GitHub Release for prod channel
if [[ "$CHANNEL" == "prod" && "$SKIP_GITHUB_RELEASE" == "false" ]]; then
  echo "Publishing SHA256SUMS to GitHub Release: $GITHUB_RELEASE_TAG"
  if [[ "$DRY_RUN" == "true" ]]; then
    echo "[DRY RUN] Would upload SHA256SUMS to GitHub Release $GITHUB_RELEASE_TAG (genkit-ai/genkit)"
  elif [[ -f gh_sha256sums_exists ]]; then
    echo "SHA256SUMS on GitHub Release $GITHUB_RELEASE_TAG already exists (verified matching), skipping upload."
  else
    gh release upload "$GITHUB_RELEASE_TAG" SHA256SUMS -R genkit-ai/genkit
    echo "Uploaded SHA256SUMS to https://github.com/genkit-ai/genkit/releases/tag/$GITHUB_RELEASE_TAG"
  fi
fi

echo ""
echo "=== Promotion complete ==="
echo "Run update_cli_metadata.sh to update the metadata files."
