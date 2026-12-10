# CLI Release Scripts

This directory contains scripts for managing Genkit CLI releases, including promotion from GitHub artifacts to Google Cloud Storage (GCS) and publishing SHA-256 checksums.

## Overview

The release management process consists of two scripts:
1. `promote_cli_gcs.sh` - Verifies build-time SHA-256 checksums, uploads binaries and `.sha256` files to GCS, and publishes a consolidated `SHA256SUMS` asset to the `genkit-cli@<VERSION>` GitHub Release (for `prod`)
2. `update_cli_metadata.sh` - Updates metadata JSON files (`latest.json` / `next.json`) with version and SHA-256 checksum information

## Prerequisites

- Google Cloud SDK (`gcloud`) installed and authenticated
- GitHub CLI (`gh`) installed and authenticated (for artifact downloads and uploading `SHA256SUMS` to GitHub Releases)
- Appropriate permissions on the GCS bucket (`genkit-assets-cli`)

## Usage

### Promoting from a GitHub Actions Run

```bash
# Promote binaries and checksums from a specific GitHub Actions run
./scripts/cli-releases/promote_cli_gcs.sh \
  --github-run-id=123456789 \
  --channel=next \
  --version=1.46.0

# Update metadata
./scripts/cli-releases/update_cli_metadata.sh \
  --channel=next \
  --version=1.46.0
```

### Promoting to Prod (GCS + GitHub Release `SHA256SUMS`)

```bash
# Promote binaries and checksums from a GitHub Actions run or release tag.
# For --channel=prod, this also uploads SHA256SUMS to the genkit-cli@1.46.0 GitHub Release.
./scripts/cli-releases/promote_cli_gcs.sh \
  --github-run-id=123456789 \
  --channel=prod \
  --version=1.46.0

# Update latest.json with version and per-platform sha256 fields
./scripts/cli-releases/update_cli_metadata.sh \
  --channel=prod \
  --version=1.46.0
```

### Backfilling Checksums for an Existing GCS Release

If a versioned release is already in GCS without `.sha256` files or a GitHub Release `SHA256SUMS` asset, backfill them directly from the existing versioned binaries without overwriting any binaries:

```bash
./scripts/cli-releases/promote_cli_gcs.sh \
  --from-gcs \
  --channel=prod \
  --version=1.46.0

./scripts/cli-releases/update_cli_metadata.sh \
  --channel=prod \
  --version=1.46.0
```

### Dry Run Mode

Both scripts support a `--dry-run` flag to preview actions without uploading anything:

```bash
./scripts/cli-releases/promote_cli_gcs.sh \
  --github-run-id=123456789 \
  --channel=next \
  --version=1.46.0 \
  --dry-run
```

## Script Options

### promote_cli_gcs.sh

| Option | Description | Required |
|--------|-------------|----------|
| `--github-run-id=ID` | GitHub Actions run ID to download artifacts from | Exactly one of `--github-run-id`, `--github-tag`, or `--from-gcs` |
| `--github-tag=TAG` | GitHub release tag to download binary assets from | Exactly one of `--github-run-id`, `--github-tag`, or `--from-gcs` |
| `--from-gcs` | Backfill `.sha256` files and GitHub `SHA256SUMS` from existing GCS versioned binaries | Exactly one of `--github-run-id`, `--github-tag`, or `--from-gcs` |
| `--channel=CHANNEL` | Target channel (`prod`/`next`) | No (default: `next`) |
| `--version=VERSION` | Version string for GCS paths (e.g. `1.46.0`) | Yes |
| `--bucket=BUCKET` | GCS bucket name | No (default: `genkit-assets-cli`) |
| `--github-release-tag=TAG` | GitHub Release tag to upload `SHA256SUMS` to | No (default: `genkit-cli@<VERSION>`) |
| `--skip-github-release` | Skip uploading `SHA256SUMS` to GitHub Release | No |
| `--dry-run` | Show what would be done without uploading anything | No |

### update_cli_metadata.sh

| Option | Description | Required |
|--------|-------------|----------|
| `--channel=CHANNEL` | Target channel (`prod`/`next`) | No (default: `next`) |
| `--version=VERSION` | Version to mark as latest | Yes |
| `--bucket=BUCKET` | GCS bucket name | No (default: `genkit-assets-cli`) |
| `--checksums-file=PATH` | Local `SHA256SUMS` file (defaults to reading `.sha256` from GCS) | No |
| `--dry-run` | Show what would be done without uploading anything | No |

## GCS Bucket Structure

The scripts create the following structure in GCS:

```
gs://genkit-assets-cli/
├── prod/
│   ├── linux-x64/
│   │   ├── latest
│   │   ├── latest.sha256
│   │   └── v1.46.0/
│   │       ├── genkit
│   │       └── genkit.sha256
│   ├── linux-arm64/
│   │   ├── latest
│   │   ├── latest.sha256
│   │   └── v1.46.0/
│   │       ├── genkit
│   │       └── genkit.sha256
│   ├── darwin-x64/
│   │   ├── latest
│   │   ├── latest.sha256
│   │   └── v1.46.0/
│   │       ├── genkit
│   │       └── genkit.sha256
│   ├── darwin-arm64/
│   │   ├── latest
│   │   ├── latest.sha256
│   │   └── v1.46.0/
│   │       ├── genkit
│   │       └── genkit.sha256
│   └── win32-x64/
│       ├── latest.exe
│       ├── latest.exe.sha256
│       └── v1.46.0/
│           ├── genkit.exe
│           └── genkit.exe.sha256
├── next/
│   └── [same structure as prod]
├── latest.json
└── next.json
```

## Metadata Format

The metadata JSON files contain version and SHA-256 information for the latest release:

```json
{
  "channel": "prod",
  "latestVersion": "1.46.0",
  "lastUpdated": "2026-11-30T22:17:12Z",
  "platforms": {
    "linux-x64": {
      "url": "https://storage.googleapis.com/genkit-assets-cli/prod/linux-x64/latest",
      "version": "1.46.0",
      "versionedUrl": "https://storage.googleapis.com/genkit-assets-cli/prod/linux-x64/v1.46.0/genkit",
      "sha256": "<64-char-hex>",
      "sha256Url": "https://storage.googleapis.com/genkit-assets-cli/prod/linux-x64/v1.46.0/genkit.sha256"
    }
  }
}
```

## Verification Tests

Run the local shell test suite covering `bin/install_cli`, `promote_cli_gcs.sh`, and `update_cli_metadata.sh`:

```bash
bash ./scripts/cli-releases/test_cli_scripts.sh
```

## Notes

- Binary naming conventions match those from `build-cli-binaries.yml`.
- Cache headers are set appropriately (1 hour for versioned files and `.sha256`, 5 minutes for `latest` and `latest.sha256`, 1 minute for metadata JSON).
- Before deploying an updated `bin/install_cli` to `cli.genkit.dev`, run `--from-gcs` backfill + `update_cli_metadata.sh` for both the currently live `prod` version (e.g. `1.46.0`) and `next` version (e.g. `1.33.0`, or promote a fresh `next` build) so `SHA256SUMS` is present on GitHub Releases and `.sha256` files exist in GCS for both channels.
