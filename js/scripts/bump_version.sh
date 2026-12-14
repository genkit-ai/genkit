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

set -e

DRY_RUN="${DRY_RUN:-false}"

echo RELEASE_TYPE=$RELEASE_TYPE
echo PREID=$PREID
echo DRY_RUN=$DRY_RUN

ROOT=`pwd`
echo ROOT=$ROOT

TAGS=()
NEWLINE=$'\n'
COMMIT_MSG="chore: version bump$NEWLINE$NEWLINE"

is_dry_run() {
    [[ "$DRY_RUN" == "true" || "$DRY_RUN" == "1" ]]
}

run_npm_version() {
    local work_dir="$1"
    shift
    if is_dry_run; then
        (cd "$work_dir" && npm version "$@" --no-git-tag-version --ignore-scripts)
    else
        (cd "$work_dir" && npm version "$@")
    fi
}

apply_version_bump() {
    local work_dir="$1"

    run_npm_version "$work_dir" "$PKG_RELEASE_TYPE" --preid "$PREID" || return 1
    NEW_VERSION=$(node -p "require(process.argv[1]).version" "$work_dir/package.json") || return 1

    # Apply --floor against the base version (pre-release stripped) on all
    # release types, matching genkit-dart's floors semantics. Once reached,
    # the floor is a no-op and can be removed.
    if [[ -n "$FLOOR" ]]; then
        BELOW_FLOOR=$(node -e '
            const parse = v => v.split("-")[0].split(".").map(Number);
            const [aM, am, ap] = parse(process.argv[1]);
            const [bM, bm, bp] = parse(process.argv[2]);
            const lt = aM !== bM ? aM < bM : am !== bm ? am < bm : ap < bp;
            console.log(lt ? "true" : "false");
        ' "$NEW_VERSION" "$FLOOR") || return 1
        if [[ "$BELOW_FLOOR" == "true" ]]; then
            local floor_target="$FLOOR"
            if [[ "$RELEASE_TYPE" == pre* ]]; then
                floor_target="${FLOOR}-${PREID}.0"
            fi
            run_npm_version "$work_dir" "$floor_target" || return 1
            NEW_VERSION=$(node -p "require(process.argv[1]).version" "$work_dir/package.json") || return 1
        fi
    fi
}

bump_version() {
    PACKAGE_PATH=$1
    shift
    PACKAGE_NAME=$1
    shift

    FLOOR=""
    TAG_PREFIXES=()
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --floor)
                if [[ $# -lt 2 || -z "$2" ]]; then
                    echo "--floor requires a version argument for $PACKAGE_NAME" >&2
                    exit 1
                fi
                FLOOR="$2"
                shift 2
                ;;
            --floor=*)
                FLOOR="${1#--floor=}"
                if [[ -z "$FLOOR" ]]; then
                    echo "--floor requires a version argument for $PACKAGE_NAME" >&2
                    exit 1
                fi
                shift
                ;;
            -*)
                echo "Unknown option '$1' for $PACKAGE_NAME" >&2
                exit 1
                ;;
            *)
                TAG_PREFIXES+=("$1")
                shift
                ;;
        esac
    done
    echo TAG_PREFIXES "${TAG_PREFIXES[*]}"
    TAG_PREFIXES+=("$PACKAGE_NAME@")

    if [[ -n "$FLOOR" && ! "$FLOOR" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
        echo "Invalid --floor '$FLOOR' for $PACKAGE_NAME: must be a stable X.Y.Z version" >&2
        exit 1
    fi

    cd "$PACKAGE_PATH"
    OLD_VERSION=`node -p "require('./package.json').version"`

    # Keep 0.x packages on 0.x during bulk major/premajor bumps; single-package
    # bumps leave KEEP_PRE_V1 unset so they can still graduate to 1.0.0.
    PKG_RELEASE_TYPE=$RELEASE_TYPE
    if [[ "${KEEP_PRE_V1:-false}" == "true" && "$OLD_VERSION" == 0.* ]]; then
        if [[ "$RELEASE_TYPE" == "premajor" ]]; then
            PKG_RELEASE_TYPE="preminor"
        elif [[ "$RELEASE_TYPE" == "major" ]]; then
            PKG_RELEASE_TYPE="minor"
        fi
    fi

    if is_dry_run; then
        # Run npm version in a temp dir so package.json stays untouched while
        # computing the exact next semver version.
        TMP_DIR=$(mktemp -d)
        cp package.json "$TMP_DIR/package.json"
        if apply_version_bump "$TMP_DIR"; then
            rm -rf "$TMP_DIR"
        else
            rm -rf "$TMP_DIR"
            cd "$ROOT"
            return 1
        fi
    else
        apply_version_bump "$PWD"
    fi

    COMMIT_MSG="$COMMIT_MSG$PACKAGE_NAME version from $OLD_VERSION to $NEW_VERSION$NEWLINE"


    for TAG_PREFIX in "${TAG_PREFIXES[@]}"
    do
        TAG="$TAG_PREFIX$NEW_VERSION"
        echo "add tag: $TAG"
        TAGS+=("$TAG")
    done

    if is_dry_run; then
        echo " - [dry-run] would bump $PACKAGE_PATH $PACKAGE_NAME $OLD_VERSION -> $NEW_VERSION tag $TAG"
    else
        echo " - bumped $PACKAGE_PATH $PACKAGE_NAME $OLD_VERSION -> $NEW_VERSION tag $TAG"
    fi

    cd "$ROOT"
}

commit_and_tag() {
    if is_dry_run; then
        echo "[dry-run] Skipping git commit and git tag"
        echo "[dry-run] Commit message:"
        echo "$COMMIT_MSG"
        echo "[dry-run] Tags:"
        for TAG in "${TAGS[@]}"
        do
            echo "  $TAG"
        done
        return
    fi

    git status
    git commit -a -m "$COMMIT_MSG"

    for TAG in "${TAGS[@]}"
    do
        echo "tag with $TAG"
        git tag "$TAG"
    done
}
