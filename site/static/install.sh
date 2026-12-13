#!/bin/sh
# curl -fsSL https://eshkol.ai/install.sh | sh
# For options, pipe to sh -s -- --variant xla --prefix "$HOME/.eshkol"
set -eu
export LC_ALL=C

die() { printf 'Eshkol: %s\n' "$*" >&2; exit 1; }

usage() {
    printf '%s\n' 'Usage: install.sh [--version TAG] [--variant lite|xla|cuda]' \
        '                  [--prefix DIR] [--no-path] [--dry-run]'
}

check_version() {
    runner=$1/bin/eshkol-run
    [ -x "$runner" ] || die "Missing executable: $runner"
    [ "$(cat "$1/share/eshkol/release-tag")" = "$version" ] || die "Incorrect release tag"
    reported=$("$runner" --version) || die "Could not run $runner --version"
    [ "$reported" = "Eshkol Compiler $version" ] || die "Unexpected compiler version: $reported"
}

finish() {
    if [ "$publishing" = yes ]; then
        # An item absent from the staged tree has already been moved into place.
        while IFS= read -r entry; do
            if [ ! -e "$sdk/$entry" ] && [ ! -L "$sdk/$entry" ]; then
                mv "$prefix/$entry" "$sdk/"
            fi
        done < "$stage/files"
        if [ -n "$backup" ]; then
            for saved in "$backup"/* "$backup/.eshkol-files"; do
                if [ -e "$saved" ] || [ -L "$saved" ]; then
                    mv "$saved" "$prefix/"
                fi
            done
            rmdir "$backup"
        fi
    fi
    if [ "$locked" = yes ]; then rmdir "$lock"; fi
    rm -rf "$stage"
}

install_sdk() {
    version=v1.4.0-connection
    variant=lite
    prefix=${HOME:+"$HOME/.eshkol"}
    hint=yes
    dry=no
    while [ "$#" -gt 0 ]; do
        case $1 in
            --version|--variant|--prefix)
                case ${2-} in ''|--*) die "$1 requires a value" ;; esac
                case $1 in
                    --version) version=$2 ;;
                    --variant) variant=$2 ;;
                    --prefix) prefix=$2 ;;
                esac
                shift ;;
            --no-path) hint=no ;;
            --dry-run) dry=yes ;;
            -h|--help) usage; return ;;
            *) usage >&2; die "Unknown option: $1" ;;
        esac
        shift
    done
    case $version in
        *[!A-Za-z0-9._-]*|*..*) die "Invalid release tag: $version" ;;
        v[0-9]*) ;;
        *) die "Expected a release tag such as v1.4.0-connection" ;;
    esac
    case $variant in lite|xla|cuda) ;; *) die "Unknown variant: $variant" ;; esac
    case $(uname -s) in
        Darwin) platform=macos ;;
        Linux) platform=linux ;;
        *) die "Supported systems are macOS and Linux" ;;
    esac
    case $(uname -m) in
        arm64|aarch64) arch=arm64 ;;
        x86_64|amd64) arch=x64 ;;
        *) die "Supported architectures are arm64 and x64" ;;
    esac
    if [ "$platform" = macos ] && [ "$variant" = cuda ]; then
        die "macOS releases provide lite and xla"
    fi
    case $prefix in
        '') die "Set HOME or supply --prefix" ;;
        /*) ;;
        *) prefix=$PWD/$prefix ;;
    esac

    name=eshkol-$version-$platform-$arch-$variant
    archive=$name.tar.gz
    base=https://github.com/tsotchke/eshkol/releases/download/$version
    printf 'Archive: %s\nURL: %s/%s\nChecksums: %s/SHA256SUMS.txt\nPrefix: %s\n' \
        "$archive" "$base" "$archive" "$base" "$prefix"
    if [ "$dry" = yes ]; then return; fi

    umask 077
    mkdir -p "$prefix"
    stage=$prefix/.staging-$$
    mkdir "$stage" || die "Cannot create staging directory: $stage"
    lock=$prefix/.eshkol-install-lock
    locked=no
    publishing=no
    backup=
    trap finish 0
    trap 'exit 1' HUP INT TERM
    curl -fsSL "$base/SHA256SUMS.txt" -o "$stage/SHA256SUMS.txt"
    expected=$(awk -v file="$archive" '
        { sub(/\r$/, "") }
        substr($0, 65) == "  " file || substr($0, 65) == " *" file {
            hash = substr($0, 1, 64)
            count++
        }
        END { if (count == 1 && hash ~ /^[[:xdigit:]]+$/) print tolower(hash) }
    ' "$stage/SHA256SUMS.txt")
    [ -n "$expected" ] || die "Expected one SHA-256 entry for $archive"
    curl -fsSL "$base/$archive" -o "$stage/$archive"
    if [ "$platform" = macos ]; then
        actual=$(shasum -a 256 < "$stage/$archive")
    else
        actual=$(sha256sum < "$stage/$archive")
    fi
    [ "${actual%% *}" = "$expected" ] || die "SHA-256 mismatch for $archive"

    tar -xzf "$stage/$archive" -C "$stage"
    sdk=$stage/$name
    check_version "$sdk"

    # Reserve only the top-level entries shipped by the SDK. Keep local
    # configuration and retain the previous installation on upgrades.
    mkdir "$lock" || die "Installation is locked: $lock"
    locked=yes
    inventory=$prefix/.eshkol-files
    for item in "$sdk"/*; do
        entry=${item##*/}
        if [ -e "$prefix/$entry" ] || [ -L "$prefix/$entry" ]; then
            if [ ! -f "$inventory" ] || ! grep -Fxq -e "$entry" "$inventory"; then
                die "$prefix/$entry already exists. Choose another --prefix."
            fi
        fi
        printf '%s\n' "$entry" >> "$stage/files"
    done
    if [ -e "$inventory" ] || [ -L "$inventory" ]; then
        mkdir "$prefix/.previous-$$"
        backup=$prefix/.previous-$$
        printf 'Previous SDK: %s\n' "$backup"
    fi
    publishing=yes
    if [ -n "$backup" ]; then mv "$inventory" "$backup/"; fi
    for item in "$sdk"/*; do
        dest=$prefix/${item##*/}
        if [ -e "$dest" ] || [ -L "$dest" ]; then
            mv "$dest" "$backup/"
        fi
        mv "$item" "$prefix/"
    done
    check_version "$prefix"
    mv "$stage/files" "$inventory"
    publishing=no
    printf 'Installed and verified %s (%s)\n' "$reported" "$variant"
    if [ "$hint" = yes ]; then
        bin=$(printf '%s' "$prefix/bin" | sed "s/'/'\\\\''/g")
        printf '%s\n' 'Run this command in your shell to add Eshkol to PATH.' \
            "export PATH='$bin':\"\$PATH\""
    fi
}

install_sdk "$@"
