#!/bin/sh
# Writes the model library's index of a models folder: one entry per model,
# from <id>.safetensors or its parts. The server reads a model's type from the file.
#   model-index.sh <models folder> <address the files are served under>
set -eu
BASE="$2/"
cd "$1"
{
  ls | sed -n -E 's/^([A-Za-z0-9_-]{1,96})\.safetensors(\.part[0-9]+)?$/\1/p' | sort -u |
    while read -r id; do
      # The names above contain no spaces.
      set -- $(ls | grep -E "^$id\.safetensors(\.part[0-9]+)?$" | sort -V)
      jq -n --arg id "$id" --arg base "$BASE" \
        --arg sha256 "$(cat -- "$@" | sha256sum | cut -d' ' -f1)" --argjson bytes "$(cat -- "$@" | wc -c)" \
        '{id: $id, name: $id, bytes: $bytes, sha256: $sha256, parts: [$ARGS.positional[] | $base + .]}' \
        --args "$@"
    done
} | jq -s '{models: .}'
