#!/bin/sh
# Writes the model library's index of a models folder: one entry per model,
# from <id>.safetensors (or its parts) and <id>.json.
#   model-index.sh <models folder> <address the files are served under>
set -eu
BASE="$2/"
cd "$1"
{
  ls | sed -n -E 's/^([A-Za-z0-9_-]{1,96})\.(safetensors(\.part[0-9]+)?|json)$/\1 \2/p' |
    awk '$1 != "index" {print $1, ($2 == "json" ? "spectral" : "transformer")}' | sort -u |
    while read -r id trainer; do
      if [ "$trainer" = transformer ]; then
        files=$(ls | grep -E "^$id\.safetensors(\.part[0-9]+)?$" | sort -V)
      else
        files="$id.json"
      fi
      # The names above contain no spaces.
      set -- $files
      jq -n --arg id "$id" --arg trainer "$trainer" --arg base "$BASE" \
        --arg sha256 "$(cat -- "$@" | sha256sum | cut -d' ' -f1)" --argjson bytes "$(cat -- "$@" | wc -c)" \
        '{id: $id, name: $id, trainer: $trainer, bytes: $bytes, sha256: $sha256, parts: [$ARGS.positional[] | $base + .]}' \
        --args "$@"
    done
} | jq -s '{models: .}'
