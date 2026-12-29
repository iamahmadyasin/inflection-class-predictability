#!/usr/bin/env bash
# Title: Download input data
# Description: Clones the UniMorph language repositories and the four Paralex lexicons
#   listed in data/sources.tsv and checks out the commit used in the analysis.
# Inputs: data/sources.tsv; environment variable DATA (default data)
# Outputs: DATA/unimorph/core/{lang}, DATA/unimorph/added/{lang}, DATA/paralex/{name}
# Dependencies: bash, git
# Author: Ahmad Yasin
# License: MIT

set -euo pipefail
DATA="${DATA:-data}"
tail -n +2 data/sources.tsv | while IFS=$'\t' read -r group name url commit; do
  case "$group" in
    paralex) dest="$DATA/paralex/$name" ;;
    *) dest="$DATA/unimorph/$group/$name" ;;
  esac
  if [[ ! -d "$dest" ]]; then
    git clone --quiet "$url" "$dest"
  fi
  git -C "$dest" checkout --quiet "$commit"
done
