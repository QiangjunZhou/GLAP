#!/bin/bash

set -eu
set -o pipefail

SF_LIST=(1 3 10)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

# Parameters (shared across SFs)
PATH_PARA="$ROOT_DIR/dataset/ldbc"
PARA_PACKAGE="bi-parameters-sf1-to-sf30000.zip"
mkdir -p "$PATH_PARA"
if [ ! -f "$PATH_PARA/$PARA_PACKAGE" ] && [ ! -d "$PATH_PARA/bi-parameters" ]; then
  wget "https://repository.surfsara.nl/datasets/cwi/ldbc-snb-bi/files/$PARA_PACKAGE" --no-check-certificate
  unzip "$PARA_PACKAGE" -d "$PATH_PARA"
  rm "$PARA_PACKAGE"
fi

for SF in "${SF_LIST[@]}"; do
  # Data
  PATH_DATA="$ROOT_DIR/dataset/ldbc/bi$SF"
  DATA_PACKAGE="bi-sf$SF-composite-projected-fk.tar.zst"
  mkdir -p "$PATH_DATA"
  if [ ! -f "$PATH_DATA/composite-projected-fk/initial_snapshot/static/Place/part-0.csv" ]; then
    wget "https://repository.surfsara.nl/datasets/cwi/ldbc-snb-bi/files/$DATA_PACKAGE" --no-check-certificate
    tar -I zstd -xvf "$DATA_PACKAGE" -C "$PATH_DATA"
    mv "$PATH_DATA/bi-sf$SF-composite-projected-fk/graphs/csv/bi/composite-projected-fk" "$PATH_DATA/composite-projected-fk"
    rm "$DATA_PACKAGE"
  fi

  # Preprocess
  dir_parent_path="$PATH_DATA/composite-projected-fk/initial_snapshot"
  for dir_path in "$dir_parent_path"/*; do
    if [ -d "$dir_path" ]; then
      # dir_path (static/dynamic)
      echo "$dir_path"
      for folder in "$dir_path"/*; do
        if [ -d "$folder" ]; then
          cd "$folder"
          rm -f _SUCCESS

          for file in *.csv.gz; do
            [ -e "$file" ] || continue
            gunzip "$file"
          done

          for file in *.csv; do
            [ -e "$file" ] || continue
            number=$(echo "$file" | cut -d '-' -f 2 | cut -d '.' -f 1)
            new_file_name="part-$number.csv"
            mv "$file" "$new_file_name"
            echo "$file -> $new_file_name"
          done

          echo "Done: $folder"
          cd - >/dev/null
        fi
      done
    fi
  done
done
