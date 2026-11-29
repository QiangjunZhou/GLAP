#!/bin/bash
# snapshot_transformer.sh
#
# This script renames and processes CSV snapshot files organized
# under static/dynamic folders for a given scale factor (sf).

sf=10

# Define the top-level directory path for snapshots
dir_parent_path="../ldbc/bi${sf}/composite-projected-fk/initial_snapshot"

# Iterate through each subdirectory under the parent (e.g., static or dynamic)
for dir_path in "$dir_parent_path"/*; do
  if [ -d "$dir_path" ]; then
    echo "Processing directory: $dir_path"
    for folder in "$dir_path"/*; do
      if [ -d "$folder" ]; then
        # Change into the snapshot subfolder
        cd "$folder" || continue

        # Remove Spark metadata files: success marker and CRC checksum files
        rm -f _SUCCESS
        rm -f *.crc .*.crc

        # Decompress all gzip-compressed CSV files
        for file in *.csv.gz; do
          gunzip "$file"
        done
        
        # Rename each .csv file in the format "part-N.csv"
        for file in *.csv; do
          number=$(echo "$file" | cut -d '-' -f 2 | cut -d '.' -f 1)
          new_file_name="part-$number.csv"
          mv "$file" "$new_file_name"
          echo "Renamed $file to $new_file_name"
        done

        echo "Finished processing folder: $folder"
        # Return to the parent directory
        cd - > /dev/null || exit
      fi
    done
  fi
done
