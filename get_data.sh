#!/bin/bash
# Downloads the training data (international results 1872-present).
# No login/token needed - pulled straight from the dataset author's GitHub.
# Run:  bash get_data.sh

set -e
mkdir -p data
echo "Downloading international football results (1872-present)..."
curl -sL -o data/results.csv \
  https://raw.githubusercontent.com/martj42/international_results/master/results.csv

echo "Done. $(wc -l < data/results.csv) rows -> data/results.csv"
head -1 data/results.csv
