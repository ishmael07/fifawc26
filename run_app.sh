#!/bin/bash
# Launches the web UI. Run:  bash run_app.sh
#
# Needs your football-data.org API key for the Live tab (other tabs work without).
# Set it once in your shell:   export FOOTBALL_DATA_TOKEN=your_key_here
# (or copy .env.example to .env and load it).
if [ -f .env ]; then export $(grep -v '^#' .env | xargs); fi

if [ -z "$FOOTBALL_DATA_TOKEN" ]; then
  echo "⚠️  FOOTBALL_DATA_TOKEN not set - the Live tab won't load."
  echo "    Get a free key at football-data.org, then: export FOOTBALL_DATA_TOKEN=your_key"
fi

# call streamlit via python3 -m so it works even when it's not on your PATH
python3 -m streamlit run app.py
