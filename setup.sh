#!/usr/bin/env bash
# Usage: bash setup.sh
set -e
python3.11 -m venv .venv || python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
