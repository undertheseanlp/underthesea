#!/bin/bash
set -e

python /dictionary/seed.py
exec label-studio start --no-browser
