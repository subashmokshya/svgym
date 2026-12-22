#!/bin/sh
# Copy the gym and its task files into the Prime Intellect package, which must be self-contained.
set -e
cd "$(dirname "$0")/.."
rm -rf prime/svgym_trading/gym prime/svgym_trading/tasks
mkdir -p prime/svgym_trading/gym/data prime/svgym_trading/tasks
cp svgym/*.py prime/svgym_trading/gym/
cp svgym/data/*.json prime/svgym_trading/gym/data/
for f in sample50 hard20 expert6 audit8 induce8 plan6; do cp tasks/$f.jsonl prime/svgym_trading/tasks/; done
