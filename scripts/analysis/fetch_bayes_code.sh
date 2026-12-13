#!/usr/bin/env bash
# Fetch the Bayesian multi-order model of Petrović & Scholtes (WWW '22) from its
# Zenodo release (doi:10.5281/zenodo.4809434), for scripts/analysis/bayes_order.py:
#
#   scripts/analysis/fetch_bayes_code.sh            # -> external/bmon/
#   python -I scripts/analysis/bayes_order.py jinan --code external/bmon --max-order 10
#
# The four files are checked against the checksums of the copy the manuscript's
# Bayesian orders were computed with, so the criterion means the same thing on
# every machine. They are not vendored into this repository.
set -euo pipefail

DEST="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/external/bmon}"
RECORD="https://zenodo.org/api/records/4809434/files"
mkdir -p "$DEST"

for f in bayes_multi_order_model_1.py constraint.py paths.py transition_counts.py; do
    if [ ! -s "$DEST/$f" ]; then
        echo "fetching $f"
        curl -fsSL "$RECORD/$f/content" -o "$DEST/$f"
    fi
done

cd "$DEST"
md5sum -c --quiet - <<'EOF'
f220762bbcf9c290457c900bdc1ad0b8  bayes_multi_order_model_1.py
62db2cc3abbebcc13ceebaa997bf569a  constraint.py
9e9e24a91e518a790862ece74d616439  paths.py
521859cf5ab5c806ae7c11ecc9c23ff3  transition_counts.py
EOF
echo "Bayesian multi-order model code verified in $DEST"
