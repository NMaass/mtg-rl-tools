#!/usr/bin/env bash
set -euo pipefail

# Pin all repo helper calls to Nick's non-LAAG gcloud profile.
exec gcloud --configuration=default "$@"
