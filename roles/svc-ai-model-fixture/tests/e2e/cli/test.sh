#!/usr/bin/env bash
# Environment:
#   MODEL_FIXTURE_CID: the container of the server
#   MODEL_FIXTURE_PORT: the port the server listens on inside it
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

[[ -n "${MODEL_FIXTURE_CID}" ]] || {
	echo "[FATAL] MODEL_FIXTURE_CID is empty; the server container was not resolved" >&2
	exit 2
}

# nocheck: container-exec-resolver  address resolved by the caller and passed in
container exec -i -e "PORT=${MODEL_FIXTURE_PORT}" "${MODEL_FIXTURE_CID}" \
	python3 -I - <"${here}/probe.py"
