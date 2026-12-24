#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

requirements=tests/requirements.txt
if ! cmp -s "${requirements}" .venv/installed; then
	python3 -m venv .venv
	.venv/bin/pip install --quiet --require-hashes --requirement "${requirements}"
	cp "${requirements}" .venv/installed
fi

for kind in unit integration; do
	(
		cd "roles/svc-ai-model-fixture/tests/${kind}/python"
		"${OLDPWD}/.venv/bin/python" -m unittest discover
	)
done
.venv/bin/python -m unittest discover --start-directory tests --top-level-directory .
