# i8-role-model-fixture

This is an AI that only pretends: it gives the answers somebody wrote down for it before. Programs that work with an AI are tested against it, so a test costs nothing, needs no internet and ends the same way every time.

This repository holds the Infinito.Nexus application role `svc-ai-model-fixture` under `roles/svc-ai-model-fixture/`. [Its README](roles/svc-ai-model-fixture/README.md) lists the doors, the scenario format, the accidents and a test of ten lines. It is published under the Infinito.Nexus Community License (Non-Commercial) (see `LICENSE`).

`infinito.yml` pins Infinito.Nexus core v17.0.0. The role was not tested with that release. It was tested only with a newer state of core's main branch, commit `4cd54667829fe7a7300537a2e2c0bad400892255`, and a full deploy has not run yet.

## Tiers

Infinito.Nexus distinguishes four role tiers, defined in [requirement 142](https://github.com/infinito-nexus/core/blob/main/docs/requirements/142-official-roles.md):
- **core:** a role in the core repository itself.
- **official:** a role listed in core's `meta/official_roles.yml`, pinned by tag and commit and shown on the catalog pages.
- **community:** any public repository with the GitHub topic `infinito-nexus-role`.
- **private:** a role declared only in an inventory.

This repository becomes a community role once it carries the topic:

```bash
gh repo edit --add-topic infinito-nexus-role
```

## Install

Declare the role for the hosts that run it; core pulls `roles/svc-ai-model-fixture/` at the given release before the deploy:

```yaml
SVC_AI_MODEL_FIXTURE: true
applications:
  svc-ai-model-fixture:
    custom: true
    source:
      url: https://github.com/infinito-nexus/i8-role-model-fixture.git
      version: <release tag>
      path: roles/svc-ai-model-fixture
```

`SVC_AI_MODEL_FIXTURE: true` belongs into test inventories only. Without it the role refuses to deploy.

## Test

`.github/workflows/test.yml` runs on every push and pull request what `scripts/test.sh` runs here: the tests of the role, then the clients of OpenAI and Anthropic with and without a real LiteLLM in front of the fixture. It installs what it needs into `.venv` and needs Python 3.13 or newer; GitHub runs it with 3.13:

```bash
scripts/test.sh
```

`tests/requirements.in` names the four packages the tests use. `tests/requirements.txt` is made from it: it names every package they bring along, with the exact version and a checksum. Never change it by hand. After a change of `tests/requirements.in` make it anew:

```bash
uv pip compile --universal --generate-hashes --python-version 3.13 --no-header --no-annotate --output-file tests/requirements.txt tests/requirements.in
```

With `MODEL_FIXTURE_URL` set, the clients ask that fixture instead of starting one. It has to hold `tests/clients/scenarios.toml` and `roles/svc-ai-model-fixture/files/scenarios/example.toml`.

## Verify

This check cannot be green yet, for two reasons:

- `.github/workflows/verify.yml` calls the workflow `call-role-verify.yml` of core at the commit `infinito.yml` pins. Core v17.0.0 does not have that workflow yet, so the run cannot even start.
- A later core release will have it, but then every deploy job stops at the guard: the role refuses to deploy unless the inventory sets `SVC_AI_MODEL_FIXTURE: true`, and the workflow has no input that sets it.

A red verify run therefore says nothing about the role. Until core can set the flag, look at the run of `test.yml` instead.

Later the check is meant to deploy the role in every variant, mode, network, distribution, filesystem and architecture core computes for it. Keep the file exactly as rendered: core compares its sha256, its `uses` commit and the job list of the run with what it computes itself.

## Update

`.github/workflows/update.yml` looks for a newer core release on every core release dispatch and once a day. It pins the newest tag in `infinito.yml` and the verify caller on the branch `update/infinito-<tag>`, opens a pull request and asks GitHub to merge it once every required check is green. It needs the repository secret `INFINITO_ROLE_TOKEN`, a token with write access to contents, pull requests and workflows.

For now merge these pull requests by hand, after a look at the run of `test.yml`. Verify cannot be green yet (see above), so it cannot decide. Do not set `INFINITO_ROLE_TOKEN` yet: without a required check GitHub merges the pull request at once, even when a check is red.

Once verify can be green, allow auto-merge, make the verify check required on the default branch, and set the secret last.

`.github/workflows/release.yml` tags the next patch release after such a pull request merged. Minor and major releases stay manual.

## Submit

Once a release tag has a green verify run, open the submission from a core checkout with the `i8-role-submit` skill. It writes the role's entry of `meta/official_roles.yml` into a pull request on core, which a maintainer merges.

## Licence

Copyright 2026 Kevin Veen-Birkenbach. This repository is published under the Infinito.Nexus Community License (Non-Commercial); see `LICENSE`.
