# Changelog

## Unreleased

- `svc-ai-model-fixture`: a pretended AI provider for tests. It speaks OpenAI's chat and responses formats and Anthropic's messages format, whole and streamed, with tool calls, token counts and the list of models.
- Answers come from a folder of scenario files; a question without a scenario is an error that shows what was asked.
- Accidents per scenario or by a call to `/fixture`: slow, limit, cut, broken tool call, too long, server error and wrong key.
- `/fixture/requests` gives back what was asked, with the keys struck out.
- The role refuses to deploy unless the inventory sets `SVC_AI_MODEL_FIXTURE: true`.
- Pins Infinito.Nexus core v17.0.0 (`e36fd72a1d83a77a565077525e82ce454fdeb849`), but was tested only with core's main branch at `4cd54667829fe7a7300537a2e2c0bad400892255`.
