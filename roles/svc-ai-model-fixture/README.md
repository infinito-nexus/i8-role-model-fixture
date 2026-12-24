# Model fixture

## Description

[Model fixture](https://github.com/infinito-nexus/i8-role-model-fixture) is an AI that only pretends: it gives the answers somebody wrote down for it before. Programs that work with an AI are tested against it, so a test costs nothing, needs no internet and ends the same way every time.

## Overview

This role builds a small server and deploys it as the container `model-fixture`. The server speaks the formats of OpenAI and Anthropic and looks every answer up in a folder of scenario files. It is made for tests alone, so the role refuses to deploy unless the inventory sets `SVC_AI_MODEL_FIXTURE: true`.

## Features

- **Three formats:** Chat completions and responses as OpenAI speaks them, messages as Anthropic speaks them, each whole or streamed, with tool calls, token counts and the list of models.
- **Written answers:** The same question always gets the same answer. A question no scenario fits gets an error that shows what was asked, never an invented answer.
- **Accidents on demand:** Slow answers, limits, cut connections, broken tool calls, endless answers, server errors and refused keys, for one scenario or for the next requests.
- **A memory for tests:** The fixture gives back what it was asked, with the keys struck out.
- **Runs alone:** It needs no other role, no key, no graphics card and no internet once its image is built. Removing it breaks nothing but the tests that ask it.

## Developer notes

### Doors

Other programs reach the fixture over these doors and no others. On its own host its address is `http://127.0.0.1:8401`.

Another role reaches it at `http://model-fixture:8080`. The name `model-fixture` is only known to a role that asks for it in its own `meta/services.yml`, with both flags:

```yaml
model-fixture:
  enabled: true
  shared: true
```

Take care when the host is itself a container, as on many test machines. Core then opens port 8401 on every network interface, not on `127.0.0.1` alone. `/fixture` needs no key, so everybody who reaches that machine can read what was asked and switch accidents on. Run it there only in a closed network. A web page cannot ask the fixture anything: a request with an `Origin` header, or for a host name with a dot, gets 403.

| Door | What it is |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI's chat format |
| `POST /v1/responses` | OpenAI's responses format, `previous_response_id` included |
| `POST /v1/messages`, `POST /v1/messages/count_tokens` | Anthropic's messages format |
| `GET /v1/models`, `GET /v1/models/<name>` | The models, in Anthropic's format when the request has an `anthropic-version` header |
| the scenario folder | `volumes/scenarios` in the instance folder of the role; every `*.toml` file in it is read, and read again once it changes |
| `GET /fixture` | Whether the scenarios are fine, and what is wrong with them; status 503 as long as something is |
| `GET /fixture/requests` | What the three formats were asked, oldest first, and which scenario answered |
| `GET`, `POST`, `DELETE /fixture/accidents` | The accidents that are switched on; switch one on; switch all off |
| `POST /fixture/reset` | Forget the requests, the accidents and the kept responses |

Any key opens the three formats, but a request without one is refused as a provider would refuse it. `/fixture` needs no key. A request has to say its length; one sent in chunks or longer than 4 MB is refused and not kept. A conversation continued with `previous_response_id` may not grow longer than 4 MB either; the fixture then answers with status 413.

### Keys in what was asked

Tests should use made-up keys all the same. `/fixture/requests` and the error messages hide:

- the key the request was sent with, wherever it turns up again;
- everything below a name that says key, password, secret, credential, cookie, token or headers, in JSON texts such as tool arguments too;
- in running text what follows such a name (`API_KEY=…`, `masterKey: …`, `Authorization: …`): a value in quotes up to its closing quote, any other up to the next space;
- the user and password of a web address, private keys, and words with the shape of a well-known kind of key.

A key that stands in a sentence with nothing to tell it apart is not found. That goes for the single word `key:` in a sentence too. A harmless value named `key` or `tokens` is hidden as well; counts such as `max_tokens` stay readable.

### A test in ten lines

With the role's own example scenarios, for pytest:

```python
from openai import OpenAI


def test_the_model_asks_for_the_lamp():
    model = OpenAI(base_url="http://127.0.0.1:8401/v1", api_key="any")
    lamp = {"type": "function", "function": {"name": "lamp_set"}}
    question = {"role": "user", "content": "Turn on the lamp."}
    asked = {"model": "fixture-small", "messages": [question], "tools": [lamp]}
    call = model.chat.completions.create(**asked).choices[0].message.tool_calls[0]
    assert call.function.arguments == '{"state":"on"}'
```

### Scenarios

A scenario says what has to be asked and what is answered. This is a whole file:

```toml
models = ["fixture-large", "fixture-small"]

[[scenario]]
name = "the lamp is asked for"
match = { last_message = "Turn on the lamp." }
answer = { tool_calls = [{ name = "lamp_set", arguments = { state = "on" } }] }

[[scenario]]
name = "the lamp is on"
match = { last_message = "Turn on the lamp.", tool_result = { contains = "ok" } }
answer = { text = "The lamp is on." }
```

- **`models`:** The models the fixture offers. All files share one list, and one of them has to name a model.
- **`match`:** `last_message` (the last message of the user), `tool_result` (what a tool gave back) and `model`. Each is a text that has to be equal, or one of `{ equals = … }`, `{ contains = … }` and `{ regex = … }`. All of them have to fit.
- **`tool_result`:** A request that hands in tool results only meets scenarios with a `tool_result`, any other request only those without. That is how one conversation walks from scenario to scenario.
- **`answer`:** A `text`, `tool_calls`, or both. `usage = { input_tokens = 7000, output_tokens = 9 }` sets the counts; without it four characters count as one token.
- **`accident`:** What goes wrong, see below.

The first scenario that fits answers, file by file in the order of their names. A mistake in any file stops all answers until it is mended, and `GET /fixture` names it. A scenario that calls a tool is an error too when the request does not offer that tool or forbids tools with `tool_choice` `none`. So is a tool result whose id belongs to no earlier tool call, as with a real provider.

### Accidents

An accident is part of a scenario, or a call to `POST /fixture/accidents` switches it on for whatever is asked next:

```bash
curl http://127.0.0.1:8401/fixture/accidents --json '{"kind": "limit", "retry_after": 7, "times": 1}'
```

| `kind` | Needs | What happens |
| --- | --- | --- |
| `slow` | `seconds` | The answer comes that much later |
| `limit` | `retry_after` | Status 429 and when to ask again, in seconds |
| `cut` | | Half of the answer, then the connection ends |
| `broken_tool_call` | | The arguments of the tool call stop in the middle; whole Anthropic messages carry an empty `input` instead, as that format cannot hold broken ones |
| `too_long` | `tokens`, up to 20000 | The answer repeats itself up to that length, or up to the limit the request sets, and says that it ran out of room |
| `server_error` | `status` | That status, from 500 to 599 |
| `wrong_key` | | Status 401, whatever the key |

Accidents hit the three formats, not the list of models or the counting of tokens.

`times` says how many requests an accident hits. Without it a switched-on accident stays until it is switched off. Accidents that are switched on come before those of a scenario, the oldest first, and one that cannot hit an answer waits for one it can. At most 100 can be switched on at once; one more is refused. The fixture serves 32 connections at once, `/fixture` included: while 32 slow answers are awaited, the next request has to wait too.

### In front of it: LiteLLM

Give LiteLLM the model `openai/fixture-small` with the `api_base` `http://model-fixture:8080/v1`, or `anthropic/fixture-large` with `http://model-fixture:8080`, and any `api_key`. The tests of the role's repository hold the same conversations with and without LiteLLM 1.106.6 between them and expect the same answers, counts, errors and accidents.

### What it does not pretend

It counts tokens by length, not as a provider does. It answers with text and tool calls only: more than one answer at once (`n`), sound, web search in chat completions, background responses, stored conversations and stored prompts are refused rather than ignored. Pictures and files in a request are taken and count as nothing.

It does not shorten a written answer to the limit of the request (`max_tokens`, `max_completion_tokens`, `max_output_tokens`). Only the accident `too_long` keeps to that limit, and `max_tokens` 0 in Anthropic's format gives an empty answer. Of `tool_choice` it heeds `none` alone: a scenario decides which tool is called, not the request.

Of the tools a request offers, a scenario can call the functions only. Tools a provider runs itself, such as web search in the responses format, and custom tools are taken and never used. An `item_reference` in the responses format is refused, because single items are not kept. In the responses format the results after the last tool call are the ones a scenario matches.

### Before you change the server

These parts look needless and are not:

- The server handles the stop signal itself. Without that every stop of the container takes ten seconds.
- Every answer closes its connection. A client that uses an old connection again would fail now and then.
- Only one request is worked on at a time. A request takes many times its size in memory once it is read.
- After a mistake in the server only the kind of error and its place are logged. The message could hold a part of the request, and so a key.
- After a refusal the server still reads what the client sends. Otherwise the client loses the refusal.
- A text that starts with a bracket need not be JSON. One of many thousand brackets makes Python give up, so that error is caught.

### Size and data

| Measured on amd64 | Memory |
| --- | --- |
| at rest | 15 MB |
| 32 requests of 1 MB at once | 56 MB |
| 32 requests of 4 MB at once, the largest it takes | 159 MB |

The limits in `meta/services.yml` are 256 MB of memory, one processor and 64 processes; the image takes 77 MB of disk. A short question is answered in a few milliseconds, one with 1 MB of conversation in about 0.3 s. The image is built for amd64 and arm64.

The scenario folder is the only data and the only place to back up. What was asked stays in memory alone, the oldest requests go once they fill 8 MB, and a restart forgets everything.
