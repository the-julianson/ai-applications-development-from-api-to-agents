# LLMs Output Tuning

In this task, you will experiment with output tuning parameters across different AI providers. The goal is to understand
how parameters like temperature, top_p, structured output, reasoning/thinking, and others affect model responses.

---

## Task

### 1. OpenAI Chat Completions
Open [openai_chat_completions_task.py](openai_chat_completions_task.py) and follow TODO 1–10:
- `n`, `temperature`, `top_p`, `max_tokens`, `stop`
- `response_format` (structured JSON output with `json_schema`)
- `frequency_penalty`, `presence_penalty`, `seed`
- `reasoning_effort` (extended thinking)

Parameters are passed as kwargs to `run()`.

### 2. OpenAI Responses API
Open [openai_responses_task.py](openai_responses_task.py) and follow TODO 1–8.

Key differences from Chat Completions:
- `max_tokens` → `max_output_tokens`
- `response_format` → `text` with format object
- `reasoning_effort` → `reasoning={"effort": "..."}`
- New: `instructions` (replaces system message), `store` + `previous_response_id`, `truncation`, `metadata`

Parameters are passed as kwargs to `run()`.

### 3. Anthropic (Optional)
Open [anthropic_task.py](anthropic_task.py) and follow TODO 1–6:
- `temperature`, `top_p`, `top_k`, `stop_sequences`
- `output_config` (structured JSON output)
- `thinking` (extended thinking with budget)

Parameters are passed as kwargs to `run()`.

### 4. Gemini (Optional)
Open [gemini_task.py](gemini_task.py) and follow TODO 1–6:
- `temperature`, `topP`, `topK`, `maxOutputTokens`
- `responseMimeType` + `responseSchema` (structured output)
- `thinkingConfig` (extended thinking with budget)

All parameters must be passed inside `generationConfig={...}`.

The Gemini task file uses `thinkingConfig: {"thinkingBudget": 5000}`. The older names `thinkMode` and `thinkBudget` are rejected by the current API.

---

## Tests

The tests live in [`tests/`](tests/). Most of them replay saved HTTP responses from [`tests/cassettes/`](tests/cassettes/), so a normal run does not call the provider APIs and does not spend tokens. A few tests are marked `live`. Those call the real APIs, spend tokens, and stay skipped unless you ask for them.

### 1. Set up the environment

From the repository root, with the virtual environment active:

```bash
pip install -r requirements-dev.txt
```

The provider clients refuse to start when a key is missing, even for cassette replay. Set all three variables before running the tests:

- `OPENAI_API_KEY`
- `ANTHROPIC_API_KEY`
- `GEMINI_API_KEY`

You can copy [`.env.example`](../.env.example) to `.env` and fill in the values, or export the variables in your shell. Do not commit `.env` or paste keys into chat, logs, or pull requests.

Cassette replay only needs the variables to be non-empty. Live tests need valid keys with available quota. Gemini's free tier is tightly rate-limited, so a live Gemini run can fail with HTTP 429 even when the key is valid.

### 2. Run the default suite

```bash
pytest
```

This replays the recorded cassettes and skips every live test. You can also run one provider:

```bash
pytest t2_llms_output_tuning/tests/test_openai_chat_completions.py
pytest t2_llms_output_tuning/tests/test_openai_responses.py
pytest t2_llms_output_tuning/tests/test_anthropic.py
pytest t2_llms_output_tuning/tests/test_gemini.py
```

Gemini cassette tests stay skipped until files exist in `tests/cassettes/test_gemini/`. After `GEMINI_API_KEY` is set and quota is available, record them once:

```bash
pytest t2_llms_output_tuning/tests/test_gemini.py --record-mode=once
```

Leave a pause between Gemini calls if the free-tier limit is 5 requests per minute.

### 3. Run the live tests

Live tests send real requests. They need valid API keys, and they spend tokens.

```bash
pytest --run-live
```

To run only the live tests:

```bash
pytest --run-live -m live
```

The same switch is available as an environment variable:

```bash
RUN_LIVE_LLM_TESTS=1 pytest
```

On Windows PowerShell:

```powershell
$env:RUN_LIVE_LLM_TESTS="1"
pytest
```

The live tests currently check:

- Chat Completions: a higher `frequency_penalty` reduces repeated wording
- Responses API: temperature `0.0` is more stable than `2.0`, and `previous_response_id` can recall a stored turn
- Anthropic: temperature `0.0` is more stable than `1.0`

Without `--run-live` or `RUN_LIVE_LLM_TESTS=1`, those tests are skipped on purpose.

---

## Screenshots

These captures are from live Task 2 runs. API key headers are redacted.

![Pytest cassette suite](test-screenshots/pytest.png)

![OpenAI Chat Completions output tuning](test-screenshots/openai-chat-completions.png)

![OpenAI Responses output tuning](test-screenshots/openai-responses.png)

![Anthropic output tuning](test-screenshots/anthropic.png)

A new Gemini chat screenshot is not included here. The free-tier daily quota for `gemini-3-flash-preview` was exhausted when these captures were made.
