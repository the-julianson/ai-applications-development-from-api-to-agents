from t2_llms_output_tuning._clients.openai_responses_client import OpenAIResponsesClient
from t2_llms_output_tuning._main import run
from commons.constants import OPENAI_TERRA_MODEL

# Set to None to disable structured output and get a normal text reply.
# Restore the TODO 4 schema from the comment under TODO 4 when you want JSON again.
LANGUAGES_TEXT_FORMAT = None

# Responses API differences from Chat Completions:
#  - "messages" -> "input", "system" message -> "instructions" param
#  - "max_tokens" -> "max_output_tokens"
#  - "response_format" -> "text" param with format object
#  - "stop" is not available in Responses API
#  - built-in conversation state via "store" + "previous_response_id"
#  - "truncation" strategy for long contexts

# TODO 1: temperature — controls randomness. Range: 0.0-2.0, default: 1.0
#  Query: "Give me a name for a coffee shop"
#  Try: temperature=0.0 vs temperature=2.0, compare outputs
#  ⚠️ Note: GPT-5.6 accepts a non-default temperature only with reasoning={"effort": "none"}
#  Observed: 0.0 -> "Juniper & Bean"; 2.0 -> "Ember & Oak Coffee".
#  temperature=0.0 with the default reasoning effort was rejected.

# TODO 2: top_p — nucleus sampling. Range: 0.0-1.0, default: 1.0
#  Query: "List 5 alternative uses for a paperclip"
#  Try: top_p=0.1 vs top_p=0.9
#  ⚠️ Note: GPT-5.6 accepts top_p only with reasoning={"effort": "none"}
#  Observed: both values were accepted with reasoning off. Default reasoning rejected top_p=0.1.
#  The model default top_p on this endpoint was 0.98, not 1.0.

# TODO 3: max_output_tokens — max tokens in response (was "max_tokens" in Chat Completions)
#  Query: "Explain quantum computing"
#  Try: max_output_tokens=50 vs max_output_tokens=2048
#  Observed: 50 stopped with status "incomplete", reason "max_output_tokens",
#  and only the words "Quantum computing" after 43 reasoning tokens.
#  2048 completed a full explanation (927 output tokens, 40 of them reasoning).
#  With reasoning off, 50 tokens returned a truncated visible paragraph.

# TODO 4: text — structured output format (replaces "response_format" from Chat Completions)
#  Uses text={"format": {...}} instead of response_format={...}
#  Query: "List 3 programming languages with their year of creation"
#  Try: text={"format": {"type": "json_schema", "name": "languages", "strict": True, "schema": {"type": "object", "properties": {"languages": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}, "year": {"type": "integer"}}, "required": ["name", "year"], "additionalProperties": False}}}, "required": ["languages"], "additionalProperties": False}}}
#  Observed: {"languages":[{"name":"Fortran","year":1957},{"name":"C","year":1972},{"name":"Python","year":1991}]}

# TODO 5: truncation — controls how long contexts are handled. Default: "disabled"
#  "auto" = drops older input messages to fit context window
#  Try: truncation="auto"
#  Observed: the short coffee-shop request completed and the response echoed truncation="auto".
#  A short prompt does not overflow the context window, so nothing was dropped.

# TODO 6: metadata — attach key-value pairs to a response for tracking/filtering. Not available in Chat Completions
#  Up to 16 key-value pairs, keys up to 64 chars, values up to 512 chars
#  Try: metadata={"project": "demo", "user": "student-1"}
#  Observed: the response echoed the same metadata object.

# TODO 7: reasoning — extended thinking config (replaces "reasoning_effort" from Chat Completions)
#  ⚠️ Note: non-default temperature/top_p work only with reasoning={"effort": "none"}
#  Query: "How many r's are in the word strawberry?"
#  Try: reasoning={"effort": "high"} vs reasoning={"effort": "low"}
#  Observed: both efforts answered 3 and spent 0 reasoning tokens on that easy question.
#  On "A bat and a ball cost $1.10...", one high-effort run spent 31 reasoning tokens
#  and a later high-effort run spent 0. Low effort spent 0. Both still answered $0.05.
#  Reasoning-token counts are not stable enough to treat as a pass/fail check.

# TODO 8: instructions — replaces the system message. Not a Chat Completions parameter.
#  Query: "Give me a name for a coffee shop"
#  Try: instructions="Reply with only the shop name, no extra words."
#  Observed: the model returned "Ember & Oak" and the response echoed the instructions.

# store + previous_response_id — server-side conversation state.
#  The chat loop in _main.py already resends the local history, so previous_response_id
#  is not passed as a static kwarg here. Tests cover the stored-response chain:
#  a follow-up that sends only "What is my secret word?" recalled "cobalt" when
#  previous_response_id pointed at the stored turn, and answered "unknown" without it.

run_kwargs = {
    "reasoning": {"effort": "high"},  # TODO 7: compare "low" vs "high"
}
if LANGUAGES_TEXT_FORMAT is not None:
    run_kwargs["text"] = LANGUAGES_TEXT_FORMAT  # TODO 4

run(
    client=OpenAIResponsesClient(OPENAI_TERRA_MODEL),
    print_request=True,  # Switch to False if you do not want to see the request in console
    print_only_content=False,  # Switch to True if you want to see only content from response
    **run_kwargs,
)
