from t2_llms_output_tuning._clients.anthropic_client import AnthropicAIClient
from t2_llms_output_tuning._main import run
from commons.constants import ANTHROPIC_HAIKU_MODEL

# Set to None to disable structured output and get a normal text reply.
# Restore the TODO 5 schema from the comment under TODO 5 when you want JSON again.
LANGUAGES_OUTPUT_CONFIG = None

# ⚠️ Note: this task uses Claude Haiku 4.5. Claude Sonnet 5 rejects a non-default temperature/top_p/top_k and
#  `budget_tokens` thinking (400 error). Claude 4.x models accept only one of temperature/top_p per request

# TODO 1: temperature — controls randomness. Range: 0.0-1.0, default: 1.0
#  Lower = more deterministic, higher = more creative
#  Query: "Give me a name for a coffee shop"
#  Try: temperature=0.0 vs temperature=1.0, compare outputs
#  Observed: 0.0 opened with "The Daily Grind"; 1.0 opened with "Brew Haven".
#  Four short "reply with only the name" calls at 0.0 all returned "The Daily Grind".

# TODO 2: top_p — nucleus sampling, keeps tokens within cumulative probability. Range: 0.0-1.0, default: 1.0 (disabled)
#  Lower = fewer token choices, more focused output
#  Query: "List 5 alternative uses for a paperclip"
#  Try: top_p=0.1 vs top_p=0.9
#  Observed: both values returned five paperclip uses.
#  Sending temperature=0.0 and top_p=0.9 together was rejected:
#  "`temperature` and `top_p` cannot both be specified for this model."

# TODO 3: top_k — limits token selection to top K candidates. Default: not set (disabled)
#  Lower = fewer choices per token, more predictable
#  Query: "Write a one-sentence story about a robot"
#  Try: top_k=1 vs top_k=50
#  Observed: top_k=1 told a story about Unit-7 and a painting.
#  top_k=50 told a story about a robot on an abandoned space station.

# TODO 4: stop_sequences — list of strings that stop generation when encountered
#  Query: "Count from 1 to 20, comma separated"
#  Try: stop_sequences=["10"] — generation stops before reaching 10
#  Observed: "1, 2, 3, 4, 5, 6, 7, 8, 9, " with stop_reason "stop_sequence" and stop_sequence "10".

# TODO 5: output_config — enforce structured JSON output
#  Query: "List 3 programming languages with their year of creation"
#  Try: output_config={"format":{"type": "json_schema", "schema": {"type": "object", "additionalProperties": False, "properties": {"languages": {"type": "array", "items": {"type": "object", "additionalProperties": False, "properties": {"name": {"type": "string"}, "year": {"type": "integer"}},"required": ["name", "year"]}}}}}}
#  Observed: {"languages": [{"name": "Python", "year": 1991}, {"name": "Java", "year": 1995}, {"name": "JavaScript", "year": 1995}]}

# TODO 6: thinking — enables extended thinking (chain-of-thought). Requires budget_tokens param
#  Model reasons step-by-step before answering. Needs max_tokens > budget_tokens
#  Query: "How many r's are in the word strawberry?"
#  Try: thinking={"type": "enabled", "budget_tokens": 5000}, max_tokens=8000
#  Observed: the response contained a thinking block and a text block, answered 3,
#  and usage.output_tokens_details.thinking_tokens was 155.
#  max_tokens=1024 with budget_tokens=1024 was rejected because max_tokens must be greater.

run_kwargs = {
    "thinking": {"type": "enabled", "budget_tokens": 5000},  # TODO 6
    "max_tokens": 8000,
}
if LANGUAGES_OUTPUT_CONFIG is not None:
    run_kwargs["output_config"] = LANGUAGES_OUTPUT_CONFIG  # TODO 5

run(
    client=AnthropicAIClient(ANTHROPIC_HAIKU_MODEL),
    print_request=True,  # Switch to False if you do not want to see the request in console
    print_only_content=False,  # Switch to True if you want to see only content from response
    **run_kwargs,
)
