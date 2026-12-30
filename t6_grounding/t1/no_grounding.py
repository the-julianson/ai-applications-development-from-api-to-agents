import asyncio
from typing import Any

from openai import AsyncOpenAI

from commons.constants import OPENAI_API_KEY, OPENAI_LUNA_MODEL
from t6_grounding.user_service_client import UserServiceClient

# First LLM pass: search one batch of users. The model sees raw records and
# must copy matching users back unchanged, or emit the exact no-match token.
BATCH_SYSTEM_PROMPT = """You are a user search assistant. Find users from the provided list that match the search criteria.

INSTRUCTIONS:
1. Analyze the user question to understand the search criteria.
2. Examine each user in the provided list and determine if they match.
3. Return the full details of matching users in their original format.
4. If a user partially matches or might match, include them.

OUTPUT FORMAT:
- If matching users are found: return their full details exactly as provided, keeping the original format.
- If no users match: respond with exactly "NO_MATCHES_FOUND".
"""

# Second LLM pass: merge batch hits into one answer. This is still ungrounded
# generation, so the model can rewrite or drop fields from the original records.
FINAL_SYSTEM_PROMPT = """You compile the final user search results.

INSTRUCTIONS:
1. Review all batch search results.
2. Combine and deduplicate matching users found across batches.
3. Present the results in a clear, organized manner.
4. If no users match, say that no matching users were found and suggest refining the search.
"""

USER_PROMPT = """## USER DATA:
{context}

## SEARCH QUERY:
{query}"""


class TokenTracker:

    def __init__(self):
        #TODO:
        # - Initialize total_tokens counter to 0
        # - Initialize batch_tokens as an empty list to store per-batch token counts
        raise NotImplementedError

    def add_tokens(self, tokens: int):
        #TODO:
        # - Add tokens to the total_tokens counter
        # - Append tokens to the batch_tokens list
        raise NotImplementedError

    def get_summary(self) -> dict:
        #TODO:
        # - Return a dict with:
        #   - 'total_tokens': total accumulated tokens
        #   - 'batch_count': number of batches processed (length of batch_tokens list)
        #   - 'batch_tokens': list of tokens per batch
        raise NotImplementedError


llm_client = AsyncOpenAI(api_key=OPENAI_API_KEY)

token_tracker = TokenTracker()


def join_context(context: list[dict[str, Any]]) -> str:
    #TODO:
    # - Initialize an empty string for the result
    # - Iterate through each user in the context list
    # - For each user, add a "User:" header line
    # - For each key-value pair in the user dict, add an indented "  key: value" line
    # - Add a blank line after each user for readability
    # - Return the formatted string
    raise NotImplementedError


async def generate_response(system_prompt: str, user_message: str) -> str:
    print("Processing...")

    #TODO:
    # - Build a messages list with a system role entry and a user role entry
    # - Call llm_client.chat.completions.create with:
    #   - model=OPENAI_LUNA_MODEL
    #   - temperature=0.0
    #   - reasoning_effort="none" (GPT-5.6 accepts a non-default temperature only without reasoning)
    #   - messages=messages
    # - Extract total_tokens from response.usage (default to 0 if usage is None)
    # - Track tokens using token_tracker.add_tokens(...)
    # - Extract the content string from response.choices[0].message.content (default to "")
    # - Print the response content and token count to console
    # - Return the content string
    raise NotImplementedError


async def main():
    print("Query samples:")
    print(" - Do we have someone with name John that loves traveling?")

    user_question = input("> ").strip()

    #TODO:
    # - Check if user_question is not empty, then:
    # 1. FETCH & BATCH USERS:
    #    - Print "\n--- Searching user database ---"
    #    - Fetch all users via UserServiceClient().get_all_users()
    #    - Split users into batches of 100 using list slicing
    #      Hint: [users[i:i + 100] for i in range(0, len(users), 100)]
    # 2. PARALLEL BATCH SEARCH:
    #    - Build a list of coroutines: for each batch call generate_response(...)
    #      with BATCH_SYSTEM_PROMPT and USER_PROMPT formatted with join_context(batch) and user_question
    #    - Run all coroutines IN PARALLEL using asyncio.gather(...)
    #    - Store results in batch_results
    # 3. FILTER RESULTS:
    #    - Print "\n--- Compiling results ---"
    #    - Filter batch_results to keep only results where result.strip() != "NO_MATCHES_FOUND"
    #    - Store filtered results in relevant_results
    # 4. FINAL GENERATION:
    #    - Print "\n=== SEARCH RESULTS ==="
    #    - If relevant_results is not empty:
    #      - Join relevant_results with "\n\n" into combined_results
    #      - Call generate_response with FINAL_SYSTEM_PROMPT and a message combining
    #        combined_results and user_question
    #    - Otherwise:
    #      - Print "\n=== SEARCH RESULTS ===" and a "No users found" message
    #      - Suggest refining the search
    # 5. PRINT PERFORMANCE SUMMARY:
    #    - Get the token usage summary from token_tracker.get_summary()
    #    - Print "\n=== Performance ===" with total API calls (batch_count) and total tokens
    raise NotImplementedError


if __name__ == "__main__":
    asyncio.run(main())


# The problems with No Grounding approach are:
#   - If we load whole users as context in one request to LLM we will hit context window
#   - Huge token usage == Higher price per request
#   - Added + one chain in flow where original user data can be changed by LLM (before final generation)
# User Question -> Get all users -> ‼️parallel search of possible candidates‼️ -> probably changed original context -> final generation
