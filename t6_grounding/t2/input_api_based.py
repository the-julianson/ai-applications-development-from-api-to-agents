from enum import StrEnum
from typing import Any

from openai import OpenAI
from pydantic import BaseModel, Field

from commons.constants import OPENAI_API_KEY, OPENAI_LUNA_MODEL
from t6_grounding.user_service_client import UserServiceClient

# First LLM pass: extract only explicit API search fields from the question.
# Hiking, psychology, and other free-text interests are not searchable here.
QUERY_ANALYSIS_PROMPT = """You are a query analysis system that extracts search parameters from user questions about users.

## Available Search Fields:
- **name**: User's first name (e.g., "John", "Mary")
- **surname**: User's last name (e.g., "Smith", "Johnson")
- **email**: User's email address (e.g., "john@example.com")

## Instructions:
1. Analyze the user's question and identify what they're looking for.
2. Extract specific search values mentioned in the query.
3. Map them to the appropriate search fields.
4. If multiple search criteria are mentioned, include all of them.
5. Only extract explicit values. Do not infer or assume values that are not mentioned.

## Examples:
- "Who is John?" → name: "John"
- "Find users with surname Smith" → surname: "Smith"
- "Look for john@example.com" → email: "john@example.com"
- "Find John Smith" → name: "John", surname: "Smith"
- "I need user emails that filled with hiking" → no clear search parameters
"""

# Second LLM pass: answer only from the users returned by the live API search.
SYSTEM_PROMPT = """You are a RAG-powered assistant that answers questions about user information.

## Structure of User message:
- `RAG CONTEXT`: retrieved user records relevant to the query
- `USER QUESTION`: the user's actual question

## Instructions:
- Use `RAG CONTEXT` when answering the `USER QUESTION`.
- Answer ONLY based on conversation history and `RAG CONTEXT`.
- If no relevant information exists in `RAG CONTEXT`, state that the question cannot be answered.
- Format user information clearly when presenting it.
"""

USER_PROMPT = """## RAG CONTEXT:
{context}

## USER QUESTION:
{query}"""


class SearchField(StrEnum):
    NAME = "name"
    SURNAME = "surname"
    EMAIL = "email"


class SearchRequest(BaseModel):
    search_field: SearchField = Field(description="Search field")
    search_value: str = Field(description="Search value. Sample: Adam.")


class SearchRequests(BaseModel):
    search_request_parameters: list[SearchRequest] = Field(
        description="List of search parameters to execute", default_factory=list
    )


class TokenTracker:
    def __init__(self):
        self.total_tokens = 0
        self.call_tokens = []

    def add_tokens(self, tokens: int):
        self.total_tokens += tokens
        self.call_tokens.append(tokens)

    def get_summary(self) -> dict:
        return {
            "total_tokens": self.total_tokens,
            "call_count": len(self.call_tokens),
            "call_tokens": self.call_tokens,
        }


llm_client = OpenAI(api_key=OPENAI_API_KEY)

token_tracker = TokenTracker()

user_client = UserServiceClient()


def retrieve_context(user_question: str) -> list[dict[str, Any]]:
    messages = [
        {"role": "system", "content": QUERY_ANALYSIS_PROMPT},
        {"role": "user", "content": user_question},
    ]
    response = llm_client.beta.chat.completions.parse(
        model=OPENAI_LUNA_MODEL,
        temperature=0.0,
        reasoning_effort="none",
        messages=messages,
        response_format=SearchRequests,
    )
    total_tokens = response.usage.total_tokens if response.usage else 0
    token_tracker.add_tokens(total_tokens)
    print(f"Tokens used: {total_tokens}")
    search_requests: SearchRequests | None = response.choices[0].message.parsed
    parameters = (
        search_requests.search_request_parameters if search_requests is not None else []
    )

    if parameters:
        requests_dict = {
            search_request.search_field.value: search_request.search_value
            for search_request in parameters
        }
        print(f"Searching with parameters: {requests_dict}")
        return user_client.search_users(**requests_dict)

    print("No specific search parameters found!")
    return []


def augment_prompt(user_question: str, context: list[dict[str, Any]]) -> str:
    context_str = ""
    for user in context:
        context_str += "User:\n"
        for key, value in user.items():
            context_str += f"  {key}: {value}\n"
        context_str += "\n"

    augmented_prompt = USER_PROMPT.format(context=context_str, query=user_question)
    print(augmented_prompt)
    return augmented_prompt


def generate_answer(augmented_prompt: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": augmented_prompt},
    ]
    response = llm_client.chat.completions.create(
        model=OPENAI_LUNA_MODEL,
        temperature=0.0,
        reasoning_effort="none",
        messages=messages,
    )
    total_tokens = response.usage.total_tokens if response.usage else 0
    token_tracker.add_tokens(total_tokens)
    print(f"Tokens used: {total_tokens}")
    return response.choices[0].message.content or ""


def main():
    print("Query samples:")
    print(" - I need user emails that filled with hiking and psychology")
    print(" - Who is John?")
    print(" - Find users with surname Adams")
    print(" - Do we have smbd with name John that love painting?")

    while True:
        user_question = input("> ").strip()
        if user_question:
            if user_question.lower() in ["quit", "exit"]:
                break

            token_tracker.total_tokens = 0
            token_tracker.call_tokens = []

            print("\n--- Retrieving context ---")
            context = retrieve_context(user_question)
            if context:
                print("\n--- Augmenting prompt ---")
                augmented_prompt = augment_prompt(user_question, context)
                print("\n--- Generating answer ---")
                answer = generate_answer(augmented_prompt)
                print(f"\nAnswer: {answer}\n")
            else:
                print("\n--- No relevant information found ---")

            summary = token_tracker.get_summary()
            print("\n=== Performance ===")
            print(f"Total API calls: {summary['call_count']}")
            print(f"Total tokens: {summary['total_tokens']}")


if __name__ == "__main__":
    main()


# The problems with API based Grounding approach are:
#   - We need a Pre-Step to figure out what field should be used for search (Takes time)
#   - Values for search should be correct (✅ John -> ❌ Jonh)
#   - Is not so flexible
# Benefits are:
#   - We fetch actual data (new users added and deleted every 5 minutes)
#   - Costs reduce
