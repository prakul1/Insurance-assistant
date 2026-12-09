"""Small wrappers around the OpenAI API. Every other file calls these two
functions, so tests can replace them with fakes (no network, no key)."""
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # copies OPENAI_API_KEY from .env into the environment
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
_client = None


def _get_client():
    """Create the client on first use, so importing this file never needs a key."""
    global _client
    if _client is None:
        _client = OpenAI()  # reads OPENAI_API_KEY from the environment
    return _client


def embed(texts):
    """Turn a list of strings into a list of vectors."""
    response = _get_client().embeddings.create(model=EMBED_MODEL, input=texts)
    return [item.embedding for item in response.data]


def ask_llm(prompt):
    """Send one prompt, get the reply text. temperature=0 makes replies repeatable."""
    response = _get_client().chat.completions.create(
        model=CHAT_MODEL, temperature=0,
        messages=[{"role": "user", "content": prompt}])
    return response.choices[0].message.content.strip()
