import os

import vertexai
from vertexai.generative_models import GenerativeModel
from vertexai.language_models import TextEmbeddingModel

from dotenv import load_dotenv

load_dotenv()

# --- Config ---

PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT") or os.getenv("VERTEX_PROJECT_ID")
if not PROJECT_ID:
    raise RuntimeError("Set GOOGLE_CLOUD_PROJECT or VERTEX_PROJECT_ID")

LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")

CHAT_MODEL_NAME = os.getenv("VERTEX_CHAT_MODEL", "gemini-2.0-flash-001")
EMBED_MODEL_NAME = os.getenv("VERTEX_EMBED_MODEL", "text-embedding-004")

# Max instances per embedding predict call (Vertex caps at 250).
EMBED_MAX_PER_CALL = int(os.getenv("VERTEX_EMBED_MAX_PER_CALL", "50"))
MAX_TOKENS_PER_REQUEST = int(os.getenv("VERTEX_EMBED_MAX_TOKENS", "19000"))


# init Vertex
vertexai.init(project=PROJECT_ID, location=LOCATION)

_embed_model = TextEmbeddingModel.from_pretrained(EMBED_MODEL_NAME)


# --- Generation options ---
#
# SECURITY NOTE: options used to live in a module-level mutable dict.
# Streamlit shares module state across ALL user sessions, so one visitor
# changing the temperature changed it for everyone. Options are now
# plain values passed per call; the UI keeps its own copy per session.

def default_gen_options() -> dict:
    """Default generation options (from env, else safe defaults)."""
    return {
        "temperature": float(os.getenv("VERTEX_TEMPERATURE", "0.0")),
        # 0 means 'disabled' (field not sent -> model default)
        "max_output_tokens": int(os.getenv("VERTEX_MAX_OUTPUT_TOKENS", "0")),
        "top_k": int(os.getenv("VERTEX_TOP_K", "0")),
    }


def _approx_tokens(s: str) -> int:
    """
    Super rough token estimate so we don't blow past Vertex limits.
    ~4 characters per token is usually a safe-ish upper bound.
    """
    s = s or ""
    return max(1, len(s) // 4)


def embed_texts(texts):
    """
    Return list of embedding vectors (list[list[float]]).

    - Accepts a single string or list of strings.
    - Batches calls by both:
        * number of instances (EMBED_MAX_PER_CALL)
        * approximate total tokens (MAX_TOKENS_PER_REQUEST)
    """
    if isinstance(texts, str):
        texts = [texts]

    if not texts:
        return []

    all_vectors = []
    batch = []
    batch_tokens = 0

    for t in texts:
        # estimate token count for this chunk
        t_tokens = _approx_tokens(t)

        # if a single chunk is insane, hard fail so you notice
        if t_tokens > MAX_TOKENS_PER_REQUEST:
            raise ValueError(
                f"Single text chunk too long (~{t_tokens} tokens). "
                "Reduce chunk size in _chunk_text or truncate the input."
            )

        # if adding this to the batch would overflow either limit -> flush
        if batch and (
            len(batch) >= EMBED_MAX_PER_CALL
            or batch_tokens + t_tokens > MAX_TOKENS_PER_REQUEST
        ):
            embeddings = _embed_model.get_embeddings(batch)
            for e in embeddings:
                all_vectors.append(e.values)

            batch = []
            batch_tokens = 0

        batch.append(t)
        batch_tokens += t_tokens

    # flush whatever is left
    if batch:
        embeddings = _embed_model.get_embeddings(batch)
        for e in embeddings:
            all_vectors.append(e.values)

    return all_vectors


def generate_text(
    prompt: str,
    system_instruction: str | None = None,
    gen_options: dict | None = None,
) -> str:
    """Call Gemini with an optional system instruction.

    SECURITY NOTE: `system_instruction` is sent through the model's dedicated
    system channel instead of being concatenated into the user prompt. This
    keeps our instructions separate from untrusted text (user questions,
    retrieved PDF chunks), which makes prompt injection harder.
    """
    opts = default_gen_options()
    opts.update(gen_options or {})

    gen_config = {"temperature": float(opts.get("temperature", 0.0))}
    max_out = opts.get("max_output_tokens")
    if isinstance(max_out, int) and max_out >= 1:
        gen_config["max_output_tokens"] = max_out
    top_k_val = opts.get("top_k")
    if isinstance(top_k_val, int) and top_k_val >= 1:
        gen_config["top_k"] = top_k_val

    model = GenerativeModel(CHAT_MODEL_NAME, system_instruction=system_instruction)
    resp = model.generate_content(prompt, generation_config=gen_config)
    return (resp.text or "").strip()
