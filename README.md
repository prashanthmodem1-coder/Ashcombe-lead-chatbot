# Ashcombe & Rowe Estates — Lead Qualification Chatbot

Python/LangGraph chatbot implementing the supplied A–E conversation flow exactly. It qualifies buyers and sellers against the supplied CSV data, answers agency and property questions, resumes the active flow after side questions, validates contact details, and never collects contact details from a lead that fails qualification.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
cp .env.example .env
python app.py
```

On macOS, the documented virtual environment path is `.venv/bin/python`.

## Run

```bash
python app.py
pytest -q
```

A live LLM key is optional for the deterministic state machine and local FAQ RAG. Configure one using `.env.example`:

- `LLM_PROVIDER`: `openai`, `gemini`, `groq`, `openrouter`, `cerebras`, `mistral`, or `ollama`
- `LLM_MODEL`: provider model name
- `LLM_API_KEY`: provider key
- `LLM_BASE_URL`: optional OpenAI-compatible provider URL
- embedding variables are recorded for deployments that add external embeddings

The developed/tested baseline uses no external API key and uses deterministic regex parsing plus local TF-IDF RAG. The agent also supports OpenAI/Gemini and OpenAI-compatible providers for natural-language intent classification. If an LLM or key is unavailable, the system falls back to the same deterministic parser and keeps operating.

## Architecture

```text
Visitor input
    -> LangGraph turn node
    -> Intent/switch checks
    -> FAQ RAG or property tool
    -> Deterministic state machine
    -> CSV qualification tool
    -> Validated contact capture
    -> Close / reassist / goodbye
```

- `src/agent.py`: LangGraph orchestration, in-memory conversation state, natural intent fallback, and lane routing.
- `src/tools.py`: budget/postcode/phone/email parsing and deterministic qualification tools.
- `src/rag.py`: TF-IDF vector/RAG retrieval over `faq.csv`.
- `src/data.py`: CSV loading and postcode normalization.
- `app.py`: command-line entry point.
- `tests/`: qualification rules and main conversation paths.

## Data Retrieval and Design Decisions

- **Properties:** exact normalized full-postcode filtering is used before status/category/budget checks. Property name/address lookup uses normalized text plus sequence similarity, and ambiguous matches are clarified.
- **Seller coverage:** exact normalized full-postcode membership in `seller_coverage.csv`.
- **FAQ:** TF-IDF vector retrieval over question and answer text with cosine similarity. This is a local in-memory vector store, requires no secret, and avoids hallucinated FAQ answers. The result is returned only above a configured confidence threshold.
- **Listings:** only `status == available` is offered. `under_offer` and `sold` are never matches.
- **Unknown data:** the bot provides the office number and makes no unsupported claim.

## Assumptions

- A full UK postcode is required for buyer and seller qualification.
- Buyer budget units accept £, million/m, thousand/k, and comma-separated numbers.
- Seller and buyer phone/email details are captured after qualification only.
- UK phone validation accepts a 10–15 digit international or local representation. Production SMS formatting would be stricter.
- Lane C is implemented as a bonus.
- The local TF-IDF FAQ store is the no-key fallback. External embedding models are optional for a larger deployment.

## Production Hardening

Handled in this implementation:

- deterministic business rules separated from language reasoning
- state/memory in the agent
- postcode, budget, phone, and email validation
- no contact capture before qualification
- provider/key/LLM failure fallback
- side-question resume prompts
- input that does not invent data
- only available listing records are returned
- no API keys committed

Additional production work:

- encrypted session storage and retention/deletion controls
- authentication, CSRF/rate limiting, and abuse prevention
- PII redaction in logs and audit events
- stronger UK postcode and international phone validation
- persistent vector store and embedding-cache lifecycle
- concurrency-safe per-session state
- prompt-injection isolation and output allowlists
- observability for latency, token use, cost, and qualification outcomes
- human handoff and CRM integration
- provider health monitoring, retries, and circuit breakers
- evaluation datasets, adversarial tests, and consent/privacy wording

## Known Limitations

- FAQ retrieval can be extended with stronger embeddings but is currently local TF-IDF.
- Intent classification is regex-first and only calls an LLM when keys are configured.
- Conversation state is in-memory and resets when the process restarts.
- The CLI is the sample interface; no FastAPI/Streamlit bonus UI is included.
# Ashcombe-lead-chatbot
