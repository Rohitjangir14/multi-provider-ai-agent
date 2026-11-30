# Multi-provider AI Agent

A Python prototype that sends one prompt to multiple configured language-model providers and returns each result separately. The application also includes a local knowledge store that can use sentence-transformer embeddings.

- `src/ai_agent/agent.py` coordinates provider requests, results, and metrics.
- `src/ai_agent/providers/` contains OpenAI, Anthropic, DeepSeek, and Groq adapters.
- `src/ai_agent/knowledge.py` loads local knowledge and initializes embeddings when needed.
- `src/ai_agent/cli.py` defines the command-line interface.

## Run the CLI

```sh
python -m pip install -e .
aiagent --help
aiagent config
```

Install the optional `providers` dependencies for live requests. Provide your own provider API keys through environment variables, such as `OPENAI_API_KEY`, and pass a model you can access. Install the `knowledge` extra for semantic search. It may download an embedding model when first used.

The release smoke check exercises configuration, the CLI, and provider dispatch with a local fake provider. It uses an isolated store. Live provider requests and model retrieval have separate setup requirements.
