# Research Assistant

A LangChain-powered research assistant that ingests documents, retrieves relevant information, and answers questions using an LLM with context awareness.

## Features

- **Document Ingestion**: Add documents or raw text to a vector database
- **Vector Search**: Retrieve relevant documents using semantic similarity
- **Multi-Query Retrieval**: Generate multiple query variations for better results
- **Contextual Answers**: Get AI-powered responses with retrieved context
- **Session Management**: Maintain conversation history across multiple questions
- **Structured Output**: Get answers with confidence scores and source citations

## Setup

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Set up environment variables** (`.env`):
   - `GOOGLE_API_KEY`: Your Google Generative AI API key

3. **Ensure Ollama is running** (for embeddings):
   ```bash
   ollama pull nomic-embed-text:latest
   ollama serve
   ```

## Usage

```python
from research_assistant import ResearchAssistant

# Initialize assistant
assistant = ResearchAssistant()

# Add documents
assistant.add_text("Your document text here", source="Document Name")

# Ask questions
response = assistant.ask("What is your question?")
print(response.answer)
print(response.sources)
```

## Configuration

- `persist_directory`: Where to store the vector database (default: `./research_db`)
- `chunk_size`: Document chunk size for splitting (default: 1000)
- `chunk_overlap`: Overlap between chunks (default: 200)
- `use_multi_query`: Enable multi-query retrieval (default: False)

## Requirements

- LangChain
- Chroma (vector database)
- Ollama (embeddings)
- Google Generative AI
- Pydantic

See `pyproject.toml` for complete dependencies.
