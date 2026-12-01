# AgentMemOS

**A persistent, concurrency-aware semantic memory engine for LLM agents.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLMs-000000)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-orange)

## Overview

AgentMemOS is a research-oriented memory management system that enables AI agents to extract, organize, update, and persist long-term semantic memories across interactions.

Unlike a conventional conversation buffer that retains raw messages, AgentMemOS transforms conversations into structured, evolving knowledge. It uses LLM-based extraction and operation classification, embedding-based retrieval, and deterministic database-level consistency mechanisms to manage the memory lifecycle.

The project applies principles from operating systems and database systems to agentic AI: optimistic concurrency control, versioned state, transactional writes, logical namespaces, and operation history. Its central design principle is to separate **probabilistic memory decisions from deterministic state management**.

## Key Features

- **Semantic memory extraction** — converts conversations into structured key-value-like facts using configurable local LLMs and schema-constrained outputs.
- **Context-aware processing** — combines recent conversation history, a session summary, and the latest interaction.
- **Semantic retrieval** — ranks stored memories using cosine similarity and prioritizes exact logical key matches.
- **Intelligent memory updates** — classifies incoming facts into `ADD`, `UPDATE`, `DELETE`, or `NOOP` operations.
- **Optimistic concurrency control** — prevents stale updates and deletions through version-checked writes and bounded conflict retries.
- **Persistent, scoped memory** — stores facts, embeddings, conversation history, and operation history in SQLite.
- **Memory auditing** — records successful mutations transactionally, including their resulting versions.
- **Local inference** — uses Ollama through LangChain for configurable language and embedding models.
- **Component-level evaluation** — supports benchmarking the memory processing components independently.

## System Architecture

```mermaid
flowchart TD
    A[User-agent interaction] --> B[Conversation repository]
    B --> C[Extraction manager]
    C --> D[LLM memory extractor]
    D --> E[Structured memory candidates]
    E --> F[Memory update manager]
    F --> G[Semantic retriever]
    H[(SQLite memory store)] --> G
    G --> I[LLM memory updater]
    I --> J[ADD / UPDATE / DELETE / NOOP]
    J --> K[Consistency layer]
    K -->|Successful mutation| H
    K -->|Version or key conflict| F
    K -->|Transactional audit entry| L[(Memory history)]
    K -->|NOOP| M[No state change]
```

### 1. Memory Extraction

The extraction pipeline identifies durable information that is worth retaining rather than storing every conversational turn as a semantic memory.

The extractor receives a structured context containing:

- A previously generated conversation summary, when available.
- Up to ten preceding messages from the same session.
- The latest user message and its corresponding agent response.

Using an LLM with Pydantic-based structured output, the extractor produces a collection of memory candidates. For example:

```json
{
  "memories": [
    {
      "key": "preferred_programming_language",
      "content": "The user prefers Python."
    }
  ]
}
```

A separate summarizer component supports incremental summarization of conversation history.

### 2. Semantic Memory Retrieval

Before updating a memory, the system searches active records within the requested namespace. Candidate content is embedded using Ollama's `nomic-embed-text` model by default and compared with stored embeddings using cosine similarity:

$$
\operatorname{sim}(a,b)=\frac{a\cdot b}{\|a\|_2\|b\|_2}
$$

The retriever first prioritizes records whose logical keys match the candidate, then ranks records by similarity. The update manager requests the top ten results by default.

This combines logical identity with semantic relevance, allowing the updater to consider related information even when wording differs. Embeddings are persisted in SQLite; the current implementation performs a linear scan rather than using an approximate nearest-neighbor index.

### 3. Memory Update Pipeline

The updater receives a candidate and retrieved memories, then proposes exactly one operation:

| Operation | Description | Example |
|---|---|---|
| `ADD` | Insert a previously unrepresented fact. | The user prefers Python. |
| `UPDATE` | Replace or augment an existing fact. | The user now prefers Rust. |
| `DELETE` | Soft-delete an explicitly retracted fact. | The user no longer has that preference. |
| `NOOP` | Leave the memory store unchanged. | The same preference is repeated. |

For updates and deletions, the updater must reference a retrieved record. Its expected version is supplied from the actual stored record rather than trusted from model-generated output. New and updated facts receive fresh embeddings before persistence.

### 4. Memory Consistency and Concurrency

LLM inference and retrieval can take time. During that interval, another agent or worker may modify the same record, leaving the original decision based on stale state.

AgentMemOS uses **optimistic concurrency control (OCC)** to detect these conflicts at write time. Each record carries a version number. An update succeeds only if the current record still has the version on which the decision was based.

```mermaid
sequenceDiagram
    participant A as Agent A
    participant B as Agent B
    participant DB as Memory store
    A->>DB: Read memory (version 1)
    B->>DB: Read memory (version 1)
    A->>DB: Update, expected version 1
    DB-->>A: Success (version 2)
    B->>DB: Update, expected version 1
    DB-->>B: Conflict
    B->>DB: Retrieve fresh memory (version 2)
    Note over B: Re-evaluate proposed operation
    B->>DB: Retry mutation if needed
```

The database enforces the version check atomically. On a detected memory conflict, the manager retrieves fresh records, re-evaluates the operation, and retries, with a default limit of three attempts.

A partial unique index also prevents duplicate active keys in the same namespace. Successful mutations and their corresponding history entries are committed in the same transaction.

These mechanisms protect against stale writes and duplicate active logical keys. They do not guarantee that an LLM-selected operation is semantically correct.

## Memory Storage

AgentMemOS uses a relational SQLite schema:

| Table | Responsibility |
|---|---|
| `messages` | Raw conversation history associated with session IDs. |
| `conversation_summaries` | Condensed session context and summary progress metadata. |
| `memory` | Semantic facts, embeddings, namespaces, versions, timestamps, and deletion state. |
| `memory_history` | Historical snapshots of successful `ADD`, `UPDATE`, and `DELETE` operations. |

The `scope` field supports logical memory namespaces, including a default `shared` namespace. Different namespaces can contain the same logical key. Soft deletion preserves history while excluding deleted records from active retrieval. Namespaces provide logical separation, not an authentication or authorization boundary.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python / asyncio | Asynchronous memory processing and orchestration |
| Ollama | Local language-model and embedding inference |
| LangChain | Model integration and schema-constrained generation |
| Pydantic | Typed memory candidates, decisions, and results |
| SQLite | Durable storage, transactions, constraints, and version checks |
| `nomic-embed-text` | Default semantic embedding model |

## Getting Started

### Prerequisites

- Python 3.10 or newer
- [Ollama](https://ollama.com/) installed and running
- A local language model capable of structured JSON output

### Installation

```bash
git clone https://github.com/DanMint/AgentMemOS.git
cd AgentMemOS

python -m venv .venv
source .venv/bin/activate

pip install langchain-ollama langchain-core pydantic
```

On Windows PowerShell, activate the virtual environment with `.\.venv\Scripts\Activate.ps1`.

Download the default embedding model and a language model for the example:

```bash
ollama pull nomic-embed-text
ollama pull llama3.1:8b
```

Initialize the local database from the repository root:

```bash
python -m src.main
```

This creates the database at `db/memories.db`.

### Minimal Usage Example

The following example demonstrates the update pipeline directly using a structured candidate. Run it from the repository root after initializing the database. The language model is configurable; the model below is illustrative rather than a benchmark recommendation.

```python
import asyncio

from src.memory.consistency import MemoryConsistency
from src.memory.manager import MemoryUpdateManager
from src.memory.models import ExtractedMemories, MemoryCandidate
from src.memory.retriever import MemoryRetriever
from src.memory.updater import MemoryUpdater
from src.storage.memory_repository import MemoryRepository


async def main():
    repository = MemoryRepository()
    retriever = MemoryRetriever(repository)
    updater = MemoryUpdater(model="llama3.1:8b", temperature=0)
    consistency = MemoryConsistency(repository)

    manager = MemoryUpdateManager(retriever, updater, consistency)

    extracted = ExtractedMemories(
        memories=[
            MemoryCandidate(
                key="preferred_programming_language",
                content="The user prefers Python.",
            )
        ]
    )

    results = await manager.process(extracted, scope="shared")

    for result in results:
        print(result.model_dump())


if __name__ == "__main__":
    asyncio.run(main())
```

On a fresh database, the intended outcome is an `ADD` operation with an assigned memory ID and version `1`. Subsequent runs may produce a `NOOP` if the fact already exists. The operation classification depends on the selected language model.

## Project Structure

Selected core files and evaluation directories:

```text
AgentMemOS/
├── benchmark_results/         # Benchmark outputs
├── src/
│   ├── main.py                # Database initialization and schema
│   ├── memory/
│   │   ├── extractor.py       # LLM-based fact extraction
│   │   ├── summarizer.py      # Incremental conversation summarization
│   │   ├── retriever.py       # Embeddings and similarity search
│   │   ├── updater.py         # Memory operation classification
│   │   ├── manager.py         # Extraction and update orchestration
│   │   ├── consistency.py     # Validated operation application
│   │   └── models.py          # Structured memory data models
│   └── storage/
│       ├── repository.py     # Conversation storage and context assembly
│       └── memory_repository.py # Versioned semantic memory persistence
├── testing/
│   └── llmTesting/            # LLM component evaluation
└── README.md
```

## Evaluation and Benchmarking

AgentMemOS separates model-dependent behavior from storage correctness so that each can be evaluated independently. The project includes component-level evaluation of memory extraction, update decisions, and summarization.

Relevant evaluation dimensions include extraction precision and recall, operation classification accuracy, target selection accuracy, replacement content correctness, invalid outputs, and inference latency. These metrics help characterize the trade-offs between memory quality and local inference cost.

- [Benchmark results](benchmark_results/)
- [LLM evaluation code](testing/llmTesting/)

Component-level benchmarks should not be interpreted as end-to-end conversational memory accuracy or evidence of correctness under every concurrent workload.

## Research Directions

AgentMemOS is a research prototype exploring reliable long-term memory for agentic AI. Potential extensions include:

- Integrating stored semantic memories into response generation across sessions.
- Stronger deterministic validation of cross-key updates and memory identity.
- Concurrent workload and conflict-recovery stress testing.
- Memory poisoning detection, provenance, and trust-aware retrieval.
- Explicit access control for shared and agent-specific memory.
- Scalable vector indexing and end-to-end long-term memory evaluation.

---

Developed by [Daniel Mints](https://github.com/DanMint) as part of ongoing work on agentic AI memory, reliability, and security.
