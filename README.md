cat > README.md << 'EOF'
# LangChain.js Production Course

Production-grade AI application development with LangChain.js v1, TypeScript, Node.js, and Ollama. No hype, no outdated tutorials.

📺 **YouTube Playlist:** [Programming with Aditya](https://www.youtube.com/@ProgrammingByAditya)

## What This Course Covers

A 20+ video playlist for mid-to-senior backend developers who want to build real AI applications — not toy demos.

- **LangChain.js v1 fundamentals** — LCEL, prompts, chains, output parsers
- **Memory with LangGraph** — the modern way (not deprecated `BufferMemory`)
- **RAG (Retrieval Augmented Generation)** — load → split → embed → retrieve → generate
- **Vector databases** — MemoryVectorStore for learning, Pinecone for production
- **Agents** — tools, `bindTools`, manual agent loops, `createAgent` (not `createReactAgent` — deprecated in v1)
- **Streaming** — `.stream()`, `streamEvents()`, Express + Server-Sent Events
- **Production error handling** — retries, timeouts, abort signals, structured logging, Zod validation
- **AWS Lambda deployment** — honest trade-offs, swap Ollama for Groq, bundle with esbuild

## Tech Stack (Locked Versions)

| Layer | Choice | Notes |
|-------|--------|-------|
| Language | TypeScript (ESM) | `"type": "module"`, `.js` extensions on relative imports |
| Runtime | Node.js 20+ | Required for LangChain.js v1 |
| Framework | LangChain.js v1 | `langchain@^1.3.5`, `@langchain/core@^1.1.42` |
| Local LLM | Ollama | `llama3.1:8b`, `llama3-groq-tool-use`, `nomic-embed-text` (768-dim) |
| State/Agents | LangGraph | `@langchain/langgraph` for memory & agents |
| Vector DB | Pinecone | 768-dim, cosine, AWS us-east-1 |
| Schema | Zod v4 | Structured output and tool schemas |
| Bundler | tsx (dev), esbuild (Lambda) | |

Versions are pinned intentionally for tutorial reproducibility. Don't run `npm update` — newer LangChain versions may have breaking changes.

## Prerequisites

- Node.js 20+ installed
- Ollama installed and running locally (covered in Video 2)
- Comfortable with TypeScript and Node.js
- Familiarity with async/await, promises, ESM modules

This is **not** a beginner JavaScript course. If you're just starting out with Node.js, learn the basics first.

## Setup

```bash
# Clone the repo
git clone git@github.com:programmingwithaditya/langchainjs-production-course.git
cd langchainjs-production-course

# Install dependencies (versions are pinned)
npm install

# Edit .env with your keys (Pinecone needed for Video 6, others optional)
```

