import { getLLM, getEmbeddings } from "@shared/llm";
import { readFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { requiredEnv } from "@shared/env";
import { Document } from "@langchain/core/documents";
import { RecursiveCharacterTextSplitter } from "@langchain/classic/text_splitter";
import { PineconeStore } from "@langchain/pinecone";
import { Pinecone } from "@pinecone-database/pinecone";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { StringOutputParser } from "@langchain/core/output_parsers";

// ESM equivalent of __dirname
const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

// Toggle this on first run, then flip to false to skip re-indexing
const SHOULD_INDEX = false;

async function loadAndSplit() {
  const text = await readFile(
    join(__dirname, "../05-rag/docs/langchain-intro.txt"),
    "utf-8",
  );

  const docs = [
    new Document({
      pageContent: text,
      metadata: { source: "langchain-intro.txt", topic: "framework-overview" },
    }),
  ];
  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: 500,
    chunkOverlap: 50,
  });
  return splitter.splitDocuments(docs);
}
function getPineconeIndex() {
  const apiKey = requiredEnv("PINECONE_API_KEY");
  const indexName = requiredEnv("PINECONE_INDEX_NAME");
  const pc = new Pinecone({ apiKey });
  return pc.index(indexName);
}

async function indexDocuments(chunks: Document[]) {
  const embeddings = getEmbeddings();
  const pineconeIndex = getPineconeIndex();
  console.log(`Embedding ${chunks.length} chunks ...`);

  // Step 1: Embed all chunks (Ollama return 768-dim vectors in ~10ms each)
  const texts = chunks.map((c) => c.pageContent);
  const vectors = await embeddings.embedDocuments(texts);
  console.log(`Generated ${vectors.length} embeddings.`);

  // Step 2: Build Pinecone records
  // CRITICAL: store the text in metadata so retrieval can return it later
  const records = chunks.map((doc, i) => ({
    id: `langchain-intro-${i}`,
    values: vectors[i],
    metadata: {
      text: doc.pageContent,
      source: String(doc.metadata.source ?? "unknown"),
      topic: String(doc.metadata.topic ?? "general"),
      // Flatten loc into primitive fields (handy for filtering later)
      line_from: doc.metadata.loc?.lines?.from ?? 0,
      line_to: doc.metadata.loc?.lines?.to ?? 0,
    },
  }));

  // Step 3: Sanity check before sending
  console.log(`Upserting ${records.length} records to Pinecone...`);
  if (records.length === 0) {
    throw new Error("No records to upsert - check the embedding step.");
  }

  // Step 4: Upsert directly to Pinecone (bypasses LangChain's broken batcher)
  await pineconeIndex.upsert({ records });
  console.log(`Indexed ${records.length} vectors in Pinecone.`);
}

async function loadExistingIndex() {
  const embeddings = getEmbeddings();
  const pineconeIndex = getPineconeIndex();
  return PineconeStore.fromExistingIndex(embeddings, {
    pineconeIndex,
  });
}

async function main() {
  const llm = getLLM(0);
  // Sanity check: do embeddings even work?
  const embeddings = getEmbeddings();
  const sampleVec = await embeddings.embedQuery("hello world");
  console.log(`📐 Embedding dimensions: ${sampleVec.length}`);
  console.log(`📐 First 5 values: ${sampleVec.slice(0, 5).join(", ")}`);

  // ─────────────────────────────────────────────
  // Part 1: The Problem - MemoryVectorStore is ephemeral
  // ─────────────────────────────────────────────

  console.log("\n--- Part 1: The Problem --");
  console.log("MemoryVectorStore from 5th section re-embeds on every restart.");
  console.log("Slow, expensive, doesn't scale. Time for a real DB.\n");

  // ─────────────────────────────────────────────
  // Part 2: Index - one-time upload to Pinecone
  // ─────────────────────────────────────────────
  if (SHOULD_INDEX) {
    console.log("\n--- Part 2: Index ---");
    const chunks = await loadAndSplit();
    console.log(`Prepared ${chunks.length} chunks`);
    await indexDocuments(chunks);
    console.log(
      "\n Set SHOULD_INDEX = false on next run to skip re-indexing\n",
    );
  } else {
    console.log("\n--- Part 2: Skipped (already indexed) ---\n");
  }

  // ─────────────────────────────────────────────
  // Part 3: Reload - connect to existing index
  // ─────────────────────────────────────────────
  console.log("\n--- Part 3: Reload existing index ---");
  console.log("Connecting to Pinecone (no re-embedding)...");
  const vectorStore = await loadExistingIndex();
  console.log("Connected");

  // ─────────────────────────────────────────────
  // Part 4 RAG with persistent store
  // ─────────────────────────────────────────────
  console.log("\n--- Part 4: RAG with Pinecone ---");
  const ragPrompt = ChatPromptTemplate.fromMessages([
    [
      "system",
      `Answer the user's question using ONLY the context below. If the answer is not in the context, say "I don't know based on the provided documents."
      
      Context: {context}`,
    ],
    ["human", "{question}"],
  ]);

  const formatDocs = (docs: Document[]) =>
    docs.map((d) => d.pageContent).join("\n");

  const ragChain = async (question: string) => {
    const docs = await vectorStore.similaritySearch(question, 3);
    const chain = ragPrompt.pipe(llm).pipe(new StringOutputParser());
    return chain.invoke({ context: formatDocs(docs), question });
  };

  const questions = [
    "What is LangChain.js v1?",
    "What does the @langchain/classic package contain?",
    "What Node.js version is required?",
  ];

  for (const q of questions) {
    console.log(`\nQuestion: ${q}`);
    console.log(`\nAnswer: ${await ragChain(q)}`);
  }

  // ─────────────────────────────────────────────
  // Part 5: Metadata filtering - the killer feature
  // ─────────────────────────────────────────────
  console.log("\n--- Part 5: Metadata filtering ---");
  console.log("Pinecone supports filtering vectors by metadata.");
  const filtered = await vectorStore.similaritySearch(
    "What is LangChain?",
    2,
    {
      topic: "framework-overview",
    }, // only search chunks tagged this way
  );

  console.log(`\n Got ${filtered.length} result matchin the filter:`);
  filtered.forEach((doc, i) => {
    console.log(`\n [${i + 1}] ${doc.pageContent.slice(0, 100)}...`);
    console.log(`metadata: ${JSON.stringify(doc.metadata)}`);
  });
}
main().catch(console.error);
