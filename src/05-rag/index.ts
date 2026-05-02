import { TextLoader } from "@langchain/classic/document_loaders/fs/text";
// import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";
import { RecursiveCharacterTextSplitter } from "@langchain/classic/text_splitter";
import { StringOutputParser } from "@langchain/core/output_parsers";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { Document } from "@langchain/core/documents";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { getEmbeddings, getLLM } from "@shared/llm";

// ESM equivalent of __dirname
const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

async function main() {
  const llm = getLLM(0);
  const embeddings = getEmbeddings();

  // ─────────────────────────────────────────────
  // Part 1: The Problem - show the hallucination
  // ─────────────────────────────────────────────
  console.log("\n--- Part 1: The Problem --");
  const r1 = await llm.invoke(
    "What is LangChain.js v1, and what changed from older versions?",
  );
  console.log("(No context) Response 1:", r1.content);

  // ─────────────────────────────────────────────
  // Part 2: Load - read the document
  // ─────────────────────────────────────────────

  console.log("\n--- Part 2: Load --");
  const loader = new TextLoader(join(__dirname, "docs/langchain-intro.txt"));
  const rawDocs: Document[] = await loader.load();
  console.log(`Loaded ${rawDocs.length} document(s)`);
  console.log(`Total characters: ${rawDocs[0].pageContent.length}`);

  // ─────────────────────────────────────────────
  // Part 3: Split - chunk the document
  // ─────────────────────────────────────────────
  console.log("\n--- Part 3: Split --");
  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: 500,
    chunkOverlap: 50,
  });

  const chunks = await splitter.splitDocuments(rawDocs);
  console.log(`Split into ${chunks.length} chunks`);
  console.log(
    `First chunk preview: "${chunks[0].pageContent.slice(0, 100)}..."`,
  );

  // ─────────────────────────────────────────────
  // Part 4: Embed + Store - turn chunks into vectors
  // ─────────────────────────────────────────────

  console.log("\n--- Part 4: Embed + Store --");
  console.log("Embedding chunks (this takes a few seconds locally)...");
  const vectorStore = await MemoryVectorStore.fromDocuments(chunks, embeddings);
  console.log("vector store ready");

  // Optional: peek at the embeddings shape
  const sampleVec = await embeddings.embedQuery("hello");
  console.log(`Each embedding is a ${sampleVec.length}-dimensional vector`);

  // ─────────────────────────────────────────────
  // Part 5: Retrieve - similarity search
  // ─────────────────────────────────────────────
  console.log("/n--- Part 5: Retrieve --");
  const question =
    "What is LangChain.js v1, and what changed from older versions?";
  const retrived = await vectorStore.similaritySearch(question, 3);
  console.log(`Retrieved ${retrived.length} relevant chunks:`);
  retrived.forEach((doc, i) => {
    console.log(`\nChunk ${i + 1}: "${doc.pageContent.slice(0, 120)}..."`);
  });

  // ─────────────────────────────────────────────
  // Part 6: Generate - RAG chain
  // ─────────────────────────────────────────────

  console.log("\n--- Part 6: Generate --");
  const ragPrompt = ChatPromptTemplate.fromMessages([
    [
      "system",
      `You are a helpful assistant. Answer the user's question using ONLY the context below. If the answer is not in the context say "I don't know based on the provided documents."
        Context:{context}`,
    ],
    ["human", "Question: {question}"],
  ]);
  const formatDocs = (docs: Document[]) =>
    docs.map((d) => d.pageContent).join("\n---\n");

  // Build the RAG chain
  const ragChain = async (q: string) => {
    const docs = await vectorStore.similaritySearch(q, 3);
    const chain = ragPrompt.pipe(llm).pipe(new StringOutputParser());
    return chain.invoke({ context: formatDocs(docs), question: q });
  };

  // Ask the same question - now grounded in the docs
  const grounded = await ragChain(question);
  console.log("RAG Response:", grounded);

  // ─────────────────────────────────────────────
  // Part 7: Interactive — try different questions
  // ─────────────────────────────────────────────

  console.log("\n--- Part 7: More questions --");
  const questions = [
    "What does the @langchain/classic package contain?",
    "What Node.js version does LangChain.js require?",
    "How does RAG work according to the docs?",
    "Who is the president of France?", // Out-of-context — should refuse
  ];
  for (const q of questions) {
    console.log(`\nQuestion: ${q}`);
    console.log(`Answer: ${await ragChain(q)}`);
  }
}

main().catch(console.error);
