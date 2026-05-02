import { ChatOllama } from "@langchain/ollama";
import { OllamaEmbeddings } from "@langchain/ollama";
import "dotenv/config";

const baseUrl = process.env.OLLAMA_BASE_URL ?? "http://127.0.0.1:11434";

// Standard chat model - videos 1-5, 8, 9

export const getLLM = (temperature = 0.7) => {
  return new ChatOllama({
    model: "llama3.2",
    temperature,
    baseUrl,
  });
};

// Tool-calling model - videos 7 (agents)
export const getToolLLM = () => {
  return new ChatOllama({
    model: "llama3-groq-tool-use",
    temperature: 0,
    baseUrl,
  });
};

// Embedding - videos 5 (RAG) and 6 (vector DB)
export const getEmbeddings = () => {
  return new OllamaEmbeddings({
    model: "nomic-embed-text",
    baseUrl,
  });
};
