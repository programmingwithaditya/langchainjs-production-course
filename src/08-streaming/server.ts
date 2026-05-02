import express from "express";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { StringOutputParser } from "@langchain/core/output_parsers";
import { getLLM } from "@shared/llm";

const app = express();
app.use(express.json());

// Health check
app.get("/", (_req, res) => {
  res.send("Streaming server is up. POST /chat with {message: '...'}");
});

// ─────────────────────────────────────────────
// Streaming endpoint - Server-Sent Events
// ─────────────────────────────────────────────

app.post("/chat", async (req, res) => {
  const { message } = req.body as { message?: string };
  if (!message) {
    res.status(400).json({ error: "message is required" });
    return;
  }

  // SSE headers - this is what tells the browser to stream
  res.setHeader("Content-Type", "text/event-stream");
  res.setHeader("Cache-Control", "no-cache");
  res.setHeader("Connection", "keep-alive");
  res.flushHeaders();

  const llm = getLLM(0.7);
  const prompt = ChatPromptTemplate.fromMessages([
    ["system", "You are a helpful assistant. Keep relies under 100 words."],
    ["human", "{input}"],
  ]);
  const chain = prompt.pipe(llm).pipe(new StringOutputParser());
  try {
    for await (const chunk of await chain.stream({ input: message })) {
      // SSE format: each event is "data: <payload>\n\n"
      res.write(`data: ${JSON.stringify({ token: chunk })}\n\n`);
    }
    res.write(`data: ${JSON.stringify({ done: true })}\n\n`);
    res.end();
  } catch (err) {
    const msg = err instanceof Error ? err.message : "unknow error";
    res.write(`data: ${JSON.stringify({ error: msg })}\n\n`);
    res.end();
  }
});

// Handle client disconnects gracefully
app.use((req, _res, next) => {
  req.on("close", () => {
    // cleanup if needed - abort upstream calls in real apps
  });
  next();
});

const PORT = 3000;
app.listen(PORT, () => {
  console.log(`Streaming server: http://localhost:${PORT}`);
  console.log(`Try: curl -N -X POST http://localhost:${PORT}/chat \\`);
  console.log(` -H "Content-Type: application/json"\\`);
  console.log(` -d '{"message": "Tell me a short story"}'`);
});
