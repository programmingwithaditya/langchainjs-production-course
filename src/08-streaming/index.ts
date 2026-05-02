import { z } from "zod";
import { getToolLLM, getLLM } from "@shared/llm";
import { createAgent, HumanMessage, tool } from "langchain";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { StringOutputParser } from "@langchain/core/output_parsers";

async function main() {
  const llm = getLLM(0.7);

  // ─────────────────────────────────────────────
  // Part 1: The Problem - invoke() blocks
  // ─────────────────────────────────────────────

  console.log("\n--- Part 1: invoke() blocks ---");
  const t1 = Date.now();
  process.stdout.write("Waiting for full response...");
  const blocking = await llm.invoke(
    "Write a short story about a developer who builds an AI app. Three sentences. ",
  );
  console.log(`\n(took ${Date.now() - t1}ms)\n`);
  console.log(`AI, ${blocking.content}`);

  // User stares at "Waiting..."until the whole response is ready."

  // ─────────────────────────────────────────────
  // Part 2: .stream() - tokens as they generate
  // ─────────────────────────────────────────────
  console.log("\n\n--- Part 2: stream() ---");
  const t2 = Date.now();
  let firstToken = 0;
  process.stdout.write("AI");

  const stream = await llm.stream(
    "Write a short story about a developer who builds an AI app. Three sentences. ",
  );
  for await (const chunk of stream) {
    if (firstToken === 0) firstToken = Date.now() - t2;
    process.stdout.write(chunk.content as string);
  }
  console.log(
    `\n\n First Token: ${firstToken}ms | Total: ${Date.now() - t2}ms`,
  );

  // Notice: First token appears almost immediately. Total time is similar
  // to invoke(), but the *perceived* speed is dramatically better.

  // ─────────────────────────────────────────────
  // Part 3: Stream a chain (prompt -> llm -> parser)
  // ─────────────────────────────────────────────
  console.log("\n\n--- Part 3: Streaming a chain ---");
  const prompt = ChatPromptTemplate.fromMessages([
    ["system", "You are a {style} writer."],
    ["human", "Write a 3-sentence story about: {topic}"],
  ]);

  const chain = prompt.pipe(llm).pipe(new StringOutputParser());

  process.stdout.write("AI");
  for await (const chunk of await chain.stream({
    style: "noir detective",
    topic: "a missing semicolon",
  })) {
    process.stdout.write(chunk); // already a string thanks to the parser
  }
  console.log();

  // ─────────────────────────────────────────────
  // Part 4: StreamEvents -- see Every step (tool calls etc.)
  // ─────────────────────────────────────────────

  console.log("\n\n--- Part 4: streamEvents (agents) ---");
  const calculatorTool = tool(async ({ a, b }) => `${a * b}`, {
    name: "multiply",
    description: "Multiply two numbers",
    schema: z.object({
      a: z.number(),
      b: z.number(),
    }),
  });

  const agent = createAgent({
    model: getToolLLM(),
    tools: [calculatorTool],
    systemPrompt: "Use tools for math. Show your work briefly.",
  });
  const events = agent.streamEvents(
    {
      messages: [new HumanMessage("What is 247 times 89? Then explain.")],
    },
    { version: "v2" },
  );

  for await (const event of events) {
    // Tool calls
    if (event.event === "on_tool_start") {
      console.log(
        `\n Calling ${event.name}(${JSON.stringify(event.data.input)})`,
      );
    }
    if (event.event === "on_tool_end") {
      console.log(`${event.name} -> ${JSON.stringify(event.data.output)}`);
    }

    // LLM tokens (the actual content streaming)
    if (event.event === "on_chat_model_stream") {
      const chunk = event.data.chunk;
      const content = chunk?.content;
      if (typeof content === "string" && content) {
        process.stdout.write(content);
      }
    }
  }
  console.log();
}
main().catch(console.error);
