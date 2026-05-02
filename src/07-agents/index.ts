import {
  HumanMessage,
  SystemMessage,
  ToolMessage,
  BaseMessage,
} from "@langchain/core/messages";
import { createAgent } from "langchain";
import { z } from "zod";
import { getToolLLM } from "@shared/llm";
import { tool, type StructuredToolInterface } from "@langchain/core/tools";

async function main() {
  const llm = getToolLLM();

  // ─────────────────────────────────────────────
  // Part 1: The Problem - LLMs can't actually Do anything
  // ─────────────────────────────────────────────

  console.log("\n--- Part 1: The Problem ---");
  const naive = await llm.invoke(
    "What is 19847 multiplied by 1234? Answer with just the number.",
  );
  console.log("LLM doing math:", naive.content);
  console.log("Real answer:", 19847 * 1234);
  // The model will probably get the wrong. Even if it gets it right,
  // It's pattern-matching, not calculating. Don't trust it.

  // ─────────────────────────────────────────────
  // Part 2: Define Tools
  // A tool = function + description + argument schema
  // ─────────────────────────────────────────────
  console.log("\n--- Part 2: Define Tools ---");
  const calculatorTool = tool(
    async ({ a, b, operation }) => {
      switch (operation) {
        case "add":
          return `${a + b}`;
        case "subtract":
          return `${a - b}`;
        case "multiply":
          return `${a * b}`;
        case "divide":
          return b === 0 ? "Error: divide by zero" : `${a / b}`;
      }
    },
    {
      name: "Calculator",
      description: "Performs basic arithmetic on two numbers.",
      schema: z.object({
        a: z.number().describe("First number"),
        b: z.number().describe("Second number"),
        operation: z
          .enum(["add", "subtract", "multiply", "divide"])
          .describe("Which arithmetic operation to perform"),
      }),
    },
  );

  const currentTimeTool = tool(
    async ({ timezone }) => {
      const now = new Date().toLocaleString("en-US", {
        timeZone: timezone || "UTC",
        dateStyle: "full",
        timeStyle: "long",
      });
      return now;
    },
    {
      name: "current_time",
      description:
        "Returns the current date and time for a given timezone (e.g 'Asia/Singapore', 'America/New_York'). Defaults to UTC.",
      schema: z.object({
        timezone: z.string().optional().describe("IANA timezone name"),
      }),
    },
  );

  const weatherTool = tool(
    async ({ city }) => {
      // Fake weather - real API would go here
      const fakeWeather: Record<string, string> = {
        Singapore: "32°C, humid, partly cloudy",
        Tokyo: "24°C, clear skies",
        London: "12°C, light rain",
        "New York": "18°C, sunny",
      };
      return fakeWeather[city] ?? `No data for ${city}`;
    },
    {
      name: "get_weather",
      description:
        "Get current weather for a city. Supported: Singapore, Tokyo, London and New york.",
      schema: z.object({
        city: z.string().describe("City name"),
      }),
    },
  );
  const tools: StructuredToolInterface[] = [
    calculatorTool,
    currentTimeTool,
    weatherTool,
  ];
  console.log(
    `Defined ${tools.length} tools: ${tools.map((t) => t.name).join(", ")}`,
  );

  // ─────────────────────────────────────────────
  // Part 3: Tools Calling by Hand
  // Show What's happening under the hood - bind tools, see what the model picks
  // ─────────────────────────────────────────────
  console.log("\n--- Part 3: Tool Calling (manual) ---");
  const llmWithTools = llm.bindTools(tools);
  const response = await llmWithTools.invoke([
    new HumanMessage("What's 19847 multiplied by 1234?"),
  ]);

  console.log("Model decided to call:");
  console.log(JSON.stringify(response.tool_calls, null, 2));
  // Models returns a structured tool) call field - name + args
  // It hasn't actualy run anything yet. We have to execute it.

  // Execulte the tool the model chose
  if (response.tool_calls && response.tool_calls.length > 0) {
    const call = response.tool_calls[0];
    const result = await calculatorTool.invoke(call.args as any);
    console.log(`Tool result: ${result}`);
  }

  // ─────────────────────────────────────────────
  // Part 4: The Agent Loop (still manual, full picture)
  // ─────────────────────────────────────────────
  console.log("\n--- Part 4: Manual Agent Loop ---");
  const messages: BaseMessage[] = [
    new SystemMessage("You are a helpful assistant. Use tools when needed."),
    new HumanMessage("What's 145 times 87, and what times is it in Singapore?"),
  ];

  let response2 = await llmWithTools.invoke(messages);
  messages.push(response2);

  // Run all tools calls the model wanted
  while (response2.tool_calls && response2.tool_calls.length > 0) {
    for (const call of response2.tool_calls) {
      const tool = tools.find((t) => t.name === call.name);
      if (!tool) continue;
      const result = await tool.invoke(call.args as any);
      console.log(`${call.name}(${JSON.stringify(call.args)})->${result}`);
      messages.push(
        new ToolMessage({ content: result, tool_call_id: call.id ?? "" }),
      );
    }
    // Send results back, see if the model wants more tools or is done
    response2 = await llmWithTools.invoke(messages);
    messages.push(response2);
  }
  console.log("\n Final Answer: ", response2.content);

  // ─────────────────────────────────────────────
  // Part 5: createReactAgent - the production way
  // LangGraph handles the loop, error retries message history
  // ─────────────────────────────────────────────
  console.log("\n-- Part 5: ---");
  const agent = createAgent({
    model: llm,
    tools,
  });
  const result = await agent.invoke({
    messages: [
      new HumanMessage(
        `What's the weather in Singapore, and what time is it there right now?`,
      ),
    ],
  });
  console.log("AI response", result.messages.at(-1)?.content);

  // ─────────────────────────────────────────────
  // Part 6: Multi-tool orchestration
  // ─────────────────────────────────────────────
  console.log("\n--- Part 6: Multi-tool ---");
  const result2 = await agent.invoke({
    messages: [
      new HumanMessage(
        "I'm planning a trip, Tell me the weather in Tokyo, the current time there, and calculate how many hours that is from now in Singapore (Just substract the hours, ignore date math).",
      ),
    ],
  });
  console.log("AI", result2.messages.at(-1)?.content);
}

main().catch(console.error);
