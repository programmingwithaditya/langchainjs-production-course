import { getLLM } from "@shared/llm";
import {
  BaseMessage,
  SystemMessage,
  HumanMessage,
  AIMessage,
} from "@langchain/core/messages";
import {
  ChatPromptTemplate,
  MessagesPlaceholder,
} from "@langchain/core/prompts";
import { StringOutputParser } from "@langchain/core/output_parsers";
import {
  MessagesAnnotation,
  StateGraph,
  MemorySaver,
  START,
  END,
} from "@langchain/langgraph";

async function main() {
  const llm = getLLM(0.7);
  // ─────────────────────────────────────────────
  // Part 1: The Problem - LLMs are stateless
  // ─────────────────────────────────────────────
  console.log("\n--- Part 1: The Problem --");
  const r1 = await llm.invoke("Hi! My name is Aditya.");
  console.log("Response 1:", r1.content);

  const r2 = await llm.invoke("What is my name?");
  console.log("Response 2:", r2.content);

  // Model has no idea - each invoke() is independent.

  // ─────────────────────────────────────────────
  // Part 2: Manual Memory — track messages yourself
  // ─────────────────────────────────────────────

  console.log("\n--- Part 2: Manual Memory --");
  const history: BaseMessage[] = [
    new SystemMessage("You are a helpful assistant who remembers details"),
  ];

  async function chat(userInput: string) {
    history.push(new HumanMessage(userInput));
    const response = await llm.invoke(history);
    history.push(new AIMessage(response.content));
    console.log("User:", userInput);
    console.log("AI Assistant:", response.content);
  }

  await chat("Hi! My name is Aditya and I'm a Node.js developer.");
  await chat("I'm working on a Youtube channel about Langchain and AI.");
  await chat("What is my name and what am I building?");

  console.log(`History length: ${history.length} message`);

  // ─────────────────────────────────────────────
  // Part 3: MessagesPlaceholder - clean prompt with history
  // ─────────────────────────────────────────────

  console.log("\n--- Part 3: MessagesPlaceholder --");

  const prompt = ChatPromptTemplate.fromMessages([
    ["system", "You are a {personality} assistant, keep replies short"],
    new MessagesPlaceholder("history"),
    ["human", "{input}"],
  ]);

  const chain = prompt.pipe(llm).pipe(new StringOutputParser());

  const conversation: BaseMessage[] = [];
  async function chatWithChain(input: string, personality = "cheerful") {
    const reply = await chain.invoke({
      personality,
      history: conversation,
      input,
    });
    conversation.push(new HumanMessage(input));
    conversation.push(new AIMessage(reply));
    console.log("User:", input);
    console.log("AI Assistant:", reply);
  }

  await chatWithChain("My favorite language is TypeScript.");
  await chatWithChain("What did I just tell you?");

  // ─────────────────────────────────────────────
  // Part 4: LangGraph Checkpointer - the production way
  // Multiple users, persistent, automatic state management
  // ─────────────────────────────────────────────

  console.log("\n--- Part 4: LangGraph Checkpointer --");

  // Define the node that calls the model

  const callModel = async (state: typeof MessagesAnnotation.State) => {
    const response = await llm.invoke([
      new SystemMessage("You are a helpful assistant who remembers context."),
      ...state.messages,
    ]);
    return { messages: [response] };
  };

  // Build and graph
  const workflow = new StateGraph(MessagesAnnotation)
    .addNode("model", callModel)
    .addEdge(START, "model")
    .addEdge("model", END);

  // Attach the checkpointer - this is what makes memory automatic
  const memory = new MemorySaver();
  const app = workflow.compile({ checkpointer: memory });

  // Each "thread_id"is a separate conversation, and the checkpointer automatically saves all messages
  const aditya = { configurable: { thread_id: "aditya" } };
  const bob = { configurable: { thread_id: "bob" } };

  console.log("\nAditya's conversation:");
  let res = await app.invoke(
    {
      messages: [new HumanMessage("Hi, I'm Aditya. I love TypeScript.")],
    },
    aditya,
  );

  console.log("AI: ", res.messages.at(-1)?.content);

  console.log("\Bob's conversation (separate thread):");
  res = await app.invoke(
    {
      messages: [new HumanMessage("Hi, I'm Bob. I love Python.")],
    },
    bob,
  );

  console.log("AI: ", res.messages.at(-1)?.content);

  console.log("\n Back to Aditya - does it remember?");
  res = await app.invoke(
    {
      messages: [
        new HumanMessage("What is my name and favorite programming language?"),
      ],
    },
    aditya,
  );

  console.log("AI: ", res.messages.at(-1)?.content);

  console.log("\n Back to Bob - does it confuse the threads?");
  res = await app.invoke(
    {
      messages: [
        new HumanMessage("What is my name and favorite programming language?"),
      ],
    },
    bob,
  );

  console.log("AI: ", res.messages.at(-1)?.content);
}
main().catch(console.error);
