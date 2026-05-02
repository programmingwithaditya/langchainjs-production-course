import { SystemMessage, HumanMessage } from "@langchain/core/messages";
import { getLLM } from "../../shared/llm";

async function main() {
  const llm = getLLM();
  const response = await llm.invoke([
    new SystemMessage("You are a helpful assistant who replies in one line."),
    new HumanMessage("Explain what an API is in one line."),
  ]);
  console.log("\n", response.content, "\n");
}

main().catch(console.error);
