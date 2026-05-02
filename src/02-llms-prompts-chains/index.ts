import { getLLM } from "../../shared/llm"
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { StringOutputParser } from "@langchain/core/output_parsers";

async function main() {
    const llm = getLLM();
    // ─────────────────────────────────────────────
    // Part 1: Raw LLM calls (recap from video 1)
    // ─────────────────────────────────────────────
    console.log("\n--- Part 1: Raw LLM calls ---");
    const response1 = await llm.invoke("Tell me a one-line joke about JavaScript. ");
    console.log("Response 1 Content:", response1.content);
    console.log("Response 1 Type:", response1.constructor.name);
    // ─────────────────────────────────────────────
    // Part 2: Using a PromptTemplate
    // ─────────────────────────────────────────────
    console.log("\n--- Part 2: Using a PromptTemplate ---");
    const prompt = ChatPromptTemplate.fromMessages([
        ["system", "You are a witty {profession} who explains things in one line."],
        ["human", "Explain {topic} to me."]
    ])

    // See what the template produces before sending it
    const formatted = await prompt.formatMessages({
        profession: "stand-up comedian",
        topic: "recursion"
    })
    console.log("Formatted Messages:", formatted);
    // ─────────────────────────────────────────────
    // Part 3: The Chain - prompt | model | parser
    // ─────────────────────────────────────────────
    console.log("\n--- Part 3: The Chain ---");
    const parser = new StringOutputParser();
    const chain = prompt.pipe(llm).pipe(parser);
    
    const result = await chain.invoke({
        profession: "stand-up comedian",
        topic: "recursion"
    });
    console.log("Chain Result:", result);
    // ─────────────────────────────────────────────
    // Part 4: Reusing the chain with different inputs
    // ─────────────────────────────────────────────
    console.log("\n--- Part 4: Reusing the chain with different inputs ---");
    const topics = ["closures", "promises", "event loop", "prototypal inheritance"];
    for (const topic of topics) {
        const answer = await chain.invoke({
            profession: "pirate",
            topic
        });
        console.log(`Topic: ${topic} | Answer: ${answer}`);
    }
}

main().catch(console.error);