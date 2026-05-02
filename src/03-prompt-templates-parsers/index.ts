import {
  ChatPromptTemplate,
  FewShotChatMessagePromptTemplate,
} from "@langchain/core/prompts";
import {
  StringOutputParser,
  JsonOutputParser,
} from "@langchain/core/output_parsers";
import { z } from "zod";
import { getLLM } from "../../shared/llm";

async function main() {
  // temperature 0 = predictable output important for structured tasks, temperature 1 = more creative output
  const llm = getLLM(0);

  // ─────────────────────────────────────────────
  // Part 1: Partial Variables
  // Pre-fill some template values, leave others for runtime
  // ─────────────────────────────────────────────

  console.log("\n--- Part 1: Partial Variables ---\n");

  const translatorPrompt = ChatPromptTemplate.fromMessages([
    ["system", "You are a {style} translator. Translate to {target_lang}."],
    ["human", "{text}"],
  ]);

  // Lock in style + language once, reuse with different texts
  const spanishTranslator = await translatorPrompt.partial({
    style: "professional",
    target_lang: "Spanish",
  });

  const chain1 = spanishTranslator.pipe(llm).pipe(new StringOutputParser());

  console.log(await chain1.invoke({ text: "Hello, how are you today?" }));
  console.log(await chain1.invoke({ text: "The meeting is at 3 PM." }));

  // ─────────────────────────────────────────────
  // Part 2: Few-Shot Prompting
  // Teach the model the exact format you want with examples
  // ─────────────────────────────────────────────

  console.log("\n--- Part 2: Few-Shot Prompting ---\n");

  const examples = [
    { input: "happy", output: "😊 joyful and light" },
    { input: "sad", output: "😢 heavy and quiet" },
    { input: "angry", output: "😠 hot and sharp" },
  ];

  // getting error in fewShotPrompt so added any
  // const examplePrompt = ChatPromptTemplate.fromMessages([
  //   ["human", "{input}"],
  //   ["ai", "{output}"],
  // ]);
  // // const fewShotPrompt = new FewShotChatMessagePromptTemplate({
  // //   examplePrompt,
  // //   examples,
  // //   inputVariables: [],
  // // });

  // // const emotionPrompt = ChatPromptTemplate.fromMessages([
  // //   ["system", "Describe emotions with an emoji and a short two-word phrase."],
  // //   fewShotPrompt as any,
  // //   ["human", "{emotion}"],
  // // ]);

  // Few-shot = just example exchanges in the message history
  const exampleMessages: ["human" | "ai", string][] = examples.flatMap(
    ({ input, output }) => [
      ["human", input],
      ["ai", output],
    ],
  );

  const emotionPrompt = ChatPromptTemplate.fromMessages([
    ["system", "Describe emotions with an emoji and a short two-word phrase."],
    ...exampleMessages,
    ["human", "{emotion}"],
  ]);

  const chain2 = emotionPrompt.pipe(llm).pipe(new StringOutputParser());

  console.log("anxious →", await chain2.invoke({ emotion: "anxious" }));
  console.log("excited →", await chain2.invoke({ emotion: "excited" }));

  // ─────────────────────────────────────────────
  // Part 3: JSON Output(the loose way)
  // Note: double {{}} escapes braces inside templates
  // ─────────────────────────────────────────────
  console.log("\n--- Part 3: JsonOutputParser ---\n");

  const jsonPrompt = ChatPromptTemplate.fromMessages([
    [
      "system",
      `Extract person details from text. Respond Only with Valid JSON in this exact shape: {{ "name": string, "age": number, "city": string }}`,
    ],
    ["human", "{text}"],
  ]);

  const jsonParser = new JsonOutputParser<{
    name: string;
    age: number;
    city: string;
  }>();
  const chain3 = jsonPrompt.pipe(llm).pipe(jsonParser);
  const data = await chain3.invoke({
    text: "Hi, I'm Aditya, 28 years old, form Singapore.",
  });
  console.log("Parsed:", data);
  console.log("Type-checked access:", data.name.toUpperCase());

  // ─────────────────────────────────────────────
  // Part 4: Structured Output with Zod (the righ way)
  // Type-safe, validated, no manual JSON parsing, better error handling
  // ─────────────────────────────────────────────
  console.log("\n--- Part 4: withStructuredOutput + Zod ---\n");
  const PersonSchema = z.object({
    name: z.string().describe("Full name"),
    age: z.number().describe("Age in years"),
    hobbies: z.array(z.string()).describe("List of hobbies"),
    isStudent: z.boolean().describe("Whether they are currently a student"),
  });

  type Person = z.infer<typeof PersonSchema>;

  const structuredLlm = llm.withStructuredOutput(PersonSchema, {
    name: "person_extractor",
  });
  const person: Person = await structuredLlm.invoke(
    "Hello, I'm Aditya, 28, love hiking and coding, and I'm not in school anymore.",
  );
  console.log("Person: ", person);
  console.log("First hobby:", person.hobbies[0]);
  console.log("Is student?", person.isStudent ? "Yes" : "No");
}

main().catch(console.error);
