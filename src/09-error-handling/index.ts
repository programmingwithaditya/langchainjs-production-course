import { ChatPromptTemplate } from "@langchain/core/prompts";
import { z } from "zod";
import { getLLM } from "@shared/llm";

// ─────────────────────────────────────────────
// Tiny utilities — production patterns, no deps
// ─────────────────────────────────────────────

async function withRetry<T>(
  fn: () => Promise<T>,
  opts: { attempts?: number; baseDelayMs?: number; label?: string } = {},
) {
  const { attempts = 3, baseDelayMs = 500, label = "operation" } = opts;
  for (let i = 1; i <= attempts; i++) {
    try {
      return await fn();
    } catch (err) {
      if (i === attempts) throw err;
      const delay = baseDelayMs * 2 ** (i - 1); // exponential backoff
      const jitter = Math.random() * 200; // avoid thundering herd
      console.warn(
        `${label} attempt ${i} failed, retrying in ${Math.round(delay + jitter)}ms`,
      );
      await new Promise((r) => setTimeout(r, delay + jitter));
    }
  }
  throw new Error("unreachable");
}

async function withTimeout<T>(
  fn: (signal: AbortSignal) => Promise<T>,
  ms: number,
  label = "operation",
): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), ms);
  try {
    return await fn(controller.signal);
  } catch (err) {
    if (controller.signal.aborted) {
      throw new Error(`${label} timed out after ${ms}ms`);
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

function log(
  level: "info" | "warn" | "error",
  event: string,
  fields: Record<string, unknown> = {},
) {
  // Structured logs - easy to ship to Loki, Datadog, etc.
  console.log(
    JSON.stringify({ ts: new Date().toDateString(), level, event, ...fields }),
  );
}

async function main() {
  const llm = getLLM(0);

  // ─────────────────────────────────────────────
  // PART 1: Retries with exponential backoff
  // ─────────────────────────────────────────────

  console.log("\n--- Part 1: Retries ----");
  let attempt = 0;
  const flaky = async () => {
    attempt++;
    if (attempt < 3) throw new Error("simulated network blip");
    return "succeeded on attempt " + attempt;
  };

  const result1 = await withRetry(flaky, { label: "flaky-call" });
  console.log(result1);

  // ─────────────────────────────────────────────
  // PART 2: Timeouts on LLM calls
  // ─────────────────────────────────────────────
  console.log("\n--- Part 2: Timeouts ---");

  try {
    const result2 = await withTimeout(
      (signal) => llm.invoke("Say hello briefly." + { signal }),

      5_000,
      "llm-invoke",
    );
    console.log("AI", result2.content);
  } catch (err) {
    log("error", "llm_call_failed", { reason: (err as Error).message });
  }

  // Demo: enforce an unreasonable short timeout to prove it works
  try {
    await withTimeout(
      (signal) =>
        llm.invoke("Write a long essay about distributed systems.", { signal }),
      50, // 50ms guaranteed to fail
      "deliberately-short",
    );
  } catch (err) {
    console.log("Caught timeout as expected :", (err as Error).message);
  }

  // ─────────────────────────────────────────────
  // PART 3: Abort/Cancellation when user disconnects
  // ─────────────────────────────────────────────
  console.log("\n--- Part 3: Abort mid-stream ---");
  const controller = new AbortController();

  // Simulate User closing the tab after 300ms

  setTimeout(() => {
    console.log("\n User disconnected - aborting...");
    controller.abort();
  }, 3000);

  try {
    const stream = await llm.stream(
      "Count slowly from 1 to 100 with a description for each.",
      { signal: controller.signal },
    );
    for await (const chunk of stream) {
      process.stdout.write(chunk.content as string);
    }
  } catch (err) {
    if (controller.signal.aborted) {
      log("info", "stream_aborted", { reason: "client_disconnect" });
    } else {
      throw err;
    }
  }

  // ─────────────────────────────────────────────
  // PART 4: Rate limiting (simple semaphore)
  // ─────────────────────────────────────────────
  console.log("\n\n--- Part 4: Rate limit ---");

  // Allow only 2 concurrent LLM calls
  let inFlight = 0;
  const MAX_CONCURRENT = 2;
  const queue: (() => void)[] = [];

  async function rateLimited<T>(fn: () => Promise<T>): Promise<T> {
    if (inFlight >= MAX_CONCURRENT) {
      await new Promise<void>((resolve) => queue.push(resolve));
    }
    inFlight++;
    try {
      return await fn();
    } finally {
      inFlight--;
      const next = queue.shift();
      if (next) next();
    }
  }

  // Fire 5 requests at once — semaphore caps to 2 in-flight
  const tasks = Array.from({ length: 5 }, (_, i) =>
    rateLimited(async () => {
      log("info", "request_start", { id: i });
      await llm.invoke(`Reply with just the word "${i}".`);
      log("info", "request_done", { id: i });
    }),
  );
  await Promise.all(tasks);
  console.log("✅ All 5 done — never more than 2 in flight");

  // ─────────────────────────────────────────────
  // PART 5: Structured output validation (graceful)
  // ─────────────────────────────────────────────
  console.log("\n--- Part 5: Validation & graceful degradation ---");

  const PersonSchema = z.object({
    name: z.string(),
    age: z.number(),
  });

  // Sometimes models invent fields, miss fields, or hallucinate types.
  // Validate everything coming out of the LLM. Treat it like user input.
  async function extractPerson(text: string) {
    try {
      const structured = llm.withStructuredOutput(PersonSchema, {
        name: "person",
      });
      const raw = await withRetry(
        () =>
          withTimeout(
            (signal) => structured.invoke(text, { signal }),
            10_000,
            "extract",
          ),
        { attempts: 2, label: "extract-person" },
      );
      return PersonSchema.parse(raw); // double-check even if withStructuredOutput claims it's typed
    } catch (err) {
      log("error", "extract_failed", {
        text,
        reason: (err as Error).message,
      });
      return null; // graceful: caller decides what to do
    }
  }

  console.log(await extractPerson("Aditya is 28 years old."));
  console.log(await extractPerson("Today is sunny in Singapore.")); // no person — should return null

  // ─────────────────────────────────────────────
  // PART 6: Putting it together — production-shaped wrapper
  // ─────────────────────────────────────────────
  console.log("\n--- Part 6: Production wrapper ---");

  const prompt = ChatPromptTemplate.fromMessages([
    ["system", "You are a helpful assistant. Reply in one sentence."],
    ["human", "{question}"],
  ]);

  async function ask(question: string, requestId = crypto.randomUUID()) {
    const start = Date.now();
    log("info", "ask_start", { requestId, question });

    try {
      const chain = prompt.pipe(llm);
      const response = await withRetry(
        () =>
          withTimeout(
            (signal) => chain.invoke({ question }, { signal }),
            15_000,
            `ask:${requestId}`,
          ),
        { attempts: 3, label: `ask:${requestId}` },
      );

      const durationMs = Date.now() - start;
      log("info", "ask_done", { requestId, durationMs });
      return response.content as string;
    } catch (err) {
      log("error", "ask_failed", {
        requestId,
        reason: (err as Error).message,
        durationMs: Date.now() - start,
      });
      // Graceful fallback — never crash the parent service
      return "Sorry, I'm temporarily unavailable. Please try again in a moment.";
    }
  }

  console.log(await ask("What is TypeScript?"));
}
main().catch(console.error);
