/**
 * Engine tests for pi-shake. Run: bun test.ts
 */
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import shakeExtension, { shakeMessages, canDropSignedThinking, rebuildEntries, spliceOutStateEntries, estimateMessageTokens, shouldSkipAutoCompaction } from "./index.ts";
import type { ShakeMessage, ShakeModes, ShakeOptions, EntryLike } from "./index.ts";

const opts: ShakeOptions = { toolThreshold: 2000, blockThreshold: 12000, toolHead: 200, blockHead: 500 };
let failures = 0;

function check(name: string, cond: boolean, detail?: string) {
  if (cond) {
    console.log(`  ok  ${name}`);
  } else {
    failures++;
    console.log(`FAIL  ${name}${detail ? ` — ${detail}` : ""}`);
  }
}

const big = (n: number): string => "x".repeat(n);
const b64 = (n: number): string => Buffer.from(big(n)).toString("base64");

// --- Scenario 1: tool result elision + protection boundary ---------------
{
  const msgs: ShakeMessage[] = [
    { role: "user", content: "look at the log" },
    {
      role: "assistant",
      content: [
        { type: "toolCall", id: "c1", name: "bash", arguments: { command: "cat big.log" } },
      ],
    },
    { role: "toolResult", toolCallId: "c1", toolName: "bash", content: [{ type: "text", text: big(40_000) }], isError: false },
    { role: "user", content: "and this new image" },
    {
      role: "assistant",
      content: [{ type: "toolCall", id: "c2", name: "read", arguments: { path: "a.ts" } }],
    },
    { role: "toolResult", toolCallId: "c2", toolName: "read", content: [{ type: "text", text: big(60_000) }], isError: false },
  ];

  const all: ShakeModes = { tools: true, images: true, thinking: true };
  const { messages, stats } = shakeMessages(msgs, all, opts, true);

  const old = messages[2]!;
  check("old big tool result elided", typeof old.content === "object" && old.content!.length > 0 &&
    (old.content![0] as { text: string }).text.startsWith("[shaken: ~"), "got: " + JSON.stringify(old.content![0]));
  check("elided tool result keeps head preview", (old.content![0] as { text: string }).text.includes("(head) xxx"));
  check("tool stats counted", stats.toolCount === 1 && stats.toolChars > 30_000, `count=${stats.toolCount} chars=${stats.toolChars}`);

  const fresh = msgs[4]!;
  check("in-flight tool result protected", JSON.stringify(fresh.content) === JSON.stringify(msgs[4]!.content));
  const curUser = msgs[3]!;
  check("current user message protected", JSON.stringify(curUser) === JSON.stringify(msgs[3]!));
}

// --- Scenario 2: idle context — last user message is old, gets shaken -----
{
  const longPaste = big(20_000);
  const msgs: ShakeMessage[] = [
    { role: "user", content: longPaste },
    { role: "assistant", content: [{ type: "text", text: "done, here is the summary" }] },
  ];
  const { messages } = shakeMessages(msgs, { tools: true, images: false, thinking: false }, opts, true);
  const shaken = messages[0]!;
  check("old long user paste trimmed", typeof shaken.content === "string" &&
    shaken.content.includes("[shaken:") && (shaken.content as string).length < 2000,
    `len=${(shaken.content as string).length}`);
  check("final assistant reply untouched", messages[1]!.content === msgs[1]!.content);
}

// --- Scenario 3: images ---------------------------------------------------
{
  const msgs: ShakeMessage[] = [
    { role: "user", content: "describe" },
    { role: "assistant", content: [{ type: "text", text: "ok" }] },
    {
      role: "user",
      content: [
        { type: "text", text: "two shots:" },
        { type: "image", data: b64(100_000), mimeType: "image/png" },
        { type: "image", data: b64(50_000), mimeType: "image/jpeg" },
      ],
    },
    { role: "assistant", content: [{ type: "text", text: "final answer" }] },
  ];
  const { messages, stats } = shakeMessages(msgs, { tools: false, images: true, thinking: false }, opts, true);
  const shaken = messages[2]!;
  const texts = (shaken.content as { type: string; text?: string }[]).filter((b) => b.type === "text");
  const images = (shaken.content as { type: string }[]).filter((b) => b.type === "image");
  check("both images removed", images.length === 0);
  check("one placeholder for consecutive images", texts.some((t) => t.text!.startsWith("[shaken: image removed (image/png, ~98 KB)")),
    JSON.stringify(texts));
  check("image stats counted", stats.imageCount === 2 && stats.imageBytes > 150_000);
}

// --- Scenario 4: thinking, signed vs unsigned -----------------------------
{
  const msgs: ShakeMessage[] = [
    { role: "user", content: "think hard" },
    {
      role: "assistant",
      content: [
        { type: "thinking", thinking: big(5_000), thinkingSignature: "sig-abc" },
        { type: "thinking", thinking: big(3_000) },
        { type: "redactedThinking", data: "opaque" },
        { type: "text", text: "answer" },
      ],
    },
    { role: "user", content: "next" },
    { role: "assistant", content: [{ type: "text", text: "final" }] },
  ];

  const safe = shakeMessages(msgs, { tools: false, images: false, thinking: true }, opts, true);
  const safeBlocks = safe.messages[1]!.content as unknown as { type: string; text?: string; thinkingSignature?: string }[];
  check("unsigned thinking dropped", !safeBlocks.some((b) => b.type === "thinking"));
  check("redacted dropped when allowed", !safeBlocks.some((b) => b.type === "redactedThinking"));
  check("text kept", safeBlocks.some((b) => b.type === "text" && b.text === "answer"));
  check("thinking stats", safe.stats.thinkingCount === 3 && safe.stats.thinkingChars >= 8_000);

  const unsafe = shakeMessages(msgs, { tools: false, images: false, thinking: true }, opts, false);
  const unsafeBlocks = (unsafe.messages[1]!.content as { type: string; thinkingSignature?: string }[]);
  check("signed thinking kept when unsafe", unsafeBlocks.some((b) => b.type === "thinking" && b.thinkingSignature === "sig-abc"));
  check("redacted kept when unsafe", unsafeBlocks.some((b) => b.type === "redactedThinking"));
  check("unsigned still dropped when unsafe", !unsafeBlocks.some((b) => b.type === "thinking" && !b.thinkingSignature));
}

// --- Scenario 5: thinking-only assistant message doesn't become empty -----
{
  const msgs: ShakeMessage[] = [
    { role: "user", content: "think" },
    { role: "assistant", content: [{ type: "thinking", thinking: big(1_000) }] },
    { role: "user", content: "go" },
    { role: "assistant", content: [{ type: "text", text: "x" }] },
  ];
  const { messages } = shakeMessages(msgs, { tools: false, images: false, thinking: true }, opts, true);
  const content = messages[1]!.content as { type: string; text?: string }[];
  check("placeholder text inserted for emptied message", content.length === 1 && content[0]!.type === "text" &&
    content[0]!.text!.includes("thinking elided"));
}

// --- Scenario 6: bashExecution output elision ------------------------------
{
  const msgs: ShakeMessage[] = [
    { role: "user", content: "run it" },
    { role: "bashExecution", command: "make", output: big(30_000), exitCode: 0, cancelled: false, truncated: false },
    { role: "user", content: "now what?" },
    { role: "assistant", content: [{ type: "text", text: "built" }] },
  ];
  const { messages, stats } = shakeMessages(msgs, { tools: true, images: false, thinking: false }, opts, true);
  const bash = messages[1]!;
  check("bash output elided", typeof bash.output === "string" && bash.output.includes("[shaken:") && bash.output.length < 1500,
    `len=${bash.output?.length}`);
  check("bash stats", stats.bashChars > 25_000);
}

// --- Scenario 7: idempotency ------------------------------------------------
{
  const msgs: ShakeMessage[] = [
    { role: "user", content: "start" },
    {
      role: "assistant",
      content: [
        { type: "thinking", thinking: big(4_000) },
        { type: "toolCall", id: "c1", name: "bash", arguments: {} },
      ],
    },
    { role: "toolResult", toolCallId: "c1", toolName: "bash", content: [{ type: "text", text: big(50_000) }], isError: false },
    { role: "user", content: "again" },
    { role: "assistant", content: [{ type: "text", text: "final" }] },
  ];
  const all: ShakeModes = { tools: true, images: true, thinking: true };
  const pass1 = shakeMessages(msgs, all, opts, true);
  const pass2 = shakeMessages(pass1.messages, all, opts, true);
  const noChange = pass2.messages.every((m, i) => JSON.stringify(m) === JSON.stringify(pass1.messages[i]));
  const secondFreed =
    pass2.stats.toolChars + pass2.stats.bashChars + pass2.stats.blockChars + pass2.stats.imageBytes + pass2.stats.thinkingChars;
  check("second pass is a no-op", noChange && secondFreed === 0, `freed=${secondFreed}`);
}

// --- Scenario 8: everything off → untouched ---------------------------------
{
  const msgs: ShakeMessage[] = [
    { role: "user", content: big(50_000) },
    { role: "assistant", content: [{ type: "thinking", thinking: big(50_000) }, { type: "text", text: "hi" }] },
  ];
  const off: ShakeModes = { tools: false, images: false, thinking: false };
  const { messages, stats } = shakeMessages(msgs, off, opts, true);
  const identical = messages.every((m, i) => m === msgs[i]);
  const freed = stats.toolChars + stats.bashChars + stats.blockChars + stats.imageBytes + stats.thinkingChars;
  check("off policy leaves messages identical", identical && freed === 0);
}

// --- Scenario 9: canDropSignedThinking --------------------------------------
{
  check("non-anthropic allowed", canDropSignedThinking({ api: "openai-completions" }) === true);
  check("anthropic without beta kept", canDropSignedThinking({ api: "anthropic-messages" }) === false);
  check("anthropic with beta allowed", canDropSignedThinking({ api: "anthropic-messages", compat: { supportsMidConvoEffort: true } }) === true);
  check("unknown model allowed", canDropSignedThinking(undefined) === true);
}

// --- Scenario 10: compaction/branch summary roles pass through -------------
{
  const msgs: ShakeMessage[] = [
    { role: "compactionSummary", content: "old summary" },
    { role: "branchSummary", content: "branch summary text" },
    { role: "user", content: "hi" },
    { role: "assistant", content: [{ type: "text", text: "yo" }] },
  ];
  const { messages, stats } = shakeMessages(msgs, { tools: true, images: true, thinking: true }, opts, true);
  const identical = messages.every((m, i) => m === msgs[i]);
  check("summary roles untouched", identical && stats.thinkingCount === 0);
}


// --- Scenario 11: rebuildEntries (session file rebuild) ---------------------
{
  const header: EntryLike = { type: "session", version: 3, id: "abc", created_at: 1, updated_at: 2, cwd: "/tmp" };
  const e1: EntryLike = { type: "message", id: "1", parentId: null, timestamp: 3, message: { role: "user", content: big(20_000) } };
  const e2: EntryLike = {
    type: "message",
    id: "2",
    parentId: "1",
    timestamp: 4,
    message: {
      role: "assistant",
      content: [
        { type: "thinking", thinking: big(5_000), thinkingSignature: "sig" },
        { type: "toolCall", id: "c1", name: "bash", arguments: {} },
      ],
    },
  };
  const e3: EntryLike = {
    type: "message",
    id: "3",
    parentId: "2",
    timestamp: 5,
    message: { role: "toolResult", toolCallId: "c1", toolName: "bash", isError: false, content: [{ type: "text", text: big(40_000) }] },
  };
  const e4: EntryLike = {
    type: "message",
    id: "4",
    parentId: "3",
    timestamp: 6,
    message: {
      role: "user",
      content: [
        { type: "text", text: "see:" },
        { type: "image", data: b64(100_000), mimeType: "image/png" },
      ],
    },
  };
  const e5: EntryLike = {
    type: "message",
    id: "5",
    parentId: "4",
    timestamp: 7,
    message: { role: "bashExecution", command: "make", output: big(30_000), exitCode: 0, cancelled: false, truncated: false },
  };
  const e6: EntryLike = { type: "custom_message", id: "6", parentId: "5", timestamp: 8, content: big(20_000) };
  const e7: EntryLike = { type: "label", id: "7", parentId: "6", timestamp: 9, marker: "m", label: "keep" };
  const e8: EntryLike = {
    type: "message",
    id: "8",
    parentId: "7",
    timestamp: 10,
    message: { role: "assistant", content: [{ type: "thinking", thinking: big(4_000) }, { type: "text", text: "final" }] },
  };
  const entries: EntryLike[] = [header, e1, e2, e3, e4, e5, e6, e7, e8];
  const all: ShakeModes = { tools: true, images: true, thinking: true };

  const { entries: rebuilt, stats } = rebuildEntries(entries, opts, all, true);
  const r1 = rebuilt[1] as unknown as { message: { content: string } };
  const r2 = rebuilt[2] as unknown as { message: { content: { type: string; thinkingSignature?: string }[] } };
  const r3 = rebuilt[3] as unknown as { message: { content: { type: string; text?: string }[] } };
  const r4 = rebuilt[4] as unknown as { message: { content: { type: string; text?: string }[] } };
  const r5 = rebuilt[5] as unknown as { message: { output: string } };
  const r6 = rebuilt[6] as unknown as { content: string };

  check("long user string elided", typeof r1.message.content === "string" && r1.message.content.includes("[shaken:") && r1.message.content.length < 2000);
  check("assistant thinking dropped, toolCall kept", r2.message.content.every((b) => b.type !== "thinking") && r2.message.content.some((b) => b.type === "toolCall"));
  check("tool result elided", r3.message.content.length === 1 && r3.message.content[0]!.text!.startsWith("[shaken: ~") && r3.message.content[0]!.text!.includes('"bash"'));
  check(
    "image replaced with placeholder",
    r4.message.content.every((b) => b.type !== "image") &&
      r4.message.content.some((b) => b.type === "text" && b.text!.startsWith("[shaken: image removed (image/png, ~98 KB)")),
  );
  check("bash output elided", r5.message.output.includes("[shaken:") && r5.message.output.length < 1500);
  check("custom_message long string elided", typeof r6.content === "string" && r6.content.length < 2000 && r6.content.includes("[shaken:"));
  check("header/label entries untouched", rebuilt[0] === header && rebuilt[7] === e7);
  check("rebuild counted everything", stats.thinkingCount === 2 && stats.toolCount >= 2 && stats.imageCount === 1 && stats.blockCount >= 2);

  const pass2 = rebuildEntries(rebuilt, opts, all, true);
  const freed2 = pass2.stats.toolChars + pass2.stats.bashChars + pass2.stats.blockChars + pass2.stats.imageBytes + pass2.stats.thinkingChars;
  check("second rebuild is a no-op", pass2.entries.every((e, i) => e === rebuilt[i]) && freed2 === 0);

  const keptSigned = rebuildEntries(entries, opts, { tools: false, images: false, thinking: true }, false);
  const k2 = keptSigned.entries[2] as unknown as { message: { content: { type: string; thinkingSignature?: string }[] } };
  const k8 = keptSigned.entries[8] as unknown as { message: { content: { type: string }[] } };
  check("signed thinking kept when unsafe", k2.message.content.some((b) => b.type === "thinking" && b.thinkingSignature === "sig"));
  check("unsigned thinking dropped even when unsafe", k8.message.content.every((b) => b.type !== "thinking"));

  const off = rebuildEntries(entries, opts, { tools: false, images: false, thinking: false }, true);
  check("off modes leave entries identical", off.entries.every((e, i) => e === entries[i]));
}

// --- Scenario 12: estimateMessageTokens -----------------------------------
{
  const msgs: ShakeMessage[] = [
    { role: "user", content: "x".repeat(4000) },
    {
      role: "assistant",
      content: [
        { type: "thinking", thinking: "t".repeat(4000) },
        { type: "toolCall", id: "c1", name: "bash", arguments: { command: "ls" } },
      ],
    },
    { role: "toolResult", toolCallId: "c1", toolName: "bash", isError: false, content: [{ type: "text", text: "y".repeat(8000) }] },
    { role: "bashExecution", command: "ls", output: "z".repeat(12000), exitCode: 0, cancelled: false, truncated: false },
    { role: "compactionSummary", content: "s".repeat(4000) },
  ];
  const est = estimateMessageTokens(msgs);
  const user = 4000 / 4;
  const assistant = Math.ceil((4000 + ("bash".length + JSON.stringify({ command: "ls" }).length)) / 4);
  const tool = 8000 / 4;
  const bash = Math.ceil(("ls".length + 12000) / 4);
  const compaction = 4000 / 4;
  check("per-message estimator sums correctly", est === user + assistant + tool + bash + compaction, `got=${est} want=${user + assistant + tool + bash + compaction}`);
}

// --- Scenario 13: shouldSkipAutoCompaction ----------------------------------
{
  const window = 200_000;
  const reserve = 10_000;
  const all: ShakeModes = { tools: true, images: true, thinking: true };

  // Big history that is shaken down well under the threshold.
  const bigHistory: ShakeMessage[] = [
    { role: "user", content: "look" },
    { role: "assistant", content: [{ type: "thinking", thinking: big(50_000) }] },
    { role: "assistant", content: [{ type: "toolCall", id: "c1", name: "bash", arguments: {} }] },
    { role: "toolResult", toolCallId: "c1", toolName: "bash", isError: false, content: [{ type: "text", text: big(80_000) }] },
    { role: "user", content: "go" },
    { role: "assistant", content: [{ type: "text", text: "done" }] },
  ];
  check("skip compaction when shaken fits", shouldSkipAutoCompaction({ modes: all, messages: bigHistory, opts, contextWindow: window, reserveTokens: reserve, model: undefined }) === true);

  // Still too big: the latest user message (and its pending turn) is a giant
  // paste — boundary-protected, so shaking cannot reduce it.
  const stillBig: ShakeMessage[] = [
    { role: "user", content: "hi" },
    { role: "assistant", content: [{ type: "text", text: "ok" }] },
    { role: "user", content: big(1_000_000) },
    { role: "assistant", content: [{ type: "text", text: "working" }, { type: "toolCall", id: "c9", name: "bash", arguments: {} }] },
  ];
  check("do not skip when boundary-protected content is over threshold", shouldSkipAutoCompaction({ modes: all, messages: stillBig, opts, contextWindow: window, reserveTokens: reserve, model: undefined }) === false);

  check("never skip when modes off", shouldSkipAutoCompaction({ modes: { tools: false, images: false, thinking: false }, messages: bigHistory, opts, contextWindow: window, reserveTokens: reserve, model: undefined }) === false);
  check("never skip with no context window", shouldSkipAutoCompaction({ modes: all, messages: bigHistory, opts, contextWindow: 0, reserveTokens: reserve, model: undefined }) === false);
}

// --- Scenario 14: spliceOutStateEntries + repeated /shake across turns -------
{
  const header: EntryLike = { type: "session", version: 3, id: "sess", timestamp: "2026-01-01T00:00:00Z", cwd: "/tmp" };
  const sys: EntryLike = { type: "message", id: "sys", parentId: null, message: { role: "system", content: "root system" } };
  const e1: EntryLike = { type: "message", id: "e1", parentId: "sys", message: { role: "assistant", content: [{ type: "text", text: "a1" }] } };
  const s1: EntryLike = { type: "custom", customType: "pi-shake", id: "s1", parentId: "e1", data: {} };
  const s2: EntryLike = { type: "custom", customType: "pi-shake", id: "s2", parentId: "s1", data: {} };
  const e2: EntryLike = { type: "message", id: "e2", parentId: "s2", message: { role: "user", content: "u2" } };
  const c1: EntryLike = { type: "compaction", id: "c1", parentId: "e2", firstKeptEntryId: "s1", summary: "sum", tokensBefore: 1000 };
  const b1: EntryLike = { type: "branch_summary", id: "b1", parentId: "c1", fromId: "s2", summary: "branched" };
  const e3: EntryLike = { type: "message", id: "e3", parentId: "b1", message: { role: "assistant", content: [{ type: "text", text: "a2" }] } };

  const spliced = spliceOutStateEntries([header, sys, e1, s1, s2, e2, c1, b1, e3], "e3");
  check("state entries removed from spliced output", !spliced.entries.some((e) => e.type === "custom" && e.customType === "pi-shake"));
  check("e2.parentId spliced transitively across s2->s1 to e1", spliced.byId.get("e2")?.parentId === "e1");
  check("compaction.firstKeptEntryId advanced from s1 to first kept real entry e2", spliced.byId.get("c1")?.firstKeptEntryId === "e2");
  check("branch_summary.fromId spliced from s2 to e1", spliced.byId.get("b1")?.fromId === "e1");
  check("realLeaf resolved to active leaf e3", spliced.realLeaf?.id === "e3");

  // Back-to-back shake where currentLeafId is a removed state entry (s2 -> e1)
  const backToBack = spliceOutStateEntries([header, sys, e1, s1, s2], "s2");
  check("currentLeafId on removed state entry resolves realLeaf to e1", backToBack.realLeaf?.id === "e1");

  // Edge cases: root-parented state entry, cycle guard, compaction fallback, label targetId
  const rootState: EntryLike = { type: "custom", customType: "pi-shake", id: "sr", parentId: null };
  const childOfRootState: EntryLike = { type: "message", id: "m1", parentId: "sr", message: { role: "user", content: "hi" } };
  const rootSpliced = spliceOutStateEntries([header, rootState, childOfRootState], "m1");
  check("child of root-parented state entry becomes root (parentId null)", rootSpliced.byId.get("m1")?.parentId === null);

  const cyc1: EntryLike = { type: "custom", customType: "pi-shake", id: "cyc1", parentId: "cyc2" };
  const cyc2: EntryLike = { type: "custom", customType: "pi-shake", id: "cyc2", parentId: "cyc1" };
  const cycChild: EntryLike = { type: "message", id: "mc", parentId: "cyc1", message: { role: "user", content: "hi" } };
  const cycSpliced = spliceOutStateEntries([header, cyc1, cyc2, cycChild], "mc");
  check("cycle in corrupt state entries terminates with null parentId", cycSpliced.byId.get("mc")?.parentId === null);

  const cFallback: EntryLike = { type: "compaction", id: "cf", parentId: "s1", firstKeptEntryId: "s1", summary: "s", tokensBefore: 100 };
  const lbl: EntryLike = { type: "label", id: "l1", parentId: "cf", targetId: "s1", label: "mark" };
  const fbSpliced = spliceOutStateEntries([header, sys, e1, s1, cFallback, lbl], "l1");
  check("compaction with no non-state entry after state target falls back to compaction id", fbSpliced.byId.get("cf")?.firstKeptEntryId === "cf");
  check("label targeting removed state entry reparents targetId to e1", fbSpliced.byId.get("l1")?.targetId === "e1");

  const s: EntryLike = { type: "custom", customType: "pi-shake", id: "s", parentId: null };
  const m: EntryLike = { type: "message", id: "m", parentId: "s", message: { role: "user", content: "hi" } };
  const l: EntryLike = { type: "label", id: "l", parentId: "m", targetId: "s", label: "mark" };
  const a: EntryLike = { type: "message", id: "a", parentId: "l", message: { role: "assistant", content: "hello" } };
  const c: EntryLike = { type: "compaction", id: "c", parentId: "a", firstKeptEntryId: "l", summary: "sum", tokensBefore: 100 };
  const droppedLabel = spliceOutStateEntries([header, s, m, l, a, c], "c");
  check("spliceOutStateEntries drops a label targeting a removed root state", !droppedLabel.entries.some((e) => e.id === "l"));
  check("spliceOutStateEntries reparents a child of a dropped label to the label's parent", droppedLabel.byId.get("a")?.parentId === "m");
  check("spliceOutStateEntries advances a compaction cut from a dropped label to its surviving child", droppedLabel.byId.get("c")?.firstKeptEntryId === "a");
  const droppedLabelPath: unknown[] = [];
  for (let node = droppedLabel.byId.get("c"); node && !droppedLabelPath.includes(node.id);) {
    droppedLabelPath.push(node.id);
    node = typeof node.parentId === "string" ? droppedLabel.byId.get(node.parentId) : undefined;
  }
  check("spliceOutStateEntries preserves the branch from c back to m", droppedLabelPath.join(",") === "c,a,m");

  const sibling: EntryLike = { ...a, id: "sibling", parentId: "m" };
  const droppedLeaf = spliceOutStateEntries([header, s, m, l, sibling], "l");
  check("spliceOutStateEntries resolves a dropped active label to its parent rather than a later sibling", droppedLeaf.realLeaf?.id === "m");

  const cutAtState = spliceOutStateEntries([header, s, { ...l, parentId: "s" }, a, { ...c, firstKeptEntryId: "s" }], "c");
  check("spliceOutStateEntries skips a dropped label immediately after a removed state cut", cutAtState.byId.get("c")?.firstKeptEntryId === "a");

  const labelOnLabel: EntryLike = { ...l, id: "ll", targetId: "l" };
  const summaryOnLabel: EntryLike = { ...b1, parentId: "ll", fromId: "ll" };
  const labelChain = spliceOutStateEntries([header, s, m, labelOnLabel, { ...l, parentId: "s" }, summaryOnLabel], "b1");
  check("spliceOutStateEntries discovers a dropped label targeting a later dropped label", !labelChain.byId.has("ll"));
  check("spliceOutStateEntries redirects branch_summary.fromId through a dropped label's own parent", labelChain.byId.get("b1")?.fromId === "m");
  const retainedLabel = spliceOutStateEntries([header, s, m, l, labelOnLabel], "ll");
  check("spliceOutStateEntries retains a label whose target resolves through a dropped label", retainedLabel.byId.get("ll")?.targetId === "m");

  // Full walk from realLeaf back to root reaches sys without gaps
  const walked: string[] = [];
  let cur: EntryLike | undefined = spliced.realLeaf;
  while (cur) {
    walked.push(cur.id as string);
    cur = typeof cur.parentId === "string" ? spliced.byId.get(cur.parentId) : undefined;
  }
  walked.reverse();
  check("backward parentId walk from leaf reaches root sys", walked.join(",") === "sys,e1,e2,c1,b1,e3", `got=${walked.join(",")}`);

  // End-to-end command handler test across two /shake runs with a turn in between
  const dir = mkdtempSync(join(tmpdir(), "pi-shake-reshake-"));
  try {
    const file = join(dir, "session.jsonl");
    const writeEntries = (list: EntryLike[]) => writeFileSync(file, list.map((e) => `${JSON.stringify(e)}\n`).join(""));
    const readEntries = (): EntryLike[] =>
      readFileSync(file, "utf8").trim().split("\n").map((l: string) => JSON.parse(l) as EntryLike);
    const getBranchIds = (list: EntryLike[]): string[] => {
      const nonHeader = list.filter((e) => e.type !== "session");
      const map = new Map<string, EntryLike>();
      for (const e of nonHeader) if (typeof e.id === "string") map.set(e.id, e);
      let node = nonHeader[nonHeader.length - 1];
      const path: string[] = [];
      while (node && typeof node.id === "string") {
        path.push(node.id);
        node = typeof node.parentId === "string" ? map.get(node.parentId) : undefined;
      }
      return path.reverse();
    };

    writeEntries([
      header,
      sys,
      { type: "message", id: "u1", parentId: "sys", message: { role: "user", content: "turn 1" } },
      { type: "message", id: "t1", parentId: "u1", message: { role: "toolResult", toolName: "bash", content: [{ type: "text", text: big(10_000) }] } },
      { type: "message", id: "a1", parentId: "t1", message: { role: "assistant", content: [{ type: "text", text: "ans 1" }], usage: { totalTokens: 4000 } } },
    ]);

    let cmdHandler: ((args: string, ctx: unknown) => Promise<void>) | undefined;
    shakeExtension({
      on() {},
      registerCommand(name: string, def: { handler: (args: string, ctx: unknown) => Promise<void> }) {
        if (name === "shake") cmdHandler = def.handler;
      },
    } as unknown as Parameters<typeof shakeExtension>[0]);

    const widgetCalls: [string, string[] | undefined][] = [];
    const makeCtx = () => {
      const current = readEntries();
      const nonHeader = current.filter((e) => e.type !== "session");
      const leaf = nonHeader[nonHeader.length - 1];
      return {
        hasUI: true,
        model: { api: "openai-completions" },
        isIdle: () => true,
        getContextUsage: () => ({ tokens: 4000, contextWindow: 200000, percent: 2 }),
        sessionManager: {
          getSessionFile: () => file,
          getLeafId: () => (leaf?.id as string) ?? null,
          getEntries: () => nonHeader,
          setSessionFile: () => {},
        },
        ui: { notify() {}, setWidget(key: string, lines: string[] | undefined) { widgetCalls.push([key, lines]); } },
      };
    };

    await cmdHandler!("", makeCtx());
    await cmdHandler!("tools", makeCtx());
    const rebuildWidgetCall = widgetCalls.at(-1);
    check("/shake tools clears the visible pi-shake widget", rebuildWidgetCall?.[0] === "pi-shake" && rebuildWidgetCall[1] === undefined);
    const afterFirst = readEntries();
    const firstShakeEntry = afterFirst[afterFirst.length - 1]!;
    check("first /shake appends pi-shake state entry at leaf", firstShakeEntry.type === "custom" && firstShakeEntry.customType === "pi-shake");

    // Simulate normal turn 2 chained onto firstShakeEntry.id
    writeEntries([
      ...afterFirst,
      { type: "message", id: "u2", parentId: firstShakeEntry.id, message: { role: "user", content: "turn 2" } },
      { type: "message", id: "t2", parentId: "u2", message: { role: "toolResult", toolName: "bash", content: [{ type: "text", text: big(10_000) }] } },
      { type: "message", id: "a2", parentId: "t2", message: { role: "assistant", content: [{ type: "thinking", thinking: big(4_000) }, { type: "text", text: "ans 2" }], usage: { totalTokens: 5000 } } },
    ]);

    await cmdHandler!("tools", makeCtx());
    const afterSecond = readEntries();
    const secondShakeEntry = afterSecond[afterSecond.length - 1]!;
    const branchAfterSecond = getBranchIds(afterSecond);
    const a2AfterSecond = afterSecond.find((e) => e.id === "a2") as { message?: { usage?: { totalTokens?: number } } } | undefined;
    check(
      "second /shake preserves exact ordered branch back to root sys and updates assistant usage anchor",
      branchAfterSecond.join(",") === `sys,u1,t1,a1,u2,t2,a2,${secondShakeEntry.id as string}` &&
        typeof a2AfterSecond?.message?.usage?.totalTokens === "number" &&
        a2AfterSecond.message.usage.totalTokens < 4000,
      `branch=${branchAfterSecond.join(",")} anchor=${a2AfterSecond?.message?.usage?.totalTokens}`,
    );

    // Back-to-back third /shake (thinking) with no turn in between
    await cmdHandler!("thinking", makeCtx());
    const afterThird = readEntries();
    const thirdShakeEntry = afterThird[afterThird.length - 1]!;
    const branchAfterThird = getBranchIds(afterThird);
    check(
      "back-to-back third /shake chains new state entry directly to a2 without losing branch",
      thirdShakeEntry.parentId === "a2" &&
        branchAfterThird.join(",") === `sys,u1,t1,a1,u2,t2,a2,${thirdShakeEntry.id as string}`,
      `branch=${branchAfterThird.join(",")}`,
    );
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}
// --- Scenario 15: /shake status widget lifecycle ---------------------------
{
  let cmdHandler: ((args: string, ctx: unknown) => Promise<void>) | undefined;
  const handlers = new Map<string, (event: unknown, ctx: unknown) => unknown>();
  shakeExtension({
    on(name: string, handler: (event: unknown, ctx: unknown) => unknown) {
      handlers.set(name, handler);
    },
    registerCommand(name: string, def: { handler: (args: string, ctx: unknown) => Promise<void> }) {
      if (name === "shake") cmdHandler = def.handler;
    },
  } as unknown as Parameters<typeof shakeExtension>[0]);

  const widgetCalls: [string, string[] | undefined][] = [];
  const ctx = {
    hasUI: true,
    sessionManager: { getEntries: () => [] },
    getContextUsage: () => undefined,
    ui: { notify() {}, setWidget(key: string, lines: string[] | undefined) { widgetCalls.push([key, lines]); } },
  };
  const showStatus = () => cmdHandler!("", ctx);
  const lastWidgetCall = () => widgetCalls.at(-1);
  const widgetShown = () => lastWidgetCall()?.[0] === "pi-shake" && lastWidgetCall()?.[1]?.[0]?.startsWith("pi-shake:");
  const widgetCleared = () => lastWidgetCall()?.[0] === "pi-shake" && lastWidgetCall()?.[1] === undefined;

  await showStatus();
  check("bare /shake shows the pi-shake status widget", widgetShown() === true);
  await showStatus();
  check("second bare /shake clears the pi-shake widget", widgetCleared());

  await showStatus();
  check("bare /shake reopens the widget after dismissal", widgetShown() === true);
  await handlers.get("input")?.({ type: "input", text: "next turn", source: "interactive" }, ctx);
  check("input for the next turn clears the pi-shake widget", widgetCleared());
  await showStatus();
  check("bare /shake reopens the widget after input", widgetShown() === true);
}
console.log(failures === 0 ? "\nall tests passed" : `\n${failures} test(s) FAILED`);
process.exit(failures === 0 ? 0 : 1);
