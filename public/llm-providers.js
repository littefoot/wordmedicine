/**
 * public/llm-providers.js
 * =======================
 * Unified Browser-Side AI Provider Layer for World Medicine Atlas.
 *
 * Supports three 100% client-direct modes (zero backend relay):
 * 1. Ungated 1-Click Hugging Face WebGPU Models (`@mlc-ai/web-llm`):
 *    - Qwen 2.5 0.5B Compact (~400 MB) — Apache 2.0, zero login, zero token.
 *    - Qwen 2.5 3B Balanced  (~2.0 GB) — Apache 2.0, zero login, zero token.
 * 2. MedGemma 2 E4B (~4.69 GB) via Cloudflare R2 (`@litert-lm/core` WebGPU):
 *    - $0 egress self-hosted mirror with mandatory HAI-DEF Terms acceptance
 *      and accompanying `/assets/HAI-DEF-NOTICE.txt`.
 * 3. Bring-Your-Own-Key (BYOK) Cloud Providers (stored only in localStorage):
 *    - Google Gemini, Anthropic Claude, OpenAI (ChatGPT), DeepSeek.
 */

// Live Cloudflare R2 public URLs ($0 egress, CORS enabled for worldmedicine.web.app)
export const DEFAULT_R2_GEMMA3_1B_URL =
  "https://pub-28c725c7784f4dea961b882a1bb63968.r2.dev/gemma3-1b-it.task";
export const DEFAULT_R2_MEDGEMMA_URL =
  "https://pub-28c725c7784f4dea961b882a1bb63968.r2.dev/medgemma-2-e4b-it.litertlm";

export const LOCAL_BROWSER_MODELS = {
  "qwen25-05b": {
    id: "qwen25-05b",
    runtime: "webllm",
    // Desktop WebGPU uses MLC q4f32_1; mobile phones & non-WebGPU browsers auto-route to ONNX WASM SIMD Worker
    mlcModelId: "Qwen2.5-0.5B-Instruct-q4f32_1-MLC",
    onnxModelId: "onnx-community/Qwen2.5-0.5B-Instruct",
    label: "Qwen 2.5 0.5B Compact (Mobile WASM / Desktop WebGPU)",
    sizeLabel: "~400 MB",
    repoUrl: "https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct",
    gated: false,
  },
  "qwen25-3b": {
    id: "qwen25-3b",
    runtime: "webllm",
    mlcModelId: "Qwen2.5-3B-Instruct-q4f16_1-MLC",
    label: "Qwen 2.5 3B Balanced (WebGPU)",
    sizeLabel: "~2.0 GB",
    repoUrl: "https://huggingface.co/mlc-ai/Qwen2.5-3B-Instruct-q4f16_1-MLC",
    gated: false,
  },
  "gemma3-1b-r2": {
    id: "gemma3-1b-r2",
    runtime: "litert-r2",
    r2Key: "r2_gemma3_1b_url",
    defaultUrl: DEFAULT_R2_GEMMA3_1B_URL,
    label: "Gemma 3 1B Compact (Cloudflare R2 WebGPU)",
    sizeLabel: "~529 MB",
    repoUrl: "https://huggingface.co/litert-community/Gemma3-1B-IT",
    gated: true,
  },
  "medgemma-2-e4b": {
    id: "medgemma-2-e4b",
    runtime: "litert-r2",
    r2Key: "r2_medgemma_url",
    defaultUrl: DEFAULT_R2_MEDGEMMA_URL,
    label: "MedGemma 2 E4B (Cloudflare R2 WebGPU)",
    sizeLabel: "~4.69 GB",
    repoUrl: "https://huggingface.co/litert-community/medgemma-2-e4b-it-litert-lm",
    gated: true,
  },
};

export const KEY_STORAGE_PREFIX = "wma_api_key_";

export function getSavedKey(provider) {
  return localStorage.getItem(KEY_STORAGE_PREFIX + provider) || "";
}

export function saveKey(provider, value) {
  const clean = (value || "").trim();
  if (clean) {
    localStorage.setItem(KEY_STORAGE_PREFIX + provider, clean);
  } else {
    localStorage.removeItem(KEY_STORAGE_PREFIX + provider);
  }
}

export function clearAllKeys() {
  for (const p of ["gemini", "claude", "openai", "deepseek", "r2_gemma3_1b_url", "r2_medgemma_url"]) {
    localStorage.removeItem(KEY_STORAGE_PREFIX + p);
  }
}

/**
 * Detects mobile/tablet browsers where WebGPU compute shaders (Adreno/Xclipse/iOS)
 * are unreliable for LLM prefill and CPU WebAssembly SIMD in a Web Worker is much safer.
 */
export function isMobileDevice() {
  if (typeof navigator === "undefined") return false;
  const ua = navigator.userAgent || "";
  return /Android|iPhone|iPad|iPod|Mobile/i.test(ua);
}

export async function checkWebGpuSupport() {
  if (!navigator.gpu) return { supported: false, reason: "WebGPU not exposed by this browser" };
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return { supported: false, reason: "No compatible WebGPU adapter found" };
    return { supported: true, reason: "WebGPU Ready" };
  } catch (err) {
    return { supported: false, reason: err.message };
  }
}

/**
 * Detects and cleanly truncates repetitive degenerate loops sometimes produced
 * by 4-bit 1B edge models (e.g. repeating the same sentence 3+ times).
 */
function stripRepetitionLoop(text) {
  const trimmed = (text || "").trim();
  // Match any 25+ char substring repeated immediately 2 or more times in a row
  const loopMatch = trimmed.match(/(.{25,220}?)(?:\s*\1){2,}/s);
  if (loopMatch && typeof loopMatch.index === "number") {
    return trimmed.slice(0, loopMatch.index + loopMatch[1].length).trim();
  }
  return trimmed;
}

/**
 * Builds plain-English comparative prompts with recent in-RAM conversation
 * history so users can ask follow-up questions naturally.
 *
 * When `compactBudget` is true (e.g., Gemma 3 1B `ekv2048` with a strict
 * 2,048-token total KV cache for input + output combined), trims context to
 * top 4 passages (~420 chars each) and 2 recent turns so total input stays
 * under ~1,000 tokens, leaving ~1,000+ tokens for a complete formatted answer.
 */
function buildComparativePrompts(question, hits, history = [], { compactBudget = false } = {}) {
  const systemPrompt = compactBudget
    ? [
        "You are a clear comparative historian of world medicine.",
        "Using ONLY the excerpts below, answer in plain modern English with short ### headings and bullet points.",
        "Fix OCR typos (e.g., 'puflfballs' -> 'puffball mushrooms'), name each herb/remedy clearly, explain how it is prepared or applied,",
        "cite sources as [1], [2], and end with one sentence noting this is historical research, not medical advice.",
      ].join(" ")
    : [
        "You are an objective, crystal-clear comparative historian of world medicine.",
        "Follow these formatting and clarity rules strictly:",
        "1. PLAIN MODERN ENGLISH: Never list cryptic archaic terms, truncated names, or OCR typos unexplained (fix 'puflfballs' to 'puffball mushrooms', explain 'mouse-ear' as mouse-ear hawkweed, 'hound's-tongue' as Cynoglossum officinale, 'burnt black leather' as charred leather ash).",
        "2. EXPLAIN HOW TO PREPARE & USE: Whenever you mention an herb, mineral, or remedy, state briefly what it is AND how the text says to prepare/apply it (boiled as tea, crushed into a poultice, dusted dry, inhaled as steam).",
        "3. SEPARATE PRACTICAL VS. ARCHAIC FOLKLORE: Keep practical botanical, dietary, and surgical methods clearly separated from archaic/superstitious/animal folklore.",
        "4. CLEAN MARKDOWN STRUCTURE: Use short '###' headings and concise bullet points with bold lead-ins. Cite sources inline as [1], [2], etc.",
        "5. End with a single brief sentence noting that historical medical texts are for research and not a substitute for modern clinical care.",
      ].join("\n");

  const maxHistoryTurns = compactBudget ? 2 : 4;
  const maxHistoryChars = compactBudget ? 320 : 900;
  const recent = history.slice(-maxHistoryTurns);
  const historyBlock = recent.length
    ? "=== RECENT CONVERSATION ===\n" +
      recent
        .map((m) => `${m.role === "user" ? "User" : "Assistant"}: ${m.content.slice(0, maxHistoryChars)}`)
        .join("\n") +
      "\n\n"
    : "";

  const maxHits = compactBudget ? 4 : hits.length;
  const maxSnippetChars = compactBudget ? 420 : 1200;
  const chosenHits = hits.slice(0, maxHits);

  const contextBlocks = chosenHits.map((h, idx) => {
    const snippet = h.text.length > maxSnippetChars ? h.text.slice(0, maxSnippetChars) + "..." : h.text;
    return `[${idx + 1}] ${h.work_title} (${h.tradition}, ${h.era}) — ${h.heading}\n${snippet}`;
  });

  const sourcesSection = contextBlocks.length
    ? "=== PRIMARY SOURCE EXCERPTS ===\n" + contextBlocks.join("\n\n---\n\n")
    : "=== PRIMARY SOURCE EXCERPTS ===\n(No new passages matched; answer using the recent conversation context.)";

  const userPrompt = `${historyBlock}${sourcesSection}\n\n=== CURRENT QUESTION ===\n${question}`;
  return { systemPrompt, userPrompt };
}

/**
 * Manages both:
 * - Ungated Hugging Face `@mlc-ai/web-llm` models (1-click, zero login)
 * - Self-hosted Cloudflare R2 MedGemma 2 E4B via `@litert-lm/core`
 */
export class LocalWebGpuManager {
  constructor() {
    this.loadedModelId = null;
    this.runtime = null; // "webllm" | "wasm-worker" | "mediapipe-task" | "litert-r2"
    this.engine = null;
    this.wasmWorker = null;
    this._reqCounter = 0;
  }

  /** Helper to send a promise-tracked request to the dedicated WASM Web Worker. */
  _callWasmWorker(type, payload, { onProgress, onToken } = {}) {
    return new Promise((resolve, reject) => {
      if (!this.wasmWorker) {
        this.wasmWorker = new Worker("/wasm-llm-worker.js", { type: "module" });
      }
      const id = ++this._reqCounter;
      const handleMessage = (event) => {
        const msg = event.data || {};
        if (msg.id !== id) return;
        if (msg.type === "progress") {
          onProgress?.(msg.pct, msg.text);
        } else if (msg.type === "token") {
          onToken?.(msg.text);
        } else if (msg.type === "loaded" || msg.type === "done") {
          this.wasmWorker.removeEventListener("message", handleMessage);
          this.wasmWorker.removeEventListener("error", handleError);
          resolve(msg);
        } else if (msg.type === "error") {
          this.wasmWorker.removeEventListener("message", handleMessage);
          this.wasmWorker.removeEventListener("error", handleError);
          reject(new Error(msg.message || "Mobile WASM Worker error"));
        }
      };
      const handleError = (err) => {
        this.wasmWorker?.removeEventListener("message", handleMessage);
        this.wasmWorker?.removeEventListener("error", handleError);
        reject(new Error(err?.message || "Mobile WASM Worker crashed"));
      };
      this.wasmWorker.addEventListener("message", handleMessage);
      this.wasmWorker.addEventListener("error", handleError);
      this.wasmWorker.postMessage({ type, id, payload });
    });
  }

  async loadModel(modelId, onProgress, { haiDefAccepted = false } = {}) {
    const spec = LOCAL_BROWSER_MODELS[modelId];
    if (!spec) throw new Error(`Unknown local model: ${modelId}`);

    const gpu = await checkWebGpuSupport();
    const useMobileWasm = Boolean(spec.onnxModelId) && (isMobileDevice() || !gpu.supported);

    // --- Path A0: Mobile-Safe CPU WebAssembly SIMD Worker (Android, iOS, & non-WebGPU browsers) ---
    if (useMobileWasm) {
      await this._callWasmWorker("load", { modelId: spec.onnxModelId }, { onProgress });
      this.loadedModelId = modelId;
      this.runtime = "wasm-worker";
      this.engine = this.wasmWorker;
      return `${spec.label.split("(")[0].trim()} (Mobile WASM)`;
    }

    if (!gpu.supported) {
      throw new Error(`WebGPU required for ${spec.label} (${gpu.reason}). Try Qwen 2.5 0.5B which works on CPU WebAssembly.`);
    }

    // --- Path A: Desktop Ungated 1-click Hugging Face via @mlc-ai/web-llm ---
    if (spec.runtime === "webllm") {
      onProgress?.(4, `Loading @mlc-ai/web-llm runtime for ${spec.label}...`);
      const webllm = await import("https://esm.run/@mlc-ai/web-llm");
      this.engine = await webllm.CreateMLCEngine(spec.mlcModelId, {
        initProgressCallback: (report) => {
          const pct = Math.max(5, Math.min(99, Math.round((report.progress || 0) * 100)));
          onProgress?.(pct, report.text || `Loading ${spec.label}...`);
        },
      });
      this.loadedModelId = modelId;
      this.runtime = "webllm";
      onProgress?.(100, `${spec.label} ready locally on WebGPU (cached in browser)`);
      return spec.label;
    }

    // --- Path B: Gemma 3 1B / MedGemma 2 E4B from Cloudflare R2 ($0 egress) + Terms Gate ---
    if (spec.runtime === "litert-r2") {
      if (!haiDefAccepted) {
        throw new Error(`Please accept the Gemma / HAI-DEF Terms checkbox before downloading ${spec.label}.`);
      }
      const r2Url = getSavedKey(spec.r2Key) || spec.defaultUrl;
      if (!r2Url) {
        throw new Error(
          `No Cloudflare R2 URL configured for ${spec.label} yet. Paste your public R2 URL below (or use Qwen 2.5 1-click from Hugging Face above).`
        );
      }

      onProgress?.(2, `Checking browser cache for ${spec.label}...`);
      const cache = await caches.open("world-medicine-atlas-models-v1");
      let cachedResp = await cache.match(r2Url);

      if (!cachedResp) {
        onProgress?.(5, `Downloading ${spec.label} (${spec.sizeLabel}) from Cloudflare R2...`);
        const resp = await fetch(r2Url);
        if (!resp.ok) {
          throw new Error(`Cloudflare R2 download failed (HTTP ${resp.status}). Verify CORS and public bucket URL.`);
        }

        const totalBytes = Number(resp.headers.get("content-length") || 0);
        const reader = resp.body.getReader();
        const chunks = [];
        let received = 0;

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          chunks.push(value);
          received += value.byteLength;
          if (totalBytes > 0) {
            const pct = Math.min(92, Math.round((received / totalBytes) * 90) + 5);
            const mb = (received / (1024 * 1024)).toFixed(0);
            const totMb = (totalBytes / (1024 * 1024)).toFixed(0);
            onProgress?.(pct, `Downloading from Cloudflare R2: ${mb} / ${totMb} MB`);
          }
        }

        const blob = new Blob(chunks, { type: "application/octet-stream" });
        await cache.put(r2Url, new Response(blob));
        cachedResp = await cache.match(r2Url);
      }

      const modelBlob = await cachedResp.blob();
      const objectUrl = URL.createObjectURL(modelBlob);

      // Route MediaPipe `.task` bundles to @mediapipe/tasks-genai and `.litertlm` bundles to @litert-lm/core
      if (r2Url.toLowerCase().endsWith(".task")) {
        onProgress?.(95, "Initializing MediaPipe WebGPU runtime...");
        try {
          const genai = await import("https://esm.run/@mediapipe/tasks-genai");
          const fileset = await genai.FilesetResolver.forGenAiTasks(
            "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-genai/wasm"
          );
          this.engine = await genai.LlmInference.createFromOptions(fileset, {
            baseOptions: { modelAssetPath: objectUrl },
            maxTokens: 2048,
            topK: 40,
            temperature: 0.8,
          });
          this.loadedModelId = modelId;
          this.runtime = "mediapipe-task";
        } catch (mpErr) {
          const msg = String(mpErr?.message || mpErr);
          if (msg.includes("ModifyGraphWithDelegate") || msg.includes("LiteRTResourceCalculator") || msg.includes("WebGPU")) {
            throw new Error(
              "Mobile Chrome's WebGPU driver rejected this MediaPipe Gemma delegate (not a RAM limit — desktop Chrome/Edge works). On mobile, try 'Qwen 2.5 0.5B' (Hugging Face), Instant Search, or a Cloud API key."
            );
          }
          throw mpErr;
        }
      } else {
        onProgress?.(95, "Initializing LiteRT-LM WebGPU runtime...");
        const litert = await import("https://esm.sh/@litert-lm/core");
        this.engine = await litert.Engine.create({
          model: objectUrl,
          mainExecutorSettings: { maxNumTokens: 4096 },
        });
        this.loadedModelId = modelId;
        this.runtime = "litert-r2";
      }
      onProgress?.(100, `${spec.label} ready locally on WebGPU`);
      return spec.label;
    }

    throw new Error(`Unsupported runtime: ${spec.runtime}`);
  }

  async synthesize(question, hits, history = [], onToken = null) {
    if (!this.engine) {
      throw new Error("Local WebGPU model is not loaded yet. Open Models & Keys to load one first.");
    }
    const isCompact = this.loadedModelId === "qwen25-05b" || this.runtime === "mediapipe-task";
    const { systemPrompt, userPrompt } = buildComparativePrompts(question, hits, history, {
      compactBudget: isCompact,
    });
    const t0 = performance.now();

    try {
      // --- Mobile-Safe CPU WebAssembly SIMD Worker (never freezes UI or hits Adreno WebGPU hangs) ---
      if (this.runtime === "wasm-worker") {
        // Keep prompt compact on mobile CPU so prefill finishes in ~2-4 seconds before live token streaming
        const mobilePrompt = buildComparativePrompts(question, hits.slice(0, 3), history.slice(-2), {
          compactBudget: true,
        });
        const res = await this._callWasmWorker(
          "generate",
          {
            systemPrompt: mobilePrompt.systemPrompt,
            userPrompt: mobilePrompt.userPrompt,
            maxNewTokens: 320,
          },
          { onToken }
        );
        return {
          answer: stripRepetitionLoop(res.text || ""),
          modelLabel: "Qwen 2.5 0.5B (Local Mobile WASM)",
          elapsedS: Number(((performance.now() - t0) / 1000).toFixed(2)),
        };
      }

      if (this.runtime === "webllm") {
        // Stream tokens live with a 35s first-token watchdog so mobile GPU driver hangs never spin forever
        const streamPromise = this.engine.chat.completions.create({
          messages: [
            { role: "system", content: systemPrompt },
            { role: "user", content: userPrompt },
          ],
          temperature: 0.4,
          max_tokens: isCompact ? 450 : 900,
          stream: true,
        });

        const firstTokenTimeout = new Promise((_, reject) =>
          setTimeout(
            () =>
              reject(
                new Error(
                  "Local WebGPU timed out after 35s without generating a token (common on mobile Chrome Adreno WebGPU drivers). Try Instant Search or a free Gemini API key on mobile, or run local WebGPU on desktop Chrome/Edge."
                )
              ),
            35000
          )
        );

        const chunks = await Promise.race([streamPromise, firstTokenTimeout]);
        let text = "";
        let gotFirst = false;
        const iter = chunks[Symbol.asyncIterator]();

        while (true) {
          const nextStep = gotFirst
            ? await iter.next()
            : await Promise.race([iter.next(), firstTokenTimeout]);
          if (nextStep.done) break;
          const delta = nextStep.value?.choices?.[0]?.delta?.content || "";
          if (delta) {
            gotFirst = true;
            text += delta;
            onToken?.(text);
          }
        }
        return {
          answer: stripRepetitionLoop(text),
          modelLabel: LOCAL_BROWSER_MODELS[this.loadedModelId]?.label || "WebLLM WebGPU",
          elapsedS: Number(((performance.now() - t0) / 1000).toFixed(2)),
        };
      }

      if (this.runtime === "mediapipe-task") {
        // Gemma 3 1B ekv2048 has a 2,048-token total KV cache (input + output).
        const gemmaPrompt =
          `<start_of_turn>user\n${systemPrompt} Keep the answer concise (4 to 6 bullet points total, never repeat a sentence).\n\n${userPrompt}<end_of_turn>\n<start_of_turn>model\n`;
        const rawText = await this.engine.generateResponse(gemmaPrompt);
        return {
          answer: stripRepetitionLoop(rawText || ""),
          modelLabel: LOCAL_BROWSER_MODELS[this.loadedModelId]?.label || "Gemma 3 1B WebGPU",
          elapsedS: Number(((performance.now() - t0) / 1000).toFixed(2)),
        };
      }

      const conv = await this.engine.createConversation({
        preface: { messages: [{ role: "system", content: systemPrompt }] },
      });
      let out = "";
      const stream = await conv.sendMessage(userPrompt);
      for await (const chunk of stream) {
        out += typeof chunk === "string" ? chunk : chunk?.text || "";
        if (out) onToken?.(out);
      }
      return {
        answer: stripRepetitionLoop(out),
        modelLabel: LOCAL_BROWSER_MODELS[this.loadedModelId]?.label || "MedGemma 2 WebGPU",
        elapsedS: Number(((performance.now() - t0) / 1000).toFixed(2)),
      };
    } catch (err) {
      const msg = String(err?.message || err);
      // If mobile/desktop WebGPU recycled or disposed the GPU device, reset cleanly so next turn can reload
      if (msg.includes("disposed") || msg.includes("DeviceLost") || msg.includes("GPU")) {
        this.engine = null;
        this.loadedModelId = null;
        this.runtime = null;
        throw new Error(
          "Your browser reset the WebGPU memory buffer during generation. Send your question again to quickly reload from cache (now trimmed for lower mobile memory)."
        );
      }
      throw err;
    }
  }
}

export async function synthesizeWithCloud(provider, question, hits, history = []) {
  const apiKey = getSavedKey(provider);
  if (!apiKey) {
    throw new Error(`No API key saved for ${provider.toUpperCase()}. Add your key in Models & Keys.`);
  }
  const { systemPrompt, userPrompt } = buildComparativePrompts(question, hits, history);
  const t0 = performance.now();

  if (provider === "gemini") {
    const model = "gemini-2.5-flash";
    const url = `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent?key=${encodeURIComponent(apiKey)}`;
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        system_instruction: { parts: [{ text: systemPrompt }] },
        contents: [{ role: "user", parts: [{ text: userPrompt }] }],
      }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error?.message || `Gemini HTTP ${resp.status}`);
    const text = data.candidates?.[0]?.content?.parts?.map((p) => p.text).join("") || "";
    return { answer: text.trim(), modelLabel: `Gemini (${model})`, elapsedS: Number(((performance.now() - t0) / 1000).toFixed(2)) };
  }

  if (provider === "claude") {
    const model = "claude-sonnet-4-20250514";
    const resp = await fetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "x-api-key": apiKey,
        "anthropic-version": "2023-06-01",
        "anthropic-dangerous-direct-browser-access": "true",
      },
      body: JSON.stringify({
        model,
        max_tokens: 1600,
        system: systemPrompt,
        messages: [{ role: "user", content: userPrompt }],
      }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error?.message || `Claude HTTP ${resp.status}`);
    const text = data.content?.map((c) => c.text).join("") || "";
    return { answer: text.trim(), modelLabel: `Claude (${model})`, elapsedS: Number(((performance.now() - t0) / 1000).toFixed(2)) };
  }

  if (provider === "openai" || provider === "deepseek") {
    const isDeepSeek = provider === "deepseek";
    const endpoint = isDeepSeek
      ? "https://api.deepseek.com/chat/completions"
      : "https://api.openai.com/v1/chat/completions";
    const model = isDeepSeek ? "deepseek-chat" : "gpt-4o-mini";

    const resp = await fetch(endpoint, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify({
        model,
        messages: [
          { role: "system", content: systemPrompt },
          { role: "user", content: userPrompt },
        ],
      }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error?.message || `${provider} HTTP ${resp.status}`);
    const text = data.choices?.[0]?.message?.content || "";
    const label = isDeepSeek ? `DeepSeek (${model})` : `OpenAI (${model})`;
    return { answer: text.trim(), modelLabel: label, elapsedS: Number(((performance.now() - t0) / 1000).toFixed(2)) };
  }

  throw new Error(`Unsupported cloud provider: ${provider}`);
}
