/**
 * public/wasm-llm-worker.js
 * =========================
 * Dedicated Web Worker running 100% browser-side CPU WebAssembly (WASM SIMD)
 * inference via Transformers.js v3 (`@huggingface/transformers`) for mobile
 * phones (Android Chrome, iOS Safari) and devices without reliable WebGPU.
 *
 * Why a dedicated WASM Web Worker solves the mobile hang:
 * 1. Android Chrome's Adreno/Xclipse WebGPU drivers frequently stall or trigger
 *    GPU watchdog resets during WebLLM prompt prefill, leaving the UI stuck at
 *    "Generating answer locally...".
 * 2. Running `onnx-community/Qwen2.5-0.5B-Instruct` (`dtype: "q4"`, `device: "wasm"`)
 *    inside a background Web Worker completely bypasses unstable mobile GPU drivers,
 *    never blocks the UI thread, caches weights in the browser Cache API, and
 *    streams tokens live word-by-word via `TextStreamer`.
 */

import {
  AutoTokenizer,
  AutoModelForCausalLM,
  TextStreamer,
  env,
} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3";

// Always fetch ONNX weights from Hugging Face Hub and cache them in browser Cache Storage
env.allowLocalModels = false;
env.useBrowserCache = true;

let tokenizer = null;
let model = null;
let loadedModelId = null;

self.addEventListener("message", async (event) => {
  const { type, id, payload } = event.data || {};

  // --- 1. Load & cache the quantized ONNX model in WASM ---
  if (type === "load") {
    const modelId = payload?.modelId || "onnx-community/Qwen2.5-0.5B-Instruct";
    try {
      if (loadedModelId === modelId && tokenizer && model) {
        self.postMessage({ type: "loaded", id, modelId });
        return;
      }

      self.postMessage({
        type: "progress",
        id,
        pct: 4,
        text: `Initializing Mobile WASM runtime for ${modelId}...`,
      });

      const fileProgress = new Map();
      const progress_callback = (info) => {
        if (!info) return;
        if (info.status === "progress" && info.file) {
          fileProgress.set(info.file, {
            loaded: Number(info.loaded || 0),
            total: Number(info.total || 0),
          });
          let sumLoaded = 0;
          let sumTotal = 0;
          for (const entry of fileProgress.values()) {
            sumLoaded += entry.loaded;
            sumTotal += entry.total;
          }
          if (sumTotal > 0) {
            const pct = Math.max(5, Math.min(95, Math.round((sumLoaded / sumTotal) * 90) + 5));
            const mb = (sumLoaded / (1024 * 1024)).toFixed(0);
            const totMb = (sumTotal / (1024 * 1024)).toFixed(0);
            self.postMessage({
              type: "progress",
              id,
              pct,
              text: `Downloading Mobile WASM weights: ${mb} / ${totMb} MB`,
            });
          }
        } else if (info.status === "ready") {
          self.postMessage({
            type: "progress",
            id,
            pct: 97,
            text: "Compiling WebAssembly SIMD inference graph...",
          });
        }
      };

      tokenizer = await AutoTokenizer.from_pretrained(modelId, { progress_callback });
      model = await AutoModelForCausalLM.from_pretrained(modelId, {
        dtype: "q4",
        device: "wasm",
        progress_callback,
      });
      loadedModelId = modelId;

      self.postMessage({
        type: "progress",
        id,
        pct: 100,
        text: "Qwen 2.5 0.5B ready locally (Mobile WebAssembly SIMD)",
      });
      self.postMessage({ type: "loaded", id, modelId });
    } catch (err) {
      self.postMessage({
        type: "error",
        id,
        message: err?.message || String(err),
      });
    }
    return;
  }

  // --- 2. Stream a grounded RAG answer token-by-token ---
  if (type === "generate") {
    if (!tokenizer || !model) {
      self.postMessage({
        type: "error",
        id,
        message: "Mobile WASM model is not loaded yet.",
      });
      return;
    }

    try {
      const { systemPrompt, userPrompt, maxNewTokens = 320 } = payload || {};
      const messages = [
        { role: "system", content: systemPrompt },
        { role: "user", content: userPrompt },
      ];

      const inputs = tokenizer.apply_chat_template(messages, {
        add_generation_prompt: true,
        return_dict: true,
      });

      let accumulated = "";
      const streamer = new TextStreamer(tokenizer, {
        skip_prompt: true,
        skip_special_tokens: true,
        callback_function: (chunk) => {
          if (!chunk) return;
          accumulated += chunk;
          self.postMessage({ type: "token", id, text: accumulated });
        },
      });

      await model.generate({
        ...inputs,
        max_new_tokens: maxNewTokens,
        do_sample: true,
        temperature: 0.4,
        top_p: 0.9,
        repetition_penalty: 1.12,
        streamer,
      });

      self.postMessage({ type: "done", id, text: accumulated });
    } catch (err) {
      self.postMessage({
        type: "error",
        id,
        message: err?.message || String(err),
      });
    }
  }
});
