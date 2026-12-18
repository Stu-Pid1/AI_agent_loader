// Auto-growing context window for Ollama chats, with GPU-memory warnings.
//
// Ollama silently cuts off the start of a conversation once it is longer than num_ctx.
// Before every request we estimate how many tokens the conversation needs and raise
// num_ctx (in steps, never shrinking within a chat) up to the model's own maximum.
// We also estimate how much GPU memory that context costs (KV cache bytes per token
// come from the model's metadata via api/ctxinfo) and warn before it outgrows the GPUs.
// After each reply, api/ps tells us what Ollama really allocated, which calibrates the
// estimate and shows whether part of the model spilled into system RAM.
//
// Usage:  const C = Ctx.create({ onWarn: (text, level) => ... });  page.append(C.meter);
//         const p = await C.plan({model, gpu, messages, tools, base, reply, state});
//         options.num_ctx = p.num_ctx;  ...send...;  await C.after(model, p, state);
// `state` is a per-chat object ({} for a new chat); C keeps its context size in it.
const Ctx = (() => {
  const STEP = 8192;
  const overhead = {};     // model -> bytes Ollama uses beyond weights + KV (calibrated from api/ps)
  const GB = b => (b / 2 ** 30).toFixed(1);
  const K = t => t >= 1024 ? (t / 1024).toFixed(t >= 10240 ? 0 : 1) + "k" : String(t);
  const RANK = {ok: 0, info: 0, warn: 1, danger: 2, over: 3};

  function estimateTokens(messages, tools) {
    let chars = 0, images = 0;
    for (const m of messages || []) {
      chars += String(m.content || "").length + 16;          // + chat-template tokens per message
      if (m.tool_calls) chars += JSON.stringify(m.tool_calls).length;
      images += (m.images || []).length;
    }
    if (tools) chars += JSON.stringify(tools).length;
    return Math.ceil(chars / 3) + images * 1600;              // ~3 chars/token: errs on the big side
  }
  const roundUp = t => Math.ceil(t / STEP) * STEP;
  const bytesFor = (info, ctx) => info.weights + (overhead[info.model] ?? (0.05 * info.weights + 5e8)) + info.kv_per_token * ctx;

  function create({onWarn = () => {}} = {}) {
    const meter = document.createElement("span");
    meter.className = "dim"; meter.style.whiteSpace = "nowrap";

    function show(p, spilledBytes) {
      if (!p) { meter.textContent = ""; meter.title = ""; return; }
      const color = {warn: "var(--amber, #e0a43a)", danger: "var(--red, #e05a5a)", over: "var(--red, #e05a5a)"}[p.level] || "";
      meter.style.color = color;
      meter.textContent = `ctx ~${K(p.prompt)} / ${K(p.num_ctx)}` + (p.max ? ` (max ${K(p.max)})` : "") +
        ` · VRAM ≈ ${GB(p.bytes)} / ${GB(p.budget)} GB` + (spilledBytes ? ` · ${GB(spilledBytes)} GB in RAM!` : "") +
        (p.level === "warn" || p.level === "danger" || p.level === "over" ? " ⚠" : "");
      meter.title = `Context window grows automatically as the chat gets longer (never past the model's max of ${p.max ? K(p.max) : "?"} tokens).\n` +
        `Conversation ≈ ${p.prompt} tokens + room for the reply → num_ctx ${p.num_ctx}.\n` +
        `GPU memory estimate: model ${GB(p.info.weights)} GB + context ${GB(p.info.kv_per_token * p.num_ctx)} GB (KV cache ${p.info.kv_type}) ` +
        `of ${GB(p.budget)} GB free for Ollama on ${p.info.gpus.join(" + ")}.`;
    }

    function escalate(state, level, text) {
      if (RANK[level] > (state.warned ?? 0)) { state.warned = RANK[level]; onWarn(text, level); }
    }

    async function plan({model, gpu = "auto", messages, tools, base, reply = 8192, auto = true, state = {}}) {
      let r = null;
      try { r = await fetch(`api/ctxinfo?model=${encodeURIComponent(model)}&gpu=${encodeURIComponent(gpu)}`); } catch {}
      if (!r?.ok) { show(null); return {num_ctx: Math.max(base || 8192, state.ctx || 0), level: "ok"}; }
      const info = await r.json();
      const max = info.max_ctx || 0, budget = info.vram_budget;
      const start = Math.max(base || info.default_ctx, state.ctx || 0);
      // room for the reply: up to 4k (a longer reply still works, Ollama shifts the window)
      const prompt = estimateTokens(messages, tools), need = prompt + Math.min(reply, 4096) + 512;
      const first = !state.ctx;
      let ctx = start;
      if (auto && need > ctx) {   // grow by at least 1.5x so the model isn't reloaded every message
        let want = roundUp(Math.max(need, ctx * 1.5));
        if (bytesFor(info, want) > budget && bytesFor(info, roundUp(need)) <= budget) want = roundUp(need);
        ctx = want;
      }
      if (max) ctx = Math.min(ctx, max);
      const bytes = bytesFor(info, ctx);
      const level = (max && need > max) ? "over" : bytes > budget ? "danger" : bytes > 0.85 * budget ? "warn" : "ok";
      const p = {num_ctx: ctx, prompt, need, reply, max, bytes, budget, level, info, grew: ctx > start ? start : 0};
      state.ctx = ctx;
      show(p);
      if (p.grew && !first) onWarn(`Context window grown ${K(p.grew)} → ${K(ctx)} tokens (conversation ≈ ${K(prompt)}). Ollama reloads the model for this, so this reply starts a few seconds later.`, "info");
      if (level === "over") escalate(state, level, `⛔ This conversation (≈ ${K(prompt)} tokens + reply) is longer than ${model}'s maximum context of ${K(max)} tokens. Ollama will drop the oldest messages. Start a new chat (paste a summary in) to keep everything.`);
      else if (level === "danger") escalate(state, level, `⛔ A ${K(ctx)}-token context needs about ${GB(bytes)} GB but only ≈ ${GB(budget)} GB of GPU memory is free for Ollama (model ${GB(info.weights)} GB + context ${GB(info.kv_per_token * ctx)} GB). Part of the model will run from system RAM, which is much slower. Options: start a new chat, unload other GPU programs, use a smaller model, or set OLLAMA_KV_CACHE_TYPE=q8_0 with OLLAMA_FLASH_ATTENTION=1 on the Ollama service (halves context memory).`);
      else if (level === "warn") escalate(state, level, `⚠ The context is getting big for your GPUs: ≈ ${GB(bytes)} of ${GB(budget)} GB (model ${GB(info.weights)} GB + ${K(ctx)}-token context ${GB(info.kv_per_token * ctx)} GB). A bit more and it will spill into system RAM and slow down a lot.`);
      return p;
    }

    // After a reply: read what Ollama actually allocated; calibrate and check for RAM spill.
    async function after(model, p, state = {}) {
      if (!p?.info) return;
      try {
        const ps = await (await fetch("api/ps")).json();
        const m = (ps.models || []).find(x => x.name === model || x.model === model);
        if (!m) return;
        const loadedCtx = m.context_length || p.num_ctx;
        overhead[model] = Math.max(0, m.size - p.info.weights - p.info.kv_per_token * loadedCtx);
        p.bytes = bytesFor(p.info, p.num_ctx);
        const spilled = m.size_vram < m.size * 0.97 ? m.size - m.size_vram : 0;
        if (spilled) { p.level = "danger"; escalate(state, "danger", `⛔ Ollama put ${GB(spilled)} GB of ${model} (of ${GB(m.size)} GB with its ${K(loadedCtx)}-token context) in system RAM because it didn't fit on the GPUs, so replies are much slower now. Start a new chat for a smaller context, unload other models, or set OLLAMA_KV_CACHE_TYPE=q8_0 + OLLAMA_FLASH_ATTENTION=1 on the Ollama service.`); }
        show(p, spilled);
      } catch {}
    }

    return {meter, plan, after, reset: () => show(null), estimateTokens};
  }
  return {create, estimateTokens};
})();
