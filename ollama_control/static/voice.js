// Local voice for the Ollama pages: microphone -> Whisper (server) -> text, and
// reply text -> Piper (server) -> audio. Nothing is sent anywhere but this app.
//
//   const v = Voice.create({ onText: text => ..., onState: state => ... });
//   v.toggleMic()            start/stop listening (stops by itself after a pause)
//   v.speaker.feed(delta)    stream reply text in; whole sentences are spoken as they complete
//   v.speaker.flush()        speak whatever is left
//   v.speaker.stop()         stop talking now
//   await v.speaker.idle()   resolves when everything queued has been spoken
//   v.controls()             DOM element with mic button + voice settings
(function () {
  const H = { "X-Ollama-GUI": "1" };
  const LS = k => "voice." + k;
  const get = (k, d) => { const v = localStorage.getItem(LS(k)); return v === null ? d : JSON.parse(v); };
  const set = (k, v) => localStorage.setItem(LS(k), JSON.stringify(v));

  let status = null;
  async function loadStatus() {
    try { status = await (await fetch("api/voice/status")).json(); } catch { status = { stt: false, tts: false, voices: [] }; }
    return status;
  }

  // ---------- speaker ----------
  function makeSpeaker(settings) {
    let buf = "", queue = [], playing = false, gen = 0, audio = null, waiters = [];
    const done = () => { if (!playing && !queue.length) { waiters.splice(0).forEach(r => r()); } };

    function clean(t) {
      return t.replace(/```[\s\S]*?```/g, " ").replace(/`([^`]*)`/g, "$1")
              .replace(/!?\[([^\]]*)\]\([^)]*\)/g, "$1").replace(/[*_#>|~]/g, "").replace(/\s+/g, " ").trim();
    }
    function fetchAudio(text) {   // returns a promise of a playable thing
      if (status?.tts && status.voices?.length) {
        return fetch("api/voice/tts", { method: "POST", headers: { ...H, "Content-Type": "application/json" },
          body: JSON.stringify({ text, voice: settings.voice(), speed: settings.speed() }) })
          .then(r => r.ok ? r.blob() : null).then(b => b && { url: URL.createObjectURL(b) }).catch(() => null);
      }
      return Promise.resolve({ browser: text });   // fallback: browser speech synthesis
    }
    async function pump() {
      if (playing) return;
      playing = true;
      const my = gen;
      while (queue.length && my === gen) {
        const item = await queue.shift();
        if (!item || my !== gen) continue;
        await new Promise(res => {
          if (item.url) {
            audio = new Audio(item.url);
            audio.onended = audio.onerror = () => { URL.revokeObjectURL(item.url); res(); };
            audio.play().catch(res);
          } else {
            const u = new SpeechSynthesisUtterance(item.browser);
            u.rate = settings.speed(); u.onend = u.onerror = res;
            speechSynthesis.speak(u);
          }
        });
      }
      playing = false; audio = null;
      done();
    }
    function say(text) {
      text = clean(text);
      if (!text || !settings.enabled()) return;
      queue.push(fetchAudio(text));   // start synthesis now, play in order
      pump();
    }
    return {
      say,
      feed(delta) {
        if (!settings.enabled()) return;
        buf += delta;
        // speak complete sentences; keep code blocks together
        if ((buf.match(/```/g) || []).length % 2) return;
        const m = buf.match(/^([\s\S]*?[.!?:;\n])(\s+)(?=\S)/);
        if (m && m[1].trim().length > 1) {
          let cut = m[0].length;
          // gather a few sentences per request for natural flow, but start quickly
          const more = buf.slice(cut).match(/^([\s\S]{0,200}?[.!?\n])(\s+)/);
          if (queue.length && more) cut += more[0].length;
          say(buf.slice(0, cut)); buf = buf.slice(cut);
        }
      },
      flush() { if (buf.trim()) say(buf); buf = ""; },
      stop() {
        gen++; buf = ""; queue = [];
        if (audio) { audio.pause(); audio = null; }
        if (window.speechSynthesis) speechSynthesis.cancel();
        playing = false; done();
      },
      idle() { return (!playing && !queue.length) ? Promise.resolve() : new Promise(r => waiters.push(r)); },
      get busy() { return playing || queue.length > 0; },
    };
  }

  // ---------- microphone ----------
  function create({ onText, onState = () => {} }) {
    const settings = {
      enabled: () => get("speak", false),
      voice: () => get("voice", ""),
      speed: () => get("speed", 1.0),
      autoSend: () => get("autoSend", true),
      handsFree: () => get("handsFree", false),
    };
    const speaker = makeSpeaker(settings);
    let rec = null, stream = null, ctx = null, raf = 0, state = "idle";
    const setState = s => { state = s; onState(s); micBtn && paint(); };

    async function start({ quietTimeout = 0 } = {}) {
      if (state !== "idle") return;
      if (!status?.stt) { alert("Speech-to-text is not installed.\nRun: bash ollama_control/scripts/setup-voice.sh"); return; }
      speaker.stop();   // barge-in: stop talking when you start
      try { stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } }); }
      catch (e) { alert("Microphone not available: " + e.message); return; }
      const chunks = [];
      rec = new MediaRecorder(stream, MediaRecorder.isTypeSupported("audio/webm;codecs=opus") ? { mimeType: "audio/webm;codecs=opus" } : {});
      rec.ondataavailable = e => e.data.size && chunks.push(e.data);
      rec.onstop = async () => {
        cancelAnimationFrame(raf); ctx?.close(); stream.getTracks().forEach(t => t.stop());
        if (rec._cancel || !chunks.length) { setState("idle"); return; }
        setState("transcribing");
        try {
          const r = await fetch("api/voice/stt", { method: "POST", headers: H, body: new Blob(chunks, { type: rec.mimeType }) });
          const j = await r.json();
          setState("idle");
          if (!r.ok) throw new Error(j.detail || j.error || r.status);
          if (j.text) onText(j.text, settings.autoSend());
        } catch (e) { setState("idle"); alert("Transcription failed: " + e.message); }
      };
      rec.start(250);
      setState("listening");

      // stop automatically after ~1.2 s of quiet once you've started talking
      ctx = new AudioContext();
      const an = ctx.createAnalyser(); an.fftSize = 1024;
      ctx.createMediaStreamSource(stream).connect(an);
      const data = new Float32Array(an.fftSize);
      let spoke = false, quietSince = performance.now(), t0 = performance.now(), floor = 0.01;
      const tick = () => {
        an.getFloatTimeDomainData(data);
        const rms = Math.sqrt(data.reduce((s, x) => s + x * x, 0) / data.length);
        const now = performance.now();
        if (now - t0 < 300) floor = Math.max(floor, rms * 1.5);          // learn background level
        const loud = rms > Math.max(0.015, floor * 2);
        if (loud) { spoke = true; quietSince = now; }
        if (spoke && now - quietSince > 1200) return stop();
        if (!spoke && quietTimeout && now - t0 > quietTimeout) return cancel();
        if (now - t0 > 120000) return stop();
        raf = requestAnimationFrame(tick);
      };
      raf = requestAnimationFrame(tick);
    }
    function stop() { if (rec && rec.state === "recording") rec.stop(); }
    function cancel() { if (rec && rec.state === "recording") { rec._cancel = true; rec.stop(); } }

    // ---------- controls ----------
    let micBtn = null;
    function paint() {
      micBtn.textContent = state === "listening" ? "● Listening… (click to send)" : state === "transcribing" ? "… Transcribing" : "🎤 Talk";
      micBtn.style.background = state === "listening" ? "#a33" : "";
      micBtn.disabled = state === "transcribing";
    }
    function controls() {
      const el = (t, p = {}, ...k) => { const e = Object.assign(document.createElement(t), p); e.append(...k); return e; };
      micBtn = el("button", { title: "Talk (Ctrl+Space). Stops by itself when you pause.", onclick: () => state === "listening" ? stop() : start() });
      paint();
      const chk = (key, label, title, dflt) => {
        const i = el("input", { type: "checkbox", checked: get(key, dflt), onchange: () => set(key, i.checked) });
        i.style.width = "auto";
        return el("label", { title, style: "display:flex;gap:4px;align-items:center;font-size:12.5px;white-space:nowrap" }, i, label);
      };
      const voiceSel = el("select", { title: "Voice", style: "width:auto", onchange: () => set("voice", voiceSel.value) });
      const speed = el("input", { type: "number", min: 0.5, max: 2, step: 0.1, value: get("speed", 1.0), title: "Speaking speed", style: "width:64px;flex:none",
        onchange: () => set("speed", +speed.value || 1) });
      const box = el("span", { style: "display:inline-flex;gap:10px;align-items:center;flex-wrap:wrap" }, micBtn,
        chk("speak", "🔊 speak replies", "Read replies aloud", false),
        chk("autoSend", "auto-send", "Send what you said straight away (otherwise it goes into the box for editing)", true),
        chk("handsFree", "hands-free", "After a reply is spoken, listen again automatically (stops after 8 s of silence)", false),
        voiceSel, speed);
      loadStatus().then(s => {
        const vs = s.voices || [];
        voiceSel.replaceChildren(...(vs.length ? vs.map(v => el("option", { value: v, textContent: v })) : [el("option", { value: "", textContent: "browser voice" })]));
        if (vs.includes(settings.voice())) voiceSel.value = settings.voice(); else if (vs[0]) set("voice", vs[0]);
        micBtn.title = s.stt ? micBtn.title : "Speech-to-text not installed: run ollama_control/scripts/setup-voice.sh";
        if (!s.stt) micBtn.style.opacity = .5;
      });
      document.addEventListener("keydown", e => { if (e.ctrlKey && e.code === "Space") { e.preventDefault(); state === "listening" ? stop() : start(); } });
      return box;
    }

    // after a reply: in hands-free mode wait until it's been spoken, then listen again
    async function afterReply() {
      speaker.flush();
      if (!settings.handsFree()) return;
      await speaker.idle();
      await new Promise(r => setTimeout(r, 250));
      start({ quietTimeout: 8000 });
    }

    loadStatus();
    return { start, stop, cancel, toggleMic: () => state === "listening" ? stop() : start(), speaker, controls, afterReply, settings, get state() { return state; } };
  }

  window.Voice = { create, loadStatus };
})();
