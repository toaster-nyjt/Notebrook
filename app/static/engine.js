// Notebrook's sound: every track of a song as channels of one sound, so they can't drift apart, and the video following that sound's clock.
// At full speed in the song's own tuning the tracks play as they are; otherwise Signalsmith Stretch slows and retunes all of them together
// (each alone would change how a sound that is in two tracks adds up). The sound arrives a few seconds at a time and is dropped once played.
// Also here: repeating a stretch of the song, the click on every beat, and the count-in, all on the same clock.
const Engine = (() => {
  const SR = 44100, CHUNK = 6, AHEAD = 24;
  let info, C, CH, N, bus, master, gains, stretch, clickBus, base = '/api/', onEnd = () => {}, onFail = () => {};
  const chunks = new Map();                                   // chunk number -> Promise of one Float32Array per channel
  const chunk = k => {
    if (!chunks.has(k)) chunks.set(k, fetch(base + `pcm?start=${k * CHUNK * SR}&frames=${CHUNK * SR}`).then(r => r.arrayBuffer()).then(b => {
      const all = new Float32Array(b), n = all.length / CH;
      return Array.from({ length: CH }, (_, c) => all.subarray(c * n, (c + 1) * n));
    }));
    return chunks.get(k);
  };
  const forget = pos => { const k = Math.floor(pos / CHUNK); for (const j of chunks.keys()) if (j < k - 1 || j > k + AHEAD / CHUNK + 2) chunks.delete(j); };

  // the beats, for the click and the count-in: [seconds, quarters from bar 1]; bars: [start, number, beats, unit]
  let beats = [], bars = [];
  const beatLen = t => { let i = beats.findIndex(b => b[0] > t); if (i < 1) i = Math.max(1, i < 0 ? beats.length - 1 : 1); return beats.length > 1 ? beats[i][0] - beats[i - 1][0] : 0.5; };
  const downbeat = t => bars.some(b => Math.abs(b[0] - t) < 0.02);
  const blip = (when, high) => {
    const o = C.createOscillator(), g = C.createGain();
    o.frequency.value = high ? 1760 : 1175;
    g.gain.setValueAtTime(0, when); g.gain.linearRampToValueAtTime(high ? 0.5 : 0.32, when + 0.002); g.gain.exponentialRampToValueAtTime(0.0001, when + 0.06);
    o.connect(g).connect(clickBus); o.start(when); o.stop(when + 0.08);
    P.blips.push(o); o.onended = () => { P.blips = P.blips.filter(x => x !== o); };
  };

  const P = {
    on: false, at: 0, since: 0, rate: 1, semi: 0, gen: 0, sources: [], next: 0, fed: 0, base: 0, timer: null, fast: null,
    loop: null, click: false, clicked: -1, blips: [],
    pos(t = C.currentTime) { return this.on ? Math.min(info.seconds, this.at + Math.max(0, t - this.since) * this.rate) : this.at; },
    heard() { return this.pos(C.currentTime - (C.outputLatency || 0)); },
    plain() { return this.rate === 1 && !this.semi; },
    async start(lead = 0) {
      const gen = ++this.gen, at = this.at, k0 = Math.floor(at / CHUNK);
      await C.resume();
      if (this.plain()) {
        await chunk(k0);
        if (gen !== this.gen) return;
        this.since = C.currentTime + 0.05 + lead; this.next = k0; this.on = true;
        this.feedPlain(gen);
      } else {
        await stretch.dropBuffers();
        this.base = k0 * CHUNK; this.fed = k0;
        await this.feedStretch(gen, at + 2 * CHUNK);
        if (gen !== this.gen) return;
        this.since = C.currentTime + 0.1 + lead; this.on = true;
        stretch.schedule({ output: this.since, active: true, input: at - this.base, rate: this.rate, semitones: this.semi });
      }
      this.clicked = at - 0.001;
      this.timer = setInterval(() => this.tick(gen), 250);
      this.fast = setInterval(() => this.watch(gen), 10);
    },
    async feedPlain(gen) {
      while (gen === this.gen && this.next < N && this.next * CHUNK < this.pos() + AHEAD) {
        const k = this.next++, data = await chunk(k);
        if (gen !== this.gen) return;
        const b = C.createBuffer(CH, data[0].length, SR);
        data.forEach((d, c) => b.copyToChannel(d, c));
        const s = C.createBufferSource(), when = this.since + (k * CHUNK - this.at);
        s.buffer = b; s.connect(bus);
        if (when >= this.since) s.start(Math.max(when, C.currentTime), Math.max(0, C.currentTime - when)); else s.start(this.since, this.at - k * CHUNK);
        s.onended = () => { this.sources = this.sources.filter(x => x !== s); };
        this.sources.push(s);
      }
    },
    async feedStretch(gen, until) {
      while (gen === this.gen && this.fed < N && this.fed * CHUNK < until) {
        const data = await chunk(this.fed);
        if (gen !== this.gen) return;
        await stretch.addBuffers(data.map(d => d.slice()));   // copies: the node may take them over
        this.fed++;
      }
    },
    // every 10 ms: back to the start of the repeat just before its end is sent out, and the clicks of the next half second
    watch(gen) {
      if (gen !== this.gen) return;
      const pos = this.pos();
      if (this.loop && pos >= this.loop[1] - 0.06 && pos < this.loop[1] + 1) { this.change(() => { this.at = this.loop[0]; }); return; }
      if (this.click) {
        for (const [t] of beats) {
          if (t <= this.clicked) continue;
          if (t > pos + 0.5) break;
          const when = this.since + (t - this.at) / this.rate;
          if (when >= C.currentTime) blip(when, downbeat(t));
          this.clicked = t;
        }
      }
    },
    tick(gen) {
      if (gen !== this.gen) return;
      const pos = this.pos();
      if (pos >= info.seconds - 0.02) { this.halt(); this.at = 0; onEnd(); return; }
      if (this.plain()) this.feedPlain(gen);
      else { this.feedStretch(gen, pos + AHEAD); stretch.dropBuffers(Math.max(0, pos - this.base - CHUNK)); }
      forget(pos);
    },
    halt() {
      this.at = this.pos(); this.on = false; this.gen++;
      clearInterval(this.timer); clearInterval(this.fast);
      this.sources.forEach(s => { try { s.stop(); } catch (e) {} }); this.sources = [];
      this.blips.forEach(o => { try { o.stop(); } catch (e) {} }); this.blips = [];
      stretch.schedule({ output: C.currentTime, active: false });
    },
    change(f) { const on = this.on; if (on) this.halt(); f(); if (on) this.start(); },
  };

  return {
    P,
    get C() { return C; }, get master() { return master; }, get gains() { return gains; },
    async open(about, handlers, api) {
      info = about; base = api || base; onEnd = handlers.end || onEnd; onFail = handlers.fail || onFail;
      beats = about.points.map(p => [p[0]]); bars = about.bars;
      CH = info.tracks.length * 2; N = Math.ceil(info.seconds / CHUNK);
      C = new AudioContext({ sampleRate: SR, latencyHint: 'playback' });
      bus = C.createGain(); bus.channelCount = CH; bus.channelCountMode = 'explicit'; bus.channelInterpretation = 'discrete';
      const split = C.createChannelSplitter(CH); bus.connect(split);
      master = C.createGain(); master.connect(C.destination);
      clickBus = C.createGain(); clickBus.connect(C.destination);
      gains = info.tracks.map((t, k) => { const m = C.createChannelMerger(2), g = C.createGain(); split.connect(m, 2 * k, 0); split.connect(m, 2 * k + 1, 1); m.connect(g).connect(master); return g; });
      stretch = await SignalsmithStretch(C, { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [CH] });   // an input it doesn't use: with none, 1.3.2 crashes while idle and goes silent
      stretch.onprocessorerror = () => onFail('the audio engine stopped; reload the page');
      stretch.connect(bus);
    },
    // volume of each track, 0-1, in the order of info.tracks
    levels(v) { gains.forEach((g, k) => g.gain.setTargetAtTime(v[k], C.currentTime, 0.02)); },
    play(countIn) {
      if (P.on) return;
      if (P.at >= info.seconds - 0.05) P.at = 0;
      if (!countIn) { P.start(); return; }
      // one bar of clicks first, at the beat and speed where it starts
      C.resume();
      const bar = bars.filter(b => b[0] <= P.at + 0.02).pop() || bars[0], n = bar ? bar[2] : 4, beat = beatLen(P.at) / P.rate, t0 = C.currentTime + 0.1;
      for (let i = 0; i < n; i++) blip(t0 + i * beat, i === 0);
      P.start(0.1 + n * beat - 0.05);
    },
    pause() { if (P.on) P.halt(); },
    seek(t) { P.change(() => { P.at = Math.max(0, Math.min(info.seconds - 0.05, t)); }); },
    speed(r) { P.change(() => { P.rate = r; }); },
    shift(semi) { P.change(() => { P.semi = semi; }); },
    repeat(span) { P.loop = span; if (span && P.on && (P.pos() < span[0] - 0.05 || P.pos() > span[1])) this.seek(span[0]); },
    clicks(on) { P.click = on; P.clicked = P.pos() - 0.001; if (!on) { P.blips.forEach(o => { try { o.stop(); } catch (e) {} }); P.blips = []; } },
    // the video follows the sound: nudged a few percent faster or slower, jumped only when far off
    follow(v) {
      if (!v || v.readyState < 2) return;
      const t = P.heard(), err = t - v.currentTime;
      if (!P.on || C.currentTime < P.since) { if (!v.paused) v.pause(); if (Math.abs(err) > 0.04) v.currentTime = Math.max(0, t); return; }
      if (Math.abs(err) > 0.25) { v.currentTime = t + 0.03; v.playbackRate = P.rate; }
      else v.playbackRate = P.rate * (1 + Math.max(-0.08, Math.min(0.08, err * 0.8)));
      if (v.paused) v.play().catch(() => {});
    },
  };
})();
