// Lyrics under the bars, fitted to the drawn sheet: alphaTab spaces a bar by its notes and makes no room for the words under them, so words on beats close
// together run into each other. After a first drawing this reads where each beat landed and how wide each word is in alphaTab's lyric font, and per line of
// music gives its bars the widths their words need: the line keeps its width, a bar may grow to 3 times its width or shrink to 0.7 of it, and a word may reach
// into the room a neighbouring bar leaves free. Words that would still touch within a bar are joined into one phrase, put on the bar's beat nearest the middle of
// where those words stood, and the widths are found again. A line whose words still don't fit gives its last bars to the next line, as many as needed (a line
// holds at most as many bars as it had: the screen's "Bars", the PDF's own count). The caller then draws again with the model's layout
// (display.systemsLayoutMode = UseModelLayout), and fits again on that drawing until nothing changes (the fixed part of a bar is only estimated). Used by the
// practice screen and the PDFs.
(() => {
  const MAX = 3, MIN = 0.7, GAP = 8, EDGE = 16;     // px at scale 1: GAP the least room between two words, EDGE how far a word may reach past the line's ends
  const beatsOf = st => st.bars.flatMap(b => b.voices.flatMap(v => v.beats));

  function save(score) {
    return score.tracks[0].staves.map(st => beatsOf(st).map(b => b.lyrics ? [...b.lyrics] : null));
  }

  function reset(score, saved) {
    score.tracks[0].staves.forEach((st, i) => beatsOf(st).forEach((b, j) => { b.lyrics = saved[i] && saved[i][j] ? [...saved[i][j]] : null; }));
    for (const m of score.masterBars) m.displayScale = 1;
    for (const st of score.tracks[0].staves) for (const b of st.bars) b.displayScale = 1;
    score.tracks[0].systemsLayout = [];
  }

  // The widths of one line's bars. A bar is its fixed part (clef, time signature, padding: not stretched) and its content, given f times its present width;
  // a word's place along the line is then linear in the f's. Each two neighbouring words want their half widths and the gap between their centres, the first
  // and last word to reach no further than EDGE past the line's ends (wants the widths can't change, a word on the line's very first beat, are left out). Found by projecting onto each unmet want in turn and back onto the widths allowed (the line's content width, sum of c * f,
  // kept; each f within MIN and MAX); where the wants can't all be met, the widths that leave the least unmet.
  function widths(bars, words, gap, edge) {
    const n = bars.length, c = bars.map(b => b.c), C = c.reduce((s, x) => s + x, 0), cc = c.reduce((s, x) => s + x * x, 0);
    const fixedBefore = [];
    bars.reduce((s, b, i) => { fixedBefore[i] = s; return s + b.o; }, 0);
    const lineEnd = bars.reduce((s, b) => s + b.o, 0) + C;
    // a word's place = k + g . f
    const place = wd => { const g = new Array(n).fill(0); for (let j = 0; j < wd.bar; j++) g[j] = c[j]; g[wd.bar] += wd.u; return [fixedBefore[wd.bar] + bars[wd.bar].o, g]; };
    const wants = [];                                       // g . f >= h
    words.forEach((b, k) => {
      const [kb, gb] = place(b);
      if (k === 0) wants.push([gb, b.w / 2 - edge - kb]);
      if (k === words.length - 1) wants.push([gb.map(x => -x), kb + b.w / 2 - edge - lineEnd]);
      if (k) { const a = words[k - 1], [ka, ga] = place(a); wants.push([gb.map((x, j) => x - ga[j]), (a.w + b.w) / 2 + gap - (kb - ka)]); }
    });
    // the nearest widths that keep the line's content width and stay between MIN and MAX: f = clamp(y - l c), l found by halving
    const fair = y => {
      let lo = -1e4, hi = 1e4, out = y;
      for (let k = 0; k < 40; k++) {
        const l = (lo + hi) / 2; out = y.map((x, j) => Math.min(MAX, Math.max(MIN, x - l * c[j])));
        if (out.reduce((s, x, j) => s + x * c[j], 0) > C) lo = l; else hi = l;
      }
      return out;
    };
    for (let k = wants.length - 1; k >= 0; k--) if (wants[k][0].reduce((s, x) => s + x * x, 0) < 1) wants.splice(k, 1);
    const unmet = f => wants.reduce((m, [g, h]) => Math.max(m, h - g.reduce((s, x, j) => s + x * f[j], 0)), 0);
    let f = fair(bars.map(() => 1)), best = f, bestLeft = unmet(f);
    for (let round = 0; round < 150 && bestLeft > 0.01; round++) {
      for (const [g, h] of wants) {                         // onto each unmet want, then back to fair widths
        const v = h - g.reduce((s, x, j) => s + x * f[j], 0), gg = g.reduce((s, x) => s + x * x, 0);
        if (v > 0.01 && gg > 1e-9) f = fair(f.map((x, j) => x + g[j] * v / gg));
      }
      const left = unmet(f);
      if (left < bestLeft) { best = f; bestLeft = left; }
    }
    return {f: best, left: bestLeft};
  }

  // one line: widths found, close words joined within a bar, widths found again, until no more words join. Gives the widths, what is left unmet (px) and the
  // words of each bar (joined)
  function solve(line, gap, edge, width) {
    const bars = line.map(b => ({...b, groups: b.groups.map(g => ({...g})), joined: false}));
    let r = {f: bars.map(() => 1), left: 0};
    for (let round = 0; round < 8; round++) {
      const words = bars.flatMap((b, i) => b.groups.map(g => ({...g, bar: i})));
      if (!words.length) break;
      r = widths(bars, words, gap, edge);
      let joined = false;
      bars.forEach((b, i) => {
        const g = b.groups, f = r.f[i];
        for (let k = 1; k < g.length; k++) {
          const A = g[k - 1], B = g[k];
          if ((B.u - A.u) * f >= (A.w + B.w) / 2 + gap - 0.5) continue;
          const text = A.text + ' ' + B.text, mid = ((A.u * f - A.w / 2) + (B.u * f + B.w / 2)) / 2 / f;
          const near = b.spots.reduce((m, s) => Math.abs(s.u - mid) < Math.abs(m.u - mid) ? s : m, b.spots[0]);
          g.splice(k - 1, 2, {text, w: width(text), u: near.u});
          g.sort((x, y) => x.u - y.u);
          b.joined = joined = true;
          k = 0;
        }
      });
      if (!joined) break;
    }
    return {...r, bars};
  }

  function fit(score, lookup, settings) {
    if (!lookup || !lookup.staffSystems.length) return false;
    const staff = score.tracks[0].staves.find(st => (st.showStandardNotation || st.showTablature) && beatsOf(st).some(b => b.lyrics && b.lyrics.length));
    if (!staff) return false;
    const scale = settings.display.scale, gap = GAP * scale, edge = EDGE * scale;
    const ctx = document.createElement('canvas').getContext('2d');
    ctx.font = settings.display.resources.elementFonts.get(alphaTab.NotationElement.EffectLyrics).toCssString(scale);
    const width = t => ctx.measureText(t).width;
    const track = score.tracks[0];

    // every bar as drawn: its fixed part o (up to the first beat; a bar of one rest has it in the middle of the content, so the content starts as far before it as
    // it ends after it), its content c, its beats and words from where the content starts; and how many bars its line may hold
    const all = [];
    lookup.staffSystems.forEach(sys => sys.bars.forEach((mb, k) => {
      const bb = mb.bars.find(x => x.bar && x.bar.staff === staff), left = mb.realBounds.x;
      const beats = bb ? bb.beats.filter(x => x.beat.voice.index === 0) : [];
      const lone = beats.length === 1 && beats[0].beat.isRest;
      const o = !beats.length ? null : lone ? Math.max(0, 2 * (beats[0].onNotesX - left) - mb.realBounds.w) : Math.max(0, Math.min(...beats.map(x => x.realBounds.x)) - left);
      all.push({mb, o, beats, left, w: mb.realBounds.w, first: k === 0, cap: sys.bars.length});
    }));
    const median = xs => { const s = xs.filter(x => x !== null).sort((a, b) => a - b); return s.length ? s[s.length >> 1] : null; };
    const plain = median(all.filter(b => !b.first).map(b => b.o)), opening = median(all.filter(b => b.first).map(b => b.o));
    const clef = plain !== null && opening !== null ? Math.max(0, opening - plain) : 0;     // what a line's first bar has more (clef, key)
    for (const b of all) {
      if (b.o === null) b.o = plain !== null ? plain + (b.first ? clef : 0) : 12 * scale;
      b.o = Math.min(b.o, b.w * 0.6);
      b.c = Math.max(1, b.w - b.o);
      b.base = b.o - (b.first ? clef : 0);                    // its fixed part when not the first of a line
      b.spots = b.beats.map(x => ({beat: x.beat, u: Math.max(0, x.onNotesX - b.left - b.o)}));
      b.groups = b.spots.filter(s => s.beat.lyrics && s.beat.lyrics.length).map(s => { const text = s.beat.lyrics.join(' '); return {text, w: width(text), u: s.u}; });
    }
    const lineWidth = Math.max(...lookup.staffSystems.map(s => s.bars.reduce((n, mb) => n + mb.realBounds.w, 0)));

    // bars i .. i+n-1 as one line: the content shares the line's width as drawn now, each bar keeping its share
    const asLine = (i, n) => {
      const part = all.slice(i, i + n), o = part.map((b, k) => b.base + (k === 0 ? clef : 0));
      const k = Math.max(0.2, (lineWidth - o.reduce((s, x) => s + x, 0)) / part.reduce((s, b) => s + b.c, 0));
      return part.map((b, j) => ({...b, o: o[j], c: b.c * k, spots: b.spots.map(s => ({...s, u: s.u * k})), groups: b.groups.map(g => ({...g, u: g.u * k}))}));
    };
    const fits = line => {
      const words = line.flatMap(b => b.groups);
      if (words.reduce((s, g) => s + g.w, 0) + gap * (words.length - 1) > lineWidth + 2 * edge) return null;   // more words than the line is wide
      const r = solve(line, gap, edge, width);
      return r.left <= 1 ? r : null;
    };

    // lines: from each bar, as many bars as fit, no more than its line held
    const counts = [];
    let changed = false;
    for (let i = 0; i < all.length;) {
      const most = Math.min(all[i].cap, all.length - i);
      let n = most, r = null;
      for (; n > 1; n--) if ((r = fits(asLine(i, n)))) break;
      if (!r) { n = Math.max(1, n); r = solve(asLine(i, n), gap, edge, width); }
      counts.push(n);
      r.bars.forEach((b, j) => {
        const ds = b.c * r.f[j];
        b.mb.bars.forEach(x => { if (x.bar) x.bar.displayScale = ds; });
        score.masterBars[b.mb.index].displayScale = ds;
        if (b.joined || Math.abs(r.f[j] - 1) > 0.01) changed = true;
        if (!b.joined) return;
        for (const s of b.spots) s.beat.lyrics = null;
        for (const g of b.groups) { const s = b.spots.find(x => Math.abs(x.u - g.u) < 0.01); s.beat.lyrics = [s.beat.lyrics ? s.beat.lyrics[0] + ' ' + g.text : g.text]; }
      });
      i += n;
    }
    const before = lookup.staffSystems.map(s => s.bars.length);
    if (counts.join() !== before.join()) changed = true;
    track.systemsLayout = counts;
    track.defaultSystemsLayout = counts[counts.length - 1] || 4;
    return changed;
  }

  (typeof window !== 'undefined' ? window : globalThis).Words = {save, reset, fit};
})();
