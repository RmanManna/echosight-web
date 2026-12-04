// Speech, sound and vibration. One voice at a time: urgent alerts interrupt, everything else
// waits its turn (the iOS FeedbackPolicy idea). Haptic patterns from the glasses' vibration
// language are played as left/right stereo pulses (headphones give direction), and as phone
// vibration where the browser allows it (Android; iPhone browsers don't expose vibration).

export class Speech {
  constructor() {
    this.synth = window.speechSynthesis;
    this.speaking = false;
    this.current = null;
    this.last = '';
    this.language = 'english';
    this.rate = 1.0;
    this.voiceName = '';
    this.screenReaderMode = false;
    this.live = null; // aria-live element for screen-reader mode
    this.onSpeak = null;
    this.queue = [];
  }

  get canSpeak() { return !this.speaking && !this.queue.length; }

  /** Must run inside a tap on iOS before speech works. */
  unlock() {
    if (!this.synth) return;
    const u = new SpeechSynthesisUtterance(' ');
    u.volume = 0;
    this.synth.speak(u);
  }

  voice() {
    if (!this.synth) return null;
    const voices = this.synth.getVoices();
    if (this.voiceName) {
      const v = voices.find((x) => x.name === this.voiceName);
      if (v) return v;
    }
    const lang = this.language === 'spanish' ? 'es' : 'en';
    return voices.find((v) => v.lang?.startsWith(lang) && /enhanced|premium|natural/i.test(v.name))
      ?? voices.find((v) => v.lang?.startsWith(lang) && v.default)
      ?? voices.find((v) => v.lang?.startsWith(lang)) ?? null;
  }

  /**
   * level: 'urgent' interrupts; 'normal' waits behind whatever is playing; 'answer' replaces
   * ordinary chatter (answers to questions should come right away).
   */
  say(text, level = 'normal', { remember = true, onEnd } = {}) {
    if (!text) return;
    if (remember) this.last = text;
    this.onSpeak?.(text, level);
    if (this.screenReaderMode || !this.synth) {
      if (this.live) { this.live.textContent = ''; setTimeout(() => { this.live.textContent = text; }, 30); }
      setTimeout(() => onEnd?.(), Math.min(6000, 60 * text.length));
      return;
    }
    if (level === 'urgent' || level === 'answer') {
      this.queue = [];
      if (this.speaking) this.synth.cancel();
    } else if (this.speaking) {
      this.queue.push({ text, onEnd });
      return;
    }
    this.play(text, onEnd);
  }

  play(text, onEnd) {
    const u = new SpeechSynthesisUtterance(text);
    const v = this.voice();
    if (v) { u.voice = v; u.lang = v.lang; } else u.lang = this.language === 'spanish' ? 'es-US' : 'en-US';
    u.rate = this.rate;
    this.speaking = true;
    this.current = u;
    const done = () => {
      if (this.current !== u) return;
      this.current = null;
      this.speaking = false;
      onEnd?.();
      const next = this.queue.shift();
      if (next) this.play(next.text, next.onEnd);
    };
    u.onend = done;
    u.onerror = done;
    this.synth.speak(u);
    // Safari sometimes never fires onend; don't let that block alerts forever.
    setTimeout(() => { if (this.current === u && !this.synth.speaking) done(); }, 400 + 110 * text.length);
  }

  stop() {
    this.queue = [];
    this.current = null;
    this.speaking = false;
    this.synth?.cancel();
  }
}

export class Haptics {
  constructor() {
    this.ctx = null;
    this.sounds = true;
    this.vibration = true;
    this.canVibrate = typeof navigator.vibrate === 'function';
  }

  unlock() {
    if (!this.ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (AC) this.ctx = new AC();
    }
    this.ctx?.resume?.();
  }

  tone(t, ms, left, right, freq) {
    const ctx = this.ctx;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    const merger = ctx.createChannelMerger(2);
    const gl = ctx.createGain(), gr = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.value = freq;
    gl.gain.value = left; gr.gain.value = right;
    osc.connect(gain);
    gain.connect(gl); gain.connect(gr);
    gl.connect(merger, 0, 0); gr.connect(merger, 0, 1);
    merger.connect(ctx.destination);
    const end = t + ms / 1000;
    gain.gain.setValueAtTime(0, t);
    gain.gain.linearRampToValueAtTime(0.28, t + 0.008);
    gain.gain.setValueAtTime(0.28, Math.max(t + 0.009, end - 0.015));
    gain.gain.linearRampToValueAtTime(0, end);
    osc.start(t);
    osc.stop(end + 0.02);
  }

  /** steps: [{left, right, ms}] with strengths 0-255, as HapticPattern.Step. */
  play(steps, { freq = 520 } = {}) {
    if (!steps?.length) return;
    if (this.vibration && this.canVibrate) {
      // navigator.vibrate alternates on/off, and the patterns already alternate (on, off, on...).
      navigator.vibrate(steps.map((s) => s.ms));
    }
    if (!this.sounds || !this.ctx) return;
    let t = this.ctx.currentTime + 0.01;
    for (const s of steps) {
      if (s.left || s.right) this.tone(t, s.ms, s.left / 255, s.right / 255, freq);
      t += s.ms / 1000;
    }
  }

  beacon(bearing) {
    if (!this.ctx || !this.sounds) {
      if (this.vibration && this.canVibrate) navigator.vibrate(30);
      return;
    }
    // Panned by the actual bearing, not just three sides, so it works as a sonar-style guide.
    const pan = Math.max(-1, Math.min(1, bearing / 45));
    const left = Math.min(1, 1 - pan), right = Math.min(1, 1 + pan);
    this.tone(this.ctx.currentTime + 0.01, 45, left * 0.8, right * 0.8, 880);
  }

  tick() { this.play([{ left: 80, right: 80, ms: 35 }], { freq: 1200 }); }
}
