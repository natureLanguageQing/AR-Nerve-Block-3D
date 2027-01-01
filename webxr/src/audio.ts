import type { OodMode, SafetyLevel } from "./types";

/**
 * Web Audio API non-occluding clinical proximity & OOD alert synthesizer.
 */
export class SafetyAudio {
  private ctx: AudioContext | null = null;
  private enabled = false;
  private lastBeepMs = 0;

  toggle(): boolean {
    this.enabled = !this.enabled;
    if (this.enabled && !this.ctx) {
      this.ctx = new AudioContext();
    }
    if (this.enabled && this.ctx?.state === "suspended") {
      void this.ctx.resume();
    }
    return this.enabled;
  }

  tick(safety: SafetyLevel, ood: OodMode): void {
    if (!this.enabled || !this.ctx) return;
    const now = performance.now();

    let intervalMs = 0;
    let freq = 660;
    let dur = 0.08;

    if (safety === "DANGER") {
      intervalMs = 240;
      freq = 1040;
      dur = 0.09;
    } else if (ood === "OOD_LOCKOUT") {
      intervalMs = 650;
      freq = 820;
      dur = 0.12;
    } else if (safety === "WARN") {
      intervalMs = 550;
      freq = 620;
      dur = 0.07;
    }

    if (intervalMs === 0 || now - this.lastBeepMs < intervalMs) return;
    this.lastBeepMs = now;

    const osc = this.ctx.createOscillator();
    const gain = this.ctx.createGain();
    osc.type = safety === "DANGER" ? "sawtooth" : "sine";
    osc.frequency.value = freq;
    gain.gain.setValueAtTime(0.08, this.ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, this.ctx.currentTime + dur);
    osc.connect(gain);
    gain.connect(this.ctx.destination);
    osc.start();
    osc.stop(this.ctx.currentTime + dur);
  }
}
