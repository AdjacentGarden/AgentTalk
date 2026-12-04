class VoiceCapture extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.rate = options.processorOptions.rate;
    this.sessionResetGen = options.processorOptions.sessionResetGen;
    this.resetSamples();
    this.port.onmessage = ({ data }) => {
      const next = data?.sessionResetGen;
      if (Number.isSafeInteger(next) && next > this.sessionResetGen) {
        this.sessionResetGen = next;
        this.resetSamples();
      }
    };
  }
  resetSamples() {
    this.phase = 0;
    this.sum = 0;
    this.count = 0;
    this.used = 0;
    this.frame = new Float32Array(Math.round(this.rate / 50));
  }
  process(inputs) {
    const input = inputs[0]?.[0];
    if (!input) return true;
    for (const x of input) {
      this.sum += x;
      this.count++;
      this.phase += this.rate;
      if (this.phase >= sampleRate) {
        this.phase -= sampleRate;
        this.frame[this.used++] = this.sum / this.count;
        this.sum = 0;
        this.count = 0;
        if (this.used === this.frame.length) {
          this.port.postMessage({ samples: this.frame, sessionResetGen: this.sessionResetGen }, [this.frame.buffer]);
          this.frame = new Float32Array(Math.round(this.rate / 50));
          this.used = 0;
        }
      }
    }
    return true;
  }
}
registerProcessor('voice-lab-capture', VoiceCapture);
