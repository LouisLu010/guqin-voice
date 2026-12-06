"""Segment speech, embed speakers (ECAPA), find the dominant speaker, score clips for use as cloning references."""
import json, numpy as np, soundfile as sf, torch
from scipy.signal import resample_poly
from faster_whisper.vad import get_speech_timestamps, VadOptions
from speechbrain.inference.speaker import EncoderClassifier

SR = 48000
dn, _ = sf.read("full_dn.wav", dtype="float32")     # DeepFilterNet(15 dB) output, mono 48k
pre, _ = sf.read("full_pre.wav", dtype="float32")   # high-passed original, mono 48k
y16 = resample_poly(dn, 1, 3).astype(np.float32)

ts = get_speech_timestamps(y16, VadOptions(min_silence_duration_ms=500, speech_pad_ms=150,
                                           max_speech_duration_s=14))
segs = [(t["start"] / 16000, t["end"] / 16000) for t in ts]
segs = [(a, b) for a, b in segs if 2.0 <= b - a <= 15]
print("candidate segments:", len(segs))

enc = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb",
                                     savedir="/projects/sandbox/.hf/ecapa", run_opts={"device": "cpu"})
torch.set_num_threads(8)
embs = []
with torch.no_grad():
    for a, b in segs:
        w = torch.from_numpy(y16[int(a * 16000):int(b * 16000)])[None]
        e = enc.encode_batch(w).squeeze().numpy()
        embs.append(e / np.linalg.norm(e))
E = np.stack(embs)

# dominant speaker centroid via iterative trimmed mean
c = E.mean(0); c /= np.linalg.norm(c)
for _ in range(5):
    sim = E @ c
    keep = sim >= np.percentile(sim, 30)
    c = E[keep].mean(0); c /= np.linalg.norm(c)
sim = E @ c

# local SNR on the original: segment energy vs 10th pct of 50ms frames in +-20 s window
def snr(a, b):
    s = pre[int(a * SR):int(b * SR)]
    lo, hi = max(0, int((a - 20) * SR)), min(len(pre), int((b + 20) * SR))
    w = pre[lo:hi]; h = SR // 20; n = len(w) // h
    fr = (w[:n * h].reshape(n, h) ** 2).mean(1)
    return 10 * np.log10(np.mean(s ** 2) / (np.percentile(fr, 10) + 1e-12))

out = []
for (a, b), s in zip(segs, sim):
    out.append(dict(start=round(a, 2), end=round(b, 2), dur=round(b - a, 2), sim=round(float(s), 3), snr=round(snr(a, b), 1)))
json.dump(out, open("segments.json", "w"), ensure_ascii=False, indent=0)

sims = np.array([o["sim"] for o in out])
print("similarity to dominant speaker: percentiles p5/p10/p25/p50/p90:", np.round(np.percentile(sims, [5, 10, 25, 50, 90]), 3))
hist, edges = np.histogram(sims, bins=12)
print("histogram:", list(zip(np.round(edges[:-1], 2).tolist(), hist.tolist())))
low = sorted(out, key=lambda o: o["sim"])[:15]
print("least similar segments (possible other speakers):")
for o in low:
    print(f"  {int(o['start']//60):02d}:{o['start']%60:05.2f} dur {o['dur']:5.2f} sim {o['sim']:.3f} snr {o['snr']:.1f}")
