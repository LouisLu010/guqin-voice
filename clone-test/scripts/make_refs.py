"""Cut chosen reference clips from the denoised track, normalize, and re-transcribe with two ASR models for cross-checking."""
import json, numpy as np, soundfile as sf, os
from scipy.signal import resample_poly
from faster_whisper import WhisperModel

cand = {round(s["start"], 2): s for s in json.load(open("ref_candidates.json"))}
want = [488.07, 671.98, 792.84, 2757.96, 2770.51, 3272.39]
dn, sr = sf.read("full_dn.wav", dtype="float32")
os.makedirs("refs", exist_ok=True)
models = {m: WhisperModel(m, device="cpu", compute_type="int8", cpu_threads=8) for m in ["large-v3", "medium"]}
for st in want:
    s = cand[st]
    a, b = int((s["start"] - 0.15) * sr), int((s["end"] + 0.15) * sr)
    x = dn[a:b].copy()
    x *= 10 ** (-1.0 / 20) / np.abs(x).max()          # peak -1 dBFS
    n = int(0.02 * sr); x[:n] *= np.linspace(0, 1, n); x[-n:] *= np.linspace(1, 0, n)
    name = f"refs/ref_{int(st//60):02d}m{int(st%60):02d}s.wav"
    sf.write(name, x, sr, subtype="PCM_16")
    y = resample_poly(x, 1, 3).astype(np.float32)
    print(f"{name} dur {len(x)/sr:.2f}s sim {s['sim']} snr {s['snr']}")
    for m, mod in models.items():
        seg, _ = mod.transcribe(y, language="zh", beam_size=5)
        print(f"   {m:9s}: {''.join(t.text for t in seg)}")
