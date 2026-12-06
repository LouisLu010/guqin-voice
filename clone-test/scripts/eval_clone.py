"""Score cloned outputs: speaker similarity to the teacher (ECAPA cosine) and ASR content check."""
import glob, json, numpy as np, soundfile as sf, torch
from scipy.signal import resample_poly
from speechbrain.inference.speaker import EncoderClassifier
from faster_whisper import WhisperModel

enc = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb",
                                     savedir="/projects/sandbox/.hf/ecapa", run_opts={"device": "cpu"})
def load16(p):
    x, sr = sf.read(p, dtype="float32")
    x = x.mean(1) if x.ndim > 1 else x
    from math import gcd
    g = gcd(16000, sr)
    return resample_poly(x, 16000 // g, sr // g).astype(np.float32)
def emb(x):
    with torch.no_grad():
        e = enc.encode_batch(torch.from_numpy(x)[None]).squeeze().numpy()
    return e / np.linalg.norm(e)

# teacher centroid from held-out teacher segments (exclude reference clips' neighbourhood)
segs = [s for s in json.load(open("segments.json")) if s["sim"] >= 0.78 and s["dur"] >= 4]
refs_t = [3272.39, 792.84]
segs = [s for s in segs if all(abs(s["start"] - r) > 30 for r in refs_t)]
dn, sr = sf.read("full_dn.wav", dtype="float32")
rng = np.random.default_rng(0)
pick = rng.choice(len(segs), 60, replace=False)
E = []
for i in pick:
    s = segs[i]
    E.append(emb(resample_poly(dn[int(s["start"]*sr):int(s["end"]*sr)], 1, 3).astype(np.float32)))
E = np.stack(E)
c = E.mean(0); c /= np.linalg.norm(c)
loo = [float(E[i] @ ((E.sum(0) - E[i]) / np.linalg.norm(E.sum(0) - E[i]))) for i in range(len(E))]
print(f"baseline: real teacher clips vs centroid  mean {np.mean(loo):.3f}  min {np.min(loo):.3f}")
other = "/projects/sandbox/tts/CosyVoice/asset/zero_shot_prompt.wav"
print(f"baseline: unrelated speaker (CosyVoice demo prompt) vs centroid {emb(load16(other)) @ c:.3f}")
for r in sorted(glob.glob("refs/*.wav")):
    print(f"reference {r:24s} vs centroid {emb(load16(r)) @ c:.3f}")

asr = WhisperModel("large-v3", device="cpu", compute_type="int8", cpu_threads=8)
for f in sorted(glob.glob("/projects/sandbox/tts/out/*/*.wav")):
    x = load16(f)
    seg, _ = asr.transcribe(x, language="zh", beam_size=5)
    txt = "".join(t.text for t in seg)
    print(f"{f.split('out/')[1]:34s} dur {len(x)/16000:5.1f}s  sim {emb(x) @ c:.3f}  ASR: {txt}", flush=True)
