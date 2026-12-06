import sys, json, time, torch, torchaudio
sys.path.insert(0, "third_party/Matcha-TTS")
from cosyvoice.cli.cosyvoice import AutoModel

jobs = json.load(open(sys.argv[1]))
torch.set_num_threads(8)
m = AutoModel(model_dir="pretrained_models/Fun-CosyVoice3-0.5B")
for j in jobs:
    t0 = time.time()
    parts = [o["tts_speech"] for o in m.inference_zero_shot(
        j["text"], "You are a helpful assistant.<|endofprompt|>" + j["ref_text"], j["ref"], stream=False)]
    wav = torch.cat(parts, dim=1)
    torchaudio.save(j["out"], wav, m.sample_rate)
    print(f"{j['out']}: {wav.shape[1]/m.sample_rate:.1f}s audio in {time.time()-t0:.0f}s", flush=True)
