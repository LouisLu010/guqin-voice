import sys, json, time, torch
from indextts.infer_v2_5 import IndexTTS2

jobs = json.load(open(sys.argv[1]))
torch.set_num_threads(8)
tts = IndexTTS2(cfg_path="checkpoints/config.yaml", model_dir="checkpoints", use_bf16=False)
for j in jobs:
    t0 = time.time()
    tts.infer(spk_audio_prompt=j["ref"], text=j["text"], lang="ZH", output_path=j["out"], verbose=False)
    print(f"{j['out']}: done in {time.time()-t0:.0f}s", flush=True)
