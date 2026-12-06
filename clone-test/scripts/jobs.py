import json, os
R = "/projects/sandbox/work/refs/"
REFS = {
    "54m32s": "从这个图像上看，这是一个什么？它说是某生物细胞分裂的图像，这幅图像应该是什么？",
    "13m12s": "如果是自由组合，应该产生大A小，大A大B，大A小B，小A大B，小A小B，四种配子。",
}
TEXTS = [
    "同学们，我们来看这道遗传题。",
    "如果两对基因是自由组合的，那么后代的表现型比例应该是九比三比三比一，对不对？",
    "这道题大家回去再好好想一想，下节课我们接着讲。",
]
for model in ["cosyvoice3", "indextts25"]:
    os.makedirs(f"/projects/sandbox/tts/out/{model}", exist_ok=True)
    jobs = []
    for i, t in enumerate(TEXTS, 1):
        jobs.append(dict(ref=R + "ref_54m32s.wav", ref_text=REFS["54m32s"], text=t,
                         out=f"/projects/sandbox/tts/out/{model}/s{i}_ref54m32s.wav"))
    jobs.append(dict(ref=R + "ref_13m12s.wav", ref_text=REFS["13m12s"], text=TEXTS[1],
                     out=f"/projects/sandbox/tts/out/{model}/s2_ref13m12s.wav"))
    json.dump(jobs, open(f"/projects/sandbox/tts/jobs_{model}.json", "w"), ensure_ascii=False, indent=1)
print("ok")
