import time, torch
from sglang_omni.models.higgs_tts.stages import resolve_checkpoint, get_or_load_codec
snap="/home/k8s-worker-node/.cache/huggingface/hub/models--bosonai--higgs-audio-v3-tts-4b/snapshots/32e13878dd71ef6768547f2a27839d1be6b54713"
ck=resolve_checkpoint(snap)
codec=get_or_load_codec(ck,"cuda","bfloat16")
N=8  # num_codebooks
def mk(T): return torch.randint(0,1000,(T,N),dtype=torch.long)
def bench(fn,it=20):
    torch.cuda.synchronize(); t=time.perf_counter()
    for _ in range(it): fn()
    torch.cuda.synchronize(); return (time.perf_counter()-t)/it*1000
# warm
for _ in range(5): codec.decode(mk(15))
print("=== single decode latency (ms) ===")
for T in [8,15,30,75,150]:
    print(f"  T={T:4d}: {bench(lambda:codec.decode(mk(T))):.2f} ms")
print("=== batched decode (decode_batch) of B first-chunks T=15 ===")
for B in [1,8,16,32,64]:
    lst=[mk(15) for _ in range(B)]
    for _ in range(3): codec.decode_batch(lst)
    ms=bench(lambda:codec.decode_batch([mk(15) for _ in range(B)]),it=10)
    print(f"  B={B:3d}: total={ms:.2f} ms  per-item={ms/B:.2f} ms")
