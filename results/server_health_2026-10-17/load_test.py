import multiprocessing as mp, sys, time
def burn(stop):
    x = 1
    while time.time() < stop:
        x = (x * 1103515245 + 12345) & 0xffffffff
def gpu(stop):
    import torch
    a = torch.randn(8192, 8192, device='cuda', dtype=torch.float16); b = torch.randn_like(a)
    while time.time() < stop:
        for _ in range(50):
            a @ b
        torch.cuda.synchronize()
mode, sec = sys.argv[1], float(sys.argv[2]); stop = time.time() + sec
ps = [mp.Process(target=burn, args=(stop,)) for _ in range(mp.cpu_count())] if mode in ('cpu', 'both') else []
for p in ps: p.start()
if mode in ('gpu', 'both'): gpu(stop)
for p in ps: p.join()
