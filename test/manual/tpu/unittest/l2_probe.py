import subprocess, sys
def one(m):
    import torch, torch_tpu
    torch.tpu.set_device(0); D="tpu:0"
    if m=="lin3d": print("ok", torch.nn.functional.linear(torch.randn(1,6,8192).bfloat16().to(D), torch.randn(4096,8192).bfloat16().to(D)).shape)
    elif m=="mm3d": print("ok", (torch.randn(1,6,8192).bfloat16().to(D) @ torch.randn(8192,4096).bfloat16().to(D)).shape)
    elif m=="mm3d_contig": print("ok", (torch.randn(1,6,8192).bfloat16().to(D) @ torch.randn(4096,8192).bfloat16().to(D).t().contiguous()).shape)
    elif m=="lin3d_batch2": print("ok", torch.nn.functional.linear(torch.randn(2,6,8192).bfloat16().to(D), torch.randn(4096,8192).bfloat16().to(D)).shape)
if len(sys.argv)>1: one(sys.argv[1])
else:
    for m in ["lin3d","mm3d","mm3d_contig","lin3d_batch2"]:
        r=subprocess.run([sys.executable,"-c",f"import runpy,sys; sys.argv=['x','{m}']; runpy.run_path('{__file__}',run_name='__main__')"],capture_output=True,text=True)
        l=[x for x in (r.stdout+r.stderr).splitlines() if x.startswith("ok") or "ASSERT" in x]
        print(m, r.returncode, (l[0][:70] if l else ""))
