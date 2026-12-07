import subprocess, sys
def one(m):
    import torch, torch_tpu
    torch.tpu.set_device(0); D="tpu:0"; torch.manual_seed(0)
    q=torch.randn(1,8,1,512).bfloat16(); k=torch.randn(1,1,1,512).bfloat16()
    if m=="scores":
        a=q@k.transpose(2,3); b=q.to(D)@k.to(D).transpose(2,3)
    elif m=="out":
        p=torch.softmax(torch.randn(1,8,1,1),-1).bfloat16()
        a=p@k; b=p.to(D)@k.to(D)
    elif m=="out2":
        p=torch.softmax(torch.randn(1,8,1,2),-1).bfloat16(); k2=torch.randn(1,1,2,512).bfloat16()
        a=p@k2; b=p.to(D)@k2.to(D)
    elif m=="scores2":
        k2=torch.randn(1,1,2,512).bfloat16(); a=q@k2.transpose(2,3); b=q.to(D)@k2.to(D).transpose(2,3)
    d=(a.float()-b.float().cpu()).abs().max().item()
    print("ok",m,a.shape,"maxabs",d)
if len(sys.argv)>1: one(sys.argv[1])
else:
    for m in ["scores","out","out2","scores2"]:
        r=subprocess.run([sys.executable,"-c",f"import runpy,sys; sys.argv=['x','{m}']; runpy.run_path('{__file__}',run_name='__main__')"],capture_output=True,text=True)
        l=[x for x in (r.stdout+r.stderr).splitlines() if x.startswith("ok") or "ASSERT" in x]
        print(m, r.returncode, (l[0][:80] if l else ""))
