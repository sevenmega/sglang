import subprocess, sys
def one(m):
    import torch, torch_tpu
    torch.tpu.set_device(0); D="tpu:0"; torch.manual_seed(0)
    h=torch.randn(1,8,2,2).float(); hs=torch.randn(1,8,2,256).float()
    ref=torch.einsum("bsij,bsjd->bsid", h.transpose(-1,-2), hs)
    outs=[]
    for _ in range(3):
        if m=="einsum":
            o=torch.einsum("bsij,bsjd->bsid", h.to(D).transpose(-1,-2), hs.to(D))
        elif m=="elemwise":
            o=(h.to(D).transpose(-1,-2).unsqueeze(-1)*hs.to(D).unsqueeze(-3)).sum(-2)
        elif m=="matmul4d":
            o=h.to(D).transpose(-1,-2)@hs.to(D)
        outs.append(o.cpu())
    for o in outs:
        print("maxabs", (o-ref).abs().max().item())
if len(sys.argv)>1: one(sys.argv[1])
else:
    for m in ["einsum","elemwise","matmul4d"]:
        r=subprocess.run([sys.executable,"-c",f"import runpy,sys; sys.argv=['x','{m}']; runpy.run_path('{__file__}',run_name='__main__')"],capture_output=True,text=True)
        print(m, r.returncode, (r.stdout+r.stderr).strip().splitlines()[-1][:60])
