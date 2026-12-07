import subprocess
import sys


def one(mode):
    import torch
    import torch_tpu  # noqa

    torch.tpu.set_device(0)
    D = "tpu:0"
    x3 = torch.randn(1, 6, 512).bfloat16().to(D)
    w = torch.randn(12, 512).bfloat16()
    if mode == "linear_bf16":
        torch.nn.functional.linear(x3, w.to(D))
    elif mode == "linear_f32":
        torch.nn.functional.linear(x3.float(), w.to(D).float())
    elif mode == "linear_f32_w_f32":
        torch.nn.functional.linear(x3, w.float().to(D))
    elif mode == "mm_f32":
        x3.float() @ w.float().to(D).t()
    elif mode == "mm_f32_contig":
        x3.float() @ w.float().to(D).t().contiguous()
    elif mode == "mm_bf16":
        x3 @ w.to(D).t()
    elif mode == "mm_bf16_contig":
        x3 @ w.to(D).t().contiguous()
    elif mode == "mm2d_f32":
        x3[0].float() @ w.float().to(D).t()
    elif mode == "mm2d_f32_contig":
        x3[0].float() @ w.float().to(D).t().contiguous()
    elif mode == "mm2d_bf16":
        x3[0] @ w.to(D).t()
    print("ok", mode)


if len(sys.argv) > 1:
    one(sys.argv[1])
else:
    modes = sys.argv[0] and [
        "linear_bf16", "linear_f32", "linear_f32_w_f32", "mm_f32", "mm_f32_contig",
        "mm_bf16", "mm_bf16_contig", "mm2d_f32", "mm2d_f32_contig", "mm2d_bf16",
    ]
    for m in modes:
        r = subprocess.run(
            [sys.executable, "-c", f"import runpy,sys; sys.argv=['x','{m}']; runpy.run_path('{__file__}',run_name='__main__')"],
            capture_output=True, text=True,
        )
        line = [l for l in (r.stdout + r.stderr).splitlines() if l.startswith("ok") or "ASSERT" in l]
        print(f"{m:20s} rc={r.returncode} {line[0][:70] if line else ''}")
