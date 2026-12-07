import subprocess
import sys


def one(mode):
    import torch
    import torch_tpu  # noqa

    torch.tpu.set_device(0)
    D = "tpu:0"
    x3 = torch.randn(1, 6, 512).float().to(D)
    x3c = torch.randn(6, 512).float().to(D)
    w = torch.randn(512, 12).float().to(D)
    wb = torch.randn(512, 12).bfloat16().to(D)
    if mode == "f32_3d_contig_w":
        x3 @ w
    elif mode == "f32_3d_bt":
        x3 @ w.view(512, 12).contiguous()
    elif mode == "f32_2d":
        x3c @ w
    elif mode == "f32_3d_transpose_view":
        x3 @ w.t() if False else x3 @ torch.randn(12, 512).float().to(D).t()
    elif mode == "linear_f32_w_contig":
        torch.nn.functional.linear(x3, w.t().contiguous().t())
    elif mode == "f32_3d_batch2":
        torch.randn(2, 6, 512).float().to(D) @ w
    elif mode == "f32_3d_w_transposed_source":
        ww = torch.randn(12, 512).float().to(D)
        x3 @ ww.t().contiguous()
    print("ok", mode)


if len(sys.argv) > 1:
    one(sys.argv[1])
else:
    for m in [
        "f32_3d_contig_w",
        "f32_3d_bt",
        "f32_2d",
        "f32_3d_batch2",
        "f32_3d_w_transposed_source",
        "linear_f32_w_contig",
    ]:
        r = subprocess.run(
            [sys.executable, "-c", f"import runpy,sys; sys.argv=['x','{m}']; runpy.run_path('{__file__}',run_name='__main__')"],
            capture_output=True, text=True,
        )
        line = [l for l in (r.stdout + r.stderr).splitlines() if l.startswith("ok") or "ASSERT" in l]
        print(f"{m:26s} rc={r.returncode} {line[0][:60] if line else ''}")
