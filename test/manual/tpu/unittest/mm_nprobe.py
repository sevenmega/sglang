import subprocess
import sys

F = __file__


def one(n):
    import torch
    import torch_tpu  # noqa

    torch.tpu.set_device(0)
    a = torch.randn(6, 512).bfloat16().to("tpu:0")
    b = torch.randn(512, n).bfloat16().to("tpu:0")
    print("ok", (a @ b).cpu().shape)


if len(sys.argv) > 1:
    one(int(sys.argv[1]))
else:
    for n in (7, 8, 12, 15, 16, 20, 24, 32, 48, 64, 100, 128, 256):
        r = subprocess.run([sys.executable, "-c", f"import runpy,sys; sys.argv=['x','{n}']; runpy.run_path('{F}',run_name='__main__')"],
                           capture_output=True, text=True)
        line = [l for l in (r.stdout + r.stderr).splitlines() if l.startswith("ok") or "ASSERT" in l]
        print(f"N={n:4d} rc={r.returncode} {line[0][:60] if line else ''}")
