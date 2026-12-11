"""Diff the per-pid DSV4 readback sequences of two identical trials.

    python dbg_diff.py /tmp/dsv4_dbg3.log

Each pass over the 43 layers starts with an `L0.hs_in` readback, so a pid's
lines split into passes on that name. Trial0's pass k is compared line by
line with trial1's pass k; the first mismatching line names the first op
whose output drifted.
"""
import re
import sys
from collections import defaultdict

LINE = re.compile(r"\[tp dbg r\S* p(\d+)\] (L\d+\.\w+): .* sum=([-\d.e+]+)")


def main(path):
    per_pid = defaultdict(list)
    for raw in open(path):
        m = LINE.search(raw)
        if m:
            per_pid[int(m.group(1))].append((m.group(2), float(m.group(3))))

    for pid, seq in sorted(per_pid.items()):
        passes, cur = [], []
        for name, val in seq:
            if name == "L0.hs_in" and cur:
                passes.append(cur)
                cur = []
            cur.append((name, val))
        passes.append(cur)
        if len(passes) % 2:
            print(f"pid {pid}: {len(passes)} passes, odd -- skipping")
            continue
        # The first new token comes from the prefill pass, so each trial is
        # `max_new` passes (1 prefill + max_new - 1 decode).
        half = len(passes) // 2
        first = None
        ninf = 0
        for k in range(half):
            a, b = passes[k], passes[k + half]
            if len(a) != len(b):
                print(f"pid {pid} pass {k}: length {len(a)} vs {len(b)}")
                continue
            for i, ((na, va), (nb, vb)) in enumerate(zip(a, b)):
                if na != nb:
                    print(f"pid {pid} pass {k} line {i}: {na} vs {nb}")
                    break
                if va != vb:
                    ninf += 1
                    if first is None:
                        first = (k, na, va, vb)
        if first is None:
            print(f"pid {pid}: identical readbacks")
        else:
            k, name, va, vb = first
            print(f"pid {pid}: first drift pass {k} {name}: {va:.9e} vs {vb:.9e} "
                  f"({ninf} differing readbacks)")


if __name__ == "__main__":
    main(sys.argv[1])
