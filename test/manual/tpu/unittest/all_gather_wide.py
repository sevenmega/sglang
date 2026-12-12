"""Moved to test/manual/tpu/basic/all_gather_wide.py.

The version that lived here activated sglang's platform plugin (binding a
device) before creating the process group, which deadlocks; the basic/ copy
imports the helper only after ``init_process_group``.
"""
