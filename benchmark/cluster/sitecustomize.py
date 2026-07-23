"""Expose the Slurm CPU allocation to submissions that call os.cpu_count().

Apptainer shares the host kernel, so Python 3.12's os.cpu_count() otherwise
reports every CPU on the physical node even when srun has bound the process to
four allocated cores. Container engines normally virtualize this via cgroups.
"""
import os

_value = os.environ.get("AGENTOPT_CPU_COUNT")
if _value:
    try:
        _count = max(1, int(_value))
    except ValueError:
        pass
    else:
        os.cpu_count = lambda: _count
        if hasattr(os, "process_cpu_count"):
            os.process_cpu_count = lambda: _count
