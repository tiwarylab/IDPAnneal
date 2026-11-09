#!/bin/bash
# Does this node's GPU actually work? Sourced by the GPU job scripts.
#
#   gpu_probe_or_exit <micromamba> <env-prefix> [openmm|torch]
#
# A broken GPU fails every job within seconds while SLURM keeps allocating
# the node. The probe makes that failure immediate and legible: it names the
# node, writes .bad_node in the job directory, and exits 90 so the caller can
# tell a node problem from a job problem.
#
# It also catches the opposite case -- no GPU visible at all -- which would
# otherwise fall back to CPU and run far slower than intended.
#
# The job cannot exclude the node itself; scontrol refuses ExcNodeList once a
# job is running. launch_campaign.sh collects the .bad_node files instead.
gpu_probe_or_exit() {
    local MM="$1" ENV="$2" KIND="${3:-openmm}" out rc node

    case "$KIND" in
      torch)
        out=$("$MM" run -p "$ENV" python -c '
import sys, torch
if not torch.cuda.is_available():
    sys.exit("no CUDA device visible (CPU would be slow)")
torch.zeros(8, device="cuda").sum().item()
print("gpu ok:", torch.cuda.get_device_name(0))
' 2>&1); rc=$? ;;
      *)
        out=$("$MM" run -p "$ENV" python -c '
from openmm import Platform, System, VerletIntegrator, Context
from openmm.unit import dalton
s = System(); s.addParticle(1.0 * dalton)
c = Context(s, VerletIntegrator(0.001), Platform.getPlatformByName("CUDA"))
print("gpu ok:", c.getPlatform().getName(),
      c.getPlatform().getPropertyValue(c, "DeviceName"))
' 2>&1); rc=$? ;;
    esac

    if [ $rc -eq 0 ]; then
        echo "[gpu-probe] $out"
        return 0
    fi

    node="$(hostname -s)"
    echo "[gpu-probe] FAILED on $node (exit $rc):"
    printf '%s\n' "$out" | sed 's/^/[gpu-probe]   /'
    # the launcher reads this to exclude the node on resubmission. Only
    # under SLURM: run by hand the probe cannot tell a broken GPU from no
    # GPU allocated, and a false entry would make the launcher avoid a
    # node that is fine.
    if [ -n "${SLURM_JOB_ID:-}" ]; then
        printf '%s\n' "$node" > .bad_node
        echo "[gpu-probe] recorded $node in $(pwd)/.bad_node; exiting 90"
    else
        echo "[gpu-probe] not a SLURM job, so no .bad_node written; exiting 90"
    fi
    exit 90
}
