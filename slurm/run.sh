#!/usr/bin/env bash
# Submit from the repository root with the desired Python environment activated.
set -euo pipefail

usage() {
    cat <<'EOF'
slurm/run.sh one MODULE [OPTIONS]
slurm/run.sh chunks TOTAL MODULE [OPTIONS]
slurm/run.sh tune MODULE [OPTIONS]

Use a module relative to experiments, such as sindy.empirical.run.
The chunks and tune modes map a contiguous Slurm array to model arguments.
See slurm/README.md for sbatch examples.
EOF
}

fail() {
    printf '%s\n' "$*" >&2
    exit 2
}

if [[ $# == 0 || $1 == --help ]]; then
    usage
    exit 0
fi
root=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
cd "$root"
[[ -d experiments ]] || fail "Submit from the repository root."
mode=$1
shift
if [[ $mode == chunks ]]; then
    total=${1:-}
    [[ $total =~ ^[1-9][0-9]*$ ]] || fail "Specify the positive number of windows to split."
    shift
fi
[[ $# -ge 1 ]] || fail "Specify an experiment module."
module=$1
shift
python=${PYTHON:-python}
if [[ $mode == one ]]; then
    exec "$python" -u -m "experiments.$module" "$@"
fi
[[ $mode == chunks || $mode == tune ]] || fail "Unknown mode $mode"

task=${SLURM_ARRAY_TASK_ID:-0}
first=${SLURM_ARRAY_TASK_MIN:-0}
count=${SLURM_ARRAY_TASK_COUNT:-1}
last=${SLURM_ARRAY_TASK_MAX:-$((first+count-1))}
[[ $task =~ ^[0-9]+$ && $first =~ ^[0-9]+$ && $count =~ ^[1-9][0-9]*$ && $last =~ ^[0-9]+$ ]] ||
    fail "Invalid Slurm array settings."
(( last - first + 1 == count && first <= task && task <= last )) ||
    fail "Use a contiguous Slurm array with step 1."
slot=$((task-first))
named=false
for option in "$@"; do
    case "$option" in
        --start-chunk|--start-chunk=*|--end-chunk|--end-chunk=*|--combo-index|--combo-index=*)
            fail "This launcher supplies chunk boundaries and combination indices." ;;
        --run-name|--run-name=*) named=true ;;
    esac
done
if [[ $mode == tune ]]; then
    case "$module" in
        *.tune|sindy.synthetic.tune_full|svise.synthetic.full) ;;
        *) fail "Use a tuning module with --combo-index." ;;
    esac
    set -- "$@" --combo-index "$slot"
else
    start=$((total*slot/count))
    stop=$((total*(slot+1)/count))
    if (( start == stop )); then
        printf 'No windows assigned to task %s.\n' "$task"
        exit 0
    fi
    case "$module" in
        pysr.*.run|empirical.baseline) end=$stop ;;
        sindy.*.run|svise.*.run|sindy.synthetic.noiseless) end=$((stop-1)) ;;
        *) fail "Use a runner that accepts --start-chunk and --end-chunk." ;;
    esac
    set -- "$@" --start-chunk "$start" --end-chunk "$end"
fi
if [[ $module != pysr.*.run && $named == false ]]; then
    set -- "$@" --run-name "run_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}"
fi
exec "$python" -u -m "experiments.$module" "$@"
