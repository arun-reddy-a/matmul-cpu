#!/usr/bin/env bash
# Run all seven matmul benchmarks: 1,2 with default clang; 3-7 with -O3 -mcpu=native -ffast-math.
# Requires: clang++, Google Benchmark (libbenchmark). Output is written to benchmark_results.txt.

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${SCRIPT_DIR}/src"
cd "$SCRIPT_DIR"
RESULTS_FILE="${SCRIPT_DIR}/benchmark_results.txt"
BIN_DIR="${SCRIPT_DIR}/build"
rm -rf "$BIN_DIR"
mkdir -p "$BIN_DIR"

# Refuse to run under Rosetta / x86_64: numbers would not reflect native Apple Silicon.
if [[ "$(uname -m)" != "arm64" || "$(sysctl -n sysctl.proc_translated 2>/dev/null || echo 0)" == "1" ]]; then
  echo "ERROR: not running natively on arm64 (uname -m=$(uname -m)). Open a native (non-Rosetta) terminal." >&2
  exit 1
fi

# Prefer the project's virtualenv Python (see Readme), fall back to python3 on PATH.
if [[ -x "${SCRIPT_DIR}/.venv/bin/python" ]]; then
  PYTHON="${SCRIPT_DIR}/.venv/bin/python"
else
  PYTHON="$(command -v python3 || true)"
fi

# Same as your working command: Homebrew include/lib + benchmark linkage
BASE_CXX="clang++ -std=c++17 -I/opt/homebrew/include"
BASE_LD="-L/opt/homebrew/lib -lbenchmark -lpthread"

echo "========================================" | tee "$RESULTS_FILE"
echo "Matmul CPU benchmark results" | tee -a "$RESULTS_FILE"
echo "Generated: $(date)" | tee -a "$RESULTS_FILE"
echo "========================================" | tee -a "$RESULTS_FILE"
{
  echo "Machine:  $(sysctl -n machdep.cpu.brand_string), $(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null)P+$(sysctl -n hw.perflevel1.physicalcpu 2>/dev/null)E cores, $(( $(sysctl -n hw.memsize) / 1073741824 )) GB"
  echo "OpenMP threads: ${OMP_NUM_THREADS:-default ($(sysctl -n hw.ncpu))}"
  echo "OS:       macOS $(sw_vers -productVersion) ($(uname -m), native)"
  echo "Compiler: $(clang++ --version | head -1)"
  echo "SDK:      $(xcrun --show-sdk-version 2>/dev/null || echo unknown)"
  echo "-mcpu=native target-cpu: $(clang++ -mcpu=native -### -x c++ /dev/null -c 2>&1 | tr ' ' '\n' | grep -A1 target-cpu | tail -1 | tr -d '\"')"
  if [[ -n "$PYTHON" ]]; then
    echo "Python:   $("$PYTHON" -c 'import platform,sys;print(platform.python_version(), platform.machine())') ($PYTHON)"
    "$PYTHON" -c 'import numpy as np; c=np.show_config(mode="dicts"); print("NumPy:   ", np.__version__, "BLAS:", c["Build Dependencies"]["blas"]["name"])' 2>/dev/null || echo "NumPy:    not installed"
    "$PYTHON" -c 'import torch; print("PyTorch: ", torch.__version__, "CPU threads:", torch.get_num_threads(), "MPS:", torch.backends.mps.is_available())' 2>/dev/null || echo "PyTorch:  not installed"
  fi
} | tee -a "$RESULTS_FILE"
echo "========================================" | tee -a "$RESULTS_FILE"

run_one() {
  local src="$1"
  local name="$2"
  local extra_cxx="$3"
  local extra_ld="${4:-}"
  local src_path="${SRC_DIR}/$src"
  local base="${BIN_DIR}/bench_${name}"
  local ld_flags="$BASE_LD $extra_ld"
  echo "" | tee -a "$RESULTS_FILE"
  echo "--- $src ($name) ---" | tee -a "$RESULTS_FILE"
  echo "Compile: $BASE_CXX $extra_cxx $src_path -o ${base} $ld_flags" | tee -a "$RESULTS_FILE"
  if ! $BASE_CXX $extra_cxx "$src_path" -o "${base}" $ld_flags; then
    echo "FAILED to compile $src" | tee -a "$RESULTS_FILE"
    return 1
  fi
  echo "Running..." | tee -a "$RESULTS_FILE"
  if "${base}" 2>&1 | tee -a "$RESULTS_FILE"; then
    echo "Done: $src" | tee -a "$RESULTS_FILE"
  else
    echo "FAILED to run $src" | tee -a "$RESULTS_FILE"
    return 1
  fi
}

# 1.cpp and 2.cpp: regular clang (no -O3/-march/-ffast-math)
run_one "1.cpp" "1" ""
run_one "2.cpp" "2" ""

# 3–7: optimized flags
# On arm64, -mcpu=native tunes for the host core; -march=native only picks a baseline ISA (apple-m1).
OPT_FLAGS="-O3 -mcpu=native -ffast-math"
run_one "3.cpp" "3" "$OPT_FLAGS"
run_one "4.cpp" "4" "$OPT_FLAGS"
run_one "5.cpp" "5" "$OPT_FLAGS"
run_one "6.cpp" "6" "$OPT_FLAGS"
# 7.cpp uses OpenMP: need libomp include path, -fopenmp, and -lomp
OMP_FLAGS="-I/opt/homebrew/opt/libomp/include -Xpreprocessor -fopenmp"
run_one "7.cpp" "7" "$OPT_FLAGS $OMP_FLAGS" "-L/opt/homebrew/opt/libomp/lib -lomp"

# NumPy matmul (same 1024×1024 float32, for comparison with 7.cpp)
echo "" | tee -a "$RESULTS_FILE"
if [[ -n "$PYTHON" ]]; then
  "$PYTHON" "${SRC_DIR}/benchmark_numpy_matmul.py" 2>&1 | tee -a "$RESULTS_FILE" || true
  echo "" | tee -a "$RESULTS_FILE"
  # PyTorch matmul: CPU and MPS (Apple GPU)
  "$PYTHON" "${SRC_DIR}/benchmark_torch_matmul.py" 2>&1 | tee -a "$RESULTS_FILE" || true
else
  echo "python3 not found; skip NumPy benchmark" | tee -a "$RESULTS_FILE"
fi

echo "" | tee -a "$RESULTS_FILE"
echo "========================================" | tee -a "$RESULTS_FILE"
echo "All benchmarks finished. Results in: $RESULTS_FILE" | tee -a "$RESULTS_FILE"
