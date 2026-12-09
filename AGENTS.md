# AGENTS.md — Agent-first setup hub for Linux + AMD RDNA 2 (`gfx1030` / `gfx1031` / `gfx1032`)

This file is written for coding agents (Codex, Claude Code, Gemini CLI and similar). A user gave you this repository and asked you to install one of the RDNA 2 stacks below on their PC and verify it. Work through Step 0 to Step 3 in order. Every step says what to run, what to check, and when to stop and ask the user.

## Scope and support policy

- **Target:** Linux on AMD RDNA 2 GPUs that `rocminfo` reports as `gfx1030` (e.g. RX 6800 / 6800 XT / 6900 XT / 6950 XT), `gfx1031` (e.g. RX 6700 XT / 6750 XT) or `gfx1032` (e.g. RX 6600 / 6600 XT / 6650 XT). `rocminfo` decides, not the product name.
- **Evidence base:** every number in the linked repositories comes from one machine: RX 6900 XT 16 GB (`gfx1030`), Ryzen 7 7800X3D, 64 GB RAM, Ubuntu, ROCm 10 (AMD TheRock `gfx103X-all` 10.0.0 tarball for native builds, ROCm 10.x PyTorch wheels for PyTorch work). `gfx1031` and `gfx1032` are compile targets; no runtime measurement was taken on those cards.
- **No individual environment support.** The maintainer does not troubleshoot individual machines (no per-user installation support or after-service through issues). This file is the support model: the user's own coding agent detects the host, installs into an isolated user directory, runs the verification gates and reports the result. Measured reproductions or counter-examples on other RDNA 2 cards may still be reported as issues; they are data, not support requests.
- Speedups and timings in the linked repositories describe that one machine. Do not promise them to the user and do not report them as reproduced unless you measured them.

## Step 0 — Host pre-flight and hard stops

Save this diagnostic script and run it with `bash`. It only reads; it always exits `0`, so a missing tool or an unset variable cannot abort your session. Keep its output for the final report.

```bash
#!/usr/bin/env bash
# Diagnostics only: never exits non-zero, never changes the system.
echo "--- OS";      uname -a; cat /etc/os-release 2>/dev/null | head -4
echo "--- memory";  free -g
echo "--- disk";    df -h "$HOME"
echo "groups: $(id -nG)"
echo "--- GPUs from the kernel driver (KFD topology; does not need rocminfo)"
TARGETS=""; idx=0; KFD=/sys/class/kfd/kfd/topology/nodes
if [ -d "$KFD" ]; then
  for id in $(ls "$KFD" | grep -E '^[0-9]+$' | sort -n); do   # numeric node order, as Strata's hip_gpu_archs()
    n="$KFD/$id"
    v=$(awk '$1 == "gfx_target_version" {print $2}' "$n/properties" 2>/dev/null)
    s=$(awk '$1 == "simd_count" {print $2}' "$n/properties" 2>/dev/null)
    { [ "${v:-0}" -gt 0 ] && [ "${s:-0}" -gt 0 ]; } 2>/dev/null || continue   # CPU nodes have no SIMDs
    gfx=$(printf 'gfx%d%x%x' $((v / 10000)) $((v / 100 % 100)) $((v % 100)))
    node="/dev/dri/renderD$(awk '$1 == "drm_render_minor" {print $2}' "$n/properties")"
    case "$gfx" in gfx1030|gfx1031|gfx1032) role="RDNA 2 target" ;; *) role="not a target" ;; esac
    echo "GPU $idx: $gfx ($role), kfd node $id, $node"
    if [ "$role" = "RDNA 2 target" ]; then
      TARGETS="$TARGETS $gfx=GPU$idx"
      if [ -r "$node" ] && [ -w "$node" ]; then echo "  read-write ok: $node"; else echo "  NO READ-WRITE ACCESS: $node"; fi
    fi
    idx=$((idx + 1))
  done
else
  echo "no /sys/class/kfd/kfd/topology: the kernel driver exposes no ROCm-capable GPU"
fi
if [ -r /dev/kfd ] && [ -w /dev/kfd ]; then echo "read-write ok: /dev/kfd"; else echo "NO READ-WRITE ACCESS: /dev/kfd"; fi
echo "--- rocminfo"
if command -v rocminfo >/dev/null 2>&1; then
  out=$(env -u ROCR_VISIBLE_DEVICES rocminfo 2>&1); rc=$?
  echo "$out" | awk '/^\*+$/{next} /^Agent [0-9]+/{a=$2} /^[[:space:]]+Name:[[:space:]]+gfx/{print "agent " a ": " $2}'
  echo "rocminfo exit status: $rc"; [ "$rc" = 0 ] || echo "$out" | tail -n 5
else
  echo "rocminfo: not installed (no ROCm user space yet; the GPU list above comes from the kernel)"
fi
if command -v amd-smi >/dev/null 2>&1; then amd-smi static --asic 2>&1 | grep -E 'GPU:|MARKET_NAME|TARGET_GRAPHICS_VERSION'; fi
echo "--- hipcc";  command -v hipcc && hipcc --version 2>&1 | head -2
echo "--- ROCm trees"; ls -d /opt/rocm* 2>/dev/null || echo "no /opt/rocm*"
echo "--- ROCm selection variables"
found=0
for v in HSA_OVERRIDE_GFX_VERSION ROCM_PATH HIP_PATH HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES; do
  if [ -n "${!v+x}" ]; then echo "$v=${!v}"; found=1; fi
done
[ "$found" = 1 ] || echo "none set"
echo "--- RDNA 2 targets found:${TARGETS:- none}"
exit 0
```

The GPU list comes from the kernel driver, so it works before any ROCm is installed and separates "no ROCm user space yet" (`rocminfo: not installed`) from "no RDNA 2 GPU" (`RDNA 2 targets found: none`). Every GPU is listed, so an integrated GPU (for example `gfx1036` on a Ryzen 7000 desktop CPU) cannot hide or stand in for the discrete card; only `gfx1030`, `gfx1031` and `gfx1032` count as targets, and only the targets' render nodes are checked. `GPU <n>` follows the rule Strata's server uses for HIP ordinals (`hip_gpu_archs()` in `terminal/serve/server.py`): KFD nodes sorted as numbers (node `10` after node `2`), counting only nodes with `simd_count > 0` and a graphics version, with `HIP_VISIBLE_DEVICES` and `ROCR_VISIBLE_DEVICES` unset. Confirm it with the PyTorch listing below or, for Strata, with the engine log line the recipe's smoke script checks.

### Hard stops

Do not work around these. Tell the user what you found and wait.

| Condition | How to detect | Action |
|---|---|---|
| Windows (native) | no Linux `uname` | Stop. Not supported. |
| WSL | `uname -r` contains `microsoft` or `WSL` | Stop. Not verified. |
| No `gfx1030` / `gfx1031` / `gfx1032` device | `RDNA 2 targets found: none` (the kernel lists no such GPU, or there is no KFD topology at all) | Stop and name the architectures you found. An integrated GPU is not a target. If several GPUs are listed, select the card as described in "Choosing the GPU" below. |
| `/dev/kfd` or the target card's render node not usable by this user | `NO READ-WRITE ACCESS: /dev/kfd` or `NO READ-WRITE ACCESS` under the target's `GPU <n>` line; or `rocminfo exit status` other than `0` with an error about `/dev/kfd`. Render nodes of GPUs you will not use are not checked and do not matter. | Stop. Ask the user to run `sudo usermod -aG render,video "$USER"` and then log out and back in (or reboot). Re-run Step 0 afterwards. Do not `chmod` device nodes, do not run builds or Python as root. |
| No ROCm user space yet | `rocminfo: not installed` while a target is listed | Ask the user which ROCm to use (see "Toolchains" below). Do not install system packages without approval. |
| ROCm installed but not working | `rocminfo exit status` other than `0`, or no `gfx103x` agent although the kernel lists the target | Report the last lines Step 0 printed and stop; do not mix in another ROCm or set `HSA_OVERRIDE_GFX_VERSION`. |
| Not enough disk or RAM for the chosen track | `df -h`, `free -g` | Report the numbers and ask. |

### Choosing the GPU (several GPUs)

HIP numbers the GPUs it can see from `0`, and every stack here uses device `0` unless told otherwise. Work out the number with `HIP_VISIBLE_DEVICES` and `ROCR_VISIBLE_DEVICES` **unset**, because a number read while a mask is active means something else once the mask changes. Then export `HIP_VISIBLE_DEVICES=<that number>` in every shell of the track, keep `ROCR_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` unset, and check that logical device `0` is the RDNA 2 card:

- **PyTorch tracks:** the listing and the check in "PyTorch virtualenv" below.
- **Strata (no PyTorch):** use the `GPU <n>` number of the target from Step 0, which numbers the GPUs the way Strata's own server does (`hip_gpu_archs()` in `terminal/serve/server.py`: KFD nodes in numeric order, only nodes with SIMDs and a graphics version). The engine uses HIP device `0` of what it sees and prints it in its log (`strata generate: GPU 0: <name> (<gfx>)`); the recipe's smoke script takes the target architecture as `GFX` and fails unless that line names exactly that architecture.

### Isolation rules

- Work in one dedicated directory, for example `$HOME/rdna2-ai/`, with one clone per repository and one Python virtualenv per track (for example `$HOME/rdna2-ai/venvs/<track>`).
- Do not overwrite, upgrade or remove `/opt/rocm*`, anything under `/usr`, the system Python, or the user's existing virtualenvs. No `sudo pip`, no installs into the system interpreter, no edits to shell start-up files or `/etc/ld.so.conf.d` unless the user asks for them.
- A user-local ROCm (for example an unpacked TheRock tarball) is activated per shell only: export `ROCM_PATH` and put `$ROCM_PATH/bin` first on `PATH` and `$ROCM_PATH/lib` (plus `$ROCM_PATH/lib64` where it exists) in front of the existing `LD_LIBRARY_PATH`, keeping the old value, in the shell that builds and runs.
- Before any large download (ROCm tarballs or wheels, PyTorch wheels, model weights, GGUF files) run `df -h` on the target filesystem, tell the user what will be downloaded, from where, its size if the source states it, and where it will go. Wait for approval. Never accept a model licence on the user's behalf.
- Run one GPU job at a time and heavy builds one after another.

### Toolchains

- **PyTorch tracks (1, 3, 4, 5)** need a ROCm-enabled PyTorch `>= 2.11` inside a new, dedicated virtualenv; see "PyTorch virtualenv" below.
- **Kernel builds** call `hipcc` from `PATH` plus the host `g++`. Recorded compilers: `torch-rdna2` `v0.4.0` was built with Ubuntu's packaged `hipcc` (its `scripts/build.py` auto-detects the LLVM 22 device bitcode); the Strata Qwen4 engine was built with the TheRock 10.0.0 tarball's `lib/llvm/bin/clang++` (HIP `7.15.26333`). Other compilers may work but are unverified; record which one you used.
- **Track 2 (Strata)** needs a ROCm development tree with the `hip`, `hipblas` and `rocblas` CMake packages, CMake `>= 3.24`, Ninja and a C++20 host compiler. The measured build used AMD TheRock `therock-dist-linux-gfx103X-all-10.0.0.tar.gz` unpacked in a user directory (project: <https://github.com/ROCm/TheRock>). The system ROCm was not replaced.

### PyTorch virtualenv (tracks 1, 3, 4, 5)

**Create** a new virtualenv for the track. Do not reuse or modify an existing one. If the path exists, this prints `STOP`, returns exit status `1` and creates nothing; install into the venv only after this command succeeded (or chain the install to it with `&&`):

```bash
export VENV="$HOME/rdna2-ai/venvs/<track>"
bash -c 'set -eu; if [ -e "$VENV" ]; then echo "STOP: $VENV already exists; choose a new path" >&2; exit 1; fi; mkdir -p "$(dirname "$VENV")"; python3 -m venv "$VENV"' && echo "created $VENV"
```

**Install** a ROCm PyTorch `>= 2.11` into it. Verified by the maintainer: `2.11.0+rocm10.0.0` and `2.12.0+rocm10.2.0a20261011`. The latter came from AMD's TheRock nightly index `https://nightly.repo.amd.com/rocm/whl-next/`, which publishes one device package per architecture (`amd-torch-device-gfx1030`, `amd-torch-device-gfx1031`, `amd-torch-device-gfx1032`); pick the one that matches the card. Only the `gfx1030` package was used by the maintainer, and the exact `pip install` command was not recorded (see [`rdna2-gfx1030-imagegen-recipes/hardware.md`](https://github.com/unixyo/rdna2-gfx1030-imagegen-recipes/blob/main/hardware.md)), so show the user the command and the download size before running it. Never install `torch` from PyPI or from an unpinned third-party `requirements.txt`; that can pull a CUDA build.

**Check** the build and the device numbering. PyTorch numbers every visible GPU, including an iGPU. First list them with no mask; these are the numbers `HIP_VISIBLE_DEVICES` takes:

```bash
env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES "$VENV/bin/python" -c 'import torch; [print(i, torch.cuda.get_device_properties(i).gcnArchName, torch.cuda.get_device_properties(i).name) for i in range(torch.cuda.device_count())]'
```

If the RDNA 2 card is not `0` in that list, `export HIP_VISIBLE_DEVICES=<its number in that list>`. Then check that logical device `0` is the RDNA 2 card:

```bash
"$VENV/bin/python" - <<'EOF'
import sys, torch
n = torch.cuda.device_count()
archs = [torch.cuda.get_device_properties(i).gcnArchName for i in range(n)]
print("torch", torch.__version__, "hip", torch.version.hip, "devices", n, archs)
ok = "rocm" in torch.__version__ and bool(torch.version.hip) and n > 0 and archs[0].split(":")[0] in ("gfx1030", "gfx1031", "gfx1032")
print("logical device 0 is an RDNA 2 target:", ok)
sys.exit(0 if ok else 1)
EOF
```

If it exits `1` because device `0` is another GPU, take the number from the unmasked listing above (never from a listing made while `HIP_VISIBLE_DEVICES` was set), export it, run the check again, and keep that variable exported for every later command of the track.

Every later command calls `"$VENV/bin/python"` / `"$VENV/bin/pip"` explicitly. If you activate the venv instead, confirm `command -v python` points inside `$VENV` before any `pip install`.

### Toolchain traps

1. **Never set `HSA_OVERRIDE_GFX_VERSION`.** With a ROCm that ships `gfx103X` code, `rocminfo` reports the RX 6900 XT natively as `gfx1030`. The stacks here compile native code objects for `gfx1031` / `gfx1032` (or for the architecture you name), so no override is needed; an override makes the runtime report a different architecture than the card and defeats the architecture checks these stacks rely on. If it is already set, unset it in your working shell and tell the user.
2. **Mixed ROCm trees.** `which hipcc`, `hipcc --version` and the libraries loaded at run time must come from the ROCm you chose. When building Strata against a user-local TheRock tree, pass all three explicitly: `-DCMAKE_PREFIX_PATH="$ROCM_PATH"`, `-DCMAKE_HIP_COMPILER="$ROCM_PATH/lib/llvm/bin/clang++"` and `-DCMAKE_HIP_ARCHITECTURES=<your gfx103x>`. Strata's `engine/cmake/hip_backend.cmake` sets `CMAKE_HIP_ARCHITECTURES` to `gfx1100` when it is not given, and a system `/usr/bin/hipcc` or clang found first can be mixed in; the binary then has no code for an RDNA 2 card and the engine refuses to start on it. After configuring, `grep -E '^(CMAKE_HIP_COMPILER|CMAKE_HIP_ARCHITECTURES|hip_DIR)' <build-dir>/CMakeCache.txt` must show paths under `$ROCM_PATH` and your architecture.
3. **`gfx1031` / `gfx1032` coverage differs by repository.** `torch-rdna2`, `seplab-rdna2-direct-hip` and `applio-rdna2-direct-hip` build `gfx1030;gfx1031;gfx1032` fat binaries by default. `rdna2-diffusion-sage-hip/build.sh` accepts only `GPU_ARCH=gfx1030` and exits otherwise. Strata builds for the architecture you name, but several RDNA 2 fast paths on its branch are gated at run time to exactly `gfx1030` (for example `verify_is_gfx1030()` in `engine/src/core/verify.cpp`), so `gfx1031` / `gfx1032` run the generic Wave32 kernels there.

## Step 1 — Decision router

Ask the user which goal they have if it is not clear. Pick exactly one track. For tracks 1 and 2, the linked repository has its own `AGENTS.md` with the full procedure; follow it.

| # | User goal | Repository and verified ref | Detailed procedure |
|---|---|---|---|
| 1 | PyTorch acceleration, ComfyUI, Wan 2.1 / 2.2 causal VAE decode | [`unixyo/torch-rdna2`](https://github.com/unixyo/torch-rdna2), tag `v0.4.0` (commit `6c7565b`; `main` pointed at the same commit when this file was written) | [`torch-rdna2/AGENTS.md`](https://github.com/unixyo/torch-rdna2/blob/main/AGENTS.md) |
| 2 | Local MoE LLM: Qwen4-35B-A3B `Q6_K` with a 384K configured context (speed measured up to 16,058 tokens, quality at about 128K; Inkling-2-Mini only on explicit request) | Engine [`unixyo/Strata`](https://github.com/unixyo/Strata/tree/research/qwen4-rdna2-20261204) branch `research/qwen4-rdna2-20261204` (head `ae1efb162` when this file was written) + recipe [`unixyo/strata-rdna2-gfx1030-recipe`](https://github.com/unixyo/strata-rdna2-gfx1030-recipe) `main` | [`strata-rdna2-gfx1030-recipe/AGENTS.md`](https://github.com/unixyo/strata-rdna2-gfx1030-recipe/blob/main/AGENTS.md) |
| 3 | Diffusion and 3DGS: Qwen-Image-2.1, MOSS-Image, Idol 3DGS; ComfyUI recipes | [`unixyo/rdna2-diffusion-sage-hip`](https://github.com/unixyo/rdna2-diffusion-sage-hip) `main` (`079c547` verified) + [`unixyo/rdna2-gfx1030-imagegen-recipes`](https://github.com/unixyo/rdna2-gfx1030-imagegen-recipes) `main` (`28050dc` verified) | Track 3 below |
| 4 | Music source separation and MIR: BS-Roformer, PolarFormer (PoPE), Mel-Band Roformer | [`unixyo/seplab-rdna2-direct-hip`](https://github.com/unixyo/seplab-rdna2-direct-hip) `main` (`d6b47a2` verified) | Track 4 below |
| 5 | RVC training and voice conversion with Applio | [`unixyo/applio-rdna2-direct-hip`](https://github.com/unixyo/applio-rdna2-direct-hip) `main` (`eed713f` verified) on stock [`IAHispano/Applio`](https://github.com/IAHispano/Applio) `1fd0250` | Track 5 below |

Version labels versus git refs: `torch-rdna2` has real tags (`v0.2.1`, `v0.3.0`, `v0.4.0`). The labels `v4.0` (diffusion), `v2.1` (seplab), `v6.2` / `v10` (Applio presets) are README release names, not git tags: `rdna2-diffusion-sage-hip` has only the tag `v3.0`, `seplab-rdna2-direct-hip` has no tags, and `applio-rdna2-direct-hip` has only `v7.0-rc1`. For those, clone `main` and record `git rev-parse HEAD`. If `main` has moved past the commit listed above, say so in the report.

In every command below, `$VENV` is the track's virtualenv that contains the ROCm PyTorch build.

### Track 1 — `torch-rdna2` (summary)

```bash
git clone --branch v0.4.0 https://github.com/unixyo/torch-rdna2.git && cd torch-rdna2
export MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1=0
export MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53=0
python3 -B scripts/build.py --jobs 6 --python "$VENV/bin/python"
"$VENV/bin/pip" install --no-build-isolation --no-deps -e .
"$VENV/bin/python" -B -m torch_rdna2 doctor
"$VENV/bin/python" -B -m unittest discover -s tests -v
```

Before building: `setuptools >= 77.0.3` in `$VENV` (the editable install reads `license = "MIT"` with `--no-build-isolation`), `Python.h` for the venv's Python, and a HIP 7 `hipcc` (`libamdhip64.so.7`). Do not point `ROCM_DEVICE_LIB_PATH` under `/home` or `/mnt`: the build records it in `results/build_manifest.json` and the privacy test then fails by design.

**Pass:** the build prints `[build] OK ... librdna2_kernels.so (... 3258 code objects ...)`; `doctor` prints `MIOpen gfx1030 guards OK: True` and a `GPU <n>: gfx103x ...` line for the selected card; the test run ends with `Ran 140 tests` and `OK` (no failures, errors or skips). Details, CPU-only checks and ComfyUI notes: [`torch-rdna2/AGENTS.md`](https://github.com/unixyo/torch-rdna2/blob/main/AGENTS.md).

### Track 2 — Strata Qwen4-35B-A3B (summary)

Default path: build the fork branch `research/qwen4-rdna2-20261204` (head `ae1efb162` when written) with `-DSTRATA_GEOMETRY=q4_lite` and the three explicit toolchain options from trap 2; pass the required gates; check the GGUF layout and tensor placement before converting; convert with the fork's own tools; generate the public-core config (no DFlash2 drafter); run the smoke script.

- Refs: `ae1efb162` is the default build; `cc0fa3709` (= `4e4ec7e28` + `patches/qwen4/0001..0007`, an ancestor of the head) is the tree the 2026-12-06 numbers were measured on, with DFlash2; `4e4ec7e28` is a merge commit that exists only on the fork and must be fetched from it.
- Supported model layouts: one `Q6_K` file (the layout run end to end), or exactly two shards with shard 2 holding only `per_layer_token_embd.weight`. The two-shard layout is contract-checked only: the recipe's check reads the headers, but no real two-shard file has been converted or served. `TRUNK_GGUF` and `PLE_GGUF` are separate absolute paths. Any other layout is not supported.
- Do **not** use the historical recipes (`v0.1.42` + `patches/engine` / `patches/serve`, `2af30ccaa` + `patches/v2`, `patches/inkling2`) unless the user asks for that model or version.
- The DFlash2 `selq4` pack, the `Sol62-v1` / `alesha_v3` loop adapters and the `qwen4-ko-filter` table are optional. If they are not present, leave their flags off.
- VRAM (16 / 12 / 8 GB) and RAM (64 / 32 GB) starting points, including `--kv-resident` and `--conversation-cache-slots 0`, are in the recipe's `AGENTS.md`. None of them is a measurement of the public core.

**Pass:** CTest reports `100% tests passed, 0 tests failed out of 15` with no skipped test; `native_expert_parity --synthetic q6_K/q6_K` (with `Q4KQ_PARITY_EMBD=2048 Q4KQ_PARITY_FF=512`) ends with `0 failures` and both `q6k_rdna2` lines `-> ok`; the smoke script, run with `GFX=<target gfx103x>`, ends with `SMOKE PASSED` within its 20-minute limit (a new server on a port the OS picked, `/health` with `"loaded": true`, the same instance before and after the chat request, the engine's GPU `0` being exactly `$GFX`, and an answer whose `choices[0].message.content` contains the expected word). On `gfx1031` / `gfx1032` the same gates apply; the `gfx1030`-only fast paths are not selected there, so record that those paths were not exercised. Full procedure: [`strata-rdna2-gfx1030-recipe/AGENTS.md`](https://github.com/unixyo/strata-rdna2-gfx1030-recipe/blob/main/AGENTS.md).

### Track 3 — Diffusion and 3DGS (`rdna2-diffusion-sage-hip` + `rdna2-gfx1030-imagegen-recipes`)

`gfx1030` only: `build.sh` exits with `ERROR: This validated build requires gfx1030` for any other `GPU_ARCH`.

**Required public gate** (public checkout plus the freshly built libraries only):

```bash
git clone https://github.com/unixyo/rdna2-diffusion-sage-hip.git && cd rdna2-diffusion-sage-hip
git rev-parse HEAD
export PYTHON_BIN="$VENV/bin/python"
GPU_ARCH=gfx1030 ./build.sh
"$PYTHON_BIN" -B - <<'EOF'
import sys, torch
sys.path.insert(0, "src")
import rdna2_cpp_loader, rdna2_hip_ops as hops
rdna2_cpp_loader.get_extension()
assert hops.library_metadata()["cpp_extension"]["hip_libraries_match_manifest"]
print("device:", torch.cuda.get_device_properties(0).gcnArchName)
torch.manual_seed(20261127)
a = torch.randint(-32, 32, (64, 8192), device="cuda", dtype=torch.int8)
w = torch.randint(-32, 32, (130, 8192), device="cuda", dtype=torch.int8)
sa = torch.rand(64, device="cuda") * 0.01
sb = torch.rand(130, device="cuda") * 0.01
y = hops.hip_int8_gemm_dequant(a, w, sa, sb, separate_fma=True)
assert y is not None
gemm_err = (y - (a.float() @ w.float().T) * (sa[:, None] * sb[None, :])).abs().max().item()
assert gemm_err < 1e-3, gemm_err
print(f"int8_gemm max_abs={gemm_err:.3e} ok")
for d in (64, 128):
    q = torch.randn(1, 2, 129, d, device="cuda", dtype=torch.float16)
    k = torch.randn(1, 2, 65, d, device="cuda", dtype=torch.float16)
    v = torch.randn_like(k)
    s = d ** -0.5
    ref = torch.matmul((torch.matmul(q.float(), k.float().transpose(-1, -2)) * s).softmax(-1), v.float())
    for name, fn, tol in (("flash", hops.hip_flash_attention, 1e-3), ("sage", hops.hip_sage_attention, 2e-2)):
        out = fn(q, k, v, s, False)
        assert out is not None and bool(torch.isfinite(out).all())
        e = out.float() - ref
        nrmse = (e.square().mean().sqrt() / (ref.square().mean().sqrt() + 1e-12)).item()
        assert nrmse <= tol, (name, d, nrmse)
        assert torch.equal(out, fn(q, k, v, s, False)), (name, d, "nondeterministic")
        print(f"{name} D{d} nrmse={nrmse:.6f} ok")
print("PUBLIC DIFFUSION SMOKE PASSED")
EOF
```

- Set `PYTHON_BIN` to the user's own ROCm PyTorch virtualenv. Do not copy the example paths from the repository README: `build.sh` otherwise falls back to a maintainer lab virtualenv and exits when it is missing, and the README's one-line form `PYTHON_BIN=... "$PYTHON_BIN" -B ...` expands `$PYTHON_BIN` before the assignment takes effect. Export it first, as above.
- **Pass:** `build.sh` prints five `Summary (...)` lines (`librdna2_attention_v3/v4`, `librdna2_diffusion`, `librdna2_idol_attention_v3`, `librdna2_sage_flash_d64_v2`; 330 kernels in total) with `vgpr_spills=0 sgpr_spills=0 scratch_gt0=0 warnings=0`, the C++ shim line, then `=== Build complete ===`; the smoke prints `PUBLIC DIFFUSION SMOKE PASSED` and exits `0`. The smoke reuses the repository's own acceptance criteria: INT8 GEMM `max_abs < 1e-3` against an FP32 reference (`bench/test_guards.py`), Flash `nrmse <= 0.001` and Sage `nrmse <= 0.02` against FP32 attention plus identical repeats (`bench/test_attention_v3.py`), and the loader's check that the shim and libraries match the fresh build manifest. On the maintainer's RX 6900 XT, run from a fresh clone of `079c547`, it printed `max_abs=0.000e+00`, Flash `0.000265` / `0.000266` and Sage `0.010864` / `0.011932`.
- The build rewrites the tracked file `results/v4_build/cpp_<abi>.json`; `git status` showing it modified is expected. Do not commit it.

**Internal reproduction only (not an install gate):** every `bench/test_*.py` (9 scripts) and the benchmark scripts call `ensure_upstream_readonly()` (`bench/upstream_readonly.py`). It expects three of the maintainer's internal lab checkouts at fixed locations (listed in that file) and `bwrap`, and on any other host stops with `bubblewrap is required for the upstream read-only contract` or `read-only upstream mount verification failed: {}`. In addition, `bench/test_gemm_v4_cpp.py` and `bench/test_idol_condition_cache.py` require `--out`, and `bench/test_p2_guards_and_abba.py` compares against the read-only `v3.0` `librdna2_diffusion.so` reference libraries. Do not run them as install checks, do not create stand-in lab directories, and do not patch the check. The end-to-end benchmarks (`bench/bench_qwen_e2e.py`, `bench/bench_moss_e2e.py`) additionally need model virtualenvs, ComfyUI and model weights.
- For ComfyUI workflows use `rdna2-gfx1030-imagegen-recipes`: read its `hardware.md` first, then the recipe README (`qwen-image/`, `moss-image/`, `minimax-h3/`). Each README lists the model's Hugging Face repository, pinned revision, size and SHA-256; get the user's approval before downloading. None of its scripts download anything unless you run a fetch script.

### Track 4 — Music source separation and MIR (`seplab-rdna2-direct-hip`)

Requires Python `>= 3.12` in `$VENV`: `librosa==1.0.0` declares `Requires-Python >=3.12`. Save this as `install-seplab.sh` and run `bash install-seplab.sh` in the work directory with `VENV` exported. It stops at the first failing step, so the tests never run after a failed build, a wrong checkout or a replaced `torch`:

```bash
#!/usr/bin/env bash
# SepLab: build, pinned third-party code, minimal packages, unit tests. Stops at the first failure.
set -euo pipefail
: "${VENV:?set VENV to the virtualenv of this track}"
PY="$VENV/bin/python"
MSST_REF=1d4b3c431b37de696b3795ed2018493aacba946f
POPE_REF=f306e51f4e12f64b6184bfc39b8b4529c4869e21
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else "STOP: SepLab needs Python >= 3.12 (librosa 1.0.0)")'
if [ -e seplab-rdna2-direct-hip ]; then echo "STOP: ./seplab-rdna2-direct-hip already exists" >&2; exit 1; fi
git clone https://github.com/unixyo/seplab-rdna2-direct-hip.git
cd seplab-rdna2-direct-hip
echo "seplab commit: $(git rev-parse HEAD)"
PYTHON_BIN="$PY" ./build.sh
git clone https://github.com/ZFTurbo/Music-Source-Separation-Training.git src/msst-main
git -C src/msst-main checkout --detach "$MSST_REF"
git clone https://github.com/lucidrains/PoPE-pytorch.git src/PoPE-pytorch
git -C src/PoPE-pytorch checkout --detach "$POPE_REF"
[ "$(git -C src/msst-main rev-parse HEAD)" = "$MSST_REF" ] || { echo "STOP: MSST is not at $MSST_REF" >&2; exit 1; }
[ "$(git -C src/PoPE-pytorch rev-parse HEAD)" = "$POPE_REF" ] || { echo "STOP: PoPE is not at $POPE_REF" >&2; exit 1; }
before=$("$PY" -c 'import torch; print(torch.__version__)')
"$PY" -m pip install --no-deps rotary-embedding-torch==0.9.2 torch-einops-utils==0.2.6
"$PY" -m pip install einops==0.8.2 beartype==0.23.1 einx==0.4.3 librosa==1.0.0
after=$("$PY" -c 'import torch; print(torch.__version__)')
[ "$before" = "$after" ] || { echo "STOP: pip replaced torch ($before -> $after)" >&2; exit 1; }
echo "torch unchanged: $after"
export MSST_ROOT="$PWD/src/msst-main" POPE_ROOT="$PWD/src/PoPE-pytorch"
export SEPLAB_VR_PYTHON=/nonexistent/seplab-cross-venv-disabled
"$PY" -B bench/test_seplab_ops.py
"$PY" -B bench/test_v2_new_ops.py
echo "SEPLAB CHECKS PASSED"
```

- `./build.sh` forwards to `hip/build.sh`, which builds `gfx1030;gfx1031;gfx1032` by default and ends with a zero-spill / zero-scratch / zero-warning / `<= 32 KiB` LDS gate.
- The tests import the MSST `bs_roformer` / `mel_band_roformer` modules, `PoPE_pytorch` and `rotary_embedding_torch`. The two checkouts are pinned to the commits the maintainer's verification used, and the package versions are the ones in the maintainer's verified venv. `rotary-embedding-torch` and `torch-einops-utils` declare `torch` as a dependency, so they are installed with `--no-deps`; the other four do not depend on `torch`. The checkouts are code only; no model checkpoint or audio file is needed.
- **Pass:** the script ends with `SEPLAB CHECKS PASSED`, after `build.sh`'s gate step and `ALL UNIT CHECKS PASSED!` from `bench/test_seplab_ops.py`. Both tests rewrite tracked files under `results/` (`v2_unit_ops_verification.json`, `v2_new_ops_verification.json`); do not commit them.
- **Conditional, separate check:** `bench/test_seplab_ops.py` also runs a cross-venv `audio-separator` test whenever `SEPLAB_VR_PYTHON` names an existing file, and when the variable is unset it looks for the maintainer's lab venv under the home directory (`test_seplab_ops.py:357-358`). The script therefore sets it to a path that cannot exist, which skips that test. Run it only on request, with `SEPLAB_VR_PYTHON` pointing to a separate venv that has `python-audio-separator`; otherwise report it as "not run".
- Full-song separation (`sep.sh`) needs user-supplied checkpoints and audio; run it only on request.

### Track 5 — Applio RVC (`applio-rdna2-direct-hip`)

`v6.2` is the default preset; `v7` / `v9` / `v10` are opt-in launcher flags (`./run-applio-hip.sh --v10`).

Never reuse an existing Applio or overlay checkout: `scripts/apply-to-vanilla-applio.sh` always copies the overlay over its target (`cp -a overlay/. <target>/`), and the overlay's `build.sh` rewrites its `build/` directory and manifests. Save this script as `install-applio.sh` and run `bash install-applio.sh` with `VENV` exported. The whole flow is one `set -euo pipefail` script: a refused path, a failed clone, a wrong commit, a dirty checkout or a failed overlay step ends it before `cd` and `./build.sh`. By default it creates a new, unique parent directory with `mktemp -d`; if you set `APPLIO_DIR` and `OVERLAY_DIR` yourself, both must be new absolute paths, and `mkdir` (which fails on an existing path) creates them before anything is cloned:

```bash
#!/usr/bin/env bash
# Fresh Applio + RDNA 2 overlay: refuse existing paths, create new ones, build, verify. Stops at the first failure.
set -euo pipefail
: "${VENV:?set VENV to the virtualenv of this track}"
[ -x "$VENV/bin/python" ] || { echo "STOP: $VENV/bin/python not found" >&2; exit 1; }
APPLIO_URL="${APPLIO_URL:-https://github.com/IAHispano/Applio.git}"
APPLIO_COMMIT=1fd0250006512103eeec7c6c61d2dd59824533b5
OVERLAY_URL="${OVERLAY_URL:-https://github.com/unixyo/applio-rdna2-direct-hip.git}"
if [ -z "${APPLIO_DIR:-}" ] && [ -z "${OVERLAY_DIR:-}" ]; then
  mkdir -p "$HOME/rdna2-ai"
  BASE=$(mktemp -d "$HOME/rdna2-ai/applio.XXXXXX")
  APPLIO_DIR="$BASE/Applio" OVERLAY_DIR="$BASE/applio-rdna2-direct-hip"
fi
: "${APPLIO_DIR:?set both APPLIO_DIR and OVERLAY_DIR, or neither}" "${OVERLAY_DIR:?set both APPLIO_DIR and OVERLAY_DIR, or neither}"
for d in "$APPLIO_DIR" "$OVERLAY_DIR"; do
  case "$d" in /*) ;; *) echo "STOP: $d is not an absolute path" >&2; exit 1 ;; esac
  if [ -e "$d" ] || [ -L "$d" ]; then echo "STOP: $d already exists; refusing to reuse or modify it" >&2; exit 1; fi
done
mkdir -p "$(dirname "$APPLIO_DIR")" "$(dirname "$OVERLAY_DIR")"
mkdir "$APPLIO_DIR" "$OVERLAY_DIR"
git clone "$APPLIO_URL" "$APPLIO_DIR"
git -C "$APPLIO_DIR" checkout --detach "$APPLIO_COMMIT"
[ "$(git -C "$APPLIO_DIR" rev-parse HEAD)" = "$APPLIO_COMMIT" ] || { echo "STOP: Applio HEAD is not $APPLIO_COMMIT" >&2; exit 1; }
[ -z "$(git -C "$APPLIO_DIR" status --porcelain)" ] || { echo "STOP: the fresh Applio checkout is not clean" >&2; exit 1; }
git clone "$OVERLAY_URL" "$OVERLAY_DIR"
echo "overlay commit: $(git -C "$OVERLAY_DIR" rev-parse HEAD)"
"$OVERLAY_DIR/scripts/apply-to-vanilla-applio.sh" "$APPLIO_DIR"
cd "$OVERLAY_DIR"
APPLIO_DIR="$APPLIO_DIR" PYTHON_BIN="$VENV/bin/python" ./build.sh
APPLIO_DIR="$APPLIO_DIR" "$VENV/bin/python" bench/verify_v62_ops.py
echo "APPLIO OVERLAY BUILT AND VERIFIED: $APPLIO_DIR $OVERLAY_DIR"
```

- `build.sh` defaults `APPLIO_DIR` to a maintainer path and `PYTHON_BIN` to `$APPLIO_DIR/.venv-rocm10/bin/python`; the script passes both. The build and `bench/verify_v62_ops.py` need only the ROCm PyTorch in `$VENV` and the overlay's own modules. To run Applio itself afterwards (WebUI, training), install its requirements into `$VENV` without letting pip replace the ROCm PyTorch build: record `"$VENV/bin/python" -c "import torch; print(torch.__version__)"` before and after, and stop if it changed. Follow the repository's `INSTALL.md` for details.
- A failed run leaves the directories it created; the next run refuses them instead of reusing them. Inspect them before deleting anything.
- **Pass:** the script ends with `APPLIO OVERLAY BUILT AND VERIFIED`, which it reaches only after `build.sh` exited `0` past its spill/scratch/warning audit (`bench/v10_verify_build.py` writes `results/v10/build_manifest.json`) and `bench/verify_v62_ops.py` exited `0`; run it on an idle GPU. `bench/run_v7_gates.sh` is a long formal ABBA gate; run it only on request. Training or conversion needs user data and is not part of the install check.

## Step 2 — Known RDNA 2 pitfalls and recovery

| Symptom | Cause | Recovery |
|---|---|---|
| `torch.cuda.is_available()` is `False` | User not in `render` / `video`, or a CPU / CUDA PyTorch build in the venv | Step 0 hard stop; reinstall a ROCm build in the venv |
| `hipErrorNoBinaryForGpu`, "invalid device function", or Strata stopping at start with the build's architecture list | Binary compiled for another architecture (Strata's `gfx1100` default, an override, or the wrong compiler) | Reconfigure in a fresh build directory with explicit architecture and compiler (trap 2) |
| Wrong NORMAL / FP32 convolution results from MIOpen | Two MIOpen solvers return wrong results on `gfx1030` | `export MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1=0 MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53=0` ([catalog](RDNA2_OP_CATALOG_KO.md) §4.3) |
| `torch._int_mm` fails with `HIPBLAS_STATUS_INVALID_VALUE`, logs mention `TensileLibrary_lazy_gfx1030.dat` | hipBLASLt ships no `gfx1030` INT8 kernels | Use the repositories' own INT8 paths; do not swap ROCm libraries |
| Flash / memory-efficient SDPA silently falls back to the math backend | Stock PyTorch has no such kernels for `gfx1030` | Expected; `torch-rdna2`'s explicit hook or the recipe flags address it |
| Triton errors after an upgrade | Triton 3.9 removed RDNA 2 support; 3.8 is the last release that supports it | Keep Triton `3.8.x` in the venv |
| `torchaudio` nightly fails to load (missing symbol `torch_exception_get_what_without_backtrace`) | Mismatched nightly build | Follow the per-recipe workaround in `rdna2-gfx1030-imagegen-recipes/hardware.md` |
| Training kernels 1.5–2x slower with `spawn` DataLoader workers | Each worker re-imports and opens its own HIP queues | `HIP_VISIBLE_DEVICES=-1` in workers after the context exists ([guide](rdna2-ops/RDNA2_OPTIMIZATION_GUIDE_KO.md) §9.21; Applio's overlay does this) |
| Strata: pinned host allocation fails although RAM is free | Large pinned allocations can fail on ROCm | `--mmap-experts`; the engine also falls back to mmap by itself when RAM is short |
| Strata: multi-second GPU pauses (KFD) on long sessions, or swap-thrash watchdog aborts | PCIe KV streaming pauses; host RAM pressure from the conversation cache | `--kv-resident 40960` and `--conversation-cache-slots 0`, as the recipe used for long multi-session 384K serving |
| Desktop apps or the compositor killed while a model loads | The card also drives the desktop and VRAM runs out | Raise `--vram-reserve-mib` (Strata's docs give `3072` as an example) or close other GPU users |
| A build gate reports spills, scratch or warnings | Toolchain differs from the verified one | Report it with the exact log lines; do not edit kernels or loosen the gate |
| `pip install -r requirements.txt` (ComfyUI, Applio) replaces torch | Unpinned `torch` in third-party requirements | Install the ROCm build first and keep it; install the rest without replacing torch |
| `torch-rdna2`: `test_license_hygiene.py` reports `LOCAL_PATH(...)` in `results/build_manifest.json` after a successful build | `ROCM_DEVICE_LIB_PATH` pointed under `/home` or `/mnt`; the build records it in the manifest | Unset it (a user-local ROCm's own `hipcc` finds its device libraries), rebuild, rerun the test. Do not relax the test, and never commit a locally built manifest |
| Strata: `/health` answers but the model is not ready, or an old server answers | `/health` returns HTTP 200 with `"loaded": false` while loading; a fixed port can reach another server | Use the recipe's smoke script: free port, new PID, `"loaded": true`, answer text check |
| A results file mentions a host-wide setting (for example `sudo sysctl -w vm.compaction_proactiveness=0`) | Maintainer's untested experiment note | Not an install or recovery step. Do not change `sysctl` or other host-wide settings unless the user explicitly asks |

## Step 3 — Completion contract

A finished build is not a finished task. Report completion only after the track's verification gate has run on the user's GPU and you have read its output.

Skip policy, the same for every track and card: a **required** test that is skipped counts as failed. A **conditional** check (for example SepLab's cross-venv `audio-separator` test, or the internal Diffusion suites) that did not run is reported as "not run", never as passed. On `gfx1031` / `gfx1032`, a required test that passes only through a generic path (because a fast path is gated to `gfx1030`) is reported as passed together with that limitation.

The final report must contain:

1. **Host:** OS and kernel, GPU architecture and the device index you used, VRAM, RAM, ROCm / HIP version, `hipcc` path and version, PyTorch version (if any).
2. **What was installed:** each repository URL, ref and the exact commit (`git rev-parse HEAD`), install locations, and the virtualenv path.
3. **Commands run**, in order.
4. **Gate output:** quote the summary lines (for example the build gate counts, `Ran 140 tests` / `OK`, `PUBLIC DIFFUSION SMOKE PASSED`, `100% tests passed, 0 tests failed out of 15`, the `/health` response).
5. **Not verified:** everything skipped and why (end-to-end benchmarks, optional or private assets, cards other than `gfx1030`).
6. **Deviations** from this file and the reason for each.

Do not:

- present the repositories' speedups as results on the user's machine unless you measured them on it;
- disable, loosen or skip a gate, or count a skipped test as passed;
- use `sudo` for anything the user did not explicitly approve;
- retry a failing step more than once for a transient error. On a real failure, stop at the first failing gate, quote the exact error lines, say what you ruled out and what would decide the cause.

## Background reading

- [`RDNA2_OP_CATALOG_KO.md`](RDNA2_OP_CATALOG_KO.md): operator-by-operator status on `gfx1030` (Korean).
- [`rdna2-ops/RDNA2_OPTIMIZATION_GUIDE_KO.md`](rdna2-ops/RDNA2_OPTIMIZATION_GUIDE_KO.md): procedures, acceptance criteria and per-experiment records (Korean).
- [`README.md`](README.md): summary of results and the related repositories.
