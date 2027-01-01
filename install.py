"""ComfyUI Manager post-install hook: build the Tela runtime from source on aarch64.

Tela publishes no aarch64 release asset — its release builds are x86_64 only — so there is
nothing usable to download on ARM. This installer therefore clones the pinned tag, applies
`tela-spark-patch/engine-abi5-adaln-full.patch`, and builds it — which is the only way to get a
runtime on this architecture that can actually do what this pack needs.

The patch is not optional. Stock v0.5.1 does not register `adaln_proj.linear` as a LoRA target
(so the fusion turbo LoRA will not load), carries a single standalone `audio` field in ABI 4
(so `ref_audio_0..N` is impossible), and caps Spark at 131,072 rows (so a 1080p remake runs
dense). See `tela-spark-patch/ENGINE_PATCHES.md`.

It deliberately supports **only** Linux aarch64. On any other platform it does nothing and says
so, rather than downloading an x86_64 archive that could never run.
"""

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path


# The files the pack needs at runtime. Matches the layout `cmake --install` produces:
# bin/tela, lib/libh3.so, plus the bundled tokenizer, act scales and default preset.
REQUIRED_COMMON_FILES = (
    "assets/qwen2-tokenizer/vocab.json",
    "assets/qwen2-tokenizer/merges.txt",
    "assets/h3-act-scales.safetensors",
    "presets/default.txt",
    # The header is part of the runtime contract, not an extra: the ctypes worker computes its
    # struct layout from it, so a runtime whose header disagrees with its library silently reads
    # past cfg_scale into the wrong place.
    "include/h3/engine.h",
)
REQUIRED_LINUX_FILES = ("bin/tela", "lib/libh3.so", *REQUIRED_COMMON_FILES)

AARCH64_MACHINES = {"aarch64", "arm64"}

# Upstream's `native/CMakeLists.txt` declares cmake_minimum_required(VERSION 3.28). An older CMake
# fails at configure with a message that blames the wrong thing, so the floor is checked here.
MINIMUM_CMAKE = (3, 28)

# Where each model widget's files live in ComfyUI's model tree, for the environment report.
MODEL_FOLDERS = {
    "checkpoint": "diffusion_models",
    "text_encoder": "text_encoders",
    "video_vae": "vae",
    "audio_vae": "vae",
    "lora": "loras",
}
# Tela decodes in int8 only; the sampler names this build as the decoder whenever the chosen VAE is
# not an int8 build, so a machine needs it as much as the files the examples name.
INT8_VIDEO_VAE = "minimax_h3_video_vae_int8_convrot.safetensors"

# The engine patch this pack depends on. Upstream v0.5.1 cannot load the fusion turbo LoRA
# (it does not register adaln_proj.linear as a LoRA target), cannot take more than one standalone
# reference audio (ABI 4 had a single `audio` field), and mis-sizes the single-block staging buffer
# under a LoRA. Without this file a fresh install builds a runtime that fails on all three.
ENGINE_PATCH = Path(__file__).resolve().parent / "tela-spark-patch" / "engine-abi5-adaln-full.patch"

# Written into a runtime after a build: the engine patch's hash and the commit it is applied to. An
# existing runtime is reused only while its stamp equals the current one, so a pulled engine patch
# reaches the machine without the runtime folder being deleted by hand.
ENGINE_STAMP = "tela-spark-engine.txt"

STALE_RUNTIME = "The runtime was not built from the engine patch this pack ships now."

# Tela's own documented build, with one departure this tree forces.
#
# `native` runs a try_compile with SOURCE_FROM_CONTENT, which fails on cmake 3.28.3 with
# "No <bindir> specified". Passing the architecture explicitly skips that probe, so it is never
# left to CMake's own detection.
#
# TELA_CUDA_ARCH overrides it ("89" for Ada, "90" for Hopper, "100" for Blackwell datacenter).
# Without it the pack asks torch for the capability of the first visible CUDA device and builds
# for that; when torch is not importable the flag is omitted and CMake's detection is used.
def _cuda_arch():
    arch = os.environ.get("TELA_CUDA_ARCH", "").strip()
    if arch:
        return arch
    try:
        import torch
        major, minor = torch.cuda.get_device_capability(0)
        return f"{major}{minor}"
    except Exception:
        return None


def configure_args(arch):
    """CMake configure arguments for the native build, with `arch` pinned when it is known."""
    args = ["-S", "native", "-B", "build", "-DCMAKE_BUILD_TYPE=Release"]
    if arch:
        args.append(f"-DCMAKE_CUDA_ARCHITECTURES={arch}")
    return args


# Four build jobs finish reliably where one job per core can run out of memory part-way through
# this tree, so cap rather than follow os.cpu_count().
MAX_BUILD_JOBS = 4

BUILD_TIMEOUT = 4 * 60 * 60  # a cold build is long; do not let it hang forever


def load_runtime_release(root):
    """Return the source-build spec on Linux aarch64, otherwise None.

    Returning None is what makes `backend.find_executable()` fall through to
    `TELA_EXECUTABLE`, which is the intended escape hatch on every other platform.
    """
    if sys.platform != "linux" or platform.machine().lower() not in AARCH64_MACHINES:
        return None
    release = json.loads((root / "runtime_release.json").read_text(encoding="utf-8"))
    return {"version": release["version"], **release["source"]}


def runtime_directory(runtime_root, release):
    return runtime_root / release.get("directory", f"tela-{release['version']}")


def is_complete(directory, required=REQUIRED_LINUX_FILES):
    return all((directory / name).is_file() for name in required)


def engine_stamp(release):
    """What a runtime must have been built from: the engine patch as shipped, and the commit it goes on."""
    digest = hashlib.sha256(ENGINE_PATCH.read_bytes()).hexdigest()
    return f"{digest}  {release.get('commit')}"


def _engine_is_current(runtime, release):
    """False unless the runtime carries the stamp of the engine patch this pack ships now.

    A runtime built before stamps existed has none, so nothing is known about what it was built from.
    """
    try:
        return (runtime / ENGINE_STAMP).read_text(encoding="utf-8") == engine_stamp(release)
    except OSError:
        return False


def _run(command, *, cwd=None, env=None):
    print(f"[Tela-Spark] $ {' '.join(str(part) for part in command)}", flush=True)
    result = subprocess.run(command, cwd=cwd, env=env, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"command failed with exit {result.returncode}: {command[0]}")


def _cuda_environment():
    """Make nvcc reachable for CMake without requiring the user to export CUDA_HOME.

    The toolkit is commonly installed at /usr/local/cuda without being put on PATH, and CMake's
    CUDA language check fails early if it cannot find nvcc.
    """
    env = dict(os.environ)
    cuda_home = env.get("CUDA_HOME") or ("/usr/local/cuda" if Path("/usr/local/cuda").is_dir() else None)
    if cuda_home:
        env.setdefault("CUDA_HOME", cuda_home)
        env["PATH"] = f"{cuda_home}/bin:{env.get('PATH', '')}"
    return env


def _require_tool(name, hint):
    if shutil.which(name) is None:
        raise RuntimeError(f"{name} is required to build Tela but was not found on PATH. {hint}")


def _require_cmake(env):
    """Refuse a CMake older than upstream's own floor, naming the real requirement."""
    result = subprocess.run(["cmake", "--version"], env=env, check=False,
                            capture_output=True, text=True)
    match = re.search(r"cmake version (\d+)\.(\d+)", result.stdout or "")
    if match is None:
        raise RuntimeError(
            "could not read the CMake version from `cmake --version`. Install CMake "
            f"{MINIMUM_CMAKE[0]}.{MINIMUM_CMAKE[1]} or newer, then re-run."
        )
    found = (int(match.group(1)), int(match.group(2)))
    if found < MINIMUM_CMAKE:
        raise RuntimeError(
            f"CMake {found[0]}.{found[1]} is installed, but Tela's native/CMakeLists.txt requires "
            f"{MINIMUM_CMAKE[0]}.{MINIMUM_CMAKE[1]} or newer. Install a newer CMake, then re-run."
        )


def _existing_generator(source):
    """The generator a previous configure of `source/build` chose, or None."""
    cache = source / "build" / "CMakeCache.txt"
    if not cache.is_file():
        return None
    for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("CMAKE_GENERATOR:INTERNAL="):
            return line.split("=", 1)[1].strip() or None
    return None


def _generator_args(source):
    """CMake generator arguments, reusing whatever an existing build tree already uses.

    Passing a different generator to a build directory that already holds a CMakeCache.txt is a
    hard CMake error, so an existing tree wins over preference. Otherwise Ninja, then Makefiles.
    """
    existing = _existing_generator(source)
    if existing:
        return ["-G", existing], existing
    if shutil.which("ninja"):
        return ["-G", "Ninja"], "Ninja"
    if shutil.which("make") or shutil.which("gmake"):
        return [], "Unix Makefiles"
    raise RuntimeError(
        "neither ninja nor make is available, so CMake has nothing to build with. "
        "Install one (pipx install ninja, or apt install ninja-build), then re-run."
    )


def _probe_patch(source, env, *, reverse=False):
    command = ["git", "apply", "--check"]
    if reverse:
        command.append("--reverse")
    command.append(str(ENGINE_PATCH))
    return subprocess.run(command, cwd=source, env=env, check=False,
                          capture_output=True, text=True)


def _apply_engine_patch(source, env, release):
    """Apply the engine patch, recovering from a tree an older patch revision left behind.

    A source tree patched by an earlier revision of this file matches neither the patch nor its
    reverse, and refusing to build there leaves the user unable to replace a runtime they already
    have. Resetting the tracked files is safe: the tree is a clone of the pinned commit and the
    patch is the only thing meant to be in it. `build/` is kept so an incremental compile survives.
    """
    print(f"[Tela-Spark] Applying {ENGINE_PATCH.name}.", flush=True)
    if not ENGINE_PATCH.is_file():
        raise RuntimeError(
            f"the engine patch is missing: {ENGINE_PATCH}. This pack needs it to load the "
            f"fusion turbo LoRA, to accept more than one reference audio, and to size the "
            f"staging buffer correctly under a LoRA."
        )

    probe = _probe_patch(source, env)
    if probe.returncode == 0:
        _run(["git", "apply", str(ENGINE_PATCH)], cwd=source, env=env)
        return "applied"

    # Already applied, or upstream moved. Either way the build must not silently produce
    # an unpatched runtime, so make the ambiguity visible.
    if _probe_patch(source, env, reverse=True).returncode == 0:
        print("[Tela-Spark] Engine patch already present in the source.", flush=True)
        return "already-applied"

    print("[Tela-Spark] The source tree matches neither the patch nor its reverse — resetting the "
          "tracked files to the pinned commit and retrying.", flush=True)
    _run(["git", "checkout", "--", "."], cwd=source, env=env)
    _run(["git", "clean", "-fdq", "-e", "build"], cwd=source, env=env)
    probe = _probe_patch(source, env)
    if probe.returncode == 0:
        _run(["git", "apply", str(ENGINE_PATCH)], cwd=source, env=env)
        return "applied-after-reset"
    raise RuntimeError(
        f"the engine patch does not apply to {release['version']}, even from a clean tree: "
        f"{(probe.stderr or '').strip()[:300]}. Rebase tela-spark-patch/{ENGINE_PATCH.name} "
        f"onto the new tag before building."
    )


def _verify_runtime(runtime, env):
    """Start the runtime once, so a bin/library ABI mismatch fails here and not mid-render.

    `bin/tela` and `lib/libh3.so` carry the ABI version independently. `cmake --install` writes
    both, but a half-copied runtime reports ABI 4 from the CLI against an ABI 5 library, and the
    worker then rejects the very runtime it just built.
    """
    executable = runtime / "bin" / "tela"
    if not executable.is_file():
        raise RuntimeError(f"the runtime has no bin/tela: {executable}")
    try:
        result = subprocess.run([str(executable), "--version"], env=env, check=False,
                                capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{executable} --version did not return within 180 s") from None
    reported = ((result.stdout or "") + (result.stderr or "")).strip()
    if result.returncode != 0:
        raise RuntimeError(
            f"the built runtime does not start ({executable} --version exited "
            f"{result.returncode}): {reported[:300] or '(no output)'}"
        )
    if "abi v5" not in reported:
        raise RuntimeError(
            f"the built runtime reports {reported[:120]!r}, expected ABI 5. bin/tela and "
            f"lib/libh3.so are from different builds — reinstall the whole runtime."
        )
    print(f"[Tela-Spark] Runtime reports: {reported.splitlines()[0] if reported else '(no output)'}",
          flush=True)


def _example_nodes(graph):
    """Every node of a saved workflow, including those inside its subgraph definitions."""
    yield from graph.get("nodes", [])
    for subgraph in (graph.get("definitions") or {}).get("subgraphs", []):
        yield from subgraph.get("nodes", [])


def _examples(root):
    """(filename, graph) for every bundled example workflow that parses."""
    for path in sorted((root / "example_workflow").glob("*.json")):
        try:
            yield path.name, json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue


def _example_requirements(root):
    """The model files the bundled example workflows name, as (folder, filename) pairs.

    Read from the workflows rather than hardcoded, so this report cannot drift from what the
    examples actually ask for.
    """
    required = set()
    for _name, graph in _examples(root):
        for node in _example_nodes(graph):
            named = node.get("widgets_values_named")
            if not isinstance(named, dict):
                continue
            for key, folder in MODEL_FOLDERS.items():
                value = named.get(key)
                if isinstance(value, str) and value and value != "none":
                    required.add((folder, value))
                    if key == "video_vae" and "int8" not in value.lower():
                        required.add((folder, INT8_VIDEO_VAE))
    return sorted(required)


def _warn_environment(root):
    """Report what a fresh machine is missing, without ever failing the install.

    None of this is needed to build the runtime, so every line is informational: ffmpeg is needed
    by the MC: Build Canvas and MC: Build mask nodes at render time, the two ComfyUI core modules by the bundled
    examples, and the weights by any render at all.
    """
    comfyui = root.parent.parent
    print("[Tela-Spark] Environment check:", flush=True)

    missing_media = [name for name in ("ffmpeg", "ffprobe") if shutil.which(name) is None]
    if missing_media:
        print(f"[Tela-Spark]   {', '.join(missing_media)} not on PATH — the MC: Build Canvas and "
              f"MC: Build mask nodes need them. Install ffmpeg.", flush=True)
    else:
        print("[Tela-Spark]   ffmpeg/ffprobe: found", flush=True)

    core = [name for name in ("nodes_minimax_h3.py", "nodes_resolution.py")
            if not (comfyui / "comfy_extras" / name).is_file()]
    if core:
        print(f"[Tela-Spark]   ComfyUI is missing {', '.join(core)} — the bundled example workflows "
              f"need Empty MiniMax H3 AV Latent (and, for FL2VA, Resolution Selector). Update ComfyUI.", flush=True)
    else:
        print("[Tela-Spark]   ComfyUI core nodes for the examples: found", flush=True)

    required = _example_requirements(root)
    if required:
        missing = [(folder, name) for folder, name in required
                   if not (comfyui / "models" / folder / name).is_file()]
        if missing:
            print(f"[Tela-Spark]   {len(missing)} of {len(required)} model files the examples name are "
                  f"not in {comfyui / 'models'}:", flush=True)
            for folder, name in missing:
                print(f"[Tela-Spark]     {folder}/{name}", flush=True)
            print("[Tela-Spark]   (expected if you use extra_model_paths.yaml — this reads only "
                  "ComfyUI's default model folders.)", flush=True)
        else:
            print(f"[Tela-Spark]   model files for the examples: all {len(required)} found", flush=True)

    missing_inputs = [f"example_workflow/{name}" for name in
                      ("reference_image.png", "reference_last_frame.png", "example_voice.wav")
                      if not (comfyui / "input" / name).is_file()]
    if missing_inputs:
        print(f"[Tela-Spark]   copy {' '.join(missing_inputs)} into {comfyui / 'input'} "
              f"before running the examples.", flush=True)


def build_runtime(runtime_root, release, source_root=None):
    """Clone the pinned tag into `tela/`, build it, and install into `.runtime/<directory>`.

    `source_root` defaults to `<plugin>/tela`, which is where the source tree persists between runs;
    pass it explicitly to build somewhere else. The tree's contents are upstream's and gitignored,
    so the repository still redistributes no Tela code.
    """
    destination = runtime_directory(runtime_root, release)
    if is_complete(destination) and _engine_is_current(destination, release):
        print(f"[Tela-Spark] Runtime already prepared: {destination}", flush=True)
        _verify_runtime(destination, env=_cuda_environment())
        return destination
    if is_complete(destination):
        print(f"[Tela-Spark] {STALE_RUNTIME} Rebuilding.", flush=True)

    _require_tool("git", "Install git, then re-run.")
    _require_tool("cmake", "Install CMake 3.28 or newer, then re-run.")
    _require_tool("nvcc", "Install the CUDA toolkit (nvcc), then re-run. It is commonly at /usr/local/cuda.")

    env = _cuda_environment()
    _require_cmake(env)
    runtime_root.mkdir(parents=True, exist_ok=True)

    # The source tree lives in the plugin folder and PERSISTS between runs, so a rebuild does not
    # re-clone and `tela/build/` survives for incremental compiles. Its contents are upstream's and
    # are gitignored, so the repository still redistributes no Tela code.
    #
    # The default is derived from this file's location, NOT from runtime_root: a caller that passes
    # some other runtime root (the tests use a temp folder) must not have a `tela` sibling of it
    # deleted, and this function removes the folder before cloning into it.
    source = source_root if source_root is not None else Path(__file__).resolve().parent / "tela"
    if (source / ".git").is_dir():
        print(f"[Tela-Spark] Reusing the existing source tree at {source}.", flush=True)
    else:
        # A partially-written folder from an interrupted clone would make `git clone` fail, so
        # clear it rather than leaving the user to work out why.
        if source.exists():
            shutil.rmtree(source)
        source.parent.mkdir(parents=True, exist_ok=True)
        print(f"[Tela-Spark] Cloning Tela {release['version']} from {release['url']}", flush=True)
        _run(["git", "clone", "--depth", "1", "--branch", release["version"], release["url"], str(source)], env=env)

    # A tag can be moved upstream, and the patch was made against one specific tree. Verify the
    # commit rather than trusting the tag name, so a moved tag fails here instead of producing a
    # runtime the nodes were never written against.
    expected = release.get("commit")
    if expected:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=source, env=env,
                              check=False, capture_output=True, text=True).stdout.strip()
        if head != expected:
            raise RuntimeError(
                f"{source} is at {head or '(unknown)'}, but the engine patch was made against "
                f"{expected}. Delete the folder to re-clone, or rebase tela-spark-patch/{ENGINE_PATCH.name} "
                f"onto the tree you have."
            )
        print(f"[Tela-Spark] Source is at the pinned commit {head[:12]}.", flush=True)

    # The pack cannot work on stock upstream. Apply the engine patch before configuring, so the
    # runtime that gets built is the one the nodes were written against.
    _apply_engine_patch(source, env, release)

    generator_args, generator = _generator_args(source)
    arch = _cuda_arch()
    print(f"[Tela-Spark] Configuring with {generator}"
          f"{f' for CUDA architecture {arch}.' if arch else '.'}", flush=True)
    _run(["cmake", *configure_args(arch), *generator_args], cwd=source, env=env)

    print("[Tela-Spark] Building. This takes a while on a cold machine.", flush=True)
    jobs = str(min(os.cpu_count() or MAX_BUILD_JOBS, MAX_BUILD_JOBS))
    result = subprocess.run(["cmake", "--build", "build", "--parallel", jobs], cwd=source, env=env,
                            check=False, timeout=BUILD_TIMEOUT)
    if result.returncode != 0:
        raise RuntimeError(f"cmake --build failed with exit {result.returncode}")

    # Stage inside .runtime so a half-written install never becomes the destination.
    staged = runtime_root / f".staging-{destination.name}"
    if staged.exists():
        shutil.rmtree(staged)
    print("[Tela-Spark] Installing.", flush=True)
    _run(["cmake", "--install", "build", "--prefix", str(staged)], cwd=source, env=env)

    # The runtime header must carry the same ABI as the library. Upstream's header ships ABI 4
    # while the patched library reports ABI 5, so a caller reading the header would compute the
    # wrong struct layout and every read past cfg_scale would land in the wrong place.
    source_header = source / "native" / "include" / "h3" / "engine.h"
    header = staged / "include" / "h3" / "engine.h"
    if source_header.is_file():
        header.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_header, header)

    # Prove the header really is the patched one rather than trusting the copy.
    if header.is_file():
        text = header.read_text(encoding="utf-8", errors="replace")
        if "H3_ABI_VERSION" in text and "5u" not in text.split("H3_ABI_VERSION")[1][:12]:
            raise RuntimeError(
                "the installed runtime header still declares an older ABI. The engine patch "
                "did not reach native/include/h3/engine.h, so the ctypes worker would compute "
                "the wrong struct layout."
            )

    (staged / ENGINE_STAMP).write_text(engine_stamp(release), encoding="utf-8")

    if not is_complete(staged):
        missing = [name for name in REQUIRED_LINUX_FILES if not (staged / name).is_file()]
        raise RuntimeError(
            "the build succeeded but the install is missing required files: " + ", ".join(missing)
        )

    if destination.exists():
        if destination.is_dir() and not destination.is_symlink():
            shutil.rmtree(destination)
        else:
            destination.unlink()
    try:
        staged.rename(destination)
    except OSError:
        if not is_complete(destination):
            raise

    _verify_runtime(destination, env=env)
    print(f"[Tela-Spark] Runtime ready: {destination}", flush=True)
    return destination


def main(*, offline_only=False):
    root = Path(__file__).resolve().parent
    release = load_runtime_release(root)
    if release is None:
        if not offline_only:
            print(
                "[Tela-Spark] Automatic runtime setup supports Linux aarch64 only "
                f"(this machine is {sys.platform}/{platform.machine()}). "
                "Set TELA_EXECUTABLE to an installed Tela runtime.",
                flush=True,
            )
        return 0

    if offline_only:
        # Nothing to do at startup: building needs the network, and the Manager hook is the
        # right place for it. `backend.find_executable()` reports a missing runtime clearly.
        runtime_root = root / ".runtime"
        runtime = runtime_directory(runtime_root, release)
        if is_complete(runtime):
            if not _engine_is_current(runtime, release):
                print(f"[Tela-Spark] {STALE_RUNTIME} Run `python install.py` from the plugin folder "
                      "to rebuild it.", flush=True)
            return 0
        print(
            "[Tela-Spark] Tela runtime is not built yet. Run `python install.py` from the plugin "
            "folder, or set TELA_EXECUTABLE to an existing runtime.",
            flush=True,
        )
        return 0

    try:
        build_runtime(root / ".runtime", release)
    except Exception as error:
        arch = _cuda_arch()
        arch_flag = f" -DCMAKE_CUDA_ARCHITECTURES={arch}" if arch else ""
        print(f"[Tela-Spark] Runtime setup failed: {error}", file=sys.stderr, flush=True)
        print(
            "[Tela-Spark] Build Tela manually and point the pack at it. The engine patch is NOT "
            "optional — stock upstream cannot load the fusion turbo LoRA and cannot take more "
            "than one reference audio:\n"
            f"  git clone --depth 1 --branch {release['version']} {release['url']}\n"
            f"  git -C <clone> apply {ENGINE_PATCH}\n"
            f"  cmake -S native -B build -DCMAKE_BUILD_TYPE=Release{arch_flag}\n"
            "  cmake --build build --parallel 4 && cmake --install build --prefix <prefix>\n"
            "  export TELA_EXECUTABLE=<prefix>/bin/tela",
            file=sys.stderr,
            flush=True,
        )
        return 1
    _warn_environment(root)
    return 0


def _status(root):
    """Report whether the runtime is built and what the environment is missing. Builds nothing."""
    print(f"[Tela-Spark] Pack: {root}", flush=True)
    release = load_runtime_release(root)
    if release is None:
        print(f"[Tela-Spark] Automatic runtime setup supports Linux aarch64 only "
              f"(this machine is {sys.platform}/{platform.machine()}). "
              f"Set TELA_EXECUTABLE to an installed Tela runtime.", flush=True)
    else:
        destination = runtime_directory(root / ".runtime", release)
        if is_complete(destination):
            print(f"[Tela-Spark] Runtime: {destination}", flush=True)
            if not _engine_is_current(destination, release):
                print(f"[Tela-Spark] {STALE_RUNTIME} Run install.py to rebuild it.", flush=True)
            try:
                _verify_runtime(destination, env=_cuda_environment())
            except Exception as error:
                print(f"[Tela-Spark] Runtime check failed: {error}", file=sys.stderr, flush=True)
                return 1
        else:
            print(f"[Tela-Spark] Runtime not built — run install.py to build "
                  f"{release['version']} from source.", flush=True)
    _warn_environment(root)
    return 0


if __name__ == "__main__":
    if "--check" in sys.argv[1:]:
        sys.exit(_status(Path(__file__).resolve().parent))
    sys.exit(main())
