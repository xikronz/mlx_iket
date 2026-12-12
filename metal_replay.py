"""Collect GPU replay data with Xcode's gpudebug and decode it with iket_decode.m."""

import os
from pathlib import Path
import plistlib
import subprocess
import tempfile

from instruments import xcode_environment


DECODER = Path(__file__).with_name("iket_decode.m")
GPU_STATES = ("default", "low", "medium", "high")
EXECUTION_MODES = ("overlapping", "serial")
NO_SERVICE = "Cannot connect to gputoolsserviced"


def _run_logged(command, log, environment, *, stage, timeout):
    try:
        with log.open("wb") as stream:
            subprocess.run(
                command, stdin=subprocess.DEVNULL, stdout=stream,
                stderr=subprocess.STDOUT, env=environment, timeout=timeout, check=True,
            )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        with log.open("rb") as stream:
            stream.seek(-min(log.stat().st_size, 8_192), os.SEEK_END)
            tail = "\n".join(stream.read().decode(errors="replace").splitlines()[-12:])
        detail = "timed out" if isinstance(error, subprocess.TimeoutExpired) else f"exit {error.returncode}"
        raise RuntimeError(f"{stage} failed ({detail}).\n{tail}") from error


def _profile_streams(trace):
    return {stream.parent for stream in trace.glob("*.gpuprofiler_raw/streamData") if stream.is_file()}


def _gpudebug(staged, command, log, environment, *, desktop_user, timeout):
    """Run one gpudebug command. It needs the desktop session's GPU tools service; from another session it is
    retried inside `desktop_user`'s session through `sudo -n launchctl asuser`."""
    base = ["/usr/bin/gpudebug", "--oneshot", "-t", str(staged), "-c", command]
    try:
        _run_logged(base, log, environment, stage="Xcode GPU replay", timeout=timeout)
        if NO_SERVICE not in log.read_text(errors="replace"):
            return
    except RuntimeError as error:
        if NO_SERVICE not in str(error):
            raise
    if desktop_user is None:
        raise RuntimeError(
            "gpudebug cannot reach the GPU tools service from this session. Run from the logged-in desktop session, "
            "or pass --desktop-user NAME to run the replay inside that user's session (needs passwordless sudo)."
        )
    import pwd

    uid = pwd.getpwnam(desktop_user).pw_uid
    wrapped = ["/usr/bin/sudo", "-n", "/bin/launchctl", "asuser", str(uid),
               "/usr/bin/sudo", "-n", "-u", desktop_user, *base]
    _run_logged(wrapped, log, environment, stage="Xcode GPU replay (desktop session)", timeout=timeout)
    if NO_SERVICE in log.read_text(errors="replace"):
        raise RuntimeError(f"gpudebug cannot reach the GPU tools service in {desktop_user}'s session. Is that user logged in at the console?")


def replay_trace(trace: Path, output: Path, *, xcode: Path | None = None, gpu_state: str = "medium",
                 execution: str = "serial", desktop_user: str | None = None) -> Path:
    """Profile a working copy of a .gputrace and return its new replay stream. `execution`: "serial", or
    "overlapping" as in a live run. `gpu_state`: the pinned performance state, or "default" for none."""
    if gpu_state not in GPU_STATES or execution not in EXECUTION_MODES:
        raise ValueError(f"gpu_state is one of {GPU_STATES}, execution one of {EXECUTION_MODES}.")
    trace = trace.expanduser().resolve(strict=True)
    output = output.expanduser().resolve()
    if trace.suffix != ".gputrace":
        raise ValueError("Replay input must be a .gputrace file or bundle.")
    if output.is_relative_to(trace):
        raise ValueError("Put the replay output outside the input .gputrace.")
    environment = xcode_environment(xcode)
    if not Path("/usr/bin/gpudebug").is_file():
        raise RuntimeError("gpudebug is unavailable on this macOS installation.")
    output.mkdir(parents=True)
    staged = output / trace.name
    # On APFS the copy is copy-on-write. The original remains usable if replay fails.
    log = output / "replay.log"
    _run_logged(["/bin/cp", "-cR", str(trace), str(staged)], log, environment,
                stage="Copying the GPU capture", timeout=600)
    before = _profile_streams(staged)
    _gpudebug(staged, f"profile run --gpu-state {gpu_state} --exec {execution} --embed", log, environment,
              desktop_user=desktop_user, timeout=1800)
    created = _profile_streams(staged) - before
    if len(created) != 1:
        raise RuntimeError(f"Expected one new GPU replay stream, found {len(created)}. See {log}.")
    return created.pop()


def _unarchive(data):
    """Read Foundation's keyed archive as plain data, without constructing archived classes."""
    archive = plistlib.loads(data)
    objects = archive["$objects"]

    def unpack(value):
        if isinstance(value, plistlib.UID):
            return unpack(objects[value.data])
        if isinstance(value, list):
            return [unpack(item) for item in value]
        if not isinstance(value, dict):
            return value
        if "NS.keys" in value:
            return dict(zip(unpack(value["NS.keys"]), unpack(value["NS.objects"]), strict=True))
        for key in ("NS.objects", "NS.data", "NS.string"):
            if key in value:
                return unpack(value[key])
        return {key: unpack(item) for key, item in value.items() if key != "$class"}

    return unpack(archive["$top"]["root"])


def replay_facts(profile: Path) -> dict:
    """Xcode's facts about the replay, and the application's compute-shader address ranges."""
    stream = profile / "streamData"
    archive = _unarchive(stream.read_bytes())
    facts = {key: archive[key] for key in ("profiledPerformanceState", "profiledProfilerMode", "version", "unixTimestamp",
                                           "metalPluginName") if isinstance(archive.get(key), (int, float, str, bool))}
    mappings = [item for entry in archive.get("APSData", []) for item in _unarchive(entry).get("Program Address Mappings", [])]
    compute = [item for item in mappings if item.get("type") == "compute"]
    ranges = sorted({(item["mappedAddress"], item["mappedAddress"] + item["mappedSize"]) for item in compute
                     if type(item.get("mappedAddress")) is int and type(item.get("mappedSize")) is int and item["mappedSize"] > 0})
    facts["compute_dispatches"] = len({item.get("drawCallIndex") for item in compute})
    facts["compute_shader_ranges"] = [[hex(begin), hex(end)] for begin, end in ranges]
    facts["raw_trace"] = _raw_trace_setup(profile, [_unarchive(entry) for entry in archive.get("APSData", [])[-4:]])
    return facts


def _raw_trace_setup(profile: Path, entries: list) -> str | None:
    """The raw per-core trace's parser settings, GEN:VARIANT:REVISION:PULSE:ERA:COUNT, or None if the replay does not
    describe them. Variant and revision codes follow Xcode's own reading of the replay's GPU description."""
    for entry in reversed(entries):
        gpu, kicks, options = (entry.get(key) or {} for key in ("Configuration Variables", "Kick State Trigger Options", "APS Options"))
        generation, variant, revision = gpu.get("gpu_gen"), gpu.get("gpu_var"), gpu.get("gpu_rev")
        pulse, count, era = kicks.get("PulsePeriod"), kicks.get("CountPeriod"), options.get("SystemTimePeriod")
        if not (all(type(value) is int and value > 0 for value in (generation, pulse, count, era))
                and isinstance(variant, str) and len(variant) == 1 and isinstance(revision, str)):
            continue
        if not any(profile.glob("Profiling_f_*.raw")):
            return None
        letter, step = revision[:1].lower(), revision[1:2]
        code = ord(step) - 47 + 2 * (ord(letter) - 97) if letter in "abc" and letter and step.isdigit() else 1
        variants = {"a": 2, "c": 6, "d": 7, "m": 1, "p": 3, "s": 5}
        return f"{generation}:{variants.get(variant.lower(), 4)}:{code}:{pulse}:{era}:{count}"
    return None


def decode_generic(profile: Path, output: Path, *, xcode: Path | None = None, groups_per_core: int = 4,
                   max_groups: int = 4000, cores: str | None = None, lane_segments: int = 2000,
                   raw_windows: bool = False, markers: str | None = None) -> tuple[Path, dict]:
    """Decode a replay with iket_decode.m. Returns (directory, replay facts)."""
    profile = profile.expanduser().resolve(strict=True)
    output = output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Decode output already exists: {output}")
    if profile.suffix == ".gputrace":
        streams = _profile_streams(profile)
        if len(streams) != 1:
            raise ValueError(f"Found {len(streams)} embedded replay streams in {profile}. Pass one .gpuprofiler_raw directory.")
        profile = streams.pop()
    if not (profile / "streamData").is_file():
        raise ValueError("Pass a profiled .gputrace or its .gpuprofiler_raw directory containing streamData.")
    facts = replay_facts(profile)
    if not facts["compute_shader_ranges"]:
        raise RuntimeError(f"Xcode recorded no application compute shaders in {profile}.")
    environment = xcode_environment(xcode)
    app = Path(environment["DEVELOPER_DIR"]).parents[1]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as directory:
        work = Path(directory)
        decoder = work / "iket_decode"
        decoded = work / "decoded"
        decoded.mkdir()
        _run_logged(
            ["/usr/bin/xcrun", "clang", "-fobjc-arc", "-O2", "-Wall", "-Wextra",
             "-framework", "Foundation", str(DECODER), "-o", str(decoder)],
            decoded / "build.log", environment, stage="Building the replay reader", timeout=120,
        )
        command = [str(decoder), str(profile), str(decoded), str(app),
                   "--groups-per-core", str(groups_per_core), "--max-groups", str(max_groups),
                   "--lane-segments", str(lane_segments)]
        if raw_windows:
            command.append("--windows")
        if markers:
            command += ["--markers", markers]
        for begin, end in facts["compute_shader_ranges"]:
            command += ["--pc-range", f"{begin}:{end}"]
        if cores:
            command += ["--cores", cores]
        if facts.get("raw_trace"):
            command += ["--events", facts["raw_trace"]]
        _run_logged(command, decoded / "decode.log", environment, stage="Reading the replay's SIMD groups", timeout=3600)
        if not (decoded / "groups.jsonl").is_file() or not (decoded / "trace.json").is_file():
            raise RuntimeError("The replay reader wrote no SIMD-group histories.")
        if output.exists():
            raise FileExistsError(f"Decode output already exists: {output}")
        decoded.rename(output)
    return output, facts
