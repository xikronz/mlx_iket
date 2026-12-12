"""Record and inspect a live Metal System Trace with Xcode Instruments."""

from collections.abc import Sequence
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import xml.etree.ElementTree as ElementTree

STOCK_TEMPLATE = "Contents/Applications/Instruments.app/Contents/Packages/GPU.instrdst/Contents/Templates/Metal System Trace.tracetemplate"
FULL_COUNTER_PROFILE = 13  # the full hardware-counter set


def xcode_environment(xcode: Path | None = None) -> dict[str, str]:
    """Select full Xcode without changing the host's developer directory."""
    environment = os.environ.copy()
    configured = xcode if xcode is not None else environment.get("DEVELOPER_DIR")
    if configured:
        candidates = [Path(configured)]
    else:
        selection = subprocess.run(
            ["/usr/bin/xcode-select", "-p"], capture_output=True, text=True
        )
        candidates = [Path(selection.stdout.strip())] if selection.returncode == 0 else []
        candidates.append(Path("/Applications/Xcode.app"))
    for path in candidates:
        developer = path.expanduser().resolve()
        if developer.suffix == ".app":
            developer = developer / "Contents" / "Developer"
        if (developer / "usr" / "bin" / "xctrace").is_file():
            environment["DEVELOPER_DIR"] = str(developer)
            return environment
    if configured:
        raise ValueError(f"{configured} does not contain xctrace. Select a full Xcode installation.")
    raise RuntimeError("Full Xcode is required. Specify --xcode or set DEVELOPER_DIR.")


def _launch_target(program: str, cwd: Path) -> str:
    # Preserve the path of a symlinked interpreter so its virtualenv remains active.
    path = Path(program).expanduser()
    if "/" in program or path.suffix == ".app":
        target = Path(os.path.abspath(cwd / path))
        is_executable = target.is_file() and os.access(target, os.X_OK)
        is_app_bundle = target.suffix == ".app" and target.is_dir()
        if is_executable or is_app_bundle:
            return str(target)
    else:
        search_path = os.pathsep.join(str(cwd / directory) for directory in os.get_exec_path())
        target = shutil.which(program, path=search_path)
        if target:
            return os.path.abspath(target)
    raise FileNotFoundError(f"Cannot launch {program!r}. Supply an executable or application path.")


def record_metal_system_trace(
    command: Sequence[str],
    output: Path,
    *,
    time_limit: str | None = None,
    cwd: Path | None = None,
    xcode: Path | None = None,
    template: Path | None = None,
) -> Path:
    """Launch a command under Instruments and write its trace bundle. `template` overrides the stock template."""
    if not command:
        raise ValueError("Supply the workload command after --.")
    output = output.absolute()
    if output.suffix != ".trace":
        raise ValueError(f"Instruments recording requires a .trace destination: {output}")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Instruments trace destination already exists: {output}")
    working_directory = cwd.absolute() if cwd is not None else Path.cwd()
    workload = [_launch_target(command[0], working_directory), *command[1:]]
    args = [
        "/usr/bin/xcrun", "xctrace", "record", "--template", str(template) if template else "Metal System Trace",
        "--output", str(output), "--target-stdout", "-",
    ]
    if time_limit is not None:
        args.extend(["--time-limit", time_limit])
    try:
        subprocess.run(
            [*args, "--launch", "--", *workload], env=xcode_environment(xcode),
            cwd=working_directory, check=True,
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f"Instruments recording exited with status {error.returncode}. "
            f"See the xctrace output above and check {output} for any recorded data."
        ) from error
    if not output.is_dir():
        raise RuntimeError(f"Instruments did not create its expected trace bundle: {output}")
    return output


def export_trace_toc(trace: Path, output: Path, *, xcode: Path | None = None) -> Path:
    """Export the Instruments run and table names as XML."""
    if not trace.exists():
        raise FileNotFoundError(f"Instruments trace does not exist: {trace}")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Trace table-of-contents destination already exists: {output}")
    try:
        result = subprocess.run(
            ["/usr/bin/xcrun", "xctrace", "export", "--input", str(trace.absolute()), "--toc"],
            env=xcode_environment(xcode), check=True, stdout=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"Instruments could not export {trace} (status {error.returncode}).") from error
    if not result.stdout:
        raise RuntimeError(f"Instruments exported an empty table of contents: {trace}")
    with output.open("xb") as destination:
        destination.write(result.stdout)
    return output.absolute()


def counter_template(output: Path, *, xcode: Path | None = None, profile: int = FULL_COUNTER_PROFILE) -> Path:
    """Copy Xcode's Metal System Trace template with the GPU hardware counters and the shader profiler on. Both are
    template settings with no xctrace option, and the counters record nothing without the profiler."""
    developer = Path(xcode_environment(xcode)["DEVELOPER_DIR"])
    stock = developer.parents[1] / STOCK_TEMPLATE
    if not stock.is_file():
        raise RuntimeError(f"Xcode's Metal System Trace template is not at {stock}.")
    with stock.open("rb") as stream:
        archive = plistlib.load(stream)
    objects = archive["$objects"]
    patched = 0
    for item in objects:
        if not (isinstance(item, dict) and "NS.keys" in item and "NS.objects" in item):
            continue
        keys = [objects[key.data] for key in item["NS.keys"]]
        if "counterprofile" not in keys:
            continue
        for name, value in (("counterprofile", profile), ("counterprofileinternal", profile),
                            ("shaderprofiler", True), ("shaderprofilerinternal", True)):
            if name in keys:
                objects.append(value)
                item["NS.objects"][keys.index(name)] = plistlib.UID(len(objects) - 1)
        patched += 1
    if patched != 1:
        raise RuntimeError(f"Expected one GPU counter setting in Xcode's template, found {patched}.")
    with output.open("xb") as stream:
        plistlib.dump(archive, stream, fmt=plistlib.FMT_BINARY)
    return output


def export_table(trace: Path, schema: str, output: Path, *, xcode: Path | None = None, run: int = 1) -> Path:
    """Export one table of an Instruments trace as XML."""
    if output.exists():
        raise FileExistsError(f"Table destination already exists: {output}")
    query = f'/trace-toc/run[@number="{run}"]/data/table[@schema="{schema}"]'
    with output.open("xb") as destination:
        try:
            subprocess.run(["/usr/bin/xcrun", "xctrace", "export", "--input", str(trace.absolute()), "--xpath", query],
                           env=xcode_environment(xcode), check=True, stdout=destination, stderr=subprocess.DEVNULL,
                           stdin=subprocess.DEVNULL, timeout=3600)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            raise RuntimeError(f"Instruments could not export the {schema} table of {trace}.") from error
    return output


def table_rows(path: Path):
    """Rows of an exported table as {column mnemonic: text}. xctrace writes a repeated value once and refers to it
    by id."""
    columns, values = [], {}
    for event, element in ElementTree.iterparse(path, events=("end",)):
        if element.tag == "col":
            columns.append(element.findtext("mnemonic"))
        elif element.tag == "row":
            row = {}
            for name, cell in zip(columns, element):
                reference = cell.get("ref")
                if reference is not None:
                    row[name] = values.get((cell.tag, reference))
                else:
                    text = cell.text if cell.text and cell.text.strip() else cell.get("fmt")
                    if cell.get("id") is not None:
                        values[(cell.tag, cell.get("id"))] = text
                    for nested in cell.iter():  # composite cells nest ids that later rows refer to
                        if nested is not cell and nested.get("id") is not None:
                            values[(nested.tag, nested.get("id"))] = nested.text or nested.get("fmt")
                    row[name] = text
            yield row
            element.clear()


def kernel_intervals(trace: Path, work: Path, *, xcode: Path | None = None, pid: int | None = None) -> list[dict]:
    """Kernel execution intervals of a recording made with `counter_template`, in start order:
    {"start_ns", "duration_ns", "name", "pc", "process"}. `pid` keeps one process's shaders (the recording is
    system-wide). The timeline is sampled and misses executions of short kernels."""
    shaders = []
    for row in table_rows(export_table(trace, "metal-shader-profiler-shader-list", work / "shader-list.xml", xcode=xcode)):
        process = row.get("process") or "?"
        if pid is not None and not process.endswith(f"({pid})"):
            continue
        try:
            shaders.append((int(row["pc-start"]), int(row["pc-end"]), row.get("name") or "?", process))
        except (KeyError, TypeError, ValueError):
            continue
    intervals = []
    for row in table_rows(export_table(trace, "gpu-shader-profiler-interval", work / "shader-intervals.xml", xcode=xcode)):
        try:
            start, duration, pc = int(row["start"]), int(row["duration"]), int(row["pc"])
        except (KeyError, TypeError, ValueError):
            continue
        match = next((item for item in shaders if item[0] <= pc <= item[1]), None)
        if match is None and pid is not None:
            continue
        intervals.append({"start_ns": start, "duration_ns": duration, "pc": pc,
                          "name": match[2] if match else f"shader@0x{pc:x}", "process": match[3] if match else "?"})
    intervals.sort(key=lambda item: item["start_ns"])
    return intervals
