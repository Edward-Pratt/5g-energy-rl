"""Start one simulator episode (one OMNeT++ run) against a gym server on a given port."""
import os
import shutil
import subprocess
from pathlib import Path

from . import config

# Extra recording that the harness scores from. Recording does not touch the simulation's
# random streams, so a run with these options plays out exactly as one without them.
RECORDING = (
    "--**.cbrGeneratedBytes.result-recording-modes=+sum,+count",
    "--**.cbrReceivedBytes.result-recording-modes=+count",
    "--**.ue[*].app[*].cbrFrameDelay:vector.vector-recording=true",
)


def pin(batch_dir: Path) -> Path:
    """Copy the bridge executable, its NED files and the scenario folder into the batch.

    A rebuild or an ini/NED edit while a batch runs then cannot mix two environments.
    The gym servers run from the copy in pinned/py.
    Simu5G and INET are not copied: their libraries and NED files are not edited here.
    Returns the pinned folder; pass it to start().
    """
    dst = batch_dir / "pinned"
    if not dst.exists():
        tmp = batch_dir / "pinned.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        (tmp / "sim").mkdir(parents=True)
        shutil.copy2(config.EXE, tmp / "Simu5G-Gym")
        shutil.copytree(config.GYM_DIR / "ned", tmp / "ned")
        shutil.copytree(config.GYM_DIR / "src", tmp / "src", ignore=shutil.ignore_patterns(
            "*.o", "*.d", "*.cc", "*.h", "Simu5G-Gym", "out"))
        for f in ("omnetpp.ini", "demo.xml"):
            shutil.copy2(config.SIM_DIR / f, tmp / "sim" / f)
        # The gym servers too: jobs that start later in the batch must not pick up edits.
        py = tmp / "py"
        shutil.copytree(config.PY_DIR / "rlserver", py / "rlserver",
                        ignore=shutil.ignore_patterns("__pycache__"))
        for f in ("server_fixed.py", "serverppo.py", "serverdqn.py", "veinsgym_pb2.py"):
            shutil.copy2(config.PY_DIR / f, py / f)
        tmp.rename(dst)
    return dst


def _ned_path(pinned: Path) -> str:
    return ":".join(str(p) for p in (pinned / "ned", pinned / "src",
                                     config.ROOT / "Simu5G" / "src" / "simu5g",
                                     config.ROOT / "inet" / "src"))


def command(pinned: Path, scenario: str, run: int, port: int, result_dir: Path,
            extra: tuple[str, ...] = ()) -> list[str]:
    return [
        str(pinned / "Simu5G-Gym"), "-u", "Cmdenv", "-n", _ned_path(pinned), "omnetpp.ini",
        "-c", scenario, "-r", str(run),
        f"--result-dir={result_dir}",
        f"--*.gym.port={port}",
        *RECORDING, *extra,
    ]


def start(pinned: Path, scenario: str, run: int, port: int, result_dir: Path,
          log_path: Path, extra: tuple[str, ...] = ()) -> subprocess.Popen:
    env = dict(os.environ, LD_LIBRARY_PATH=str(config.OMNETPP_LIB))
    with open(log_path, "ab") as log:
        return subprocess.Popen(command(pinned, scenario, run, port, result_dir, extra),
                                cwd=pinned / "sim", env=env, stdout=log, stderr=subprocess.STDOUT)


def result_files(result_dir: Path, scenario: str, run: int) -> tuple[Path, Path]:
    base = result_dir / scenario / str(run)
    return base.with_suffix(".sca"), base.with_suffix(".vec")
