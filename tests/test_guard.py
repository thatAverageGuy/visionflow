import os
import subprocess
import sys


def test_stop_reaps_detached_grandchildren(tmp_path):
    child_pid = tmp_path / "pid"
    root = (
        "import subprocess,sys,time; from pathlib import Path; "
        "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(90)'],start_new_session=True); "
        f"Path({str(child_pid)!r}).write_text(str(p.pid)); time.sleep(90)"
    )
    supervisor = f"""
import sys,time
from pathlib import Path
from guard import run_guarded
deadline=time.monotonic()+5
def check():
    if Path({str(child_pid)!r}).exists() or time.monotonic()>deadline:
        raise SystemExit(17)
run_guarded([sys.executable,"-c",{root!r}],check)
"""
    result = subprocess.run([sys.executable,"-c",supervisor],capture_output=True,timeout=10)
    assert result.returncode == 17
    assert b'"cleaned_adopted_children": true' in result.stdout
    assert not os.path.exists(f"/proc/{child_pid.read_text()}")
