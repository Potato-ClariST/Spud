"""Paired visible/closed console probes against one isolated, already loaded localhost server."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time
from urllib.request import urlopen

import psutil
import win32gui
import win32pdh as pdh
import win32process

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root / "tests" / "wmma"))
from public_server import measure
from bench_long_tasks import body_for


def dedicated(*pids):
    pdh.EnumObjects(None, None, 100, True)
    names = pdh.EnumObjectItems(None, None, "GPU Process Memory", 100)[1]
    query = pdh.OpenQuery()
    try:
        handles = {pid: [pdh.AddCounter(query, rf"\GPU Process Memory({n})\Dedicated Usage")
                         for n in names if n.startswith(f"pid_{pid}_")] for pid in pids}
        pdh.CollectQueryData(query)
        return {pid: sum(pdh.GetFormattedCounterValue(h, pdh.PDH_FMT_LARGE)[1] for h in group)
                for pid, group in handles.items()}
    finally:
        pdh.CloseQuery(query)


def window(proc):
    matches = []
    def collect(hwnd, _):
        if win32process.GetWindowThreadProcessId(hwnd)[1] == proc.pid and win32gui.IsWindowVisible(hwnd):
            matches.append(hwnd)
    win32gui.EnumWindows(collect, None)
    return next(h for h in matches if win32gui.GetWindowText(h) == "Spud Console")


def run(args):
    local = args.local.resolve()
    assert (local / "Spud/Desktop/instance.dat").is_file()
    out = local / time.strftime("paired-%Y%m%d-%H%M%S")
    out.mkdir()
    print(out, flush=True)
    port = int((local / "endpoint.txt").read_text().split(":")[-1].split("/")[0])
    url = f"http://127.0.0.1:{port}"
    dwm = [p.pid for p in psutil.process_iter() if p.name().lower() == "dwm.exe"]
    engine = psutil.Process(args.pid)
    assert Path(engine.exe()).samefile(args.gui.with_name("spud.exe"))

    def probe(task, label):
        body = body_for(task, True, 128)
        result = measure(port, {"Content-Type":"application/json"}, body, out / label)
        usage = result["usage"]
        row = dict(label=label, task=task, prompt=usage["prompt_tokens"],
                   output=usage["completion_tokens"], cached=usage["prompt_tokens_details"]["cached_tokens"],
                   first_chunk_s=result["first_chunk_s"], wall=result["wall_s"], **result["reported_timings"][-1])
        print(json.dumps(row), flush=True)
        return row

    proc = None
    def show():
        nonlocal proc
        if proc:
            return
        proc = subprocess.Popen([args.gui], env=dict(os.environ, LOCALAPPDATA=str(local), SPUD_NO_UPDATE_CHECK="1"))
        time.sleep(3)
        window(proc)

    def close():
        nonlocal proc
        if proc:
            win32gui.PostMessage(window(proc), 16, 0, 0)
            assert proc.wait(timeout=10) == 0
            proc = None

    def record(name):
        readings = []
        if proc:
            gui = psutil.Process(proc.pid)
            gui.cpu_percent()
        for _ in range(6):
            time.sleep(1)
            mem = dedicated(*dwm, args.pid, proc.pid if proc else 0)
            row = dict(phase=name, dwm=sum(mem[n] for n in dwm), server=mem[args.pid])
            if proc:
                ram = gui.memory_info()
                row.update(working=ram.rss, private=ram.private, dedicated=mem[proc.pid],
                           cpu=gui.cpu_percent()/psutil.cpu_count())
            readings.append(row)
        with (out/"overhead.jsonl").open("a") as f:
            for row in readings:
                print(json.dumps(row), file=f)
        print(name, readings[-1], flush=True)

    try:
        probe("warm", "warm")
        record("closed")
        show()
        record("visible")
        win32gui.ShowWindow(window(proc), 6)
        record("minimized")
        win32gui.ShowWindow(window(proc), 9)
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(probe,"story","during-close")
            time.sleep(.4)
            second = pool.submit(probe,"math","queued")
            time.sleep(.35)
            h = json.load(urlopen(url+"/health"))
            print(h, flush=True)
            assert h["active"] == h["queued"] == 1
            close()
            assert engine.is_running() and not first.done()
            show()
            first.result()
            second.result()
            assert engine.is_running()
        close()
        record("closed-again")
        for index, visible in enumerate([False,True,True,False,False,True,True,False]):
            show() if visible else close()
            for task in ("story","math","code"):
                row = probe(task, f"{index}-{int(visible)}-{task}")
                with (out/"timings.jsonl").open("a") as f:
                    print(json.dumps(row),file=f)
        assert engine.is_running()
    finally:
        close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gui", required=True, type=Path)
    parser.add_argument("--local", required=True, type=Path)
    parser.add_argument("--pid", required=True, type=int)
    run(parser.parse_args())
