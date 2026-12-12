"""Start-up helpers for the app's web servers.

replace_previous(): if an older copy of the *same* server is still listening on the
port, stop it, so starting again always gives you a fresh server with the latest code.
Anything else holding the port is left alone and reported instead.

open_browser_when_ready(): open the page once the new server answers.

Uses psutil when installed (Windows/macOS/Linux), else /proc (Linux); stdlib otherwise,
so the standalone Ollama Control server can use it without extra packages.
"""
import os
import signal
import socket
import threading
import time
import webbrowser


def _port_open(port, host="127.0.0.1"):
    try:
        with socket.create_connection((host, port), timeout=0.3):
            return True
    except OSError:
        return False


def _listening_pids(port):
    try:
        import psutil
        return {c.pid for c in psutil.net_connections(kind="inet")
                if c.pid and c.laddr and c.laddr.port == port and c.status == psutil.CONN_LISTEN}
    except Exception:
        pass
    inodes = set()                       # Linux fallback: match listening sockets to processes
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(table) as f:
                for line in list(f)[1:]:
                    p = line.split()
                    if p[3] == "0A" and int(p[1].rsplit(":", 1)[1], 16) == port:
                        inodes.add(p[9])
        except OSError:
            pass
    pids = set()
    for pid in filter(str.isdigit, os.listdir("/proc") if os.path.isdir("/proc") else []):
        try:
            for fd in os.listdir(f"/proc/{pid}/fd"):
                link = os.readlink(f"/proc/{pid}/fd/{fd}")
                if link.startswith("socket:[") and link[8:-1] in inodes:
                    pids.add(int(pid))
                    break
        except OSError:
            pass
    return pids


def _describe(pid):
    """(cmdline list, cwd) of a process, or ([], "") if we can't see it."""
    try:
        import psutil
        p = psutil.Process(pid)
        return p.cmdline(), p.cwd()
    except Exception:
        pass
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            cmd = [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
        return cmd, os.readlink(f"/proc/{pid}/cwd")
    except OSError:
        return [], ""


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def replace_previous(port, is_ours, name="server"):
    """Stop older copies of this server on `port`. is_ours(cmdline, cwd) -> bool.
    Returns None when the port is free, else a message about who is using it."""
    if not _port_open(port):
        return None
    others = []
    for pid in _listening_pids(port) - {os.getpid()}:
        cmd, cwd = _describe(pid)
        if cmd and is_ours(cmd, cwd):
            print(f"Closing the previous {name} (pid {pid})…", flush=True)
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError as e:
                others.append(f"pid {pid}: could not stop it ({e})")
                continue
            for _ in range(50):                      # up to 5 s politely, then force
                if not _alive(pid):
                    break
                time.sleep(0.1)
            else:
                try:
                    os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
                except OSError:
                    pass
        else:
            others.append(f"pid {pid}: {' '.join(cmd) or 'unknown process'}")
    for _ in range(100):                             # wait for the port to be released
        if not _port_open(port):
            return None
        time.sleep(0.1)
    return f"port {port} is still in use" + (" by " + "; ".join(others) if others else "")


def open_browser_when_ready(url, port, timeout=300):
    """Open `url` in the default browser as soon as something answers on `port`."""
    def wait_and_open():
        end = time.time() + timeout
        while time.time() < end:
            if _port_open(port):
                webbrowser.open(url)
                return
            time.sleep(0.3)
    threading.Thread(target=wait_and_open, daemon=True).start()
