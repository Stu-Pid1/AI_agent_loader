#!/usr/bin/python3
"""Helper run with the SYSTEM python3 (it has PyGObject). Prints one JSON line.

  desktop_portal.py layout              -> monitor layout in logical pixels
  desktop_portal.py screenshot <dir>    -> screenshot via org.freedesktop.portal.Screenshot
"""
import json
import os
import shutil
import sys
import time
import urllib.parse
import uuid

import gi


def layout():
    gi.require_version("Gdk", "3.0")
    from gi.repository import Gdk
    d = Gdk.Display.get_default()
    mons = []
    for i in range(d.get_n_monitors()):
        m = d.get_monitor(i)
        g = m.get_geometry()
        mons.append({"name": m.get_model() or f"monitor {i}", "x": g.x, "y": g.y, "width": g.width, "height": g.height})
    return {"width": max(m["x"] + m["width"] for m in mons), "height": max(m["y"] + m["height"] for m in mons),
            "monitors": mons}


def screenshot(out_dir):
    from gi.repository import Gio, GLib
    gi.require_version("GdkPixbuf", "2.0")
    from gi.repository import GdkPixbuf
    bus = Gio.bus_get_sync(Gio.BusType.SESSION)
    token = "oc" + uuid.uuid4().hex[:10]
    path = "/org/freedesktop/portal/desktop/request/%s/%s" % (bus.get_unique_name()[1:].replace(".", "_"), token)
    loop, res = GLib.MainLoop(), {}

    def on_response(_c, _s, _p, _i, _sig, params):
        code, results = params.unpack()
        res.update(code=code, uri=results.get("uri"))
        loop.quit()

    bus.signal_subscribe("org.freedesktop.portal.Desktop", "org.freedesktop.portal.Request", "Response",
                         path, None, Gio.DBusSignalFlags.NO_MATCH_RULE, on_response)
    bus.call_sync("org.freedesktop.portal.Desktop", "/org/freedesktop/portal/desktop",
                  "org.freedesktop.portal.Screenshot", "Screenshot",
                  GLib.Variant("(sa{sv})", ("", {"handle_token": GLib.Variant("s", token),
                                                  "interactive": GLib.Variant("b", False)})),
                  None, Gio.DBusCallFlags.NONE, 30000, None)
    GLib.timeout_add_seconds(100, loop.quit)
    loop.run()
    if res.get("code") != 0 or not res.get("uri"):
        return {"ok": False, "error": f"portal answered {res['code']} (1 = cancelled, 2 = not allowed)" if "code" in res else "no answer from the portal"}
    src = urllib.parse.unquote(urllib.parse.urlparse(res["uri"]).path)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    full = os.path.join(out_dir, f"shot-{stamp}.png")
    shutil.move(src, full)
    pb = GdkPixbuf.Pixbuf.new_from_file(full)
    w, h = pb.get_width(), pb.get_height()
    sw = min(w, 2048)
    sh = round(h * sw / w)
    small = os.path.join(out_dir, f"shot-{stamp}.jpg")
    pb.scale_simple(sw, sh, GdkPixbuf.InterpType.BILINEAR).savev(small, "jpeg", ["quality"], ["80"])
    return {"ok": True, "full": full, "small": small, "width": w, "height": h, "small_width": sw, "small_height": sh}


if __name__ == "__main__":
    try:
        out = layout() if sys.argv[1] == "layout" else screenshot(sys.argv[2])
    except Exception as e:
        out = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    print(json.dumps(out))
