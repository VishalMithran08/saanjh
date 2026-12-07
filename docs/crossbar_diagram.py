"""Draw the modified crossbar panel: python docs/crossbar_diagram.py -> docs/crossbar_v32.png"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OLD, NEW, INK, INK2, BUS = "#8a8a8a", "#257de0", "#191919", "#666666", "#f2a600"
SRC = {"AC1": "#ec4647", "AC2": "#f2a600", "INV1": "#008a17", "INV2": "#00b894"}

fig, ax = plt.subplots(figsize=(11, 7.6), dpi=200)
ax.set_xlim(0, 110); ax.set_ylim(0, 76); ax.axis("off")


def box(x, y, w, h, text, color, fs=7, fill="white", lw=1.2, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fill, ec=color, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK)


# RS-485 bus
ax.plot([4, 106], [70, 70], color=BUS, lw=2.2)
ax.text(4, 71.5, "RS-485 bus, 9600 8N1 (one pair, daisy-chained, 120 ohm at both ends)", fontsize=7, color=INK2)
box(4, 62, 13, 6, "Raspberry Pi 5\n+ USB/TTL-RS485", OLD)
box(19, 62, 11, 6, "PZEM-016 @3\nsource AC1", OLD)
box(32, 62, 11, 6, "PZEM-016 @4\nsource AC2", OLD)
box(45, 62, 12, 6, "MFM 14DC @1, @2\nbattery V, I", OLD)
box(59, 62, 21, 6, "NEW: PZEM-014 @5-8, one per\noutput; @9-10 on inverters", NEW, fs=6.4, lw=1.8)
box(82, 62, 24, 6, "4 x 7-ch Modbus relay modules\n@25 @26 @27 @28 (one per output)", OLD)
for x in (10.5, 24.5, 37.5, 51, 69.5, 94):
    ax.plot([x, x], [68, 70], color=BUS, lw=1.2)

# sources (vertical buses)
srcx = {"AC1": 10, "AC2": 18, "INV1": 26, "INV2": 34}
labels = {"AC1": "AC1 grid (R)", "AC2": "AC2 grid (Y) via variac",
          "INV1": "INV1 + battery", "INV2": "INV2 + battery"}
for s, x in srcx.items():
    ax.plot([x, x], [6, 57.5], color=SRC[s], lw=2.4)
    k = list(srcx).index(s)
    ax.text(x, 58.2 + (k % 2) * 1.7, labels[s], ha="center", va="bottom", fontsize=5.8, color=INK)
    ax.add_patch(Rectangle((x - 1.6, 4.0), 3.2, 2.2, fc="white", ec=OLD))
    ax.text(x, 5.1, "MCB", ha="center", va="center", fontsize=5.5, color=INK2)
ax.text(22, 1.2, "RCCB 30 mA upstream of everything (check / add).  INV = 200 W 12 V inverter (BOM) on its own 12 V battery",
        ha="left", fontsize=6.0, color=NEW, x=4) if False else ax.text(4, 1.2,
        "RCCB 30 mA upstream of everything (check / add).   INV = 200 W, 12 V inverter on its own 12 V battery.",
        ha="left", fontsize=6.0, color=NEW)

# output groups
gy = [44, 31, 18, 5]
names = ["O1 health sub-centre (critical)", "O2 homes A", "O3 homes B", "O4 pump + street lights"]
for gi, (y, nm) in enumerate(zip(gy, names)):
    for si, (s, x) in enumerate(srcx.items()):
        cx = 42 + si * 6.2
        yt = y + 9.0 - si * 0.9
        ax.plot([x, cx + 2.3, cx + 2.3], [yt, yt, y + 5.4], color=SRC[s], lw=1.0)
        ax.plot([x], [yt], marker="o", ms=2.2, color=SRC[s])
        ax.add_patch(Rectangle((cx, y + 2.6), 4.6, 2.8, fc="white", ec=OLD, lw=1.0))
        ax.text(cx + 2.3, y + 4, f"K{gi*4+si+1}", ha="center", va="center", fontsize=5.8, color=INK)
        ax.text(cx + 4.9, y + 3.0, f"r{si+1}", ha="left", va="center", fontsize=4.6, color=INK2)
    ax.plot([42, 66.6], [y + 1.0, y + 1.0], color=NEW, lw=1.0, ls=(0, (2, 1.5)))
    ax.plot([44.3 + k * 6.2 for k in range(4)], [y + 4] * 4, lw=0)
    ax.plot([46.6, 48.2], [y + 4, y + 4], color=INK, lw=0)
    for k in range(4):
        ax.plot([44.3 + k * 6.2, 44.3 + k * 6.2], [y + 2.6, y + 2.0], color=INK, lw=0.8)
    ax.plot([44.3, 66.6], [y + 2.0, y + 2.0], color=INK, lw=1.2)
    ax.plot([66.6, 66.6, 70], [y + 2.0, y + 4, y + 4], color=INK, lw=1.2)
    box(70, y + 2.3, 7.5, 3.4, "fuse +\nPZEM-014", NEW, fs=5.8, lw=1.6)
    ax.plot([77.8, 80], [y + 4, y + 4], color=INK, lw=1.2)
    box(80, y + 5.2, 9.5, 2.4, "essential (direct)", OLD, fs=5.6)
    box(80, y + 2.6, 9.5, 2.4, "comfort: relay 5", NEW, fs=5.6, lw=1.4)
    box(80, y + 0.0, 9.5, 2.4, "heavy: relay 6", NEW, fs=5.6, lw=1.4)
    box(91, y + 1.3, 15, 4.6, nm + ("\npump: relay 7 (deferrable)" if gi == 3 else ""), INK2, fs=5.8)
    ax.text(41, y + 4, f"module\n@{[26, 27, 28, 25][gi]}", ha="right", va="center", fontsize=5.2, color=INK2)

# legend
ax.add_patch(Rectangle((60, 56.3), 2.4, 1.4, fc="white", ec=OLD)); ax.text(63, 57, "existing", fontsize=6.5, va="center")
ax.add_patch(Rectangle((71, 56.3), 2.4, 1.4, fc="white", ec=NEW, lw=1.6)); ax.text(74, 57, "new / changed", fontsize=6.5, va="center")
ax.plot([84, 87], [57, 57], color=NEW, lw=1.0, ls=(0, (2, 1.5)))
ax.text(88, 57, "NC-aux hardware interlock\n(per group)", fontsize=5.8, va="center", color=INK2)
ax.text(60, 53.2, "r1-r4 = relays 1-4 of that group's module (source contactors); relays 5-7 = new circuit relays.\n"
        "Addresses and relay numbers are placeholders: confirm with busscan.py and relay_probe.py.",
        fontsize=5.8, va="center", color=INK2)
os.makedirs(os.path.dirname(os.path.abspath(__file__)), exist_ok=True)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "crossbar_v32.png")
fig.savefig(out, bbox_inches="tight")
print(out)
