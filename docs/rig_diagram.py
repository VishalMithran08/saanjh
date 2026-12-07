"""Draw the bench layout: Saanjh v3.1 on the crossbar panel (docs/rig_diagram.svg and .png).

    python docs/rig_diagram.py
"""
import os

INK, QUIET, EDGE, TINT = "#1F2A24", "#52514e", "#B9C1BC", "#F3F5F3"
DK, MINT, BLUE, ORANGE, GREY = "#009530", "#EAF8EE", "#2a78d6", "#eb6834", "#8A8F8C"
FONT = "DejaVu Sans, Arial, sans-serif"
HERE = os.path.dirname(os.path.abspath(__file__))


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=11, weight=400, fill=INK, anchor="start"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}" font-family="{FONT}">{esc(s)}</text>')


def box(x, y, w, h, title, lines=(), new=False, fill="#ffffff", title_fill=INK, size=10):
    out = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="{fill}" stroke="{EDGE}" stroke-width="1.2"/>'
    if new:
        out += f'<rect x="{x - 3}" y="{y - 3}" width="{w + 6}" height="{h + 6}" rx="9" fill="none" stroke="{ORANGE}" stroke-width="2"/>'
    out += text(x + 9, y + 17, title, 11.5, 700, title_fill)
    for i, ln in enumerate(lines):
        out += text(x + 9, y + 32 + 13 * i, ln, size, 400, QUIET)
    return out


def line(pts, col=QUIET, w=1.5, dash=None, arrow=False):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    m = f' marker-end="url(#ar_{col[1:]})"' if arrow else ""
    p = " ".join(f"{'M' if i == 0 else 'L'}{x} {y}" for i, (x, y) in enumerate(pts))
    return f'<path d="{p}" fill="none" stroke="{col}" stroke-width="{w}"{d}{m}/>'


def svg():
    W, H = 1000, 760
    mk = "".join(f'<marker id="ar_{c[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                 f'orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{c}"/></marker>' for c in (QUIET, BLUE, DK, ORANGE, INK, "#6250d6"))
    b = f'<defs>{mk}</defs><rect width="{W}" height="{H}" fill="#ffffff"/>'
    b += text(20, 30, "Saanjh v3.1 on the crossbar panel", 17, 700)
    b += text(20, 50, "Existing panel parts in plain boxes; new parts outlined orange. A home's source contactors are interlocked: "
                      "one source at a time, break-before-make.", 11, 400, QUIET)
    cols = [DK, BLUE, "#6250d6"]
    for x, w, t in ((20, 230, "SOURCES (existing)"), (270, 300, "CONTACTOR GROUPS (existing, 4 x 4)"),
                    (590, 390, "HOMES BOARD (new)")):
        b += f'<rect x="{x}" y="66" width="{w}" height="410" rx="10" fill="{TINT}" stroke="{EDGE}"/>'
        b += text(x + 12, 84, t, 10.5, 700, QUIET)
    src = [("AC source", ["backup mode: the DT (300 W scaled)", "phase mode: phase R", "MCB + PZEM (existing)"]),
           ("Inverter 1 + 12 V battery", ["backup mode: DT battery", "phase mode: phase Y", "MCB + PZEM + DC meter (existing)"]),
           ("Inverter 2 + 12 V battery", ["backup mode: Home 4's inverter", "phase mode: phase B", "MCB + DC meter; PZEM new"])]
    ys = [100, 222, 344]
    for i, ((t, ls), y) in enumerate(zip(src, ys)):
        b += box(32, y, 206, 84, t, ls)
        b += f'<rect x="32" y="{y}" width="6" height="84" rx="3" fill="{cols[i]}"/>'
        b += line([(238, y + 42), (262, y + 42)], cols[i], 2.2, arrow=True)
    b += text(32, 452, "Coloured edges: which contactor in each", 9.5, 400, QUIET)
    b += text(32, 465, "group connects that source", 9.5, 400, QUIET)
    gy = [94, 182, 270, 358]
    for g, y in enumerate(gy):
        b += box(286, y, 268, 80, f"Group {g + 1} -> Home {g + 1}", [], fill="#ffffff")
        for k, lab in enumerate(("AC", "Inv1", "Inv2", "spare")):
            cx = 300 + k * 62
            on = k < 3
            stroke = cols[k] if on else EDGE
            b += f'<rect x="{cx}" y="{y + 28}" width="48" height="26" rx="4" fill="{"#ffffff" if on else TINT}" stroke="{stroke}" stroke-width="2"/>'
            b += text(cx + 24, y + 45, f"K{4 * g + k + 1}", 10, 700, INK if on else GREY, "middle")
            b += text(cx + 24, y + 68, lab, 9, 400, QUIET, "middle")
        b += line([(554, y + 41), (602, y + 41)], INK, 1.8, arrow=True)
    b += text(286, 456, "Hardware interlock: NC auxiliary contacts in", 9.5, 400, ORANGE)
    b += text(286, 469, "series with the other coils of the same group", 9.5, 400, ORANGE)
    homes = [("Home 1", ["PZEM-004T meter: limit, warning or trip", "essential 12 W (floor 14 W), always on",
                         "comfort 9 W | cooler 20 W | geyser 20 W", "red LED + buzzer: over-limit warning"]),
             ("Home 2 (e-rickshaw)", ["PZEM-004T meter", "essential 12 W (floor 14 W)",
                                      "comfort 9 W | cooler 20 W | geyser 20 W | EV 20 W", "EV relay = Saanjh relay rung (opted in)"]),
             ("Home 3", ["PZEM-004T meter", "essential 9 W (floor 11 W)", "comfort 7 W | cooler 28 W", "red LED + buzzer"]),
             ("Home 4 (has an inverter)", ["PZEM-004T meter", "essential 15 W (floor 17 W)",
                                           "comfort 9 W | cooler 20 W | geyser 20 W", "inverter shift: moves to Inverter 2"])]
    for (t, ls), y in zip(homes, gy):
        b += box(606, y, 362, 80, t, ls, new=True, size=9.5)
    # Pi
    py = 494
    b += f'<rect x="20" y="{py}" width="960" height="250" rx="10" fill="{MINT}" stroke="{DK}" stroke-width="1.6"/>'
    b += text(32, py + 20, "RASPBERRY PI 5 (existing): every Saanjh layer, as separate modules", 11.5, 700, DK)
    procs = [("Saanjh Node", ["reads the source PZEMs each minute; relay", "rungs, inverter shift, DT battery, rotation"]),
             ("Smart-meter emulators (IS 15959)", ["load limit (class 71), load switch (class 70):", "warn, or trip with a 3-6 min lockout"]),
             ("Head-end mock", ["10-45 min latency, 92% delivery,", "retries, sequence numbers"]),
             ("Saanjh cloud", ["forecast, water-filling with floors, policy", "guard; send ahead, correct, lift early"]),
             ("Topology learner", ["each home's phase from voltages alone;", "flags errors in the DISCOM's map"]),
             ("Console on port 8080", ["declare + second approval, kill switch,", "advice, live budget chart"])]
    for i, (t, ls) in enumerate(procs):
        x = 32 + (i % 3) * 315
        y = py + 32 + (i // 3) * 70
        b += box(x, y, 303, 60, t, ls, size=9.5)
    io = [("GPIO x16 -> the panel's 4 relay modules -> contactor coils K1-K16", INK),
          ("I2C -> MCP23017 (new) -> 16-channel relay board: appliance relays + warning LEDs", ORANGE),
          ("USB -> RS-485 / TTL adapters (new) -> PZEM bus, Modbus RTU 9600 baud, one address per meter", ORANGE),
          ("E-stop on the coil supply + 30 mA RCCB upstream (new, if not already fitted)", ORANGE)]
    for k, (s_, c) in enumerate(io):
        y = py + 186 + 16 * k
        b += f'<circle cx="38" cy="{y - 4}" r="4" fill="{c}"/>' + text(50, y, s_, 10.5, 400, INK)
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">{b}</svg>'


if __name__ == "__main__":
    out = os.path.join(HERE, "rig_diagram.svg")
    with open(out, "w") as f:
        f.write(svg())
    try:
        import cairosvg
        cairosvg.svg2png(url=out, write_to=out.replace(".svg", ".png"), output_width=2000)
    except ImportError:
        pass
    print("wrote", out)
