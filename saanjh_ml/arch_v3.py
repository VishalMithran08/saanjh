"""Refined Saanjh architecture with the ML layer (SVG, rendered to PNG for the report)."""
INK, QUIET, EDGE, TINT = "#1F2A24", "#52514e", "#B9C1BC", "#F3F5F3"
GREEN, DK, MINT, BLUE, ORANGE = "#3DCD58", "#009530", "#EAF8EE", "#2a78d6", "#eb6834"
FONT = "DejaVu Sans, Arial, sans-serif"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=12, weight=400, fill=INK, anchor="start", italic=False):
    st = ' font-style="italic"' if italic else ""
    return (f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}" font-family="{FONT}"{st}>{esc(s)}</text>')


def box(x, y, w, h, title, lines, kind="plain", tag=None):
    if kind == "ml":
        frame = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="{MINT}" stroke="{DK}" stroke-width="1.8"/>'
    elif kind == "dashed":
        frame = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="#ffffff" stroke="#7E8984" stroke-width="1.3" stroke-dasharray="5 4"/>'
    elif kind == "dark":
        frame = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="{DK}" stroke="{DK}"/>'
    else:
        frame = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="#ffffff" stroke="{EDGE}" stroke-width="1.2"/>'
    tc = "#ffffff" if kind == "dark" else INK
    lc = "#E6F5EA" if kind == "dark" else QUIET
    out = frame + text(x + 10, y + 19, title, 12, 700, tc)
    if tag:
        tw = 7.2 * len(tag) + 12
        out += f'<rect x="{x + w - tw - 7}" y="{y + 7}" width="{tw}" height="16" rx="8" fill="{DK}"/>'
        out += text(x + w - 7 - tw / 2, y + 19, tag, 9.5, 700, "#ffffff", "middle")
    for i, ln in enumerate(lines):
        out += text(x + 10, y + 36 + 14 * i, ln, 10.5, 400, lc)
    return out


def arrow(x1, y1, x2, y2, col=QUIET, w=1.6, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="{w}"{d} '
            f'marker-end="url(#a_{col[1:]})"/>')


def svg():
    W, H = 1000, 690
    mk = "".join(f'<marker id="a_{c[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{c}"/></marker>'
                 for c in (QUIET, DK, ORANGE, BLUE))
    b = f'<defs>{mk}</defs><rect width="{W}" height="{H}" fill="#ffffff"/>'
    b += text(20, 30, "Saanjh v3: an ML layer that measures and predicts, a rule layer that decides", 17, 700)
    b += text(20, 52, "Green boxes are learned models. Every model output feeds a deterministic allocator with guardrails; if a model fails, a simple rule takes over.", 11.5, 400, QUIET)
    # zones
    zones = [(20, 70, 250, 590, "FIELD (one DT, ~200 homes)"), (285, 70, 230, 590, "DISCOM boundary (per-home data stays)"),
             (530, 70, 450, 590, "SAANJH CLOUD (DT totals only)")]
    for x, y, w, h, t in zones:
        dash = ' stroke-dasharray="6 4"' if "DISCOM" in t else ""
        b += f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{TINT}" stroke="{EDGE}"{dash}/>'
        b += text(x + 12, y + 20, t, 11, 700, QUIET)
    # field
    b += box(32, 100, 226, 74, "Homes and shops", ["personal floor, alerts, credits", "clinics and water works exempt"])
    b += box(32, 188, 226, 74, "Smart meters (DLMS limiter)", ["15-min reads, outage log,", "pre-loaded evening cap"], "dashed")
    b += box(32, 276, 226, 88, "Saanjh Node at the DT", ["CTs every minute, LoRa relays,", "inverter shifts, battery;", "1-minute trim loop"], "dark")
    b += box(32, 378, 226, 60, "DT meter (RDSS)", ["energy balance every 15 min"], "dashed")
    b += box(32, 452, 226, 74, "Sub-metered panel", ["~100-150 homes with known", "essentials (calibration only)"])
    # DISCOM zone
    b += box(297, 100, 206, 74, "Head-end + MDM", ["collects reads, loads", "approved caps a day ahead"], "dashed")
    b += box(297, 188, 206, 88, "Floor learner", ["quantile regression per home", "+ conformal margin from", "the panel, weekly recalibrated"], "ml", "ML")
    b += box(297, 290, 206, 88, "Theft / NTL screener", ["LightGBM on consumption;", "solar registry excluded;", "inspection list for vigilance"], "ml", "ML")
    b += box(297, 392, 206, 74, "Policy guard", ["two approvals, kill switch,", "floors never lowered"])
    b += box(297, 480, 206, 74, "Credits and M&V", ["matched control groups,", "not per-home ML baselines"])
    # cloud
    b += box(542, 100, 210, 102, "DT forecaster", ["LightGBM quantiles, outages", "masked and imputed, weekly", "retrain; conformal + ACI bands;", "Chronos-2 as challenger"], "ml", "ML")
    b += box(762, 100, 206, 102, "k estimator", ["controllable share per DT", "from the energy balance;", "eligibility and allocator U"], "ml", "ML")
    b += box(542, 216, 210, 88, "Firm-flexibility declarer", ["MW per feeder that holds with", "90% probability (one-sided", "conformal lower bound)"], "ml", "ML")
    b += box(762, 216, 206, 88, "Stage A targeter", ["risk-adjusted ranking of", "homes to invite (stochastic", "knapsack, Kwac-Rajagopal)"], "ml", "ML")
    b += box(542, 318, 426, 74, "Allocator and envelope planner (rules, not ML)", ["feeder -> DT -> home water-filling with personal floors; 15-minute feedback;",
                                                                                 "residual rotation only beyond the declared depth; darkness ceiling"])
    b += box(542, 406, 426, 60, "Feeder totals", ["DT errors resampled jointly by date, so feeder bands stay calibrated"])
    b += box(542, 480, 426, 74, "DISCOM console and ledger", ["declared firm MW, block-by-block tracking, fairness ledger,",
                                                               "model health: coverage, drift alarms, fallbacks in use"])
    # flows
    b += arrow(258, 225, 297, 140, DK)             # meters -> head-end
    b += arrow(400, 174, 400, 188, DK)             # head-end -> floor learner
    b += arrow(258, 489, 297, 233, DK, 1.4, "4 3")  # panel -> floor learner
    b += arrow(258, 408, 297, 334, DK)             # DT meter -> NTL
    b += arrow(503, 233, 542, 150, DK)             # floors (aggregates) -> forecaster
    b += arrow(258, 320, 542, 140, ORANGE, 1.4, "5 4")   # node -> cloud
    b += arrow(503, 334, 762, 150, DK, 1.4)        # balance -> k estimator
    b += arrow(647, 202, 647, 216, DK)
    b += arrow(865, 202, 865, 216, DK)
    b += arrow(647, 304, 647, 318, QUIET)
    b += arrow(865, 304, 865, 318, QUIET)
    b += arrow(755, 392, 755, 406, QUIET)
    b += arrow(755, 466, 755, 480, QUIET)
    b += arrow(542, 355, 503, 429, QUIET)          # allocator -> policy guard
    b += arrow(297, 429, 258, 225, QUIET, 1.4)     # guard -> meters (caps)
    b += arrow(542, 380, 258, 330, ORANGE, 1.4, "5 4")   # schedules -> node
    b += text(20, 678, "Solid arrows: data and approved commands. Dashed orange: the Node's own link (4G/MQTT). Dashed boxes: DISCOM systems, emulated on the bench with Gurux DLMS.", 10.5, 400, QUIET)
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">{b}</svg>'


if __name__ == "__main__":
    import cairosvg
    open("figs/fig_architecture.svg", "w").write(svg())
    cairosvg.svg2png(url="figs/fig_architecture.svg", write_to="figs/fig_architecture.png", output_width=2000)
    print("ok")
