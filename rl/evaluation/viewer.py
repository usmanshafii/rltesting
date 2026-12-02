"""M4-05: episode viewer and demo simulator: plays episodes of one or more policies side by side, on the same episode,
and saves them as a GIF, an MP4 or a self-contained HTML player (matplotlib + Pillow only, rl/requirements-rl.txt).

    log  = record_episode(policy, spec)            # run one episode and log everything the viewer draws
    save_gif(log_or_logs, "demo.gif")              # the M4-05 contract: replays any logged episode
    show(logs)                                     # interactive window: space pause, left/right step, r restart
    save_animation(logs, "demo.html")              # .gif, .mp4 (needs ffmpeg) or .html (no extra software)
    save_log(logs, "demo.json") / load_log(...)    # record once, replay anywhere (no torch needed to replay)

What one column shows (one policy):
  * the sky sector (60 x 15 deg, 12 x 3 cells; rl/config/frozen.yaml grid): day or night sky, cloud cells, the
    deployed evidence per cell (CUSUM of RGB + uncooled LWIR, as a share of the threshold A), the four cameras'
    frames (deployed: RGB dashed, uncooled LWIR solid; training-only: cooled LWIR and MWIR dotted), the policy's look
    target when it exposes one, the drone and its recent track (ground truth, shown to the audience only), and the
    confirmations (star: correct, cross: false);
  * the evidence maps of the deployed cameras and of the two training-only cameras (info["privileged"]);
  * per camera, the drone's per-frame detection probability this step (bar; 0 when the drone is outside that
    camera's frame) and the best it could be if the head pointed at the drone's cell at the best zoom (tick): a tick
    above zero on RGB or LWIR means the deployed cameras have the drone's photons, so a miss is the policy's;
  * the deployed evidence in the drone's cell against the threshold A over time, with the steps where the drone
    is confirmable by the deployed cameras (the gate flag o, Filter 2) shaded.

The viewer runs the environment with the privileged cameras on so that it can draw them. That cannot change what the
deployed cameras see or the confirmation (separate random streams, tests/rl/test_invariants.py), so an episode played
here ends exactly as it does in the evaluation runner (tested in tests/rl/test_viewer.py).

Policies: anything `policy(obs) -> action` (with optional `reset(episode_seed)`), as in rl.evaluation.evaluate. A
policy with `needs_info = True` is called `policy(obs, info)` (a privileged teacher; never a deployed arm). Its run
uses `SkyEnv(actor_bands=policy.bands)` when it has `bands`. Ready-made policies and checkpoint loading:
rl/evaluation/demo_policies.py; the command line: `python -m rl.scripts.demo` (rl/DEMO.md).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rl import contracts as C
from rl.env import geometry as geo

STEP_S = C.FROZEN["cameras"]["frames_per_step"] / C.FROZEN["cameras"]["frame_hz"]      # 0.2 s
BAND_LABEL = {"rgb": "RGB", "lwir": "LWIR", "lwir_cooled": "LWIR\ncooled*", "mwir": "MWIR*"}
BAND_COLOR = {"rgb": "#f4f4f4", "lwir": "#22d3ee", "lwir_cooled": "#e879f9", "mwir": "#fb923c"}
BAND_STYLE = {"rgb": "--", "lwir": "-", "lwir_cooled": ":", "mwir": ":"}
LOG_VERSION = 1


# ---------------------------------------------------------------------------------------------------- recording
def look_target(policy):
    """(cell, zoom) the policy is heading for, if it says so (duck-typed; None otherwise)."""
    f = getattr(policy, "look_target", None)
    if callable(f):
        return f()
    tgt = getattr(policy, "target", None)                         # BayesSearchPolicy
    if tgt is None and hasattr(policy, "cycle") and hasattr(policy, "i"):
        tgt = policy.cycle[policy.i]                              # RasterPolicy
    if tgt is None:
        return None
    return (tuple(int(v) for v in tgt), int(getattr(policy, "zoom", 0)))


def _drone_pd(env, band: str, zoom: int, pointing) -> tuple[bool, float]:
    """(drone in this camera's frame, its per-frame detection probability there) at this step."""
    d, spec = env.drone, env.episode
    if not d.in_sector or env.sensor.nominal_pd(band, spec) is None:   # None: the band is off (RGB at night)
        return False, 0.0
    hfov = geo.band_hfov(band, zoom)
    if not geo.in_frame(d.az, d.el, pointing, hfov):
        return False, 0.0
    return True, float(env.sensor.pd_per_frame(band, geo.size_px(spec.span_m, d.range_m, hfov), spec))


def _step_record(env, info, policy, action) -> dict:
    d = env.drone
    pd_now, pd_best = {}, {}
    for b in C.BANDS:
        inside, pd = _drone_pd(env, b, env.zoom, env.pointing)
        pd_now[b] = pd if inside else 0.0
        pd_best[b] = max((_drone_pd(env, b, z, d.cell)[1] for z in range(C.N_ZOOM)), default=0.0) \
            if d.in_sector else 0.0
    ev = info["events"]
    priv = info["privileged"]
    tgt = look_target(policy) if policy is not None else None
    return dict(
        t=int(env.t), pointing=list(env.pointing), zoom=int(env.zoom), action=None if action is None else int(action),
        target=None if tgt is None else [list(tgt[0]), int(tgt[1])],
        evidence=np.asarray(env.actor_map.L, float).round(4).tolist(),
        priv={b: np.asarray(priv[f"evidence_{b}"], float).round(4).tolist() for b in C.PRIVILEGED_BANDS},
        drone=dict(in_sector=bool(d.in_sector), az=None if not d.in_sector else float(d.az),
                   el=None if not d.in_sector else float(d.el),
                   range_m=None if not d.in_sector else float(d.range_m),
                   cell=None if d.cell is None else list(d.cell)),
        confirmable=bool(info["truth"]["confirmable"]),
        confirmed_cell=None if ev["confirmed_cell"] is None else list(ev["confirmed_cell"]),
        correct=bool(ev["correct"]), false=bool(ev["false_confirmation"]),
        reward=float(sum(info["reward_terms"].values())),
        pd_now={b: round(v, 4) for b, v in pd_now.items()}, pd_best={b: round(v, 4) for b, v in pd_best.items()})


def record_episode(policy, spec, *, label: str | None = None, sensor_model=None, threshold_A: float | None = None,
                   env_kwargs: dict | None = None, note: str = "") -> dict:
    """Run `policy` on one episode (an EpisodeSpec, its dict, or an episode seed of the 'train' condition) and return
    the episode log the viewer draws. The environment is the evaluation runner's, with the privileged cameras on."""
    from rl.env import SkyEnv, default_sensor_model
    from rl.env.scenario import sample_episode_spec
    if isinstance(spec, (int, np.integer)):
        spec = sample_episode_spec(int(spec), "train")
    spec = spec if isinstance(spec, C.EpisodeSpec) else C.EpisodeSpec.from_dict(spec)
    kw = dict(actor_bands=getattr(policy, "bands", "student"), compute_privileged=True)
    kw.update(env_kwargs or {})
    env = SkyEnv(threshold_A=threshold_A, sensor_model=sensor_model or default_sensor_model(), **kw)
    if hasattr(policy, "reset"):
        policy.reset(spec.seed)
    obs, info = env.reset(options={"episode_spec": spec})
    steps = [_step_record(env, info, None, None)]
    needs_info = bool(getattr(policy, "needs_info", False))
    done, ret, n_false = False, 0.0, 0
    while not done:
        a = policy(obs, info) if needs_info else policy(obs)
        target = look_target(policy)                               # what the policy aimed at when it chose `a`
        obs, r, term, trunc, info = env.step(a)
        rec = _step_record(env, info, None, a)
        rec["target"] = None if target is None else [list(target[0]), int(target[1])]
        steps.append(rec)
        ret += r
        n_false += int(info["events"]["false_confirmation"])
        done = term or trunc
    conf = [s for s in steps if s["correct"]]
    cfg = policy.config() if hasattr(policy, "config") else {}
    return dict(
        log_version=LOG_VERSION, label=label or getattr(policy, "label", None) or type(policy).__name__,
        note=note or getattr(policy, "note", ""), policy_config=cfg, actor_bands=kw["actor_bands"],
        threshold_A=float(env.A), spec=spec.to_dict(), env_version=C.ENV_VERSION,
        sensor_version=env.sensor.version, cloud_cells=[list(c) for c in spec.cloud_cells], steps=steps,
        outcome=dict(correct=bool(conf), steps=len(steps) - 1, false_confirmations=n_false, ret=float(ret),
                     confirm_time_s=conf[0]["t"] * STEP_S if conf else None,
                     confirm_range_m=conf[0]["drone"]["range_m"] if conf else None,
                     ever_confirmable=bool(info["truth"]["ever_confirmable"])))


def save_log(logs, path) -> None:
    logs = logs if isinstance(logs, list) else [logs]
    Path(path).write_text(json.dumps(dict(log_version=LOG_VERSION, episodes=logs)), encoding="utf-8")


def load_log(path) -> list[dict]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    eps = d["episodes"] if isinstance(d, dict) and "episodes" in d else d
    return eps if isinstance(eps, list) else [eps]


# ---------------------------------------------------------------------------------------------------- drawing
def _spec_line(spec: dict) -> str:
    parts = [f"episode {spec['seed']}", "day" if spec["is_day"] else "night",
             f"{len(spec.get('cloud_cells', []))} cloud cells" if spec.get("cloudy") else "clear sky"]
    if spec["drone_present"]:
        parts += [f"drone {spec['span_m']:.1f} m span at {spec['speed_mps']:.0f} m/s, enters at "
                  f"{spec['entry_range_m'] / 1000:.1f} km"]
    else:
        parts += ["no drone (false-alarm test)"]
    return " · ".join(parts)


def _status(log: dict, i: int) -> tuple[str, str]:
    """(text, colour) of the column's status line at step index i."""
    st = log["steps"]
    s = st[i]
    if any(x["correct"] for x in st[:i + 1]):
        c = next(x for x in st[:i + 1] if x["correct"])
        return f"CONFIRMED at {c['drone']['range_m'] / 1000:.2f} km, t = {c['t'] * STEP_S:.1f} s", "#4ade80"
    nf = sum(x["false"] for x in st[:i + 1])
    if i == len(st) - 1:
        if log["spec"]["drone_present"]:
            txt = "MISSED (drone left the sector)" if log["outcome"]["ever_confirmable"] else \
                "not confirmed (no signal in the deployed cameras)"
            return txt + (f", {nf} false" if nf else ""), "#f87171" if log["outcome"]["ever_confirmable"] else "#cbd5e1"
        return ("no drone: " + (f"{nf} false confirmation(s)" if nf else "no false confirmation")), \
            "#f87171" if nf else "#4ade80"
    if nf:
        return f"searching · {nf} false confirmation(s)", "#fbbf24"
    return "searching", "#e2e8f0"


class _Column:
    """The artists of one policy's column; `update(i)` moves them to step index i."""

    def __init__(self, fig, gs, log: dict, t_max_s: float):
        import matplotlib.patches as mp
        from matplotlib.gridspec import GridSpecFromSubplotSpec
        self.log, self.A = log, float(log["threshold_A"])
        spec = log["spec"]
        sub = GridSpecFromSubplotSpec(4, 1, subplot_spec=gs, height_ratios=[1.75, 0.95, 1.15, 1.15], hspace=0.62)
        g = C.GRID
        # ---- sky
        ax = self.ax = fig.add_subplot(sub[0])
        ax.set_xlim(g.az_min - 1, g.az_max + 1)
        ax.set_ylim(g.el_min - 1, g.el_max + 1)
        ax.set_aspect("equal")
        ax.set_facecolor("#111827")
        top, bot = ((0.36, 0.60, 0.85), (0.70, 0.83, 0.94)) if spec["is_day"] else ((0.02, 0.04, 0.12),
                                                                                    (0.10, 0.14, 0.28))
        grad = np.linspace(0, 1, 64)[:, None, None]
        sky = (1 - grad) * np.array(bot) + grad * np.array(top)
        ax.imshow(np.repeat(sky, 2, axis=1), extent=(g.az_min, g.az_max, g.el_min, g.el_max), origin="lower",
                  aspect="auto", zorder=0)
        rng = np.random.default_rng(int(spec["seed"]))
        for r, c in log.get("cloud_cells", []):
            az0, el0 = g.az_min + c * g.cell, g.el_min + r * g.cell
            for _ in range(5):
                ax.add_patch(mp.Ellipse((az0 + rng.uniform(1, 4), el0 + rng.uniform(1.2, 3.8)), rng.uniform(2.5, 4.5),
                                        rng.uniform(1.2, 2.2), color=(0.82, 0.84, 0.88) if spec["is_day"] else
                                        (0.35, 0.37, 0.42), alpha=0.55, lw=0, zorder=1))
        self.heat = ax.imshow(np.zeros(C.GRID_SHAPE + (4,)), extent=(g.az_min, g.az_max, g.el_min, g.el_max),
                              origin="lower", interpolation="nearest", aspect="auto", zorder=2)
        from matplotlib.collections import LineCollection
        segs = [[(a, g.el_min), (a, g.el_max)] for a in geo.az_edges()] + \
            [[(g.az_min, e), (g.az_max, e)] for e in geo.el_edges()]
        self.grid = ax.add_collection(LineCollection(segs, colors="white", linewidths=0.3, alpha=0.35, zorder=3))
        self.frames = {}
        for b in C.BANDS:
            p = mp.Rectangle((0, 0), 1, 1, fill=False, ec=BAND_COLOR[b], ls=BAND_STYLE[b],
                             lw=2.0 if b in C.STUDENT_BANDS else 1.4, zorder=6)
            ax.add_patch(p)
            self.frames[b] = p
        self.target = mp.Rectangle((0, 0), g.cell, g.cell, fill=False, ec="#facc15", lw=1.6, ls=(0, (2, 2)),
                                   zorder=5)
        ax.add_patch(self.target)
        self.trail, = ax.plot([], [], color="#fde047", lw=1.0, alpha=0.8, zorder=7)
        self.drone = ax.scatter([], [], s=46, marker="^", c="#fde047", edgecolors="black", linewidths=0.8, zorder=8)
        self.drone_txt = ax.text(0, 0, "", color="#fde047", fontsize=7, zorder=9, ha="left", va="bottom")
        self.hits = ax.scatter([], [], s=260, marker="*", c="#4ade80", edgecolors="black", zorder=10)
        self.falses = ax.scatter([], [], s=90, marker="X", c="#f87171", edgecolors="black", zorder=10)
        ax.set_xticks([g.az_min, 0, g.az_max])
        ax.set_yticks([g.el_min, g.el_max])
        ax.tick_params(colors="#94a3b8", labelsize=7)
        ax.set_xlabel("azimuth (deg)", color="#94a3b8", fontsize=7, labelpad=1)
        title = log["label"] + (f"\n{log['note']}" if log.get("note") else "")
        ax.set_title(title, color="#fca5a5" if "STAND-IN" in title else "white", fontsize=10, fontweight="bold",
                     pad=16)
        self.status = ax.text(0.5, 1.02, "", transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5,
                              fontweight="bold")
        self.clock = ax.text(0.01, 0.97, "", transform=ax.transAxes, ha="left", va="top", fontsize=7,
                             color="white", zorder=11,
                             bbox=dict(boxstyle="round,pad=0.2", fc=(0, 0, 0, 0.45), ec="none"))
        # ---- evidence maps: deployed, cooled LWIR, MWIR
        mg = GridSpecFromSubplotSpec(1, 3, subplot_spec=sub[1], wspace=0.08)
        self.maps = []
        for k, (name, key) in enumerate((("deployed RGB+LWIR", "student"), ("LWIR cooled*", "lwir_cooled"),
                                         ("MWIR*", "mwir"))):
            m = fig.add_subplot(mg[k])
            im = m.imshow(np.zeros(C.GRID_SHAPE), origin="lower", cmap="inferno", vmin=0, vmax=1,
                          interpolation="nearest", aspect="auto")
            m.set_xticks([])
            m.set_yticks([])
            m.set_title(name, fontsize=7, color="white" if key == "student" else "#cbd5e1", pad=2)
            for sp in m.spines.values():
                sp.set_color(BAND_COLOR["lwir"] if key == "student" else "#64748b")
            box = m.add_patch(mp.Rectangle((-0.5, -0.5), 1, 1, fill=False, ec="#fde047", lw=1.2))
            self.maps.append((key, im, box))
        # ---- detection probability per camera
        bx = self.bars_ax = fig.add_subplot(sub[2])
        bx.set_facecolor("#0f172a")
        xs = np.arange(len(C.BANDS))
        self.bars = bx.bar(xs, np.zeros(len(xs)), color=[BAND_COLOR[b] for b in C.BANDS], width=0.6,
                           edgecolor="#e2e8f0", lw=0.4)
        self.bars = list(self.bars)
        for bar, b in zip(self.bars, C.BANDS):
            if b in C.PRIVILEGED_BANDS:
                bar.set_hatch("///")
                bar.set_alpha(0.75)
        self.best = bx.scatter(xs, np.zeros(len(xs)), marker="_", s=420, c="white", linewidths=2.0, zorder=5)
        bx.set_xticks(xs, [BAND_LABEL[b] for b in C.BANDS], fontsize=6.5, color="#e2e8f0")
        bx.set_ylim(0, 1.02)
        bx.set_yticks([0, 0.5, 1])
        bx.tick_params(colors="#94a3b8", labelsize=6.5)
        bx.set_title("drone detection probability per frame: bar now, tick = if pointed at it",
                     fontsize=6.5, color="#cbd5e1", pad=2)
        # ---- evidence over time
        tx = self.time_ax = fig.add_subplot(sub[3])
        tx.set_facecolor("#0f172a")
        t = np.array([s["t"] * STEP_S for s in log["steps"]])
        ev = np.array([s["evidence"][s["drone"]["cell"][0]][s["drone"]["cell"][1]] if s["drone"]["cell"] else np.nan
                       for s in log["steps"]])
        pv = np.array([max(s["priv"][b][s["drone"]["cell"][0]][s["drone"]["cell"][1]] for b in C.PRIVILEGED_BANDS)
                       if s["drone"]["cell"] else np.nan for s in log["steps"]])
        self.t, self.ev, self.pv = t, ev / self.A, pv / self.A
        conf = np.array([s["confirmable"] for s in log["steps"]])
        tx.fill_between(t, 0, 1.6, where=conf, color="#22c55e", alpha=0.12, step="mid", lw=0)
        tx.axhline(1.0, color="#f87171", lw=1.0, ls="--")
        tx.text(0.0, 1.03, " threshold A", color="#f87171", fontsize=6, va="bottom")
        self.ev_line, = tx.plot([], [], color=BAND_COLOR["lwir"], lw=1.4, label="deployed")
        self.pv_line, = tx.plot([], [], color=BAND_COLOR["mwir"], lw=1.0, ls=":", label="training-only (best)")
        self.now = tx.axvline(0, color="white", lw=0.6, alpha=0.6)
        tx.set_xlim(0, max(t_max_s, 1.0))
        tx.set_ylim(0, 1.6)
        tx.set_yticks([0, 1])
        tx.tick_params(colors="#94a3b8", labelsize=6.5)
        tx.set_xlabel("time (s)", color="#94a3b8", fontsize=6.5, labelpad=1)
        tx.set_title("evidence in the drone's cell / A (green: deployed cameras could confirm)", fontsize=6.5,
                     color="#cbd5e1", pad=2)
        tx.legend(fontsize=5.5, loc="upper right", frameon=False, labelcolor="#e2e8f0")
        for a in (bx, tx):
            for sp in a.spines.values():
                sp.set_color("#334155")
        # everything update() changes, in drawing order (the rest is drawn once and blitted)
        self.animated = [self.heat, self.grid, self.target, *self.frames.values(), self.trail, self.drone,
                         self.drone_txt, self.hits, self.falses, self.status, self.clock]
        for _, im, box in self.maps:
            self.animated += [im, *im.axes.spines.values(), box]
        self.animated += [*self.bars, self.best, self.ev_line, self.pv_line, self.now]
        for a in self.animated:
            a.set_animated(True)

    def update(self, i: int) -> None:
        from matplotlib import colormaps
        st = self.log["steps"]
        i = min(i, len(st) - 1)
        s = st[i]
        g = C.GRID
        ev = np.clip(np.asarray(s["evidence"]) / self.A, 0, 1)
        rgba = colormaps["YlOrRd"](0.25 + 0.75 * ev)
        rgba[..., 3] = np.where(ev < 0.03, 0.0, 0.85 * ev ** 0.7)
        self.heat.set_data(rgba)
        pr, pc = s["pointing"]
        for b, p in self.frames.items():
            a0, a1, e0, e1 = geo.frame_box((pr, pc), geo.band_hfov(b, s["zoom"]))
            p.set_xy((a0, e0))
            p.set_width(a1 - a0)
            p.set_height(e1 - e0)
            p.set_visible(not (b == "rgb" and not self.log["spec"]["is_day"]))
        if s["target"] is not None:
            (tr, tc), _ = s["target"]
            self.target.set_xy((g.az_min + tc * g.cell, g.el_min + tr * g.cell))
            self.target.set_visible(True)
        else:
            self.target.set_visible(False)
        d = s["drone"]
        trail = [(x["drone"]["az"], x["drone"]["el"]) for x in st[max(0, i - 40):i + 1] if x["drone"]["in_sector"]]
        self.trail.set_data([p[0] for p in trail], [p[1] for p in trail])
        if d["in_sector"]:
            self.drone.set_offsets([[d["az"], d["el"]]])
            self.drone_txt.set_position((d["az"] + 0.8, d["el"] + 0.5))
            self.drone_txt.set_text(f"{d['range_m'] / 1000:.1f} km")
        else:
            self.drone.set_offsets(np.empty((0, 2)))
            self.drone_txt.set_text("")
        cen = lambda rc: geo.cell_center(rc[0], rc[1])                         # noqa: E731
        hits = [cen(x["confirmed_cell"]) for x in st[:i + 1] if x["correct"]]
        falses = [cen(x["confirmed_cell"]) for x in st[:i + 1] if x["false"]]
        self.hits.set_offsets(np.array(hits) if hits else np.empty((0, 2)))
        self.falses.set_offsets(np.array(falses) if falses else np.empty((0, 2)))
        txt, col = _status(self.log, i)
        self.status.set_text(txt)
        self.status.set_color(col)
        self.clock.set_text(f"t = {s['t'] * STEP_S:5.1f} s   field {C.ZOOM_HFOV_DEG[s['zoom']]:.0f} deg")
        for key, im, box in self.maps:
            m = np.asarray(s["evidence"] if key == "student" else s["priv"][key]) / self.A
            im.set_data(np.clip(m, 0, 1))
            if d["cell"] is not None:
                box.set_xy((d["cell"][1] - 0.5, d["cell"][0] - 0.5))
                box.set_visible(True)
            else:
                box.set_visible(False)
        for bar, b in zip(self.bars, C.BANDS):
            bar.set_height(s["pd_now"][b])
        self.best.set_offsets(np.column_stack([np.arange(len(C.BANDS)), [s["pd_best"][b] for b in C.BANDS]]))
        self.ev_line.set_data(self.t[:i + 1], self.ev[:i + 1])
        self.pv_line.set_data(self.t[:i + 1], self.pv[:i + 1])
        self.now.set_xdata([self.t[i], self.t[i]])


def build_figure(logs, *, title: str | None = None, dpi: int = 100):
    """A figure with one column per log, all on the same episode clock. Returns (fig, update(frame_step))."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    logs = logs if isinstance(logs, list) else [logs]
    n = len(logs)
    fig = plt.figure(figsize=(4.3 * n + 0.4, 8.0), dpi=dpi, facecolor="#0b1120")
    gs = fig.add_gridspec(1, n, left=0.05 / n + 0.02, right=0.985, top=0.84, bottom=0.10, wspace=0.22)
    t_max = max(len(l["steps"]) - 1 for l in logs) * STEP_S
    cols = [_Column(fig, gs[k], l, t_max) for k, l in enumerate(logs)]
    specs = {json.dumps(l["spec"], sort_keys=True) for l in logs}
    head = title or ("Same episode, different policies" if len(specs) == 1 and n > 1 else "Episode replay")
    fig.text(0.5, 0.975, head, ha="center", va="top", color="white", fontsize=13, fontweight="bold")
    fig.text(0.5, 0.945, _spec_line(logs[0]["spec"]) + f" · threshold A = {logs[0]['threshold_A']:g}", ha="center",
             va="top", color="#cbd5e1", fontsize=8.5)
    handles = [Line2D([], [], color=BAND_COLOR[b], ls=BAND_STYLE[b], lw=2,
                      label=BAND_LABEL[b].replace("\n", " ") + (" frame" if b in C.STUDENT_BANDS else " frame"))
               for b in C.BANDS]
    handles += [Line2D([], [], color="#facc15", ls=(0, (2, 2)), lw=1.5, label="look target"),
                Line2D([], [], color="#fde047", marker="^", ls="", label="drone (truth)"),
                Line2D([], [], color="#4ade80", marker="*", ls="", ms=10, label="confirmed"),
                Line2D([], [], color="#f87171", marker="X", ls="", label="false confirmation")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.012), ncol=min(9, len(handles)),
               fontsize=7, frameon=False, labelcolor="#e2e8f0", handlelength=2.2)
    fig.text(0.995, 0.003, "* training-only cameras: never seen by the deployed policy", ha="right", va="bottom",
             fontsize=6.5, color="#94a3b8")

    def update(step: int):
        for c in cols:
            c.update(step)
        return [a for c in cols for a in c.animated]

    update(0)
    return fig, update


def n_steps(logs) -> int:
    logs = logs if isinstance(logs, list) else [logs]
    return max(len(l["steps"]) for l in logs)


def frame_steps(logs, stride: int = 2, hold_s: float = 2.0, fps: float = 10.0) -> list[int]:
    """The step indices drawn: every `stride`-th, the last one, then a hold on the end."""
    n = n_steps(logs)
    idx = list(range(0, n, max(1, int(stride))))
    if idx[-1] != n - 1:
        idx.append(n - 1)
    return idx + [n - 1] * int(round(hold_s * fps))


class FastRenderer:
    """Draws the static parts once and, per frame, only the artists that change (blitting): several times faster
    than redrawing the figure, which matters for a 900-step episode in four columns."""

    def __init__(self, logs, *, title: str | None = None, dpi: int = 80):
        self.fig, self.update = build_figure(logs, title=title, dpi=dpi)
        self.canvas = self.fig.canvas
        self.canvas.draw()                                     # animated artists are left out of this draw
        self.bg = self.canvas.copy_from_bbox(self.fig.bbox)

    def frame(self, step: int):
        """The figure at `step` as a PIL RGB image."""
        from PIL import Image
        self.canvas.restore_region(self.bg)
        for a in self.update(step):
            self.fig.draw_artist(a)
        buf = np.asarray(self.canvas.buffer_rgba())
        return Image.fromarray(buf[..., :3].copy())

    def close(self) -> None:
        import matplotlib.pyplot as plt
        plt.close(self.fig)


_HTML = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>{title}</title><style>
body{{background:#0b1120;color:#e2e8f0;font:14px system-ui,sans-serif;margin:0;text-align:center}}
img{{max-width:100%;height:auto}} .bar{{padding:8px}} button{{font-size:15px;margin:0 4px;padding:4px 12px}}
input[type=range]{{width:60%;vertical-align:middle}}</style></head><body>
<img id="f" alt="frame"><div class="bar"><button id="pp">pause</button><button id="st">step</button>
<input id="s" type="range" min="0" value="0"> <span id="t"></span>
<select id="sp"><option value="2">0.5x</option><option value="1" selected>1x</option><option value="0.5">2x</option>
<option value="0.25">4x</option></select></div>
<div style="font-size:12px;color:#94a3b8">space: play/pause · arrows: step · {n} frames at {fps:g} fps</div>
<script>
const F={frames};const im=document.getElementById('f'),s=document.getElementById('s'),pp=document.getElementById('pp');
const t=document.getElementById('t');s.max=F.length-1;let i=0,play=true,mult=1;
function show(k){{i=Math.max(0,Math.min(F.length-1,k));im.src='data:image/jpeg;base64,'+F[i];s.value=i;t.textContent=(i+1)+'/'+F.length;}}
function loop(){{if(play){{if(i>=F.length-1){{play=false;pp.textContent='play';}}else show(i+1);}}setTimeout(loop,{ms}*mult);}}
pp.onclick=()=>{{play=!play;if(play&&i>=F.length-1)show(0);pp.textContent=play?'pause':'play';}};
document.getElementById('st').onclick=()=>{{play=false;pp.textContent='play';show(i+1);}};
document.getElementById('sp').onchange=e=>{{mult=parseFloat(e.target.value);}};
s.oninput=()=>{{play=false;pp.textContent='play';show(parseInt(s.value));}};
document.onkeydown=e=>{{if(e.key===' '){{pp.onclick();e.preventDefault();}}else if(e.key==='ArrowRight'){{play=false;show(i+1);}}
else if(e.key==='ArrowLeft'){{play=false;show(i-1);}}}};show(0);loop();
</script></body></html>"""


def save_animation(logs, path, *, stride: int = 2, fps: float = 10.0, title: str | None = None,
                   dpi: int = 80, at_step: int | None = None) -> Path:
    """Write the episode(s) as .gif (Pillow), .html (a self-contained player: play/pause, slider, speed; no extra
    software), .mp4 (needs ffmpeg on the PATH) or .png (one still at `at_step`, default the last). Returns the path."""
    import base64
    import io
    import shutil
    import subprocess
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suf = path.suffix.lower()
    if suf not in (".gif", ".html", ".htm", ".mp4", ".png"):
        raise ValueError("output must end in .gif, .mp4, .html or .png")
    r = FastRenderer(logs, title=title, dpi=dpi)
    try:
        if suf == ".png":
            r.frame(n_steps(logs) - 1 if at_step is None else int(at_step)).save(path)
            return path
        steps = frame_steps(logs, stride, fps=fps)
        if suf == ".gif":
            uniq = list(dict.fromkeys(steps))                  # the end hold becomes a longer last frame
            frames = [r.frame(k).quantize(colors=128, method=2) for k in uniq]
            ms = [int(round(1000 / fps))] * len(uniq)
            ms[-1] *= 1 + len(steps) - len(uniq)
            frames[0].save(path, save_all=True, append_images=frames[1:], duration=ms, loop=0, optimize=False)
        elif suf in (".html", ".htm"):
            enc = []
            for k in steps:
                b = io.BytesIO()
                r.frame(k).save(b, format="JPEG", quality=82)
                enc.append(base64.b64encode(b.getvalue()).decode("ascii"))
            path.write_text(_HTML.format(title=title or "RL demo", frames=json.dumps(enc), n=len(enc), fps=fps,
                                         ms=int(round(1000 / fps))), encoding="utf-8")
        else:
            exe = shutil.which("ffmpeg")
            if exe is None:
                raise RuntimeError("MP4 needs ffmpeg on the PATH; save a .gif or .html instead")
            first = r.frame(steps[0])
            w, h = first.size
            cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                   "-r", f"{fps:g}", "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
                   "-vcodec", "libx264", str(path)]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as pr:
                pr.stdin.write(first.tobytes())
                for k in steps[1:]:
                    pr.stdin.write(r.frame(k).tobytes())
                pr.stdin.close()
                if pr.wait() != 0:
                    raise RuntimeError("ffmpeg failed")
    finally:
        r.close()
    return path


def save_gif(episode_log, path: str, **kwargs) -> None:
    """M4-05 contract: replay a logged episode (or a list of them, side by side) as a GIF."""
    save_animation(episode_log, path if str(path).lower().endswith(".gif") else f"{path}.gif", **kwargs)


def show(logs, *, stride: int = 1, fps: float = 12.0, title: str | None = None, block: bool = True):
    """Interactive window, drawn by blitting the whole figure (the static parts are drawn only on resize). Keys:
    space play/pause, right/left one step, up/down speed x2 / x0.5, r restart, home/end first/last step."""
    import matplotlib.pyplot as plt
    fig, update = build_figure(logs, title=title)
    fig.text(0.005, 0.003, "space play/pause · arrows step / speed · r restart", fontsize=6.5, color="#94a3b8")
    canvas = fig.canvas
    n = n_steps(logs)
    state = dict(i=0, playing=True, speed=max(1, int(stride)), bg=None)

    def paint():
        if state["bg"] is None:
            return
        canvas.restore_region(state["bg"])
        for a in update(state["i"]):
            fig.draw_artist(a)
        canvas.blit(fig.bbox)
        canvas.flush_events()

    def on_draw(_):                                    # full redraw (first show, resize): refresh the background
        state["bg"] = canvas.copy_from_bbox(fig.bbox)
        for a in update(state["i"]):
            fig.draw_artist(a)

    def tick():
        if state["playing"]:
            state["i"] = min(state["i"] + state["speed"], n - 1)
            if state["i"] >= n - 1:
                state["playing"] = False
            paint()

    def on_key(ev):
        k = ev.key
        if k == " ":
            state["playing"] = not state["playing"]
            if state["playing"] and state["i"] >= n - 1:
                state["i"] = 0
        elif k == "right":
            state["playing"], state["i"] = False, min(state["i"] + 1, n - 1)
        elif k == "left":
            state["playing"], state["i"] = False, max(state["i"] - 1, 0)
        elif k == "up":
            state["speed"] = min(state["speed"] * 2, 32)
        elif k == "down":
            state["speed"] = max(state["speed"] // 2, 1)
        elif k == "r":
            state["i"], state["playing"] = 0, True
        elif k == "home":
            state["i"] = 0
        elif k == "end":
            state["i"] = n - 1
        paint()

    canvas.mpl_connect("draw_event", on_draw)
    canvas.mpl_connect("key_press_event", on_key)
    timer = canvas.new_timer(interval=int(round(1000.0 / fps)))
    timer.add_callback(tick)
    timer.start()
    fig._demo_timer = timer                            # keep a reference while the window is open
    if block:
        plt.show()
    return fig


def summary_line(log: dict) -> str:
    o = log["outcome"]
    if o["correct"]:
        res = f"confirmed at {o['confirm_range_m'] / 1000:.2f} km after {o['confirm_time_s']:.1f} s"
    elif log["spec"]["drone_present"]:
        res = "missed" if o["ever_confirmable"] else "not confirmable by the deployed cameras"
    else:
        res = "no drone"
    return f"{log['label']:<32s} {res}; false confirmations {o['false_confirmations']}; return {o['ret']:.3f}"


__all__ = ["record_episode", "save_log", "load_log", "build_figure", "save_animation", "save_gif", "show",
           "summary_line", "look_target", "frame_steps", "STEP_S"]

