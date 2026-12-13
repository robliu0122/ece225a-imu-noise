# %% [markdown]
# # IMU noise assumptions, 111 h static data (TUM VI)
# ECE 225A final proj. data from `download_tumvi_static.py` -> `../data/tumvi_static/`

# %%
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
if "ipykernel" not in sys.modules:
    mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats
from scipy.optimize import fsolve
from statsmodels.stats.diagnostic import acorr_ljungbox

try:
    BASE = Path(__file__).resolve().parent.parent
except NameError:  # nb
    BASE = Path.cwd().parent
DATA, FIG, RES = BASE / "data", BASE / "figures", BASE / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
rng = np.random.default_rng(225)
R = {}
RECOMPUTE_ALLAN = True

COL = ["#257de0", "#f47230", "#00b894"]
LS = ["-", "--", ":"]
GRAY = "#555555"
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "grid.linewidth": 0.4, "grid.color": "#dddddd", "grid.alpha": 1.0,
    "lines.linewidth": 1.1, "lines.markersize": 3, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "figure.dpi": 150,
})
W1 = 3.45  # ieee col width, in

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)

def show(fig, name):
    fig.savefig(FIG / name)
    if "ipykernel" in sys.modules:
        plt.show()
    else:
        plt.close(fig)

# %% [markdown]
# ## 1. load + basic checks

# %%
t = np.load(DATA / "tumvi_static" / "time_s.npy", mmap_mode="r")
X = np.load(DATA / "tumvi_static" / "imu_f32.npy")  # gx gy gz ax ay az temp, ~2.2GB
meta = json.load(open(DATA / "tumvi_static" / "meta.json"))
N = len(t)
NAMES = ["gyro x", "gyro y", "gyro z", "acc x", "acc y", "acc z"]
dt = np.diff(np.asarray(t))
tau0 = float(np.median(dt)); fs = 1 / tau0
gap = dt > 1.5 * tau0
dur_h = (t[-1] - t[0]) / 3600
qstep = []  # quant step = min nonzero diff, 1st 1M samp
for c in range(6):
    d = np.abs(np.diff(X[:1_000_000, c].astype(np.float64)))
    qstep.append(float(d[d > 0].min()))
temp = X[:, 6]
R["data"] = dict(N=int(N), duration_h=float(dur_h), tau0=tau0, fs=fs, md5_ok=meta["md5_ok"],
                 n_gaps=int(gap.sum()), missing_s=float((dt[gap] - tau0).sum()), max_gap_s=float(dt.max()),
                 dt_std=float(dt.std()), temp_min=float(temp.min()), temp_max=float(temp.max()),
                 qstep=qstep, raw_mean=[float(X[:, c].mean(dtype=np.float64)) for c in range(6)],
                 raw_std=[float(X[:, c].std(dtype=np.float64)) for c in range(6)])
del dt, gap
print(json.dumps(R["data"], indent=1))

# %% [markdown]
# ## 2. bias vs temp, 10 min blocks (fig 1)

# %%
B = int(round(600 * fs))
nb = N // B
bm = np.stack([X[:nb * B, c].astype(np.float64).reshape(nb, B).mean(1) for c in range(7)], 1)
th = (np.arange(nb) + 0.5) * B * tau0 / 3600
dev = bm[:, :6] - bm[:, :6].mean(0)
gyro_dph = np.degrees(dev[:, :3]) * 3600
acc_mg = dev[:, 3:6] / 9.80665 * 1000

corr = []
for c in range(6):
    r, p = stats.pearsonr(bm[:, 6], bm[:, c])
    z = np.arctanh(r); se = 1 / np.sqrt(nb - 3)  # fisher
    slope = np.polyfit(bm[:, 6], bm[:, c], 1)[0]
    corr.append(dict(r=float(r), lo=float(np.tanh(z - 1.96 * se)), hi=float(np.tanh(z + 1.96 * se)), slope=float(slope)))
R["temp_corr"] = corr
R["block_range"] = dict(gyro_dph_ptp=[float(np.ptp(gyro_dph[:, i])) for i in range(3)],
                        acc_mg_ptp=[float(np.ptp(acc_mg[:, i])) for i in range(3)],
                        temp_ptp=float(np.ptp(bm[:, 6])))
for c in range(6):
    print(NAMES[c], "r w/ temp", round(corr[c]["r"], 3))

fig, ax = plt.subplots(3, 1, figsize=(W1, 3.3), sharex=True, gridspec_kw=dict(hspace=0.12))
for i, a in enumerate("xyz"):
    ax[0].plot(th, gyro_dph[:, i], color=COL[i], ls=LS[i], label="gyro " + a)
    ax[1].plot(th, acc_mg[:, i], color=COL[i], ls=LS[i], label="acc " + a)
ax[2].plot(th, bm[:, 6], color=GRAY)
ax[0].set_ylabel("gyro bias\nchange (°/h)"); ax[1].set_ylabel("acc bias\nchange (mg)"); ax[2].set_ylabel("temperature\n(°C)")
ax[2].set_xlabel("time since start (h)")
for a in ax:
    a.grid(True, axis="y"); a.margins(x=0)
ax[0].legend(ncol=3, loc="lower center", bbox_to_anchor=(0.62, 0.0), handlelength=1.8, borderaxespad=0.1, columnspacing=1.0)
ax[1].legend(ncol=3, loc="upper center", bbox_to_anchor=(0.62, 1.0), handlelength=1.8, borderaxespad=0.1, columnspacing=1.0)
fig.align_ylabels(ax)
show(fig, "fig1_overview.pdf")

# %% [markdown]
# ## 3. seg tests, 1000 segs x 2000 samp (~10 s)
# t test vs 1st 10 min / shapiro + dither / ljung-box 20 lags / brown-forsythe. if H0 true ~5% rej.
#
# ctrls: quantized wgn, and same w/ real lag 1,2 acf (MA2)

# %%
L, NSEG, LB_LAGS, NACF = 2000, 1000, 20, 50
ref_len = int(round(600 * fs))
starts = np.linspace(ref_len, N - L, NSEG).astype(np.int64)

def acf_fft(x, nlags):
    x = x - x.mean(); n = len(x)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[: nlags + 1]
    return ac / ac[0]

def ljung_box_p(x, h):
    n = len(x); rho = acf_fft(x, h)[1:]
    q = n * (n + 2) * np.sum(rho ** 2 / (n - np.arange(1, h + 1)))
    return stats.chi2.sf(q, h)

# chk vs statsmodels
xx = rng.standard_normal(L)
assert abs(ljung_box_p(xx, LB_LAGS) - acorr_ljungbox(xx, lags=[LB_LAGS])["lb_pvalue"].iloc[0]) < 1e-8

def run_tests(get_seg, ref, q):
    ref_mean = ref.mean()
    P = np.empty((NSEG, 4)); A = np.zeros(NACF + 1)
    for k in range(NSEG):
        s = get_seg(k); s0 = s - s.mean()
        P[k, 0] = stats.ttest_1samp(s, ref_mean).pvalue
        P[k, 1] = stats.shapiro(s0 + rng.uniform(-q / 2, q / 2, len(s))).pvalue
        P[k, 2] = ljung_box_p(s, LB_LAGS)
        P[k, 3] = stats.levene(s, ref, center="median").pvalue
        A += acf_fft(s, NACF)
    return P, A / NSEG

def rej_rate(P):
    return [wilson(int((P[:, j] < 0.05).sum()), NSEG) for j in range(4)]

def ma2(r1, r2):  # MA2 coefs w/ given lag1, lag2 acf
    f = lambda h: [(h[0] + h[0] * h[1]) / (1 + h[0] ** 2 + h[1] ** 2) - r1, h[1] / (1 + h[0] ** 2 + h[1] ** 2) - r2]
    h1, h2 = fsolve(f, [r1, r2])
    return np.array([1.0, h1, h2])

TESTS = ["zero mean", "Gaussian", "white", "stationary var."]
rej, rej_sim, rej_cor, acf_mean, seg_std, ma_h = {}, {}, {}, {}, [], {}
t_start = time.time()
for c in range(6):
    y = X[:, c]
    ref = y[:ref_len].astype(np.float64)
    P, A = run_tests(lambda k: y[starts[k]:starts[k] + L].astype(np.float64), ref, qstep[c])
    rej[c] = rej_rate(P)
    acf_mean[c] = A
    seg_std.append(float(np.mean([y[s:s + L].astype(np.float64).std() for s in starts])))
    mu, sd, q = float(ref.mean()), seg_std[c], qstep[c]
    sim = lambda n: np.round((mu + sd * rng.standard_normal(n)) / q) * q
    sref = sim(ref_len)
    Ps, _ = run_tests(lambda k: sim(L), sref, q)
    rej_sim[c] = rej_rate(Ps)
    h = ma2(A[1], A[2]); ma_h[c] = h
    def simc(n, h=h):
        e = np.convolve(rng.standard_normal(n + 2), h, "valid") / np.sqrt(np.sum(h * h))
        return np.round((mu + sd * e) / q) * q
    Pc, Ac = run_tests(lambda k: simc(L), simc(ref_len), q)
    rej_cor[c] = rej_rate(Pc)
    print(NAMES[c], "rej %:", [round(100 * v[0], 1) for v in rej[c]],
          "sim", [round(100 * v[0], 1) for v in rej_sim[c]],
          "corr sim", [round(100 * v[0], 1) for v in rej_cor[c]],
          f"lag1 {A[1]:.3f} (sim {Ac[1]:.3f})", f"{time.time() - t_start:.0f}s")
R["tests"] = dict(L=L, nseg=NSEG, lb_lags=LB_LAGS, names=TESTS,
                  real={NAMES[c]: rej[c] for c in range(6)}, sim={NAMES[c]: rej_sim[c] for c in range(6)},
                  sim_corr={NAMES[c]: rej_cor[c] for c in range(6)}, ma2={NAMES[c]: ma_h[c].tolist() for c in range(6)},
                  acf_lag1={NAMES[c]: float(acf_mean[c][1]) for c in range(6)},
                  acf_lag2={NAMES[c]: float(acf_mean[c][2]) for c in range(6)},
                  acf_lag5={NAMES[c]: float(acf_mean[c][5]) for c in range(6)},
                  seg_std=seg_std)

# %% [markdown]
# ## 4. dist shape, full rec (fig 2)
# rm slow bias w/ 1 s moving avg, then skew, kurt, tail counts vs gaussian

# %%
W = int(round(fs)) | 1  # odd, ~1 s
ZQ = np.linspace(-5, 5, 201)
shape, qq = [], {}
for c in range(6):
    y = X[:, c].astype(np.float64)
    cs = np.concatenate(([0.0], np.cumsum(y - y.mean())))
    ma = (cs[W:] - cs[:-W]) / W
    r = (y[W // 2: W // 2 + len(ma)] - y.mean()) - ma
    del cs, ma, y
    sd = r.std(); zr = r / sd
    row = dict(std=float(sd), skew=float(stats.skew(r)), exkurt=float(stats.kurtosis(r)))
    for k in (4, 5, 6):
        obs = int((np.abs(zr) > k).sum()); exp = 2 * stats.norm.sf(k) * len(zr)
        lo = stats.chi2.ppf(0.025, 2 * obs) / 2 if obs > 0 else 0.0  # poisson ci
        hi = stats.chi2.ppf(0.975, 2 * obs + 2) / 2
        row[f"tail{k}"] = dict(obs=obs, exp=float(exp), ratio=float(obs / exp), lo=float(lo / exp), hi=float(hi / exp))
    qq[c] = np.quantile(zr, stats.norm.cdf(ZQ))
    shape.append(row); del r, zr
    print(NAMES[c], f"skew {row['skew']:+.3f}  exkurt {row['exkurt']:+.3f}  >5sd x{row['tail5']['ratio']:.2f}")
R["shape"] = {NAMES[c]: shape[c] for c in range(6)}

fig, ax = plt.subplots(1, 2, figsize=(W1, 1.75), sharey=True, gridspec_kw=dict(wspace=0.12))
for g, a in enumerate(ax):
    a.plot([-5, 5], [-5, 5], color=GRAY, lw=0.8, ls=(0, (4, 2)), label="normal", zorder=1)
    for i in range(3):
        a.plot(ZQ, qq[3 * g + i], color=COL[i], ls=LS[i], label="xyz"[i], zorder=2)
    a.set_title(["gyroscope", "accelerometer"][g], pad=2)
    a.set_xlabel("normal quantile"); a.grid(True); a.set_xlim(-5.3, 5.3)
    a.set_xticks([-4, -2, 0, 2, 4]); a.set_yticks([-4, -2, 0, 2, 4])
ax[0].set_ylabel("standardized sample quantile")
ax[1].legend(loc="upper left", handlelength=1.8)
show(fig, "fig2_qq.pdf")

# %% [markdown]
# ## 5. allan dev (fig 3)
# N from -1/2 part, B = min/0.664, K from +1/2 line. bands: chi2, dof = floor(N/m) - 1

# %%
def adev(y, m_list):
    y = y - y.mean()
    x = np.empty(len(y) + 1); x[0] = 0.0; np.cumsum(y, out=x[1:]); x *= tau0
    out = np.empty(len(m_list))
    buf = np.empty(len(x))
    for i, m in enumerate(m_list):
        n = len(x) - 2 * m
        d = buf[:n]  # x[k+2m] - 2x[k+m] + x[k], in place (mem)
        np.subtract(x[2 * m:], x[m:-m], out=d)
        d -= x[m:-m]
        d += x[:-2 * m]
        out[i] = np.sqrt(np.dot(d, d) / n / 2) / (m * tau0)
    return out

m_list = np.unique(np.round(np.logspace(0, np.log10(N / 9), 72)).astype(np.int64))
tau = m_list * tau0
cache = RES / "allan.npz"
if RECOMPUTE_ALLAN or not cache.exists():
    t_start = time.time()
    AD = np.stack([adev(X[:, c].astype(np.float64), m_list) for c in range(6)])
    np.savez(cache, tau=tau, AD=AD); print(f"allan done, {time.time() - t_start:.0f}s")
else:
    AD = np.load(cache)["AD"]
dof = np.floor(N / m_list) - 1
ci_lo = np.sqrt(dof / stats.chi2.ppf(0.975, dof)); ci_hi = np.sqrt(dof / stats.chi2.ppf(0.025, dof))

TUM = dict(gyro=dict(N=8.0e-5, K=2.2e-6), acc=dict(N=1.4e-3, K=8.6e-5))  # schubert 18
params = []
for c in range(6):
    s = AD[c]
    wr = (tau >= 0.05) & (tau <= 1.0)
    Nw = float(np.exp(np.mean(np.log(s[wr]) + 0.5 * np.log(tau[wr]))))
    slope_w = float(np.polyfit(np.log(tau[wr]), np.log(s[wr]), 1)[0])
    imin = int(np.argmin(s)); Bi = float(s[imin] / 0.664)
    loc = np.gradient(np.log(s), np.log(tau))
    rr = (tau >= 1000) & (tau <= 10000)  # same rng all ch
    Kr = float(np.exp(np.mean(np.log(s[rr]) - 0.5 * np.log(tau[rr] / 3))))
    slope_rise = float(np.polyfit(np.log(tau[rr]), np.log(s[rr]), 1)[0])
    params.append(dict(N=Nw, slope_white=slope_w, B=Bi, tau_B=float(tau[imin]), K=Kr, slope_rise=slope_rise,
                       acf_lag0_slope=float(loc[0]), N_from_std=float(seg_std[c] / np.sqrt(fs))))
    print(NAMES[c], f"N {Nw:.3e}  B {Bi:.3e} @ {tau[imin]:.0f}s  K {Kr:.3e}  rise slope {slope_rise:.2f}")
R["allan"] = {NAMES[c]: params[c] for c in range(6)}
R["allan_ref_tumvi"] = TUM

fig, ax = plt.subplots(1, 2, figsize=(W1, 2.0), gridspec_kw=dict(wspace=0.5))
for g, a in enumerate(ax):
    for i in range(3):
        c = 3 * g + i
        a.fill_between(tau, AD[c] * ci_lo, AD[c] * ci_hi, color=COL[i], alpha=0.18, lw=0)
        a.loglog(tau, AD[c], color=COL[i], ls=LS[i], label="xyz"[i])
    ref = TUM["gyro" if g == 0 else "acc"]
    tt = np.logspace(np.log10(tau[0]), np.log10(tau[-1]), 50)
    a.loglog(tt, ref["N"] / np.sqrt(tt), color=GRAY, lw=0.7, ls=(0, (4, 2)))
    a.loglog(tt, ref["K"] * np.sqrt(tt / 3), color=GRAY, lw=0.7, ls=(0, (1, 1.5)))
    a.set_xlabel(r"averaging time $\tau$ (s)"); a.grid(True, which="major")
    a.set_title(["gyroscope", "accelerometer"][g], pad=2)
    lo, hi = AD[3 * g:3 * g + 3].min(), AD[3 * g:3 * g + 3].max()
    a.set_ylim(lo / 3, hi * (2 if g == 0 else 6)); a.set_xlim(tau[0], tau[-1])  # room for legend
    a.set_xticks([1e-2, 1e0, 1e2, 1e4])
ax[0].set_ylabel(r"Allan deviation (rad/s)"); ax[1].set_ylabel(r"Allan deviation (m/s$^2$)")
ax[0].legend(loc="lower left", handlelength=1.8)
ax[1].legend([Line2D([], [], color=GRAY, lw=0.7, ls=(0, (4, 2))), Line2D([], [], color=GRAY, lw=0.7, ls=(0, (1, 1.5)))],
             ["TUM VI white", "TUM VI rand. walk"], loc="upper center", handlelength=1.6, fontsize=6.5)
show(fig, "fig3_allan.pdf")

# %% [markdown]
# ## 6. gyro drift (fig 4)
# calib bias over Tc = 60 s, then integrate T s. not moving so angle = err
#
# var white: N^2 (T + T^2/Tc), + rw: K^2 T^2 (T + Tc)/3

# %%
TC = 60.0
HOR = np.array([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 3600], float)
mc = int(round(TC / tau0))
drift = {h: [] for h in HOR}
for c in range(3):
    y = X[:, c].astype(np.float64); y -= y.mean()
    x = np.empty(len(y) + 1); x[0] = 0.0; np.cumsum(y, out=x[1:]); x *= tau0
    del y
    for h in HOR:
        mt = int(round(h / tau0)); span = mc + mt
        s0 = np.arange(0, N - span + 1, span)
        s = s0 + mc
        bhat = (x[s] - x[s0]) / (mc * tau0)
        drift[h].append((x[s + mt] - x[s]) - bhat * mt * tau0)
    del x

rows = []
for h in HOR:
    ang = np.array(drift[h])  # 3 x nwin, rad
    nwin = ang.shape[1]
    Tc, T = mc * tau0, int(round(h / tau0)) * tau0
    vw = np.array([params[c]["N"] ** 2 * (T + T ** 2 / Tc) for c in range(3)])
    vr = vw + np.array([params[c]["K"] ** 2 * T ** 2 * (T + Tc) / 3 for c in range(3)])
    rms = np.sqrt(np.mean(ang ** 2))
    n3 = 3 * nwin
    rms_lo = rms * np.sqrt(n3 / stats.chi2.ppf(0.975, n3)); rms_hi = rms * np.sqrt(n3 / stats.chi2.ppf(0.025, n3))
    covw = wilson(int((np.abs(ang) <= 1.96 * np.sqrt(vw)[:, None]).sum()), n3)
    covr = wilson(int((np.abs(ang) <= 1.96 * np.sqrt(vr)[:, None]).sum()), n3)
    rows.append(dict(T=float(T), nwin=int(nwin), rms_obs_deg=float(np.degrees(rms)),
                     rms_lo_deg=float(np.degrees(rms_lo)), rms_hi_deg=float(np.degrees(rms_hi)),
                     rms_white_deg=float(np.degrees(np.sqrt(vw.mean()))), rms_rw_deg=float(np.degrees(np.sqrt(vr.mean()))),
                     cov_white=covw, cov_rw=covr))
D = pd.DataFrame(rows)
print(D[["T", "nwin", "rms_obs_deg", "rms_white_deg", "rms_rw_deg"]].to_string(index=False))
print("obs/white:", list(np.round(D["rms_obs_deg"] / D["rms_white_deg"], 2)))
print("obs/rw:", list(np.round(D["rms_obs_deg"] / D["rms_rw_deg"], 2)))
print("cov white:", [round(r["cov_white"][0], 3) for r in rows])
print("cov rw:", [round(r["cov_rw"][0], 3) for r in rows])
R["drift"] = dict(Tc=float(mc * tau0), rows=rows)

fig, ax = plt.subplots(2, 1, figsize=(W1, 3.0), sharex=True, gridspec_kw=dict(hspace=0.12, height_ratios=[1.35, 1]))
a = ax[0]
a.loglog(D["T"], D["rms_white_deg"], color=GRAY, ls=(0, (4, 2)), lw=1.0, label="model: white noise only")
a.loglog(D["T"], D["rms_rw_deg"], color=GRAY, ls=(0, (1, 1.5)), lw=1.2, label="model: white + random walk")
a.errorbar(D["T"], D["rms_obs_deg"], yerr=[D["rms_obs_deg"] - D["rms_lo_deg"], D["rms_hi_deg"] - D["rms_obs_deg"]],
           color=COL[0], marker="o", ms=3.5, lw=1.1, capsize=0, label="measured")
a.set_ylabel("RMS angle error (°)"); a.grid(True, which="major"); a.legend(loc="upper left")
b = ax[1]
for key, lab, col, mk in (("cov_white", "white noise only", COL[1], "s"), ("cov_rw", "white + random walk", COL[2], "^")):
    p = np.array([r[key][0] for r in rows]); lo = np.array([r[key][1] for r in rows]); hi = np.array([r[key][2] for r in rows])
    b.errorbar(D["T"], p, yerr=[p - lo, hi - p], color=col, marker=mk, ms=3.5, lw=1.0, capsize=0, label=lab)
b.axhline(0.95, color=GRAY, lw=0.8, ls=(0, (4, 2)))
b.text(1.0, 0.965, "target 95%", color=GRAY, fontsize=6.5, va="bottom", ha="left")
b.set_xscale("log"); b.set_ylim(0, 1.06); b.set_ylabel("coverage of 95%\ninterval"); b.set_xlabel("integration time T (s)")
b.grid(True, which="major"); b.legend(loc="lower left")
fig.align_ylabels(ax)
show(fig, "fig4_drift.pdf")

# %% [markdown]
# ## 7. euroc rest check
# longest stretch w/ gt speed < 0.02 m/s, noise there vs sensor.yaml

# %%
eu = {}
for seq in ["V1_02_medium", "V2_01_easy", "MH_01_easy"]:
    folder = DATA / "euroc_probe" / seq
    if not (folder / "imu0_data.csv").exists():
        print(seq, "not found, skip (see README)")
        continue
    d = pd.read_csv(folder / "imu0_data.csv").to_numpy()
    g = pd.read_csv(folder / "groundtruth_data.csv").to_numpy()
    yml = (folder / "imu0_sensor.yaml").read_text()
    getv = lambda key: float(yml.split(key + ":")[1].split()[0])
    rate = getv("rate_hz")
    sg = getv("gyroscope_noise_density") * np.sqrt(rate); sa = getv("accelerometer_noise_density") * np.sqrt(rate)
    sp = np.linalg.norm(g[:, 8:11], axis=1)
    sp = pd.Series(sp).rolling(40, center=True, min_periods=1).max().to_numpy()  # 0.2 s
    still = sp < 0.02
    best, cur, bs = (0, 0), 0, 0
    for i, v in enumerate(still):
        if v:
            if cur == 0: bs = i
            cur += 1
            if cur > best[1] - best[0]: best = (bs, i + 1)
        else:
            cur = 0
    ta, tb = g[best[0], 0], g[best[1] - 1, 0]
    m = (d[:, 0] >= ta) & (d[:, 0] <= tb)
    seg = d[m, 1:7]
    sd = (seg - seg.mean(0)).std(0)
    eu[seq] = dict(rest_s=float((tb - ta) / 1e9), rest_start_s=float((ta - d[0, 0]) / 1e9),
                   gyro_ratio=[float(v / sg) for v in sd[:3]], acc_ratio=[float(v / sa) for v in sd[3:]],
                   sigma_gyro_spec=float(sg), sigma_acc_spec=float(sa))
    print(seq, f"rest {eu[seq]['rest_s']:.1f}s", "gyro std/spec", np.round(eu[seq]["gyro_ratio"], 1),
          "acc std/spec", np.round(eu[seq]["acc_ratio"], 1))
R["euroc"] = eu

# %% [markdown]
# ## 8. save results + tex tables

# %%
lines = []
for c in range(6):
    rj = R["tests"]["real"][NAMES[c]]
    sh = R["shape"][NAMES[c]]
    lines.append(f"{NAMES[c]} & " + " & ".join(f"{100 * rj[j][0]:.1f}" for j in range(4)) +
                 f" & {round(sh['exkurt'], 2) + 0.0:.2f} & {sh['tail5']['ratio']:.1f} \\\\")
for lab, key in (("sim. white", "sim"), ("sim. corr.", "sim_corr")):
    lo = [min(100 * R["tests"][key][NAMES[c]][j][0] for c in range(6)) for j in range(4)]
    hi = [max(100 * R["tests"][key][NAMES[c]][j][0] for c in range(6)) for j in range(4)]
    lines.append(("\\midrule\n" if key == "sim" else "") + f"{lab} & " + " & ".join(
        (f"{a:.0f}" if round(a) == round(b) else f"{a:.0f}-{b:.0f}") for a, b in zip(lo, hi)) + " & & \\\\")
(RES / "table_tests.tex").write_text("\n".join(lines) + "\n")
allsim = [100 * R["tests"]["sim"][NAMES[c]][j][0] for c in range(6) for j in range(4)]
R["tests"]["sim_range_pct"] = [min(allsim), max(allsim)]

lines = []
for c in range(6):
    p = R["allan"][NAMES[c]]
    if c < 3:
        lines.append(f"{NAMES[c]} & {p['N']*1e5:.2f} & {np.degrees(p['B'])*3600:.1f} & {p['tau_B']:.0f} & {p['K']*1e6:.2f} \\\\")
    else:
        lines.append(f"{NAMES[c]} & {p['N']*1e3:.2f} & {p['B']/9.80665*1e6:.0f} & {p['tau_B']:.0f} & {p['K']*1e5:.2f} \\\\")
lines.insert(3, "TUM VI \\cite{tumvi} & 8.00 & & & 2.20 \\\\\n\\midrule")
lines.append("TUM VI \\cite{tumvi} & 1.40 & & & 8.60 \\\\")
(RES / "table_allan.tex").write_text("\n".join(lines) + "\n")

def to_py(o):  # np types -> json ok
    if isinstance(o, dict): return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [to_py(v) for v in o]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    return o
json.dump(to_py(R), open(RES / "results.json", "w"), indent=1)
print("saved", (RES / "results.json").relative_to(BASE).as_posix())
