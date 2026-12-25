"""Nonlinear stress-strain ensemble from the original research code."""
import numpy as np

def _nl_names(degree, ef_degree=None, knee_degree=None, k_temp=False):
    names = [f"a{i}" for i in range(degree + 1)] + ["k", "k1", "k2"]
    if ef_degree is not None:
        names += [f"f{i}" for i in range(ef_degree + 1)] + ["m"]
    if knee_degree is not None:
        names += [f"p{i}" for i in range(knee_degree + 1)]
    if k_temp: names += ["beta"]
    return names


P_MIN, P_MAX = 1.0, 6.0


def _nl_bounds(degree, ef_degree=None, m_range=(2.0, 8.0), knee_degree=None, k_temp=False):
    lo = [-3.0] * (degree + 1) + [10.0, -3.0, -3.0]
    hi = [3.0] * (degree + 1) + [100.0, 3.0, 3.0]
    if ef_degree is not None:
        lo += [0.2] + [-5.0] * ef_degree + [float(m_range[0])]
        hi += [5.0] + [5.0] * ef_degree + [float(m_range[1])]
    if knee_degree is not None:
        lo += [P_MIN] + [-5.0] * knee_degree
        hi += [P_MAX] + [5.0] * knee_degree
    if k_temp:
        lo += [-2.0]; hi += [2.0]
    return np.array(lo), np.array(hi)


def _knee_p(P, t, j, knee_degree):
    """Knee sharpness p(T) = clip(polynomial, P_MIN, P_MAX); returns p and the unclipped mask."""
    raw = sum(P[:, j + i:j + i + 1] * t ** i for i in range(knee_degree + 1))
    return np.clip(raw, P_MIN, P_MAX), (raw > P_MIN) & (raw < P_MAX)


def _knee(u, p):
    """K = tanh(u^p)^(1/p) (p = 1 gives tanh) and its derivatives dK/du, dK/dp."""
    u = np.maximum(u, 1e-12)
    w = u ** p
    h = np.maximum(np.tanh(w), 1e-300)
    K = h ** (1 / p)
    Ku = h ** (1 / p - 1) * (1 - h * h) * u ** (p - 1)
    Kp = K * (-np.log(h) / p ** 2 + (1 - h * h) / h * w * np.log(u) / p)
    return K, Ku, Kp


def _rational_knee(u, p):
    """u/(1+u^p)^(1/p), and derivatives wrt u and p."""
    u = np.maximum(u, 1e-12)
    w = u ** p
    log1w = np.log1p(w)
    K = u * np.exp(-log1w / p)
    Ku = np.exp(-(1.0+1.0/p)*log1w)
    Kp = K * (log1w/(p*p) - (w/(1+w))*np.log(u)/p)
    return K, Ku, Kp


def _shape(u, p, form):
    return _rational_knee(u,p) if form == 'rational' else _knee(u,p)


EF_MIN = 0.05


def _nl_decay(P, e, t, degree, ef_degree):
    """Necking factor exp(-(e/ef(T))^m); P: [M, p], e, t broadcastable to [M, N]."""
    j = degree + 4
    ef_raw = sum(P[:, j + i:j + i + 1] * t ** i for i in range(ef_degree + 1))
    ef = np.maximum(ef_raw, EF_MIN)
    m = P[:, j + ef_degree + 1:j + ef_degree + 2]
    ratio = np.maximum(e, 0) / ef
    z = ratio ** m
    return np.exp(-z), z, ratio, ef, ef_raw > EF_MIN, m


def _nl_predict(P, e, t, degree, ef_degree=None, knee_degree=None, form="tanh", k_temp=False):
    """P: [M, n_params] parameters; e, t: [N] -> predictions [M, N]."""
    amp = sum(P[:, i:i + 1] * t[None, :] ** i for i in range(degree + 1))
    k, k1, k2 = (P[:, degree + 1 + j:degree + 2 + j] for j in range(3))
    kk = k * np.exp(P[:, -1:] * t[None,:]) if k_temp else k
    if knee_degree is None:
        shape = np.tanh(kk * e[None, :])
    else:
        jk = degree + 4 + (ef_degree + 2 if ef_degree is not None else 0)
        shape = _shape(kk * e[None, :], _knee_p(P, t[None, :], jk, knee_degree)[0], form)[0]
    base = amp * shape + k1 * e[None, :] * t[None, :] + k2 * np.tanh(5 * e[None, :])
    if ef_degree is None:
        return base
    return base * _nl_decay(P, e[None, :], t[None, :], degree, ef_degree)[0]


class NonlinearModel:
    """T5: sigma = A(T)*tanh(k*e) + k1*e*T + k2*tanh(5e), A(T) a polynomial in T.
    T6 (config "decay": true): the T5 curve times a necking factor exp(-(e/ef(T))^m),
    ef(T) a polynomial of degree "ef_degree" (default 2), m a shared constant bounded
    by "m_range" (default [2, 8]; equal ends fix m).
    T7 (config "knee_degree": 0 or 1): tanh(k*e) becomes tanh((k*e)^p)^(1/p), a sharper
    yield corner for p > 1 with the same initial slope and plateau; p(T) is a polynomial
    of that degree clipped to [1, 6]. p = 1 recovers tanh.
    Two-stage fitting (config "two_stage": "freeze" or "init", needs decay and knee): the
    first half of the Adam steps fits the decay model with tanh (p = 1); the knee is then
    switched on from p close to 1. "freeze" keeps ef(T) and m fixed in the second half;
    "init" only uses the first stage as a starting point and frees every parameter.

    T8 (config "k_temperature": true): k(T) = k0*exp(beta*T), beta in [-2,2],
    for temperature-dependent yield knee location while retaining the T7 procedure.
    For a separate exploratory comparison, "knee_form": "rational" gives
    knee(u,p) = u/(1+u^p)^(1/p) instead of the T7 tanh-based knee.
    The temperature reduction multiplies the saturation shape as the plateau,
    helping avoid spurious overshoot. Parameters are bounded by a sigmoid
    reparameterisation and fitted by batched Adam with analytic gradients in NumPy (CPU),
    over `ensemble` bootstrap samples x `starts` random starts; the best start per sample
    (lowest loss on that bootstrap sample) is kept. The device argument is not used.
    """

    def __init__(self, config, device, seed):
        self.config, self.device, self.seed = config, device, seed
        self.degree = int(config.get("degree", 3))
        if self.degree < 0 or self.degree > 6:
            raise ValueError("degree must be between 0 and 6")
        self.ef_degree = int(config.get("ef_degree", 2)) if config.get("decay", False) else None
        m_range = config.get("m_range", [2.0, 8.0])
        if self.ef_degree is not None and (self.ef_degree < 0 or float(m_range[0]) > float(m_range[1])):
            raise ValueError("Need ef_degree>=0 and m_range[0]<=m_range[1]")
        kd = config.get("knee_degree", None)
        self.knee_degree = None if kd is None else int(kd)
        if self.knee_degree is not None and not 0 <= self.knee_degree <= 3:
            raise ValueError("knee_degree must be between 0 and 3")
        self.form = str(config.get("knee_form", "tanh"))
        if self.form not in ("tanh", "rational"):
            raise ValueError("knee_form must be tanh or rational")
        self.k_temp = bool(config.get("k_temperature", False))
        # Important: the new beta is appended AFTER p0,p1, preserving all old indices.
        self.names = _nl_names(self.degree, self.ef_degree, self.knee_degree, self.k_temp)
        self.lo, self.hi = _nl_bounds(self.degree, self.ef_degree, m_range, self.knee_degree, self.k_temp)
        self.jk = self.degree + 4 + (self.ef_degree + 2 if self.ef_degree is not None else 0)
        self.two_stage = config.get("two_stage", None)
        # P3 option: improve only the predictive scale; never alter fitted mean.
        # 'oob_local' estimates a smooth residual floor using fitting-split OOB errors.
        self.scale_mode = str(config.get("scale_mode", "bootstrap"))
        if self.scale_mode not in ("bootstrap", "oob_local", "oob_strain_bins", "oob_window"):
            raise ValueError("scale_mode must be bootstrap, oob_local, oob_strain_bins, or oob_window")
        self.scale_prior = float(config.get("scale_prior", 50.0))
        self.window_h = float(config.get("window_h", 0.10))
        self.window_lambda = float(config.get("window_lambda", 20.0))
        self.window_kernel = str(config.get("window_kernel", "triangular"))
        if self.window_h <= 0 or self.window_lambda < 0 or self.window_kernel not in ("hard", "triangular"):
            raise ValueError("window_h>0, window_lambda>=0, window_kernel=hard|triangular required")
        self.scale_h_e = float(config.get("scale_h_e", 0.17))
        self.scale_h_t = float(config.get("scale_h_t", 0.28))
        if self.scale_prior < 0 or self.scale_h_e <= 0 or self.scale_h_t <= 0:
            raise ValueError("P3 scale prior must be nonnegative and bandwidths positive")
        if self.two_stage is not None and (self.two_stage not in ("freeze", "init")
                                           or self.ef_degree is None or self.knee_degree is None):
            raise ValueError('two_stage must be "freeze" or "init" and needs decay and knee_degree')

    def fit(self, x, y):
        rng = np.random.default_rng(self.seed)
        d = self.degree
        e, t, target = x[:, 0].astype(float), x[:, 1].astype(float), y[:, 0].astype(float)
        n = len(target)
        count = int(self.config.get("ensemble", 12))
        starts = int(self.config.get("starts", 6))
        steps = int(self.config.get("steps", 4000))
        lr = float(self.config.get("lr", 0.05))
        if count < 2 or starts < 1 or steps < 1:
            raise ValueError("Need ensemble>=2, starts>=1, steps>=1")
        idx = np.repeat(rng.integers(0, n, (count, n)), starts, axis=0)    # [M, n]
        E, T, Y = e[idx], t[idx], target[idx]
        Tpow = np.stack([T ** i for i in range(d + 1)], 0)                  # [d+1, M, n]
        th5 = np.tanh(5 * E)
        U = rng.normal(0, 1.0, (idx.shape[0], len(self.names)))              # random starts
        decay = self.ef_degree is not None
        span = self.hi - self.lo
        m1 = np.zeros_like(U); m2 = np.zeros_like(U)
        s1 = steps // 2 if self.two_stage else 0                          # first-stage steps
        free = np.ones(len(self.names))                                    # parameters being fitted
        jd, jk = d + 4, self.jk
        if self.two_stage:
            free[jk:jk + self.knee_degree + 1] = 0                         # knee off in stage 1, beta active
        t0 = 0
        for i in range(1, steps + 1):
            if self.two_stage and i == s1 + 1:                             # switch to stage 2
                # Only reset the knee parameters. beta is fitted already in stage 1;
                # resetting U[:, jk+1:] would accidentally erase it at the switch.
                U[:, jk] = (-4.6 if self.form == "tanh" else np.log((2.4 - 1) / (6 - 2.4)))
                U[:, jk + 1:jk + 1 + self.knee_degree] = 0.0
                free[jk:] = 1
                if self.two_stage == "freeze":
                    free[jd:jk] = 0                                        # keep ef(T), m fixed
                m1[:] = 0; m2[:] = 0; t0 = s1
            knee_on = self.knee_degree is not None and free[jk] == 1 if jk < len(self.names) else False
            sg = 1 / (1 + np.exp(-U)); P = self.lo + span * sg; dP = span * sg * (1 - sg) * free
            amp = np.einsum("jm,jmn->mn", P[:, :d + 1].T, Tpow)
            k, k1, k2 = P[:, d + 1:d + 2], P[:, d + 2:d + 3], P[:, d + 3:d + 4]
            kt_factor = np.exp(P[:, -1:] * T) if self.k_temp else 1.0
            keff = k * kt_factor
            if not knee_on:
                if self.form == 'rational':
                    th, thd, _ = _rational_knee(keff * E, 2.4)
                else:
                    th = np.tanh(keff * E); thd = 1 - th ** 2
                Kp = np.zeros_like(E); pmask = np.zeros_like(E)
            else:
                pT, pmask = _knee_p(P, T, self.jk, self.knee_degree)
                th, thd, Kp = _shape(keff * E, pT, self.form)
            base = amp * th + k1 * E * T + k2 * th5
            if not decay:
                r = 2 * (base - Y) / n                                       # d(MSE)/d(prediction)
            else:
                D, z, ratio, ef, live, m = _nl_decay(P, E, T, d, self.ef_degree)
                rb = 2 * (base * D - Y) / n
                r = rb * D                                                   # d(MSE)/d(base)
                gef = rb * base * D * m * z / ef * live                      # d(MSE)/d(ef)
                gm = -rb * base * D * z * np.log(np.maximum(ratio, 1e-12))
            g = np.concatenate([np.einsum("mn,jmn->mj", r * th, Tpow),
                                (r * amp * thd * kt_factor * E).sum(1, keepdims=True),
                                (r * E * T).sum(1, keepdims=True),
                                (r * th5).sum(1, keepdims=True)]
                               + ([np.einsum("mn,jmn->mj", gef, Tpow[:self.ef_degree + 1])
                                   if self.ef_degree <= d else
                                   np.stack([(gef * T ** i).sum(1) for i in range(self.ef_degree + 1)], 1),
                                   gm.sum(1, keepdims=True)] if decay else [])
                               + ([np.stack([(r * amp * Kp * pmask * T ** i).sum(1)
                                             for i in range(self.knee_degree + 1)], 1)]
                                  if self.knee_degree is not None else [])
                               + ([(r * amp * thd * keff * E * T).sum(1, keepdims=True)] if self.k_temp else []), 1) * dP
            m1 = 0.9 * m1 + 0.1 * g; m2 = 0.999 * m2 + 0.001 * g * g
            U -= lr * (m1 / (1 - 0.9 ** (i - t0))) / (np.sqrt(m2 / (1 - 0.999 ** (i - t0))) + 1e-8)
        P = self.lo + span / (1 + np.exp(-U))
        amp = np.einsum("jm,jmn->mn", P[:, :d + 1].T, Tpow)
        final_k = P[:, d + 1:d + 2] * (np.exp(P[:,-1:] * T) if self.k_temp else 1.0)
        if self.knee_degree is None:
            shape = np.tanh(final_k * E)
        else:
            shape = _shape(final_k * E, _knee_p(P, T, self.jk, self.knee_degree)[0], self.form)[0]
        pred = amp * shape + P[:, d + 2:d + 3] * E * T + P[:, d + 3:d + 4] * th5
        if decay:
            pred = pred * _nl_decay(P, E, T, d, self.ef_degree)[0]
        loss = np.mean((pred - Y) ** 2, 1).reshape(count, starts)
        self.params = P.reshape(count, starts, -1)[np.arange(count), loss.argmin(1)]
        residual = target - _nl_predict(self.params, e, t, d, self.ef_degree, self.knee_degree, self.form, self.k_temp).mean(0)
        self.noise = np.array([max(np.sqrt(np.mean(residual ** 2)), 1e-4)])
        if self.scale_mode in ("oob_local", "oob_strain_bins", "oob_window"):
            # Each bootstrap member is chosen from 'starts' fits on one resample.
            # The OOB mask is computed ONLY from fitting split row indices.
            sampled = idx[::starts]
            member_train = _nl_predict(self.params, e, t, d, self.ef_degree,
                                       self.knee_degree, self.form, self.k_temp)
            oob = np.ones((count, n), dtype=bool)
            for b in range(count):
                oob[b, np.unique(sampled[b])] = False
            n_oob = oob.sum(axis=0)
            oob_mean = (member_train * oob).sum(axis=0) / np.maximum(n_oob, 1)
            # Rare points in every bootstrap sample revert to the fitted mean.
            oob_mean = np.where(n_oob > 0, oob_mean, member_train.mean(axis=0))
            self.scale_train_x = np.column_stack([e, t]).copy()
            self.scale_train_r2 = np.square(target - oob_mean)
            self.scale_global_r2 = max(float(np.mean(self.scale_train_r2)), 1e-8)
            self.scale_oob_frac = float(np.mean(n_oob > 0))
            if self.scale_mode == "oob_strain_bins":
                # Only fitting rows set strain cutpoints, OOB residual estimates
                # and the shrinkage reference. No calibration/evaluation targets.
                self.scale_cuts = np.quantile(e, [1/3, 2/3])
                bins = np.searchsorted(self.scale_cuts, e)
                sums = np.bincount(bins, weights=self.scale_train_r2, minlength=3)
                nums = np.bincount(bins, minlength=3)
                prior = 20.0
                self.scale_bin_r2 = np.maximum((sums + prior * self.scale_global_r2) / (nums + prior), 1e-8)
        return self

    def _p3_local_r2(self, x):
        # Smooth leave-bootstrap-out squared residuals across strain and temp.
        # This depends on FITTING rows only, never calibration/evaluation labels.
        # Query in chunks to limit memory for large arrays.
        out = np.empty(len(x), dtype=float)
        fit = self.scale_train_x
        r2 = self.scale_train_r2
        prior = self.scale_prior
        for a in range(0, len(x), 256):
            chunk = x[a:a + 256]
            de = (chunk[:, 0, None] - fit[None, :, 0]) / self.scale_h_e
            dt = (chunk[:, 1, None] - fit[None, :, 1]) / self.scale_h_t
            w = np.exp(-0.5 * (de * de + dt * dt))
            mass = np.sum(w, axis=1)
            out[a:a + len(chunk)] = ((w @ r2) + prior * self.scale_global_r2) / (mass + prior)
        return np.maximum(out, 1e-8)

    def _p3_window_r2(self, x):
        # Fitting-only OOB squared residuals; pooled across fitting temperatures.
        # A weighted average with an optional global OOB pseudo-count.
        xf = self.scale_train_x[:, 0]
        er2 = self.scale_train_r2
        global_r2 = self.scale_global_r2
        h, prior = self.window_h, self.window_lambda
        out = np.empty(len(x), dtype=float)
        for a in range(0, len(x), 256):
            dist = np.abs(np.asarray(x)[a:a+256, 0, None] - xf[None, :])
            if self.window_kernel == "hard":
                weight = (dist <= h).astype(float)
            else:
                weight = np.maximum(0.0, 1.0-dist/h)
            mass = weight.sum(axis=1)
            num = weight @ er2
            # When no fitting observations are nearby and prior is zero,
            # fall back to global scale rather than producing zero uncertainty.
            den = mass + prior
            out[a:a+len(dist)] = np.where(den > 0,
                (num + prior*global_r2) / np.maximum(den, 1e-12), global_r2)
        return np.maximum(out, 1e-8)

    def predict(self, x):
        members = _nl_predict(self.params, x[:, 0].astype(float), x[:, 1].astype(float), self.degree,
                              self.ef_degree, self.knee_degree, self.form, self.k_temp)
        v = members.var(0, ddof=1)[:, None]
        if self.scale_mode == "oob_window":
            floor2 = self._p3_window_r2(np.asarray(x, dtype=float))[:, None]
        elif self.scale_mode == "oob_local":
            floor2 = self._p3_local_r2(np.asarray(x, dtype=float))[:, None]
        elif self.scale_mode == "oob_strain_bins":
            bin_ids = np.searchsorted(self.scale_cuts, np.asarray(x)[:,0])
            floor2 = self.scale_bin_r2[bin_ids, None]
        else:
            floor2 = self.noise ** 2
        return members.mean(0)[:, None], np.sqrt(v + floor2)

    def describe(self):
        med = np.median(self.params, 0); d = self.degree
        amp = " ".join(f"{med[i]:+.4g}" + ("" if i == 0 else "*temp" + ("" if i == 1 else f"^{i}")) for i in range(d + 1))
        eq = (f"stress = ({amp})*tanh({med[d + 1]:.4g}*strain) "
              f"{med[d + 2]:+.4g}*strain*temp {med[d + 3]:+.4g}*tanh(5*strain)")
        if self.ef_degree is not None:
            j = d + 4; q = self.ef_degree
            ef = " ".join(f"{med[j + i]:+.4g}" + ("" if i == 0 else "*temp" + ("" if i == 1 else f"^{i}")) for i in range(q + 1))
            eq = (eq.replace("stress = ", "stress = [") + f"] * exp(-(strain/ef)^{med[j + q + 1]:.4g}), "
                  f"ef = max({ef}, {EF_MIN})")
        if self.knee_degree is not None:
            j = self.jk
            pp = " ".join(f"{med[j + i]:+.4g}" + ("" if i == 0 else "*temp" + ("" if i == 1 else f"^{i}"))
                          for i in range(self.knee_degree + 1))
            knee_input = "k(T)*strain" if self.k_temp else f"{med[d + 1]:.4g}*strain"
            eq = eq.replace(f"tanh({med[d + 1]:.4g}*strain)", f"knee({knee_input}, p)", 1)
            shape_desc = ("u/(1+u^p)^(1/p)" if self.form == "rational" else "tanh(u^p)^(1/p)")
            eq += f"; knee(u, p) = {shape_desc}, p = clip({pp}, {P_MIN}, {P_MAX})"
        if self.k_temp:
            if self.knee_degree is None:
                eq = eq.replace(f"tanh({med[d + 1]:.4g}*strain)", "tanh(k(T)*strain)", 1)
            eq += f"; k(T) = {med[d + 1]:.5g}*exp({med[-1]:+.5g}*temp)"
        span = self.hi - self.lo
        at_bound = [nm for nm, v, lo, hi, s in zip(self.names, med, self.lo, self.hi, span) if min(v - lo, hi - v) < 1e-3 * s]
        return {"equations": [eq], "complexity": len(self.names),
                "term_names": self.names, "coefficients": [[float(v)] for v in med],
                "support_frequency": [[1.0] for _ in med],
                "library": "single_tanh", "degree": d, "parameter_count": len(self.names),
                "decay": self.ef_degree is not None, "ef_degree": self.ef_degree,
                "knee_degree": self.knee_degree, "knee_form": self.form, "k_temperature": self.k_temp,
                "trainable_parameter_count": len(self.names) - (1 if self.ef_degree is not None
                    and self.lo[self.jk - 1] == self.hi[self.jk - 1] else 0),
                "representation": "nonlinear; complexity = parameter count including fixed m; "
                                  "equation shows bootstrap-median parameters, predictions average the members",
                "bootstrap_parameter_range": {nm: [float(self.params[:, i].min()), float(self.params[:, i].max())]
                                              for i, nm in enumerate(self.names)},
                "parameters_at_bound": at_bound}


