"""Synthetic UOWSN link-scheduling instances, scalar fitness, SA and ILS-SA.
All parameters are experimental assumptions (not measured sea data)."""
import math
import numpy as np

# ---------------- global model constants (assumptions, see report) -------------
AREA = 300.0          # m, base-paper area
RATE_MAX = 1.0        # Mbps (base-paper data rate)
TAU = 1.0             # s, slot duration
EPS_TX, EPS_RX = 10.0, 1.0   # J per slot (10 W transmit power, 1 W receive: assumed)
C_REF, R_REF = 0.15, 60.0    # nominal extinction (1/m) and link-budget reference range (m)
HALF_DIV = math.radians(30)  # half of the 60-degree beam divergence
R_INT = 70.0          # m, interference range
FLOAT_FRAC, DRIFT = 0.2, 5.0 # 20 % floating nodes, 5 m drifting radius (base paper)
LAM = np.array([0.4, 0.3, 0.3])  # scalarization weights for the single-objective search


class Instance:
    def __init__(self, N, seed, H=10, S=50, S_test=100, theta=0.2, alpha=0.9,
                 sigma_c=0.25, sigma_p_deg=10.0):
        rng = np.random.default_rng(seed)
        self.N, self.H, self.S, self.S_test = N, H, S, S_test
        self.alpha, self.theta = alpha, theta
        self.sigma_c, self.sigma_p = sigma_c, math.radians(sigma_p_deg)
        self.pos = rng.uniform(0, AREA, (N, 2))
        fl = np.zeros(N, bool)
        fl[rng.choice(N, max(1, int(round(FLOAT_FRAC * N))), replace=False)] = True
        self.drift = np.where(fl, DRIFT, 0.0)
        # candidate links: nominally feasible (SNR margin >= 1.2)
        amb_nom = 1 + 0.25 * (2250 - 1500) / 1500
        us, vs = [], []
        for u in range(N):
            for v in range(N):
                if u == v:
                    continue
                d = np.linalg.norm(self.pos[u] - self.pos[v])
                snr = math.exp(-C_REF * d + C_REF * R_REF) / amb_nom
                if snr >= 1.2:
                    us.append(u); vs.append(v)
        self.u, self.v = np.array(us), np.array(vs)
        E = self.E = len(us)
        d0 = np.linalg.norm(self.pos[self.v] - self.pos[self.u], axis=1)
        snr0 = np.exp(-C_REF * d0 + C_REF * R_REF) / amb_nom
        self.rbar = RATE_MAX * np.minimum(1.0, snr0 / 2)
        self.w = rng.integers(1, 4, E).astype(float)
        self.n = rng.integers(1, 5, E)              # max useful slots n_e
        self.q = self.n * TAU * self.rbar           # demand (Mb)
        self.B = rng.uniform(40, 100, N)            # usable energy per node (J)
        share = ((self.u[:, None] == self.u[None, :]) | (self.u[:, None] == self.v[None, :]) |
                 (self.v[:, None] == self.u[None, :]) | (self.v[:, None] == self.v[None, :]))
        self.share = share
        sc = self.gen(np.random.default_rng(seed + 1), S)
        self.avail, self.rate, self.C = sc
        rob = self.C.mean(0) >= theta
        np.fill_diagonal(rob, False)
        self.HC = (rob | share).astype(np.int16)   # hard conflicts (C1 + C2)
        self.n_robust = int(rob.sum() // 2)
        self.test = self.gen(np.random.default_rng(seed + 2), S_test)
        self.Tub = float((self.w * self.q).sum())
        self.Eub = float(((EPS_TX + EPS_RX) * self.n).sum())
        self.Lub = float((self.w * TAU * self.rbar * self.n).sum())
        self.lossw = self.w * TAU * self.rbar
        self.k_tail = int(math.ceil((1 - alpha) * S))

    # ---- scenario generator: returns availability, rate, conflict tensor ----
    def gen(self, rng, S):
        N, E = self.N, self.E
        ang = rng.uniform(0, 2 * np.pi, (S, N))
        rad = self.drift[None, :] * np.sqrt(rng.uniform(0, 1, (S, N)))
        P = self.pos[None] + np.stack([rad * np.cos(ang), rad * np.sin(ang)], -1)
        c = C_REF * np.exp(self.sigma_c * rng.standard_normal(S))
        amb = 1 + 0.25 * (rng.uniform(1500, 3000, S) - 1500) / 1500
        delta = self.sigma_p * rng.standard_normal((S, E))
        dv = P[:, self.v] - P[:, self.u]
        d = np.linalg.norm(dv, axis=2)
        snr = np.exp(-c[:, None] * d + C_REF * R_REF) / amb[:, None] * np.cos(delta) ** 2
        avail = (snr >= 1.0) & (np.abs(delta) <= math.radians(25))
        rate = RATE_MAX * np.minimum(1.0, snr / 2) * avail
        beam = np.arctan2(dv[..., 1], dv[..., 0]) + delta            # (S,E)
        w = P[:, self.v][:, None, :, :] - P[:, self.u][:, :, None, :]  # u' -> v
        dist = np.linalg.norm(w, axis=3)
        diff = np.arctan2(w[..., 1], w[..., 0]) - beam[:, :, None]
        diff = (diff + np.pi) % (2 * np.pi) - np.pi
        I = (dist <= R_INT) & (np.abs(diff) <= HALF_DIV)             # I[s,e',e]
        Cm = (I | I.transpose(0, 2, 1)) & ~self.share[None]
        return avail, rate, Cm.astype(np.int8)

    # ---- full (non-incremental) evaluation on a scenario set, for verification/testing ----
    def full_eval(self, x, scen):
        avail, rate, C = scen
        S = avail.shape[0]
        xi = x.astype(np.int16)
        cnt = np.matmul(C.astype(np.int16), xi)                       # (S,E,H)
        s = x[None] & avail[:, :, None] & (cnt == 0)
        succ = s.sum(2)
        act = x.sum(1)
        D = np.minimum(self.q[None], TAU * rate * succ)
        T = (D * self.w[None]).sum() / S
        L = (self.lossw[None] * (act[None] - succ)).sum(1)
        k = int(math.ceil((1 - self.alpha) * S))
        cvar = np.partition(L, S - k)[S - k:].mean()
        f2 = ((EPS_TX + EPS_RX) * act).sum()
        return np.array([1 - T / self.Tub, f2 / self.Eub, cvar / self.Lub]), float(T), float(L.mean())

    def check_feasible(self, x):
        """Independent verification of constraints C1-C4 (+ node energy)."""
        if np.any(x.sum(1) > self.n):
            return False
        for t in range(self.H):
            idx = np.nonzero(x[:, t])[0]
            if len(idx) and np.any(self.HC[np.ix_(idx, idx)] - np.diag(np.diag(self.HC[np.ix_(idx, idx)])) > 0):
                return False
        act = x.sum(1)
        en = np.zeros(self.N)
        np.add.at(en, self.u, EPS_TX * act)
        np.add.at(en, self.v, EPS_RX * act)
        return bool(np.all(en <= self.B + 1e-9))


class State:
    """Incrementally evaluated schedule (feasible by construction)."""
    def __init__(self, inst):
        self.I = inst
        E, H, S, N = inst.E, inst.H, inst.S, inst.N
        self.x = np.zeros((E, H), bool)
        self.hc = np.zeros((E, H), np.int16)
        self.cnt = np.zeros((S, E, H), np.int16)
        self.sb = np.zeros((S, E, H), bool)
        self.succ = np.zeros((S, E), np.int32)
        self.act = np.zeros(E, np.int32)
        self.en = np.zeros(N)

    def can_add(self, e, t):
        I = self.I
        return (not self.x[e, t] and self.hc[e, t] == 0 and self.act[e] < I.n[e] and
                self.en[I.u[e]] + EPS_TX <= I.B[I.u[e]] and self.en[I.v[e]] + EPS_RX <= I.B[I.v[e]])

    def _refresh(self, t):
        I = self.I
        new = self.x[:, t][None, :] & I.avail & (self.cnt[:, :, t] == 0)
        self.succ += new.astype(np.int32) - self.sb[:, :, t]
        self.sb[:, :, t] = new

    def add(self, e, t):
        I = self.I
        self.x[e, t] = True
        self.hc[:, t] += I.HC[:, e]
        self.cnt[:, :, t] += I.C[:, e, :]
        self.act[e] += 1
        self.en[I.u[e]] += EPS_TX
        self.en[I.v[e]] += EPS_RX
        self._refresh(t)

    def remove(self, e, t):
        I = self.I
        self.x[e, t] = False
        self.hc[:, t] -= I.HC[:, e]
        self.cnt[:, :, t] -= I.C[:, e, :]
        self.act[e] -= 1
        self.en[I.u[e]] -= EPS_TX
        self.en[I.v[e]] -= EPS_RX
        self._refresh(t)

    def objectives(self):
        I = self.I
        D = np.minimum(I.q[None], TAU * I.rate * self.succ)
        T = (D * I.w[None]).sum() / I.S
        f1 = 1 - T / I.Tub
        f2 = ((EPS_TX + EPS_RX) * self.act).sum() / I.Eub
        L = (I.lossw[None] * (self.act[None] - self.succ)).sum(1)
        k = I.k_tail
        f3 = np.partition(L, I.S - k)[I.S - k:].mean() / I.Lub
        return np.array([f1, f2, f3])

    def fitness(self):
        return float(LAM @ self.objectives())

    def load(self, x):
        for e, t in zip(*np.nonzero(self.x)):
            self.remove(e, t)
        for e, t in zip(*np.nonzero(x)):
            self.add(e, t)

    def random_feasible(self, rng, tries=None):
        I = self.I
        order = rng.permutation(I.E * I.H)
        for k in order:
            e, t = divmod(int(k), I.H)
            if self.can_add(e, t):
                self.add(e, t)


# ---------------- tweaking mechanism (neighborhood) ----------------
def tweak(st, rng):
    """Apply one random neighbourhood move; return the undo list, or None."""
    I = st.I
    r = rng.random()
    ops = []   # list of ('a'|'r', e, t) already applied

    def apply(kind, e, t):
        (st.add if kind == 'a' else st.remove)(e, t)
        ops.append((kind, e, t))

    def undo():
        for kind, e, t in reversed(ops):
            (st.remove if kind == 'a' else st.add)(e, t)

    act_idx = np.flatnonzero(st.x)
    if r < 0.25:                                    # ADD a feasible assignment
        for _ in range(30):
            e, t = int(rng.integers(I.E)), int(rng.integers(I.H))
            if st.can_add(e, t):
                apply('a', e, t); return ops_to_undo(ops, st)
        return None
    if r < 0.40:                                    # REMOVE an assignment
        if len(act_idx) == 0:
            return None
        e, t = divmod(int(act_idx[rng.integers(len(act_idx))]), I.H)
        apply('r', e, t); return ops_to_undo(ops, st)
    if r < 0.65:                                    # SHIFT an assignment to another slot
        if len(act_idx) == 0:
            return None
        e, t = divmod(int(act_idx[rng.integers(len(act_idx))]), I.H)
        t2 = int(rng.integers(I.H))
        if t2 == t:
            return None
        apply('r', e, t)
        if st.can_add(e, t2):
            apply('a', e, t2); return ops_to_undo(ops, st)
        undo(); return None
    # REPLACE: insert a link and evict the active links that block it in that slot
    for _ in range(30):
        e, t = int(rng.integers(I.E)), int(rng.integers(I.H))
        if st.x[e, t] or st.act[e] >= I.n[e]:
            continue
        blockers = np.flatnonzero(I.HC[e].astype(bool) & st.x[:, t])
        if 0 < len(blockers) <= 2:
            for b in blockers:
                apply('r', int(b), t)
            if st.can_add(e, t):
                apply('a', e, t); return ops_to_undo(ops, st)
            undo(); return None
    return None


def ops_to_undo(ops, st):
    return list(ops)


def revert(st, ops):
    for kind, e, t in reversed(ops):
        (st.remove if kind == 'a' else st.add)(e, t)


# ---------------- Simulated annealing ----------------
def sa(st, rng, budget, T0, Tend, log=None, offset=0, best_global=None, log_every=200):
    """Geometric-cooling SA on the scalar fitness. Starts from state st; returns
    (best_x, best_F, evals_used). Leaves st at the best solution found."""
    F = st.fitness()
    best_F, best_x = F, st.x.copy()
    used = 0
    for k in range(budget):
        T = T0 * (Tend / T0) ** (k / max(1, budget - 1))
        ops = None
        for _ in range(50):
            ops = tweak(st, rng)
            if ops is not None:
                break
        if ops is None:
            used += 1
        else:
            used += 1
            Fn = st.fitness()
            d = Fn - F
            if d <= 0 or rng.random() < math.exp(-d / T):
                F = Fn
                if F < best_F:
                    best_F, best_x = F, st.x.copy()
            else:
                revert(st, ops)
        if log is not None and (offset + used) % log_every == 0:
            gb = best_F if best_global is None else min(best_F, best_global[0])
            log.append(gb)
    st.load(best_x)
    return best_x, best_F, used


def run_sa(inst, seed, budget, T0, Tend, log_every=200):
    rng = np.random.default_rng(seed)
    st = State(inst)
    st.random_feasible(rng)
    log = []
    bx, bF, _ = sa(st, rng, budget, T0, Tend, log=log, log_every=log_every)
    return bx, bF, log


# ---------------- Iterated local search (SA as the embedded local search) ----------------
def kick(st, rng, p):
    """Perturbation: drop each active assignment w.p. p, then re-fill with random feasible adds."""
    I = st.I
    act = np.flatnonzero(st.x)
    drop = act[rng.random(len(act)) < p]
    for k in drop:
        e, t = divmod(int(k), I.H)
        st.remove(e, t)
    for _ in range(3 * len(drop) + 5):
        e, t = int(rng.integers(I.E)), int(rng.integers(I.H))
        if st.can_add(e, t):
            st.add(e, t)


def run_ils(inst, seed, budget, m, T_ls0, Tend, p_kick, log_every=200):
    rng = np.random.default_rng(seed)
    st = State(inst)
    st.random_feasible(rng)
    b = budget // m
    log = []
    gb = [float('inf')]
    used_total = 0
    bx, bF, used = sa(st, rng, b, T_ls0, Tend, log=log, offset=0, best_global=gb, log_every=log_every)
    used_total += used
    gb[0] = bF
    cur_x, cur_F = bx, bF
    for it in range(1, m):
        st.load(cur_x)
        kick(st, rng, p_kick)
        nx, nF, used = sa(st, rng, b, T_ls0, Tend, log=log, offset=used_total, best_global=gb, log_every=log_every)
        used_total += used
        if nF <= cur_F:                       # "better-or-equal" acceptance
            cur_x, cur_F = nx, nF
            gb[0] = min(gb[0], nF)
    return cur_x, cur_F, log


def greedy(inst):
    st = State(inst)
    order = np.argsort(-(inst.w * inst.rbar))
    for e in order:
        for t in range(inst.H):
            if st.can_add(int(e), t):
                st.add(int(e), t)
    return st.x.copy(), st.fitness()
