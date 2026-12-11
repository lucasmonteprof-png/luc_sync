"""
dense — varredura completa: cada amostra (0,2 s) do original é procurada no
português inteiro, e os trechos que batem são rastreados de ponta a ponta.

Etapas:
  1. dense_match   para cada amostra de A, a melhor posição em B, usando uma
                   janela de contexto de ~4 s (um plano parado que se repete
                   é ambíguo; 4 s com cortes de cena não são).
  2. track         âncoras (casamentos únicos) viram cadeias de mesmo offset;
                   entre cadeias, cada amostra é testada nas duas posições
                   candidatas para achar onde uma termina e a outra começa;
                   dentro de um trecho, pedaços que não batem (cena trocada
                   por outra de mesma duração) são separados.
"""
from __future__ import annotations

import numpy as np

import geometry as G

PAIR_OK = 0.62           # nota mínima (blocos) para um par de amostras "bater"
MIN_BAD_RUN = 10         # nº de amostras seguidas sem bater para virar "não bate" (2 s)


# ------------------------------------------------------------------ casamento
def _diag_window(S, k):
    """Soma em janela de 2k+1 ao longo das diagonais de S (linhas x colunas)."""
    D = S.copy()
    for r in range(1, D.shape[0]):
        D[r, 1:] += D[r - 1, :-1]
    n, m = D.shape[0] - 2 * k, D.shape[1] - 2 * k
    out = D[2 * k:2 * k + n, 2 * k:2 * k + m].copy()
    out[1:, 1:] -= D[:n - 1, :m - 1]
    return out


def dense_match(FA, wA, FB, wB, k=10, chunk=256, excl=15, progress=None):
    """Retorna (best, score, second) por amostra de A.
    F: (N, S, nb, db) blocos normalizados; w: (N, S, nb)."""
    NA, Sa, nb, db = FA.shape
    NB, Sb = FB.shape[:2]
    D = nb * db
    fwA, fwB = G.frame_weight(wA), G.frame_weight(wB)
    FAp = np.zeros((NA + 2 * k, Sa, D), np.float32)
    FAp[k:k + NA] = FA.reshape(NA, Sa, D)
    cntA = np.ones((NA + 2 * k, Sa), np.float32)
    cntA[k:k + NA] = np.maximum(wA.sum(axis=2), 1)
    wAp = np.zeros(NA + 2 * k, np.float32)
    wAp[k:k + NA] = fwA
    wBp = np.zeros(NB + 2 * k, np.float32)
    wBp[k:k + NB] = fwB
    FBt = [np.ascontiguousarray(FB[:, s].reshape(NB, D).T, dtype=np.float32) for s in range(Sb)]

    best = np.zeros(NA, np.int64)
    score = np.full(NA, -1.0, np.float32)
    second = np.full(NA, -1.0, np.float32)
    cols = np.arange(NB)
    for i0 in range(0, NA, chunk):
        i1 = min(NA, i0 + chunk)
        rows = slice(i0, i1 + 2 * k)
        X = None
        for a in range(Sa):
            fa = FAp[rows, a] / cntA[rows, a][:, None]
            for s in range(Sb):
                Y = fa @ FBt[s]
                X = Y if X is None else np.maximum(X, Y, out=X)
        S = np.zeros((X.shape[0], NB + 2 * k), np.float32)
        S[:, k:k + NB] = X
        W = np.outer(wAp[rows], wBp)
        S *= W                                           # só pares informativos contam
        acc, wacc = _diag_window(S, k), _diag_window(W, k)
        C = np.where(wacc >= k + 1, acc / np.maximum(wacc, 1), -1.0)
        j1 = C.argmax(axis=1)
        best[i0:i1] = j1
        score[i0:i1] = C[np.arange(i1 - i0), j1]
        C[np.abs(cols[None, :] - j1[:, None]) <= excl] = -1.0
        second[i0:i1] = C.max(axis=1)
        if progress:
            progress(i1 / NA)
    return best, score, second


def pair_score(FA, wA, FB, wB, ii, jj, tol=1, chunk=1500):
    """Nota por blocos (ignora os piores) de cada par (ii[p], jj[p]), aceitando
    ±tol amostras em B e qualquer posição de janela. -1 = fora de B ou liso."""
    ii, jj = np.asarray(ii, int), np.asarray(jj, int)
    out = np.full(len(ii), -1.0, np.float32)
    NB = len(FB)
    for p0 in range(0, len(ii), chunk):
        sl = slice(p0, p0 + chunk)
        a = FA[ii[sl]].astype(np.float32)
        wa = wA[ii[sl]]
        best = np.full(len(a), -1.0, np.float32)
        for d in range(-tol, tol + 1):
            j = jj[sl] + d
            ok = (j >= 0) & (j < NB)
            if not ok.any():
                continue
            jc = np.clip(j, 0, NB - 1)
            X = np.einsum("pand,psnd->pasn", a, FB[jc].astype(np.float32), optimize=True)
            Wt = wa[:, :, None, :] * wB[jc][:, None, :, :]
            sc, _ = G.trimmed(X, Wt, axis=3)
            sc = sc.max(axis=(1, 2))
            best = np.where(ok, np.maximum(best, sc), best)
        out[sl] = best
    return out


# ------------------------------------------------------------------- rastreio
def find_anchors(best, score, second, min_score=0.5, min_margin=0.08):
    good = (score >= min_score) & (score - second >= min_margin)
    return np.nonzero(good)[0]


def _intervals(points, pad, n):
    """Une [p-pad, p+pad] dos pontos em intervalos (recortados a [0, n))."""
    out = []
    for p in np.sort(points):
        lo, hi = max(0, p - pad), min(n, p + pad + 1)
        if out and lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return out


def track(FA, wA, FB, wB, best, score, second, v, log=lambda m: None,
          switch=1.5, to_none=1.0, adjacent=0.6, pad=300):
    """Caminho ótimo (Viterbi): para cada amostra de A escolhe o offset que bate
    (ou "nenhum"), pagando para trocar de offset — um plano parado que se
    repete não faz o caminho pular, e um trecho que não bate vira "nenhum".
    Retorna trechos: start, end (amostras, inclusive), o (offset por amostra)."""
    NA = len(FA)
    fw = G.frame_weight(wA) > 0
    idx = find_anchors(best, score, second)
    if len(idx) == 0:
        return []
    o_anchor = np.rint(best[idx] - v * idx).astype(int)
    vals, counts = np.unique(o_anchor, return_counts=True)
    cand = sorted({o for val, c in zip(vals, counts) if c >= 3 for o in range(val - 2, val + 3)})
    if not cand:
        return []
    cand = np.array(cand)
    K = len(cand)
    log(f"{len(idx)} âncoras, {K} posições candidatas")

    # nota de cada amostra em cada posição candidata (só perto de onde há âncoras)
    em = np.full((NA, K + 1), -5.0, np.float32)            # -5 = proibido
    em[:, K] = 0.0                                          # estado "nenhum"
    for k, o in enumerate(cand):
        near = idx[np.abs(o_anchor - o) <= 2]
        for lo, hi in _intervals(near, pad, NA):
            ii = np.arange(lo, hi)
            sc = pair_score(FA, wA, FB, wB, ii, np.rint(v * ii + o).astype(int))
            em[lo:hi, k] = np.where(fw[lo:hi], sc - PAIR_OK, 0.0)   # tela lisa: neutra

    left = np.r_[False, np.diff(cand) == 1]                 # existe vizinho o-1 / o+1?
    right = np.r_[np.diff(cand) == 1, False]
    cur = em[0].copy()
    back = np.zeros((NA, K + 1), np.int16)
    ar = np.arange(K + 1)
    for i in range(1, NA):
        st = cur[:K]
        b_any = int(cur.argmax())
        opt = np.full((4, K), -1e9, np.float32)
        opt[0] = st                                         # fica
        opt[1, 1:] = np.where(left[1:], st[:-1] - adjacent, -1e9)
        opt[2, :-1] = np.where(right[:-1], st[1:] - adjacent, -1e9)
        opt[3] = cur[b_any] - (to_none if b_any == K else switch)
        ch = opt.argmax(axis=0)
        new = np.empty(K + 1, np.float32)
        new[:K] = opt[ch, ar[:K]]
        prev = np.where(ch == 0, ar[:K], np.where(ch == 1, ar[:K] - 1, np.where(ch == 2, ar[:K] + 1, b_any)))
        b_st = int(st.argmax())
        if cur[K] >= st[b_st] - to_none:
            new[K], pk = cur[K], K
        else:
            new[K], pk = st[b_st] - to_none, b_st
        back[i, :K] = prev
        back[i, K] = pk
        cur = new + em[i]
    path = np.empty(NA, np.int64)
    path[-1] = int(cur.argmax())
    for i in range(NA - 1, 0, -1):
        path[i - 1] = back[i, path[i]]

    segs, i = [], 0
    while i < NA:
        if path[i] == K:
            i += 1
            continue
        u = i
        while u + 1 < NA and path[u + 1] != K and abs(cand[path[u + 1]] - cand[path[u]]) <= 1:
            u += 1
        # apara telas lisas nas pontas
        a, b = i, u
        while a < b and not fw[a]:
            a += 1
        while b > a and not fw[b]:
            b -= 1
        if b - a + 1 >= 8:
            o = cand[path[a:b + 1]].astype(float)
            segs.append(dict(start=int(a), end=int(b), o=o, o_start=float(np.median(o[:10])),
                             o_end=float(np.median(o[-10:]))))
        i = u + 1
    return segs


# --------------------------------------------------------- segunda passada
def _flat(F, w):
    """(N, S, nb, db) -> (N, S, nb*db) com escala tal que o produto escalar de
    dois vetores = média das correlações dos blocos (ignora blocos lisos)."""
    N, S, nb, db = F.shape
    X = F.reshape(N, S, nb * db).astype(np.float32)
    X /= np.sqrt(np.maximum(w.sum(axis=2), 1.0))[:, :, None]
    return X


def find_fragments(FA, wA, FB, wB, ranges, v, thr=0.86, topk=4, min_len=3, progress=None):
    """Procura, quadro a quadro e no português INTEIRO, as amostras do original
    que ficaram sem par (ranges = [(i0, i1), ...] em amostras). Junta amostras
    seguidas com o mesmo offset em fragmentos (≥ min_len amostras = 0,6 s).
    Serve para montagens, resumos de capítulo e planos curtos fora de ordem —
    inclusive quando o mesmo plano aparece em dois lugares do português.
    Retorna trechos no mesmo formato de track(), com frag=True."""
    NA, Sa = FA.shape[:2]
    NB, Sb = FB.shape[:2]
    fw = G.frame_weight(wA) > 0
    allidx = np.concatenate([np.arange(a, b) for a, b in ranges]) if ranges else np.zeros(0, int)
    idx = allidx[fw[allidx]] if len(allidx) else allidx
    if len(idx) < min_len:
        return []
    XB = [np.ascontiguousarray(_flat(FB[:, s:s + 1], wB[:, s:s + 1])[:, 0].T) for s in range(Sb)]
    cand = {}
    for c0 in range(0, len(idx), 256):
        ii = idx[c0:c0 + 256]
        XA = _flat(FA[ii], wA[ii])
        S = None
        for a in range(Sa):
            for s in range(Sb):
                Y = XA[:, a] @ XB[s]
                S = Y if S is None else np.maximum(S, Y, out=S)
        kk = min(60, S.shape[1] - 1)
        top = np.argpartition(-S, kk, axis=1)[:, :kk]
        for r, i in enumerate(ii):
            row = S[r]
            t = top[r][np.argsort(-row[top[r]])]
            picked = []
            for j in t:
                if row[j] < thr - 0.18:
                    break
                if all(abs(int(j) - p) > 3 for p, _ in picked):
                    picked.append((int(j), float(row[j])))
                if len(picked) == topk:
                    break
            if picked:
                cand[int(i)] = picked
        if progress:
            progress(0.8 * min(1.0, (c0 + len(ii)) / len(idx)))
    # nota robusta de cada candidato (média dos melhores blocos): letreiros,
    # créditos e logos por cima da imagem não derrubam a nota
    pi = np.array([i for i, cs in cand.items() for _ in cs], int)
    pj = np.array([j for i, cs in cand.items() for j, _ in cs], int)
    if len(pi):
        rs = pair_score(FA, wA, FB, wB, pi, pj, tol=0)
        k = 0
        for i in list(cand):
            cs = cand[i]
            cand[i] = sorted(((j, max(float(rs[k + n]), sc)) for n, (j, sc) in enumerate(cs)), key=lambda x: -x[1])
            k += len(cs)
    if progress:
        progress(1.0)

    # cadeias: amostras seguidas cujo candidato mantém o mesmo offset (j - v·i)
    chains, active = [], []
    for i in allidx:
        i = int(i)
        cs = cand.get(i, [])
        used, nxt = set(), []
        for ch in active:
            if i - ch["i"][-1] > 3:
                continue                                  # buraco grande: a cadeia acabou
            o_last = ch["o"][-1]
            bestk = None
            for k, (j, sc) in enumerate(cs):
                if k not in used and abs((j - v * i) - o_last) <= 1.5 and sc >= thr - 0.06:
                    if bestk is None or sc > cs[bestk][1]:
                        bestk = k
            if bestk is not None:
                used.add(bestk)
                j, sc = cs[bestk]
                ch["i"].append(i); ch["j"].append(j); ch["o"].append(j - v * i); ch["s"].append(sc)
                nxt.append(ch)
            elif i - ch["i"][-1] <= 2 or not fw[i]:
                nxt.append(ch)                            # tolera 1–2 amostras ruins/lisas
        for k, (j, sc) in enumerate(cs):
            if k not in used and sc >= thr:
                ch = dict(i=[i], j=[j], o=[j - v * i], s=[sc])
                chains.append(ch)
                nxt.append(ch)
        active = nxt

    # escolhe as melhores cadeias sem sobreposição
    good = [c for c in chains if len(c["i"]) >= min_len and float(np.mean(c["s"])) >= thr + 0.02]
    good.sort(key=lambda c: -sum(x - (thr - 0.1) for x in c["s"]))
    taken = np.zeros(NA, bool)
    out = []
    for c in good:
        ii = np.array(c["i"])
        lo, hi = int(ii.min()), int(ii.max())
        free = ~taken[lo:hi + 1]
        if free.mean() < 0.7:
            continue
        # maior pedaço contínuo livre
        best_run, cur = (0, -1), None
        for k, f in enumerate(free):
            if f and cur is None:
                cur = k
            if (not f or k == len(free) - 1) and cur is not None:
                end = k if f else k - 1
                if end - cur > best_run[1] - best_run[0]:
                    best_run = (cur, end)
                cur = None
        a, b = lo + best_run[0], lo + best_run[1]
        if b - a + 1 < min_len:
            continue
        sel = (ii >= a) & (ii <= b)
        o = np.array(c["o"])[sel]
        om = float(np.median(o))
        taken[a:b + 1] = True
        out.append(dict(start=a, end=b, o=np.full(b - a + 1, om), o_start=om, o_end=om, frag=True,
                        score=float(np.mean(np.array(c["s"])[sel]))))
    return sorted(out, key=lambda s: s["start"])
