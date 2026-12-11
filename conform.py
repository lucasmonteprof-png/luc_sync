"""
conform — sincronia QUADRO A QUADRO de cada trecho que bate.

Depois de achar os trechos e medir a sincronia, cada frame do original é
comparado com os frames do português em volta da posição prevista: fica-se
sabendo, frame a frame, qual frame do português mostra a mesma imagem. Daí a
sincronia de cada trecho vira uma sequência de PEDAÇOS, cada um com a sua
sincronia exata, e o português é cortado onde ela muda (frames perdidos ou
repetidos numa captura de TV, cadência de conversão de 30 para 25 fps que
desliza...). Um corte só é feito quando acerta uma sequência de frames — frame
solto (o arredondamento natural entre 25 e 30 fps) não vale um corte.

Com fps diferentes (ex.: original 30, português 25) a sincronia de um clipe na
timeline não é contínua: depende do frame em que o clipe começa (passos de
6,67 ms entre 25 e 30 fps). A sincronia de cada pedaço é escolhida nessa grade
e a exportação escolhe o frame de início que a realiza (timeline_export).
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

import geometry as G

D = 5                    # procura até 5 frames do português para cada lado
PENALTY = 0.3            # "custo" de um corte, em perda de semelhança somada
MIN_INFO = 0.80          # frame do original que não bate com nada aqui: não opina
CHUNK = 600              # frames do original lidos de uma vez


def lattice(fa, fb):
    """Passo da grade de sincronias que um clipe consegue ter na timeline:
    b/fb - o/fa com b e o inteiros = múltiplos do mdc entre 1/fa e 1/fb (1 frame
    com fps iguais; 1/150 s entre 30 e 25). Para taxas "tortas" (29,97 x 25) o
    mdc é minúsculo: aí vale 1/6 de frame do português, quase exato."""
    a = Fraction(fa).limit_denominator(1001)
    b = Fraction(fb).limit_denominator(1001)
    ta, tb = 1 / a, 1 / b
    g = Fraction(math.gcd(ta.numerator * tb.denominator, tb.numerator * ta.denominator),
                 ta.denominator * tb.denominator)
    return float(g) if float(g) >= 0.001 else 1.0 / (6 * float(b))


def _base_offset(sg):
    m = sg.get("map") or []
    if m:
        return float(np.median([p[1] for p in m]))
    t = (sg["a0"] + sg["a1"]) / 2
    return (sg["v"] - 1) * t + sg["c"]


def _viterbi(L, penalty):
    """Sincronia (estado) por frame, constante por pedaços: soma das perdas +
    penalidade por troca mínima."""
    n, m = L.shape
    cost = L[0].astype(np.float64)
    back = np.zeros((n, m), np.int32)
    ar = np.arange(m)
    for r in range(1, n):
        j = int(cost.argmin())
        move = cost[j] + penalty
        stay = cost <= move
        back[r] = np.where(stay, ar, j)
        cost = np.where(stay, cost, move) + L[r]
    path = np.empty(n, np.int32)
    path[-1] = int(cost.argmin())
    for r in range(n - 1, 0, -1):
        path[r - 1] = back[r, path[r]]
    return path


def conform_segment(engine, sg, fa, fb, cancel=lambda: None, penalty=PENALTY):
    """Pedaços [(t0, t1, sincronia)] (segundos do original; sincronia = tB - tA na
    linha do português) e estatísticas do trecho."""
    step = lattice(fa, fb)                                 # grade de sincronias que um clipe consegue ter
    J = int(math.ceil(D / fb / step))
    base = _base_offset(sg)
    X = (round(base / step) + np.arange(-J, J + 1)) * step
    i0, i1 = int(round(sg["a0"] * fa)), int(round(sg["a1"] * fa))
    n = i1 - i0
    if n < 3:
        return [(sg["a0"], sg["a1"], base)], None
    L = np.zeros((n, len(X)), np.float32)
    dec = np.zeros(n, bool)
    for c0 in range(0, n, CHUNK):
        cancel()
        cn = min(CHUNK, n - c0)
        ia = i0 + c0
        PA = engine._fine_frames("A", ia / fa, cn)
        kp = np.floor(((ia + np.arange(cn)) / fa + base) * fb + 0.5).astype(int)
        g0 = int(kp.min()) - D - 1
        PB = engine._fine_frames("B", max(0, g0) / fb, int(kp.max()) + D + 2 - max(0, g0))
        g0 = max(0, g0)
        for r in range(min(cn, len(PA[0]))):
            if G.frame_weight(PA[1][r:r + 1])[0] == 0:
                continue
            klo, khi = kp[r] - D - 1, kp[r] + D + 1
            lo, hi = max(0, klo - g0), min(len(PB[0]), khi - g0 + 1)
            if hi - lo < 3:
                continue
            y = G.fine_sim((PA[0][r:r + 1], PA[1][r:r + 1]), (PB[0][lo:hi], PB[1][lo:hi]))[0]
            yb = float(y.max())
            if yb < MIN_INFO:
                continue
            k = np.floor(((ia + r) / fa + X) * fb + 0.5 + 1e-7).astype(int) - (g0 + lo)   # frame mais próximo (meio: para cima)
            inside = (k >= 0) & (k < len(y))
            yy = np.where(inside, y[np.clip(k, 0, len(y) - 1)], yb - 0.3)
            L[c0 + r] = np.clip(yb - yy, 0, 0.3)
            b = int(y.argmax())
            far = [y[j] for j in range(len(y)) if abs(j - b) >= 2]
            dec[c0 + r] = bool(far) and yb >= 0.85 and yb - max(far) >= 0.03
    path = _viterbi(L, penalty)
    ch = np.flatnonzero(np.diff(path) != 0) + 1
    b0s, b1s = np.r_[0, ch], np.r_[ch, n]
    pieces = [((i0 + a) / fa, (i0 + b) / fa, float(X[path[a]])) for a, b in zip(b0s, b1s)]
    pieces[0] = (sg["a0"], pieces[0][1], pieces[0][2])       # pontas exatas do trecho
    pieces[-1] = (pieces[-1][0], sg["a1"], pieces[-1][2])
    wrong = (L[np.arange(n), path] >= 0.02) & dec
    # sequências de frames ainda no frame errado (buracos de até 3 frames)
    runs, cur = [], None
    for r in np.flatnonzero(dec):
        if wrong[r]:
            if cur and r - cur[1] <= 4:
                cur[1] = r
                cur[2] += 1
            else:
                cur = [r, r, 1]
                runs.append(cur)
    stats = dict(decisive=int(dec.sum()), wrong=int(wrong.sum()),
                 runs=[((i0 + a) / fa, (i0 + b + 1) / fa, k) for a, b, k in runs if k >= 4])
    return pieces, stats


def conform(engine, segments, speed=1.0, on_progress=lambda f, m: None, cancel=lambda: None):
    """Para cada trecho (que não seja "bate em parte"), sg["pieces"] e sg["conform"].
    Com velocidade diferente de 1 não se faz (a deriva viraria centenas de cortes:
    a velocidade é aplicada à mão no Resolve)."""
    if speed != 1.0:
        return None
    fa, fb = engine.infoA["fps"], engine.infoB["fps"]
    todo = [sg for sg in segments if not sg.get("weak") and sg["a1"] - sg["a0"] >= 0.3]
    total = sum(sg["a1"] - sg["a0"] for sg in todo) or 1.0
    done = 0.0
    tot = dict(decisive=0, wrong=0, runs=[], pieces=0)
    for sg in todo:
        on_progress(done / total, f"Conferindo a sincronia quadro a quadro… {done / total * 100:.0f}%")
        pieces, st = conform_segment(engine, sg, fa, fb, cancel)
        sg["pieces"] = [(round(a, 4), round(b, 4), round(x, 6)) for a, b, x in pieces]
        if st:
            sg["conform"] = st
            tot["decisive"] += st["decisive"]
            tot["wrong"] += st["wrong"]
            tot["runs"] += st["runs"]
        tot["pieces"] += len(pieces)
        done += sg["a1"] - sg["a0"]
    on_progress(1.0, "Sincronia quadro a quadro conferida")
    return tot


def realize(o_nom, x_local, ra, rb, flexible, max_shift=(2, 3)):
    """Frame de início (o) e 1º frame do português (b0) que realizam a sincronia
    x_local (segundos, no arquivo do português) com o menor erro. Com fps iguais
    é exato. Com fps diferentes o erro depende de o: se flexible, o pode andar
    alguns frames (fronteira entre pedaços do MESMO trecho); senão fica fixo.
    Retorna (o, b0, erro_em_segundos)."""
    cands = range(o_nom - max_shift[0], o_nom + max_shift[1] + 1) if flexible else (o_nom,)
    best = None
    for o in cands:
        b0 = int(math.floor((o / float(ra) + x_local) * float(rb) + 0.5 + 1e-7))
        err = b0 / float(rb) - o / float(ra) - x_local
        if best is None or abs(err) < abs(best[2]) - 1e-9:
            best = (o, b0, err)
    return best
