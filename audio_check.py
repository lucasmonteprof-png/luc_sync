"""
audio_check — conferência independente da sincronia pelo ÁUDIO.

A dublagem não compartilha trilha com o original (música e efeitos não
correlacionam), mas os dubladores falam acompanhando os atores: o desenho de
"ataques" da fala dublada segue o da fala original com um pequeno atraso
típico. Esse atraso é estável ao longo do capítulo; onde ele foge do padrão,
é indício de que ali a imagem da cópia perdeu/repetiu frames sem o áudio
acompanhar (ou o contrário) — vale conferir de ouvido.

Precisão: ~±40 ms por minuto e meio. Serve para APONTAR, não para corrigir.
"""
from __future__ import annotations

import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SR, HOP, WIN = 8000, 80, 256          # 10 ms por quadro de áudio
MAXLAG = 80                            # ±800 ms


def flux(path: str) -> np.ndarray:
    """Ataques por faixa de frequência, 100 por segundo. Shape (n, bandas)."""
    # 1ª faixa de áudio: a mesma que o Resolve põe na timeline (canais 1-2)
    raw = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-i", path, "-map", "0:a:0?",
                          "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "pipe:1"], capture_output=True).stdout
    x = np.frombuffer(raw, np.int16).astype(np.float32)
    n = (len(x) - WIN) // HOP + 1
    if n < 10:
        return np.zeros((0, 1), np.float32)
    edges = np.unique(np.round(np.geomspace(3, WIN // 2, 25)).astype(int))
    w = np.hanning(WIN).astype(np.float32)
    out = np.empty((n, len(edges) - 1), np.float32)
    for i0 in range(0, n, 20000):
        idx = np.arange(WIN)[None, :] + HOP * np.arange(i0, min(n, i0 + 20000))[:, None]
        S = np.abs(np.fft.rfft(x[idx] * w, axis=1)) ** 2
        for k in range(len(edges) - 1):
            out[i0:i0 + len(idx), k] = S[:, edges[k]:edges[k + 1]].sum(axis=1)
    L = np.log(out + 1.0)
    return np.maximum(np.diff(L, axis=0, prepend=L[:1]), 0)


def flux_pt(report) -> np.ndarray:
    """flux() do português na linha do tempo do relatório: com vários vídeos,
    cada um entra na posição dele (o vazio entre eles fica zerado)."""
    parts = report.pt_parts()
    if len(parts) == 1:
        return flux(parts[0]["path"])
    fs = [flux(p["path"]) for p in parts]
    nb = max(f.shape[1] for f in fs)
    n = int(round(parts[-1]["start"] * 100)) + len(fs[-1])
    out = np.zeros((n, nb), np.float32)
    for p, f in zip(parts, fs):
        if len(f) and f.shape[1] == nb:
            i = int(round(p["start"] * 100))
            out[i:i + len(f)] = f[:n - i]
    return out


def _curve(Fa, Fb, t, off, W=10.0):
    i, n, j = int(t * 100), int(W * 100), int(round((t + off) * 100))
    x = Fa[i:i + n]
    if j - MAXLAG < 0 or j + MAXLAG + n > len(Fb) or len(x) < n:
        return None
    xs = (x - x.mean(0)) / (x.std(0) + 1e-6)
    c = np.empty(2 * MAXLAG + 1, np.float32)
    for k, lag in enumerate(range(-MAXLAG, MAXLAG + 1)):
        y = Fb[j + lag:j + lag + n]
        c[k] = (xs * ((y - y.mean(0)) / (y.std(0) + 1e-6))).mean()
    return c


def _lag(curves):
    """Atraso (ms) e nitidez do pico da média das curvas."""
    C = np.convolve(np.mean(curves, axis=0), np.ones(7) / 7, mode="same")
    k = int(C.argmax())
    lags = (np.arange(len(C)) - MAXLAG) * 10.0
    rest = np.delete(C, range(max(0, k - 15), min(len(C), k + 16)))
    wgt = np.clip(C - np.median(C), 0, None)
    sel = np.abs(lags - lags[k]) <= 150
    return float((wgt[sel] * lags[sel]).sum() / max(1e-9, wgt[sel].sum())), float(C[k] / (rest.std() + 1e-9))


def check(report, offset_of, chunk=90.0, min_quality=4.5, limit_ms=100.0):
    """offset_of(seg) -> função t -> offset (tB - tA) usado na timeline.
    Retorna dict(typical_ms, chunks=[(t0, t1, atraso_ms, nitidez)], flags=[(t0, t1, desvio_ms)])."""
    with ThreadPoolExecutor(2) as ex:
        ja, jb = ex.submit(flux, report.a), ex.submit(flux_pt, report)
        Fa, Fb = ja.result(), jb.result()
    chunks = []
    for sg in report.segments:
        if sg["a1"] - sg["a0"] < 60 or sg.get("weak"):
            continue
        off = offset_of(sg)
        t0 = sg["a0"]
        while t0 < sg["a1"] - 45:
            t1 = min(sg["a1"], t0 + chunk)
            if sg["a1"] - t1 < 45:
                t1 = sg["a1"]
            cs = [c for t in np.arange(t0 + 1, t1 - 11, 5.0) if (c := _curve(Fa, Fb, t, off(t))) is not None]
            if len(cs) >= 6:
                lag, q = _lag(cs)
                chunks.append((float(t0), float(t1), lag, q))
            t0 = t1
    good = [c for c in chunks if c[3] >= min_quality]
    if len(good) < 4:
        return dict(typical_ms=None, chunks=chunks, flags=[], others={})
    typical = float(np.median([c[2] for c in good]))
    # só vale desvio SUSTENTADO: dois pedaços seguidos, mesmo sentido (um pedaço
    # isolado fora do padrão é ruído do método)
    flags, i = [], 0
    while i < len(good):
        dev = good[i][2] - typical
        j = i
        while (j + 1 < len(good) and abs(good[j + 1][0] - good[j][1]) < 1
               and abs(good[j + 1][2] - typical) >= limit_ms
               and np.sign(good[j + 1][2] - typical) == np.sign(dev)):
            j += 1
        if abs(dev) >= limit_ms and j > i:
            flags.append((good[i][0], good[j][1], float(np.mean([g[2] - typical for g in good[i:j + 1]]))))
        i = j + 1
    return dict(typical_ms=typical, chunks=chunks, flags=flags,
                others=_history(" + ".join(p["name"] for p in report.pt_parts()), typical))


def _history(name, typical):
    """Guarda o atraso típico de cada capítulo e devolve o dos outros já analisados."""
    import json
    from pathlib import Path
    f = Path.home() / ".cache" / "novela_sync" / "atraso_fala.json"
    try:
        hist = json.loads(f.read_text()) if f.exists() else {}
    except Exception:                                  # noqa: BLE001
        hist = {}
    others = {k: v for k, v in hist.items() if k != name}
    hist[name] = round(typical, 1)
    import os
    if os.environ.get("NOVELA_SEM_HISTORICO"):      # testes não gravam no histórico
        return others
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(hist, ensure_ascii=False, indent=1))
    except Exception:                                  # noqa: BLE001
        pass
    return others
