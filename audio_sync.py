"""
audio_sync — sincronia do SOM do português, DEPOIS da imagem (opcional).

Só roda quando a caixa "Sincronizar o áudio" está marcada. A imagem continua
mandando nos clipes (V2); este módulo mede, perto da posição que a imagem deu,
onde o SOM do português bate com o som do original. O resultado são pedaços
(a0, a1, deslocamento) que viram uma CAMADA DE ÁUDIO editada na timeline:
clipes só de áudio dos próprios arquivos do português, cortados só onde o som
muda e com o ponto de entrada na amostra exata. Com a caixa "Gerar FLAC", o
mesmo som também é gravado num FLAC do tamanho da timeline (render_flac).

Como mede: a dublagem usa a mesma trilha de música e efeitos do original; só a
voz muda. A correlação cruzada (GCC-PHAT) entre os dois áudios tem pico no
deslocamento verdadeiro. A busca é só perto da sincronia da imagem (±0,5 s):
primeiro a imagem, o som só corrige.

Dentro de um trecho o deslocamento do som é seguido janela a janela (6 s, a
cada 3 s) com um caminho de Viterbi que só muda de valor quando a mudança se
sustenta; o ponto exato da mudança é refinado com janelas de 1 s. O áudio NÃO
acompanha os cortes quadro a quadro da imagem (a cópia perde/repete frames de
vídeo, o som segue contínuo) — só muda onde o próprio som mostra que mudou,
com transição de 10 ms (sem estalo). Trecho com menos de 40 s: uma posição só.

Trava de segurança: o atraso do som de uma captura é praticamente constante
(ex.: +93 ms em todo o vídeo). Onde o som em comum aparece mais de 20 ms fora
desse padrão:
  * se o padrão também está lá (outro elemento da mixagem fora do lugar, p.ex.
    a música 4 frames adiantada, como na Querida Enemiga), fica o padrão;
  * se há outro som em comum a até 60 ms do padrão, fica ele;
  * se só há o som fora do padrão, segue-se a medição quando é o trecho
    inteiro ou dura 15 s ou mais (o som INTEIRO mudou); se é pouco tempo,
    fica o padrão.
Todos esses casos, e toda janela em que o som em comum não fica no lugar
(mais de 20 ms), viram marcador areia "Som: conferir de ouvido".

Os tempos vêm da contagem de amostras desde a 1ª amostra de cada arquivo (o
MKV guarda os tempos arredondados ao milissegundo; buscar no meio do arquivo
erra até ~1 ms).
"""
from __future__ import annotations

import json
import os
import subprocess
from functools import lru_cache

import numpy as np

import sequencia

SR = 16000                # análise
OUT_SR = 48000            # WAV gerado
WIN, HOP = 6.0, 3.0       # janelas de medição
SEARCH = 0.5              # busca ±0,5 s em volta da sincronia da imagem
PENALTY = 40.0            # custo de uma mudança de deslocamento dentro do trecho (unidades z)
SMOOTH = 8                # ±0,5 ms: deriva menor que isso não vira corte
MIN_RUN = 3               # janelas: mudança mais curta que isso não conta
CUT_MIN = 0.0004          # mudanças menores que 0,4 ms não viram corte
DEV_MIN = 0.020           # desvio do padrão do vídeo a partir do qual se confere "dois sons"
COEX = 0.003              # procura do padrão: ±3 ms
Z_COEX = 5.0              # força mínima para o padrão contar como presente
MIN_Q = 6.0               # força mínima do pico para valer como medição
TOL = 0.060               # outro som perto do padrão (incerteza da imagem num trecho curto): ±60 ms
SHORT_SEG = 40.0          # trecho mais curto que isso: uma posição só para o som
MIN_SHIFT = 15.0          # o som INTEIRO só muda de posição dentro de um trecho se a mudança durar 15 s ou mais
XFADE = 0.010             # transição dentro do áudio (10 ms)
FADE = 0.004              # pontas que encostam em silêncio (4 ms)


def _nada(*_a, **_k):
    return None


# ------------------------------------------------------------------ leitura
def probe(path):
    """dict(va=início do vídeo, anchor=tempo da 1ª amostra de áudio decodificada,
    d=anchor-va: onde a amostra 0 do áudio cai na linha do tempo da imagem).
    (Guardado por tamanho/data do arquivo: arquivo trocado com o mesmo nome é lido de novo.)"""
    import os
    st = os.stat(path)
    return _probe(str(path), st.st_size, st.st_mtime)


@lru_cache(maxsize=64)
def _probe(path, _size, _mtime):
    d = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                                   "stream=codec_type,start_time:format=start_time", "-of", "json", str(path)],
                                  capture_output=True, text=True).stdout or "{}")
    f0 = float((d.get("format") or {}).get("start_time") or 0.0)
    va = next((float(s.get("start_time") or f0) for s in d.get("streams", []) if s.get("codec_type") == "video"), f0)
    has_a = any(s.get("codec_type") == "audio" for s in d.get("streams", []))
    anchor = None
    if has_a:      # 1ª amostra DECODIFICADA (já sem as amostras de "priming" do AAC)
        fr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_frames", "-read_intervals",
                             "%+#1", "-show_entries", "frame=pts_time,best_effort_timestamp_time", "-of", "json",
                             str(path)], capture_output=True, text=True).stdout
        try:
            f = json.loads(fr)["frames"][0]
            anchor = float(f.get("pts_time") or f.get("best_effort_timestamp_time"))
        except (ValueError, KeyError, IndexError, TypeError):
            anchor = next((float(s.get("start_time") or f0) for s in d.get("streams", [])
                           if s.get("codec_type") == "audio"), f0)
    return dict(va=va, anchor=anchor, d=(anchor - va) if anchor is not None else 0.0)


def _decode_all(path, sr=SR):
    """Áudio inteiro, mono, int16, contínuo desde a 1ª amostra (sem buscas)."""
    raw = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(path),
                          "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "pipe:1"],
                         capture_output=True).stdout
    return np.frombuffer(raw, np.int16)


class _Dec:
    """Áudio de um arquivo lido em sequência (48 kHz estéreo), pela contagem de
    amostras desde a 1ª. Pedir uma posição anterior reinicia a leitura."""

    HIST = OUT_SR * 2                                   # 2 s guardados: transição volta um pouco

    def __init__(self, path):
        self.path, self.p, self.pos, self.eof = str(path), None, 0, False
        self.hist = np.zeros((0, 2), np.float32)

    def _restart(self):
        self.close()
        self.p = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-i", self.path,
                                   "-map", "0:a:0", "-vn", "-ac", "2", "-ar", str(OUT_SR), "-f", "f32le", "pipe:1"],
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.pos, self.eof = 0, False
        self.hist = np.zeros((0, 2), np.float32)

    def _take(self, n):
        buf, need = [], n * 8
        while need > 0 and not self.eof:
            b = self.p.stdout.read(need)
            if not b:
                self.eof = True
                break
            buf.append(b)
            need -= len(b)
        raw = b"".join(buf)
        raw = raw[:len(raw) - len(raw) % 8]
        self.pos += len(raw) // 8
        y = np.frombuffer(raw, np.float32).reshape(-1, 2)
        self.hist = np.concatenate([self.hist, y])[-self.HIST:]
        return y

    def read(self, j0, n):
        """Amostras j0..j0+n do arquivo (zeros antes do começo e depois do fim)."""
        out = np.zeros((n, 2), np.float32)
        if j0 < 0:
            pre = min(n, -j0)
            if pre == n:
                return out
            sub = self.read(0, n - pre)
            out[pre:pre + len(sub)] = sub
            return out
        if self.p is None or j0 < self.pos - len(self.hist):
            self._restart()
        got = 0
        if j0 < self.pos:                              # o começo ainda está guardado
            got = min(n, self.pos - j0)
            h0 = len(self.hist) - (self.pos - j0)
            out[:got] = self.hist[h0:h0 + got]
        while self.pos < j0 and not self.eof:          # avança até j0
            self._take(min(j0 - self.pos, 1 << 18))
        if got < n and self.pos == j0 + got:
            y = self._take(n - got)
            out[got:got + len(y)] = y
        return out

    def close(self):
        if self.p is not None:
            try:
                self.p.kill()
                self.p.wait()
            except Exception:                         # noqa: BLE001
                pass
            self.p = None


# ------------------------------------------------------------------ medida
def _robust_z(v):
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med))) * 1.4826 + 1e-12
    return ((v - med) / mad).astype(np.float32)


def _curve(x, y, nlag):
    """GCC-PHAT de y contra x, defasagens 0..nlag (amostras): y[i + L] ~ x[i]. Em z."""
    n = 1 << int(np.ceil(np.log2(len(x) + len(y))))
    R = np.fft.rfft(y, n) * np.conj(np.fft.rfft(x, n))
    R /= np.abs(R) + 1e-9
    return _robust_z(np.fft.irfft(R, n)[:nlag + 1])


def _maxf(S, r):
    out = S.copy()
    for d in range(1, r + 1):
        np.maximum(out[:, d:], S[:, :-d], out=out[:, d:])
        np.maximum(out[:, :-d], S[:, d:], out=out[:, :-d])
    return out


def _viterbi(S, penalty):
    """Caminho por janelas que maximiza a soma das curvas, pagando `penalty`
    a cada mudança de defasagem."""
    n, _ = S.shape
    sc = S[0].astype(np.float64)
    back = np.zeros(S.shape, bool)
    arg = np.zeros(n, np.int64)
    for t in range(1, n):
        b = int(np.argmax(sc))
        arg[t] = b
        sw = sc[b] - penalty
        m = sw > sc
        back[t] = m
        sc = np.where(m, sw, sc) + S[t]
    s = int(np.argmax(sc))
    path = np.empty(n, np.int64)
    for t in range(n - 1, -1, -1):
        path[t] = s
        if t and back[t, s]:
            s = int(arg[t])
    return path


def _group(path, min_len):
    runs = []
    for t, s in enumerate(path):
        if runs and runs[-1][2] == s:
            runs[-1][1] = t
        else:
            runs.append([t, t, int(s)])
    while len(runs) > 1:
        k = min(range(len(runs)), key=lambda q: runs[q][1] - runs[q][0])
        if runs[k][1] - runs[k][0] + 1 >= min_len:
            break
        nb = [q for q in (k - 1, k + 1) if 0 <= q < len(runs)]
        q = min(nb, key=lambda q: (abs(runs[q][2] - runs[k][2]), -(runs[q][1] - runs[q][0])))
        lo, hi = min(k, q), max(k, q)
        runs[lo] = [runs[lo][0], runs[hi][1], runs[q][2]]
        del runs[hi]
        j = 0
        while j + 1 < len(runs):                       # vizinhos com a mesma defasagem: juntos
            if runs[j][2] == runs[j + 1][2]:
                runs[j][1] = runs[j + 1][1]
                del runs[j + 1]
            else:
                j += 1
    return runs


def _peak(z, c, r):
    """Pico de z perto do índice c (±r), com interpolação parabólica."""
    lo, hi = max(0, int(c) - r), min(len(z), int(c) + r + 1)
    if hi <= lo:
        return float(c), -np.inf
    k = lo + int(np.argmax(z[lo:hi]))
    frac = 0.0
    if 0 < k < len(z) - 1:
        den = z[k - 1] - 2 * z[k] + z[k + 1]
        if den < 0:
            frac = float(np.clip(0.5 * (z[k - 1] - z[k + 1]) / den, -0.5, 0.5))
    return k + frac, float(z[k])


def _windows(a, b, dA, D, t0s, w, nl):
    nw = int(round(w * SR))
    Z, C = [], []
    for t in t0s:
        i0 = int(round((t - dA) * SR))
        j0 = i0 + D
        if i0 < 0 or j0 < 0 or i0 + nw > len(a) or j0 + nw + nl > len(b):
            continue
        x = a[i0:i0 + nw].astype(np.float32)
        y = b[j0:j0 + nw + nl].astype(np.float32)
        if x.std() < 30 or y.std() < 30:            # silêncio (int16)
            continue
        Z.append(_curve(x, y, nl))
        C.append(t + w / 2)
    return Z, C


def _quiet(b, dA, D, t, k1, k2, fps, a0, a1, span=0.07):
    """Corte num limite de frame perto de t (±2 frames), no ponto mais quieto do
    português nas duas posições (ali o som pula de uma para a outra)."""
    h = int(0.005 * SR)
    best, bt = None, round(t * fps) / fps
    for n in range(int(np.floor((t - span) * fps)), int(np.ceil((t + span) * fps)) + 1):
        tf = n / fps
        if not (a0 + 0.1 < tf < a1 - 0.1):
            continue
        i = int(round((tf - dA) * SR)) + D
        e = 0.0
        for k in (k1, k2):
            j = i + int(round(k))
            if j - h < 0 or j + h > len(b):
                e = np.inf
                break
            seg = b[j - h:j + h].astype(np.float32)
            e += float(np.mean(seg * seg))
        if best is None or e < best:
            best, bt = e, tf
    return bt


def _segment_runs(a, b, dA, dBst, a0, a1, x0, fps=None):
    """Deslocamentos do som (X = tB - tA, linha virtual do português) num trecho.
    dBst = (amostra 0 do português na linha da imagem do arquivo) + início do
    arquivo na linha virtual. Retorna dict(runs=[dict(t0, t1, X, q, n, z, zi,
    nsup, base)], C, S, base, w) — C/S = centro e curva de cada janela — ou None."""
    M = int(round(SEARCH * SR))
    nl = 2 * M
    D = int(round((x0 - SEARCH - dBst + dA) * SR))
    base = dBst - dA + D / SR                        # X na defasagem 0
    dur = a1 - a0
    w = min(WIN, max(1.5, dur - 0.4))
    hop = HOP if dur > WIN + 0.4 else 1.0
    t0s = np.arange(a0 + 0.2, a1 - w - 0.2 + 1e-9, hop)
    if not len(t0s):
        t0s = np.array([a0 + max(0.0, (dur - w) / 2)])
    Z, C = _windows(a, b, dA, D, t0s, w, nl)
    if not Z:
        return None
    S = np.stack(Z)
    if dur < SHORT_SEG:                              # trecho curto: uma posição só
        runs = [[0, len(S) - 1, int(np.argmax(_maxf(S, SMOOTH).sum(0)))]]
    else:
        runs = _group(_viterbi(_maxf(S, SMOOTH), PENALTY), MIN_RUN)

    def stats(i, j, s):
        z = _robust_z(S[i:j + 1].sum(0))
        k, q = _peak(z, s, SMOOTH + 2)
        return dict(i=i, j=j, k=k, q=q, z=z)
    rs = [stats(i, j, s) for i, j, s in runs]
    j = 0
    while j + 1 < len(rs):                           # quase iguais: sem corte
        if abs(rs[j]["k"] - rs[j + 1]["k"]) < CUT_MIN * SR:
            rs[j] = stats(rs[j]["i"], rs[j + 1]["j"], int(round((rs[j]["k"] + rs[j + 1]["k"]) / 2)))
            del rs[j + 1]
        else:
            j += 1
    out = []
    for n_, r in enumerate(rs):
        t0 = a0 if n_ == 0 else out[-1]["t1"]
        if n_ + 1 < len(rs):
            t1 = _boundary(a, b, dA, D, C[r["j"]], C[rs[n_ + 1]["i"]], r["k"], rs[n_ + 1]["k"], a0, a1)
            if fps:
                t1 = _quiet(b, dA, D, t1, r["k"], rs[n_ + 1]["k"], fps, a0, a1)
            t1 = min(max(t1, t0 + 0.1), a1)
        else:
            t1 = a1
        out.append(dict(t0=t0, t1=t1, X=base + r["k"] / SR, q=r["q"], n=r["j"] - r["i"] + 1, z=r["z"], base=base))
    for o, r in zip(out, rs):
        # para conferir o que há no pedaço: só as janelas INTEIRAS dentro dele (as
        # da borda misturam o som do pedaço vizinho)
        inner = [q for q in range(len(C)) if C[q] - w / 2 >= o["t0"] - 1e-6 and C[q] + w / 2 <= o["t1"] + 1e-6]
        inner = inner or [q for q in range(r["i"], r["j"] + 1) if o["t0"] <= C[q] <= o["t1"]] \
            or list(range(r["i"], r["j"] + 1))
        o["zi"] = _robust_z(S[inner].sum(0))
        o["nsup"] = int(sum(_peak(S[q], r["k"], int(0.001 * SR))[1] >= 6 for q in inner))
    return dict(runs=out, C=np.asarray(C), S=S.astype(np.float16), base=base, w=w)


def _boundary(a, b, dA, D, c_lo, c_hi, k1, k2, a0, a1):
    """Instante exato em que o som passa da defasagem k1 para k2: janelas de
    1 s a cada 0,05 s entre as duas janelas longas; vence a divisão que deixa
    o máximo de força em k1 antes e em k2 depois."""
    nl = 2 * int(round(SEARCH * SR))
    lo, hi = max(a0, c_lo - 3.0), min(a1, c_hi + 3.0)
    t0s = np.arange(lo, hi - 1.0 + 1e-9, 0.05)
    d, cs_t = [], []
    for t in t0s:
        Z, C = _windows(a, b, dA, D, [t], 1.0, nl)
        if not Z:
            continue
        z = Z[0]
        d.append(_peak(z, k1, 3)[1] - _peak(z, k2, 3)[1])
        cs_t.append(C[0])
    if len(d) < 2:
        return (c_lo + c_hi) / 2
    cs = np.concatenate([[0.0], np.cumsum(d)])
    m = int(np.argmax(cs))
    if m == 0:
        return cs_t[0]
    if m == len(d):
        return cs_t[-1]
    return (cs_t[m - 1] + cs_t[m]) / 2


def measure(report, offset_of, cancel=_nada, on_progress=_nada, fps=None):
    """Mede o som de cada trecho. offset_of(seg) -> função t -> sincronia da
    imagem; fps = frames por segundo da timeline (os cortes do som caem em
    limites de frame). Retorna [dict(seg, a0, a1, k, vis, runs)] (runs vazio =
    não deu para medir: trecho curto, "bate em parte", sem som em comum...)."""
    parts = report.pt_parts()
    pa = probe(report.a)
    out = []
    info = []
    for sg in report.segments:
        mid = (sg["a0"] + sg["a1"]) / 2
        x0 = offset_of(sg)(mid)
        k, _ = sequencia.locate(parts, mid + x0)
        info.append((sg, x0, k))
        out.append(dict(seg=sg, a0=sg["a0"], a1=sg["a1"], k=k, vis=x0, runs=[]))
    if pa["anchor"] is None:
        return out
    on_progress(0.0, "Lendo o som do original…")
    a = _decode_all(report.a)
    dA = pa["d"]
    order = sorted(range(len(info)), key=lambda i: (info[i][2], info[i][0]["a0"]))
    cur, b, dB = None, None, 0.0
    for n, i in enumerate(order):
        cancel()
        sg, x0, k = info[i]
        if sg["a1"] - sg["a0"] < 2.0 or sg.get("weak"):
            continue
        if k != cur:
            cur, b = k, None
            pb = probe(parts[k]["path"])
            if pb["anchor"] is not None:
                on_progress(n / len(order), f"Lendo o som do {sequencia.label(k) if len(parts) > 1 else 'português'}…")
                b, dB = _decode_all(parts[k]["path"]), pb["d"]
        if b is None:
            continue
        on_progress(n / len(order), f"Medindo a sincronia do som… trecho {n + 1} de {len(order)}")
        res = _segment_runs(a, b, dA, dB + parts[k]["start"], sg["a0"], sg["a1"], x0, fps)
        if res:
            out[i]["runs"], out[i]["win"] = res.pop("runs"), res
    on_progress(1.0, "Sincronia do som medida")
    return out


def _wmedian(vals, wts):
    o = np.argsort(vals)
    v, w = np.asarray(vals, float)[o], np.asarray(wts, float)[o]
    c = np.cumsum(w)
    return float(v[np.searchsorted(c, c[-1] / 2)])


def _hms(t):
    t = int(t)
    return f"{t // 3600}:{t // 60 % 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60}:{t % 60:02d}"


def _near_peaks(z, c, r, thr):
    """Picos locais (±0,5 ms) de z com força >= thr a até r amostras de c."""
    lo, hi = max(1, int(c) - r), min(len(z) - 1, int(c) + r + 1)
    out = []
    for g in lo + np.where(z[lo:hi] >= thr)[0]:
        if z[g] == z[max(0, g - SMOOTH):g + SMOOTH + 1].max():
            out.append(int(g))
    return out


def _unexplained(win, seg_p):
    """Janelas em que o som em comum NÃO está na posição escolhida, mas está
    forte em outra. Retorna [(t0, t1, diferença em ms)] (2+ janelas seguidas)."""
    C, S, base = win["C"], win["S"], win["base"]
    flags = []
    for q, c in enumerate(C):
        p = next((p for p in seg_p if p["a0"] <= c < p["a1"]), None)
        if p is None:
            continue
        z = S[q].astype(np.float32)
        idx = (p["off"] - base) * SR
        if _peak(z, idx, int(0.001 * SR))[1] >= Z_COEX:
            continue
        km = int(np.argmax(z))
        if z[km] >= 7 and abs(km - idx) > 0.002 * SR:
            flags.append((float(c), (base + km / SR - p["off"]) * 1000))
    spans = []
    for c, d in flags:
        if spans and c - spans[-1][1] <= 3 * HOP + 1e-6:
            spans[-1][1] = c
            spans[-1][2].append(d)
        else:
            spans.append([c, c, [d]])
    return [(c0 - HOP / 2, c1 + HOP / 2, float(np.median(ds))) for c0, c1, ds in spans
            if len(ds) >= 2 and abs(float(np.median(ds))) > DEV_MIN * 1000]      # (menos de 20 ms: imperceptível)


def decide(meas):
    """Deslocamento final do som em cada pedaço da timeline.
    Regra (imagem primeiro, o som corrige): dentro de 20 ms do padrão do
    trecho, vale a medição exata. Mais longe que isso:
      * o padrão também está lá (outro elemento da mixagem fora do lugar,
        p.ex. a música) -> fica o padrão ("dois sons");
      * há outro som em comum a até 60 ms do padrão -> fica ele;
      * só há o som fora do padrão: segue-se a medição se for o trecho inteiro
        ou durar 15 s ou mais ("deslocado"); se for pouco tempo, fica o padrão.
    Toda janela em que o som em comum não fica no lugar vira marcador.
    Retorna dict(pieces=[dict(a0, a1, k, off, how, si)], notes=[(t0, t1, texto)],
    typical={k: s}, typical_all=s ou None, cuts=n, unmeasured=[(a0, a1)])."""
    good = [(m["k"], r["X"] - m["vis"], r["n"] * min(r["q"], 40.0))
            for m in meas for r in m["runs"] if r["q"] >= MIN_Q]
    t_all = _wmedian([g[1] for g in good], [g[2] for g in good]) if good else None
    typ = {}
    for k in sorted({g[0] for g in good}):
        gk = [g for g in good if g[0] == k]
        typ[k] = _wmedian([g[1] for g in gk], [g[2] for g in gk])
    pieces, notes, unmeasured = [], [], []
    for si, m in enumerate(meas):
        k, vis = m["k"], m["vis"]
        tk = typ.get(k, t_all)
        if tk is None:
            continue                                   # nenhum som em comum no vídeo inteiro
        if not any(r["q"] >= MIN_Q for r in m["runs"]):
            pieces.append(dict(a0=m["a0"], a1=m["a1"], k=k, off=vis + tk, how="típico", si=si))
            if m["a1"] - m["a0"] >= 2.0:
                unmeasured.append((m["a0"], m["a1"]))
            continue
        # pedaços fracos dentro do trecho ficam com o vizinho
        rr = []
        for r in m["runs"]:
            if r["q"] >= MIN_Q:
                rr.append(dict(r))
            elif rr:
                rr[-1]["t1"] = r["t1"]
            else:
                rr.append(dict(r, pending=True))
        for j in range(len(rr) - 1, 0, -1):
            if rr[j - 1].get("pending"):
                rr[j]["t0"] = rr[j - 1]["t0"]
                del rr[j - 1]
        near = [(r["X"] - vis, r["n"]) for r in rr if abs(r["X"] - vis - tk) <= DEV_MIN]
        ref = _wmedian([x[0] for x in near], [x[1] for x in near]) if near else tk
        whole = len(rr) == 1
        seg_p = []
        for r in rr:
            resid = r["X"] - vis
            off, how = r["X"], "medido"
            if abs(resid - ref) > DEV_MIN:
                zi = r.get("zi", r["z"])
                c = (vis + ref - r["base"]) * SR
                kk, zc = _peak(zi, c, int(COEX * SR))
                long_ok = r["t1"] - r["t0"] >= MIN_SHIFT and r.get("nsup", 0) >= 3
                kd = (r["X"] - r["base"]) * SR             # o som em comum mais forte
                if zc >= Z_COEX:
                    off, how = r["base"] + kk / SR, "dois sons"
                else:
                    cand = _near_peaks(zi, c, int(TOL * SR), 7.0)
                    kb = min(cand, key=lambda x: abs(x - c)) if cand else None
                    if kb is not None and abs(kb - kd) > 0.001 * SR:
                        off, how = r["base"] + _peak(zi, kb, 2)[0] / SR, "dois sons"
                    elif (kb is not None and whole) or long_ok:
                        how = "deslocado"
                    else:
                        off, how = vis + ref, "padrão"     # pouco tempo: fica o padrão (vira marcador abaixo)
                if how == "dois sons":
                    notes.append((r["t0"], r["t1"], "dois",
                                  f"Aqui o português tem dois sons em comum com o original em posições diferentes "
                                  f"({resid * 1000:+.0f} ms e {(off - vis) * 1000:+.0f} ms em relação à imagem) — por "
                                  f"exemplo, a música fora do lugar na mixagem. O áudio ficou com o mais perto do padrão "
                                  f"deste vídeo ({(off - vis) * 1000:+.0f} ms). Se a fala parecer fora, confira.",
                                  (r["X"] - off) * 1000))
                elif how == "deslocado":
                    notes.append((r["t0"], r["t1"], "desl",
                                  f"Aqui o som em comum do português está {(resid - ref) * 1000:+.0f} ms fora do padrão deste "
                                  f"vídeo, e o padrão não aparece; o áudio foi posto onde o som bate com o do original. "
                                  f"Confira de ouvido.", 0.0))
            seg_p.append(dict(a0=r["t0"], a1=r["t1"], k=k, off=off, how=how, si=si))
        j = 0
        while j + 1 < len(seg_p):                      # quase iguais: um pedaço só
            p, q = seg_p[j], seg_p[j + 1]
            if abs(p["off"] - q["off"]) < CUT_MIN:
                wp, wq = p["a1"] - p["a0"], q["a1"] - q["a0"]
                p["off"] = (p["off"] * wp + q["off"] * wq) / max(1e-9, wp + wq)
                p["a1"] = q["a1"]
                if q["how"] != "medido":
                    p["how"] = q["how"]
                del seg_p[j + 1]
            else:
                j += 1
        if m.get("win"):
            dois = [j for j, n in enumerate(notes) if n[2] == "dois" and m["a0"] <= n[0] < m["a1"]]
            same = []
            for t0, t1, d in _unexplained(m["win"], seg_p):
                t0, t1 = max(m["a0"], t0), min(m["a1"], t1)
                if any(n[0] < t1 and t0 < n[1] for n in notes if n[2] in ("dois", "desl")):
                    continue
                # o MESMO elemento fora do lugar que já tem marcador "dois sons" neste trecho
                if any(abs(d - dv) <= 3.0 for dv in (notes[j][4] for j in dois)):
                    same.append(t0)
                    continue
                notes.append((t0, t1, "fora",
                              f"Aqui, por ~{t1 - t0:.0f} s, o som em comum do português aparece {d:+.0f} ms fora do lugar "
                              f"e não aparece no lugar do padrão deste vídeo; por ser pouco tempo, o áudio ficou no "
                              f"padrão. Confira de ouvido.", d))
            if same and dois:
                t0, t1, kind, txt, dv = notes[dois[0]]
                notes[dois[0]] = (t0, t1, kind, txt + f" O mesmo som fora do lugar aparece em mais {len(same)} ponto(s) "
                                  f"curto(s) deste trecho (ex.: {_hms(same[0])}), onde o áudio também ficou no padrão.", dv)
        pieces += seg_p
    merged = []
    for t0, t1, kind, txt, _d in sorted(notes):
        if merged and merged[-1][2] == kind and t0 - merged[-1][1] < 1.0:
            merged[-1] = (merged[-1][0], max(t1, merged[-1][1]), kind, merged[-1][3])
        else:
            merged.append((t0, t1, kind, txt))
    pieces.sort(key=lambda p: p["a0"])
    cuts = sum(1 for p, q in zip(pieces, pieces[1:]) if p["si"] == q["si"])     # ajustes dentro de um trecho
    return dict(pieces=pieces, notes=[(a, b, t) for a, b, _, t in merged], typical=typ, typical_all=t_all,
                cuts=cuts, unmeasured=unmeasured)


# ------------------------------------------------------------------ FLAC
class _Out:
    """Grava o som em sequência (int16 estéreo), somando as transições (crossfade)."""

    def __init__(self, write):
        self.write, self.pos, self.buf = write, 0, np.zeros((0, 2), np.float32)

    def _write(self, x):
        self.write(np.clip(np.round(x * 32767.0), -32768, 32767).astype("<i2").tobytes())

    def flush(self, upto):
        n = min(upto - self.pos, len(self.buf))
        if n > 0:
            self._write(self.buf[:n])
            self.buf = self.buf[n:]
            self.pos += n
        while self.pos < upto:                          # silêncio
            z = min(upto - self.pos, OUT_SR * 10)
            self._write(np.zeros((z, 2), np.float32))
            self.pos += z

    def add(self, start, x):
        if start < self.pos:
            x, start = x[self.pos - start:], self.pos
        if start > self.pos + len(self.buf):
            self.flush(self.pos + len(self.buf))
            self.flush(start)
        need = start + len(x) - self.pos
        if need > len(self.buf):
            self.buf = np.concatenate([self.buf, np.zeros((need - len(self.buf), 2), np.float32)])
        self.buf[start - self.pos:start - self.pos + len(x)] += x


def render_flac(report, pieces, out_path, total, on_progress=_nada, cancel=_nada):
    """FLAC estéreo 48 kHz com `total` amostras (a timeline inteira, começando no
    0 dela), com o som do português de cada pedaço no lugar certo (silêncio
    onde o português não tem par; transição de 10 ms onde o som muda)."""
    parts = report.pt_parts()
    ps = []
    for p in sorted(pieces, key=lambda p: p["a0"]):
        s0, s1 = max(0, int(round(p["a0"] * OUT_SR))), min(total, int(round(p["a1"] * OUT_SR)))
        if s1 > s0 and probe(parts[p["k"]]["path"])["anchor"] is not None:
            ps.append(dict(p, s0=s0, s1=s1))
    h = int(XFADE * OUT_SR / 2)
    fade = int(FADE * OUT_SR)
    decs = {}
    enc = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-f", "s16le",
                            "-ar", str(OUT_SR), "-ac", "2", "-i", "pipe:0", "-c:a", "flac", str(out_path)],
                           stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        o = _Out(enc.stdin.write)
        for n, p in enumerate(ps):
            cancel()
            on_progress(n / max(1, len(ps)), "Gravando o FLAC do som sincronizado…")
            jp = n > 0 and ps[n - 1]["s1"] == p["s0"]
            jn = n + 1 < len(ps) and ps[n + 1]["s0"] == p["s1"]
            r0 = max(0, p["s0"] - (h if jp else 0))
            r1 = min(total, p["s1"] + (h if jn else 0))
            nxt = (max(0, ps[n + 1]["s0"] - h) if n + 1 < len(ps) else total)
            k = p["k"]
            dec = decs.setdefault(k, _Dec(parts[k]["path"]))
            u = r0 / OUT_SR + p["off"] - parts[k]["start"] - probe(parts[k]["path"])["d"]
            j = int(round(u * OUT_SR))                 # amostra do arquivo do português
            s = r0
            while s < r1:
                m = min(OUT_SR, r1 - s)
                x = dec.read(j + (s - r0), m)
                idx = np.arange(s, s + m)
                g = np.ones(m, np.float32)
                if jp:
                    g = np.minimum(g, np.clip((idx - r0 + 0.5) / (2 * h), 0, 1))
                elif fade:
                    g = np.minimum(g, np.clip((idx - p["s0"] + 0.5) / fade, 0, 1))
                if jn:
                    g = np.minimum(g, np.clip((r1 - idx - 0.5) / (2 * h), 0, 1))
                elif fade:
                    g = np.minimum(g, np.clip((p["s1"] - idx - 0.5) / fade, 0, 1))
                o.add(s, x * g[:, None])
                s += m
                o.flush(min(s, nxt))
            o.flush(nxt)
        o.flush(total)
        enc.stdin.close()
        if enc.wait() != 0:
            raise RuntimeError("o ffmpeg não conseguiu gravar o FLAC")
    except BaseException:
        try:                                           # cancelado/erro: não deixa FLAC pela metade
            enc.kill()
            enc.wait()
        except Exception:                              # noqa: BLE001
            pass
        try:
            os.unlink(out_path)
        except OSError:
            pass
        raise
    finally:
        for d in decs.values():
            d.close()
    on_progress(1.0, "FLAC do som sincronizado gravado")
    return out_path
