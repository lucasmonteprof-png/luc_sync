"""
sequencia — vários vídeos em português tocados um depois do outro, como se
fossem um vídeo só, SEM juntar os arquivos.

O original às vezes junta o fim de um capítulo com o começo do seguinte; aí o
português vem em dois (ou mais) arquivos. O motor trabalha numa linha do tempo
VIRTUAL: o 1º arquivo começa em 0 s, o 2º depois de um VAZIO de ~30 s, e assim
por diante. O vazio não tem imagem (não bate com nada), então a passagem de um
arquivo para o outro aparece para o motor como um salto comum — cravado no
frame exato como qualquer outro. Na timeline, cada clipe aponta para o próprio
arquivo, no tempo do próprio arquivo.

Cada arquivo começa num frame inteiro da linha virtual (os frames de todos os
arquivos caem na mesma grade) e a menos de 2 ms de uma amostra de 0,2 s (as
miniaturas também caem na grade). Com um arquivo só nada muda: tudo vai
direto para o arquivo, no tempo dele.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from novela_sync import THUMB_H, THUMB_W, extract_thumbs, grab, probe, tc

VAZIO = 30.0                  # segundos sem imagem entre um arquivo e o seguinte


# ------------------------------------------------- funções sobre a lista de partes
# (partes = [dict(path, start, dur, name)], como ficam guardadas no relatório)
def locate(parts, t):
    """(índice do arquivo, tempo dentro dele) de um tempo da linha virtual.
    No vazio entre dois arquivos vale o mais próximo."""
    k = 0
    for i in range(1, len(parts)):
        if t >= (parts[i - 1]["start"] + parts[i - 1]["dur"] + parts[i]["start"]) / 2:
            k = i
    return k, t - parts[k]["start"]


def label(k):
    return f"{k + 1}º vídeo"


def tc_pt(parts, t):
    """Tempo do português para mostrar: com vários arquivos, diz qual é."""
    if len(parts) <= 1:
        return tc(t)
    k, loc = locate(parts, t)
    return f"{label(k)} {tc(loc)}"


def _aligned(f0, fps, sample_fps, tol=0.002, search=60.0):
    """Primeiro frame >= f0 cujo tempo cai a menos de `tol` s de uma amostra."""
    best, best_err = f0, 1.0
    for f in range(f0, f0 + int(search * fps)):
        x = f / fps * sample_fps
        err = abs(x - round(x)) / sample_fps
        if err < tol:
            return f
        if err < best_err:
            best, best_err = f, err
    return best


class Sequencia:
    def __init__(self, paths, sample_fps=5.0):
        if isinstance(paths, (str, Path)):
            paths = [paths]
        self.paths = [str(p) for p in paths]
        if not self.paths:
            raise ValueError("nenhum vídeo em português")
        if len({str(Path(p).resolve()) for p in self.paths}) < len(self.paths):
            raise RuntimeError("O mesmo vídeo em português foi escolhido duas vezes.")
        self.infos = [probe(p) for p in self.paths]
        self.fps = self.infos[0]["fps"]
        self.sample_fps = sample_fps
        for k, inf in enumerate(self.infos[1:], 1):
            if abs(inf["fps"] - self.fps) > 0.005:
                raise RuntimeError(
                    f"Os vídeos em português têm velocidades de quadro diferentes ({self.fps:.3f} fps no 1º, "
                    f"{inf['fps']:.3f} fps no {label(k)}): não dá para usá-los em sequência.")
        self.frame0 = [0]                              # frame da linha virtual onde cada arquivo começa
        for k in range(1, len(self.paths)):
            end = self.frame0[-1] + math.ceil(self.infos[k - 1]["duration"] * self.fps)
            self.frame0.append(_aligned(end + math.ceil(VAZIO * self.fps), self.fps, sample_fps))
        self.starts = [f / self.fps for f in self.frame0]
        self.durs = [inf["duration"] for inf in self.infos]
        self.duration = self.starts[-1] + self.durs[-1]
        self.multi = len(self.paths) > 1
        self.parts = [dict(path=p, start=s, dur=d, name=Path(p).name)
                      for p, s, d in zip(self.paths, self.starts, self.durs)]
        self.voids = [(s + d, s2) for s, d, s2 in zip(self.starts, self.durs, self.starts[1:])]
        self.sample = None

    # ------------------------------------------------------------ tempos
    def locate(self, t):
        return locate(self.parts, t)

    def label(self, k):
        return label(k)

    def tc(self, t):
        return tc_pt(self.parts, t)

    def end(self, k):
        return self.starts[k] + self.durs[k]

    def real(self, b0, b1):
        """Segundos de [b0, b1] que são imagem de verdade (fora do vazio)."""
        return sum(max(0.0, min(b1, self.end(k)) - max(b0, s)) for k, s in enumerate(self.starts))

    def at(self, t):
        """(arquivo, tempo dentro dele) — None se t cai no vazio ou fora."""
        k, loc = self.locate(t)
        if loc < -0.5 / self.fps or loc > self.durs[k]:
            return None
        return self.paths[k], max(0.0, loc)

    # ------------------------------------------------------------ imagem
    def grab(self, t, n, box, margin, size):
        """Como novela_sync.grab, na linha virtual: n frames a partir do frame
        ceil(t·fps). O vazio (e o que passa do fim de um arquivo) vem preto —
        frame preto não bate com nada."""
        if not self.multi:
            return grab(self.paths[0], t, n, box, margin, size)
        W, H = size
        g = math.ceil(max(0.0, t) * self.fps - 1e-6)    # frame da linha virtual
        out, left = [], int(n)
        while left > 0:
            k = max(i for i, f in enumerate(self.frame0) if f <= g)
            loc = g - self.frame0[k]
            nxt = self.frame0[k + 1] if k + 1 < len(self.frame0) else None
            cnt = left if nxt is None else min(left, nxt - g)
            if loc / self.fps < self.durs[k]:
                # meio frame antes: entrega exatamente o frame `loc` do arquivo
                fr = grab(self.paths[k], (loc - 0.5) / self.fps, cnt, box, margin, size)
            else:
                fr = np.zeros((0, H, W, 3), np.uint8)
            if nxt is None:                              # fim do último arquivo: acabou
                out.append(fr)
                break
            if len(fr) < cnt:
                fr = np.concatenate([fr, np.zeros((cnt - len(fr), H, W, 3), np.uint8)])
            out.append(fr)
            g += cnt
            left -= cnt
        return np.concatenate(out) if out else np.zeros((0, H, W, 3), np.uint8)

    def thumbs(self, progress=None):
        """Miniaturas (sample_fps por segundo) da linha virtual inteira. Com um
        arquivo só é o próprio cache dele; com vários, cada arquivo entra na
        posição dele e o vazio fica preto. self.sample = amostra só de imagem
        de verdade (para achar as faixas pretas)."""
        if not self.multi:
            th = extract_thumbs(self.paths[0], self.sample_fps, self.infos[0], "B", False, progress)
            self.sample = th
            return th
        tot = sum(self.durs)
        parts, done = [], 0.0
        for k, (p, inf) in enumerate(zip(self.paths, self.infos)):
            def pr(x, done=done, d=inf["duration"]):
                if progress:
                    progress((done + x * d) / tot)
            parts.append(extract_thumbs(p, self.sample_fps, inf, f"B{k + 1}", False, pr))
            done += inf["duration"]
        T = [int(round(s * self.sample_fps)) for s in self.starts]
        n = T[-1] + len(parts[-1])
        out = np.zeros((n, THUMB_H, THUMB_W), np.uint8)
        for k, th in enumerate(parts):
            m = min(len(th), (T[k + 1] if k + 1 < len(T) else n) - T[k])
            out[T[k]:T[k] + m] = th[:m]
        step = max(1, sum(len(x) for x in parts) // 800)
        self.sample = np.concatenate([np.asarray(th[::step]) for th in parts])
        return out
