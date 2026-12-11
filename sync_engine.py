"""
sync_engine — compara um vídeo ORIGINAL (A) com a versão em PORTUGUÊS (B).

Varredura completa (nada de amostragem a cada N minutos):
  1. Lê os dois vídeos inteiros em miniaturas (5 por segundo; fica em cache).
  2. Enquadramento: área útil de cada vídeo (faixas de qualquer cor), hipóteses
     "mesma imagem / um é recorte do outro / pan & scan", escala exata por SIFT.
  3. Cada amostra (0,2 s) do original é procurada no português inteiro e os
     trechos que batem são rastreados de ponta a ponta (dense.py). Saltos de
     ~0,5 s para cima, cenas trocadas e pedaços reaproveitados aparecem todos.
  3b. Segunda passada: tudo o que ficou sem par é procurado QUADRO A QUADRO no
     português inteiro (vinheta em outra posição, montagens, resumos de
     capítulo, planos curtos fora de ordem, o mesmo plano em dois lugares).
     Cada pedaço achado é confirmado em resolução real (e, se for curto, por
     pontos-chave). Entre duas posições que encaixam igual, vale a continuidade.
  4. Cada fronteira é cravada no frame exato comparando frames reais.
  5. O que não bate vira "problema"; os trechos que batem vão para a timeline.
"""
from __future__ import annotations

import math
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, asdict

import cv2
import numpy as np

from pathlib import Path

import dense
import geometry as geo_mod
import sequencia
from geometry import Geometry
from novela_sync import probe, detect_bars, grab, estimate_speed, extract_thumbs, tc, convert_fps
from sequencia import Sequencia

SAMPLE_FPS = 5.0          # amostras/s nas buscas grossas
CLIP = 3.0                # trecho do original usado num checkpoint
TEST_CLIP = 1.2           # trecho usado na busca binária
MATCH = 0.82              # correlação mínima (assinatura) para "bate"
FINE_OK = 0.75            # correlação mínima (frame a frame) para "bate"


class Cancelled(Exception):
    pass


@dataclass
class Line:
    """Mapeamento de um trecho contínuo:  tB = v·tA + c"""
    v: float
    c: float

    def __call__(self, t: float) -> float:
        return self.v * t + self.c


@dataclass
class Problem:
    kind: str
    a_start: float
    a_end: float
    b_start: float
    b_end: float
    desc: str
    preview_ok: tuple = ()        # (tA, tB) de um ponto que ainda bate
    preview_bad: tuple = ()       # (tA, tB) de um ponto que já não bate


@dataclass
class Checkpoint:
    t_a: float
    t_b: float | None
    ok: bool
    score: float | None = None    # semelhança 0-1 medida frame a frame
    note: str = ""


@dataclass
class Report:
    a: str
    b: str
    dur_a: float
    dur_b: float
    speed: float = 1.0
    geometry: str = ""
    segments: list = field(default_factory=list)   # trechos que batem: a0,a1 (s do original), v, c
    zoom_spans: list = field(default_factory=list) # (início, fim) no original: mesma cena com zoom diferente
    info_a: dict = field(default_factory=dict)
    info_b: dict = field(default_factory=dict)
    problems: list[Problem] = field(default_factory=list)
    checkpoints: list[Checkpoint] = field(default_factory=list)
    elapsed: float = 0.0
    fps_conversions: list = field(default_factory=list)
    # vídeos em português, na ordem: path, start (onde começa na linha do tempo
    # VIRTUAL do português, ver sequencia.py), dur, name. Os tempos do português
    # (b_start, c, t_b...) são todos dessa linha virtual; com um vídeo só, ela é
    # o próprio vídeo.
    parts: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)

    def pt_parts(self):
        return self.parts or [dict(path=self.b, start=0.0, dur=self.dur_b, name=Path(self.b).name)]

    def tcb(self, t):
        """Tempo do português para mostrar (com vários vídeos, diz qual)."""
        return sequencia.tc_pt(self.pt_parts(), t)

    def locate_b(self, t):
        """(arquivo do português, tempo dentro dele) de um tempo da linha virtual."""
        ps = self.pt_parts()
        k, loc = sequencia.locate(ps, t)
        return ps[k]["path"], loc


class Engine:
    def __init__(self, a: str, b, interval_min: float = 5.0, on_progress=None,
                 on_checkpoint=None, on_problem=None, cancel: threading.Event | None = None):
        # b: um vídeo em português, ou uma lista deles (tocados em sequência)
        self.bs = [str(b)] if isinstance(b, (str, Path)) else [str(x) for x in b]
        self.a, self.b = a, self.bs[0]
        self.B: Sequencia | None = None
        self.interval = interval_min * 60
        self.on_progress = on_progress or (lambda f, msg: None)
        self.on_checkpoint = on_checkpoint or (lambda cp: None)
        self.on_problem = on_problem or (lambda p: None)
        self.cancel = cancel or threading.Event()
        self.pool = ThreadPoolExecutor(4)
        self._fine_cache: dict[tuple, tuple] = {}
        self._fine_cache_limit = 512
        self.normalize_pt_fps = False
        self.geo: Geometry | None = None
        self.cuts = []                     # (e, s, linha antiga, linha nova) de cada quebra

    # ------------------------------------------------------------------ io
    def _check_cancel(self):
        if self.cancel.is_set():
            raise Cancelled()

    def _fine_frames(self, side, t, n):
        """n frames reais a partir de t, recortados na região do lado, prontos p/ comparar."""
        g = self.geo
        key = (side, g.key(), round(g.ar, 6), round(float(t), 6), int(n))
        cached = self._fine_cache.get(key)
        if cached is not None:
            return cached
        if side == "A":
            frames = grab(self.a, t, n, g.boxA, 0.0, geo_mod.grab_size(g, "A"))
        else:
            frames = self.B.grab(t, n, g.boxB, 0.0, geo_mod.grab_size(g, "B"))
        result = geo_mod.fine_prepare(frames, g)
        if len(self._fine_cache) >= self._fine_cache_limit:
            self._fine_cache.pop(next(iter(self._fine_cache)))
        self._fine_cache[key] = result
        return result

    def _tb(self, t):
        """Tempo do português para as descrições (com vários vídeos, diz qual)."""
        return self.B.tc(t)

    # ------------------------------------------------------------ matching
    @staticmethod
    def _locate(FA, wA, FB, wB):
        """Desliza a sequência A sobre B (testando as posições de janela).
        Nota de cada frame = média dos melhores blocos (ignora logos/avisos).
        Retorna (posição, nota, 2ª nota fora da vizinhança)."""
        n, m = len(FA), len(FB)
        fwA = geo_mod.frame_weight(wA)
        if n == 0 or m < n or fwA.sum() < max(2, 0.5 * n):
            return None, -1.0, -1.0
        L = m - n + 1
        nb = FA.shape[2]
        best = np.full(L, -1.0, np.float32)        # nota robusta (ignora piores blocos)
        full = np.full(L, -1.0, np.float32)        # nota com todos os blocos (mais precisa no tempo)
        for a in range(FA.shape[1]):
            fa = FA[:, a].astype(np.float32)
            for b in range(FB.shape[1]):
                X = np.einsum("knd,mnd->nkm", fa, FB[:, b].astype(np.float32), optimize=True)
                D = np.empty((nb, n, L), np.float32)
                Wd = np.empty((nb, n, L), np.float32)
                for k in range(n):
                    D[:, k] = X[:, k, k:k + L]
                    Wd[:, k] = wA[k, a][:, None] * wB[k:k + L, b].T
                for keep, out in ((None, best), (1.0, full)):
                    sc, valid = geo_mod.trimmed(D, Wd, axis=0, keep=keep)
                    cnt = valid.sum(axis=0)
                    score = np.where(cnt >= 0.6 * n, np.where(valid, sc, 0).sum(axis=0) / np.maximum(cnt, 1), -1.0)
                    np.maximum(out, score, out=out)
        # posição: a melhor pela nota completa, entre as que empatam na nota robusta
        cand = best >= best.max() - 0.03
        o = int(np.where(cand, full, -9).argmax())
        rest = best.copy()
        rest[max(0, o - 15):o + 16] = -1           # mesma cena logo ao lado não é ambiguidade
        return o, float(best[o]), float(rest.max()) if L > 31 else -1.0

    # -------------------------------------------------------- precisão fina
    def _precise(self, tA, tb_guess, n_seq=16, win=1.0):
        """Offset sub-frame: alinha uma SEQUÊNCIA de n_seq frames de A contra B
        (todos juntos). Retorna (tB exato para tA, semelhança, nitidez do pico).
        Nitidez baixa = plano parado (qualquer posição próxima serve)."""
        fa_, fb_ = self.infoA["fps"], self.infoB["fps"]
        tA0 = math.ceil(tA * fa_ - 1e-6) / fa_
        b_from = max(0.0, tb_guess - win)
        nb = int(math.ceil((2 * win + self.v * n_seq / fa_) * fb_)) + 1
        ja = self.pool.submit(self._fine_frames, "A", tA0, n_seq)
        jb = self.pool.submit(self._fine_frames, "B", b_from, nb)
        PA, PB = ja.result(), jb.result()
        nA, nB = len(PA[0]), len(PB[0])
        if nA < 3 or nB < 3:
            return tb_guess, None, 0.0
        tAs = tA0 + np.arange(nA) / fa_
        tBs = math.ceil(b_from * fb_ - 1e-6) / fb_ + np.arange(nB) / fb_
        Y = geo_mod.fine_sim(PA, PB)
        rel = np.rint(self.v * (tAs - tAs[0]) * fb_).astype(int)
        J = nB - rel[-1]
        if J < 3:
            return tb_guess, None, 0.0
        rows = np.arange(nA)
        S = np.array([Y[rows, j + rel].mean() for j in range(J)])
        j = int(S.argmax())
        frac = 0.0
        # fração de frame (parábola no pico) só com fps diferentes: com o mesmo fps
        # os frames se correspondem 1 a 1 e a parábola, torta perto de um corte de
        # cena, só desloca a medida (chegava a 1 frame de erro na ponta do trecho)
        if 0 < j < J - 1 and abs(fa_ - fb_) >= 0.01:
            den = S[j - 1] - 2 * S[j] + S[j + 1]
            if den < 0:
                frac = float(np.clip(0.5 * (S[j - 1] - S[j + 1]) / den, -0.5, 0.5))
        sim = round(float(S[j]), 3)
        sharp = float(S[j] - np.median(S))
        if sim < FINE_OK - 0.1:
            return tb_guess, sim, 0.0
        off = tBs[j] + frac / fb_ - self.v * tAs[0]
        return self.v * tA + off, sim, sharp

    def _sequence_supported(self, seg):
        """Uma cena curta só é aceita se uma sequência confirmar o mesmo offset."""
        duration = seg["te"] - seg["ts"]
        fractions = (0.25, 0.75) if duration < 2.0 else (0.2, 0.5, 0.8)
        offsets = []
        for fraction in fractions:
            t = seg["ts"] + fraction * duration
            expected = (seg["line_s"](t) * (1 - fraction) + seg["line_e"](t) * fraction)
            actual, score, _sharp = self._precise(t, expected, n_seq=16, win=0.6)
            if score is None or score < FINE_OK - 0.1 or abs(actual - expected) > 0.25:
                continue
            offsets.append(actual - expected)
        return len(offsets) >= 2 and float(np.ptp(offsets)) <= 0.15

    def _segment_supported(self, seg):
        if seg.get("frag"):
            # Fragments already passed frame-by-frame matching and high-res _frag_ok.
            return True
        return seg["te"] - seg["ts"] >= 30 or self._sequence_supported(seg)

    def _retry_rejected_fragments(self, rejected, FA, wA, FB, wB, v, n_samples, prepare):
        ranges = sorted((max(0, sg["start"]), min(n_samples, sg["end"] + 1)) for sg in rejected)
        merged = []
        for lo, hi in ranges:
            if lo >= hi:
                continue
            if merged and lo <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
            else:
                merged.append((lo, hi))
        if not merged:
            return []

        def progress(_x):
            self._check_cancel()
            self.on_progress(0.84, "Procurando os trechos rejeitados em todo o português…")

        def validate(fragments):
            with ThreadPoolExecutor(3) as ex:
                valid = list(ex.map(lambda f: self._frag_ok(f, v), fragments))
            fragments = [f for f, ok in zip(fragments, valid) if ok]
            with ThreadPoolExecutor(3) as ex:
                list(ex.map(prepare, fragments))
            return [f for f in fragments if self._segment_supported(f)]

        recovered = validate(dense.find_fragments(FA, wA, FB, wB, merged, v, progress=progress))
        covered = np.zeros(n_samples, bool)
        for frag in recovered:
            covered[frag["start"]:frag["end"] + 1] = True
        missed = []
        for lo, hi in merged:
            i = lo
            while i < hi:
                if covered[i]:
                    i += 1
                    continue
                j = i + 1
                while j < hi and not covered[j]:
                    j += 1
                if j - i >= 2:
                    missed.append((i, j))
                i = j
        if missed:
            self.on_progress(0.84, "Ampliando a busca dos trechos ainda não encontrados…")
            relaxed = dense.find_fragments(
                FA, wA, FB, wB, missed, v, thr=0.80, topk=8, min_len=2, progress=progress)
            recovered.extend(validate(relaxed))
        return recovered

    def _edge(self, lo, hi, line: Line, kind: str):
        """Frame exato da borda. kind='last': último frame de A que bate com a
        linha; kind='first': primeiro. Procura em [lo-0.3, hi+1.5]."""
        fa_, fb_ = self.infoA["fps"], self.infoB["fps"]
        t0 = max(0.0, lo - 0.3)
        t1 = min(self.dur_a, hi + TEST_CLIP + 0.3)
        nA = int((t1 - t0) * fa_) + 1
        b_from = max(0.0, line(t0) - 0.1)
        nB = int((line(t1) - line(t0) + 0.3) * fb_) + 2
        ja = self.pool.submit(self._fine_frames, "A", t0, nA)
        jb = self.pool.submit(self._fine_frames, "B", b_from, nB)
        PA, PB = ja.result(), jb.result()
        if len(PA[0]) == 0 or len(PB[0]) == 0:
            return lo if kind == "last" else hi
        tAs = math.ceil(t0 * fa_ - 1e-6) / fa_ + np.arange(len(PA[0])) / fa_
        tBs = math.ceil(b_from * fb_ - 1e-6) / fb_ + np.arange(len(PB[0])) / fb_
        Y = geo_mod.fine_sim(PA, PB)
        ok = np.zeros(len(PA[0]), bool)
        for k, t in enumerate(tAs):
            m = int(np.abs(tBs - line(t)).argmin())
            if abs(tBs[m] - line(t)) <= 0.75 / fb_:
                ok[k] = Y[k, m] >= FINE_OK
        pairs = ok[:-1] & ok[1:]
        if not pairs.any():
            return lo if kind == "last" else hi
        if kind == "first":
            return float(tAs[int(np.argmax(pairs))])
        return float(tAs[len(pairs) - int(np.argmax(pairs[::-1]))] + 1 / fa_)

    # ------------------------------------------------------------- análise
    def _group_montages(self):
        """Vários "Fora de ordem" seguidos (pedaços curtos entre eles) viram UMA
        linha: "Montagem", com a lista de onde vem cada pedaço no português."""
        probs = self.report.problems
        out, k = [], 0
        while k < len(probs):
            p = probs[k]
            def jump(q):                                    # pulo "seco" (sem pedaço grande faltando)
                return q.kind == "Fora de ordem" and q.a_end - q.a_start <= 2.0
            if not jump(p):
                out.append(p)
                k += 1
                continue
            j = k
            while j + 1 < len(probs) and jump(probs[j + 1]) and probs[j + 1].a_start - probs[j].a_end <= 30:
                j += 1
            if j - k + 1 < 3:
                out.extend(probs[k:j + 1])
                k = j + 1
                continue
            a0, a1 = probs[k].a_start, probs[j].a_end
            pieces = [sg for sg in self.report.segments if sg["a1"] > a0 - 0.01 and sg["a0"] < a1 + 30
                      and sg["a0"] >= a0 - 30]
            pieces = [sg for sg in pieces if sg["a0"] <= a1 + 0.01]
            lst = "; ".join(f"{tc(sg['a0'])[3:]}–{tc(sg['a1'])[3:]} = português {self._tb(sg['v'] * sg['a0'] + sg['c'])}"
                            for sg in pieces[:14]) + (" …" if len(pieces) > 14 else "")
            a_end = max([a1] + [sg["a1"] for sg in pieces])
            desc = (f"De {tc(a0)} a {tc(a_end)} o original é uma montagem de {len(pieces)} pedaços que estão em "
                    f"outros pontos do português (em outra ordem): {lst}")
            np_ = Problem("Montagem / fora de ordem", round(a0, 3), round(a_end, 3), probs[k].b_start, probs[j].b_end, desc,
                          preview_ok=probs[k].preview_ok, preview_bad=probs[k].preview_bad)
            out.append(np_)
            k = j + 1
        self.report.problems = out

    def _b_free(self, b0, b1):
        """Segundos de [b0, b1] do português que não aparecem em nenhum trecho
        (o vazio entre dois vídeos do português não conta: não é imagem)."""
        if b1 <= b0:
            return 0.0
        iv = sorted((max(b0, c0), min(b1, c1)) for c0, c1 in getattr(self, "_bcov", []) + self.B.voids
                    if min(b1, c1) > max(b0, c0))
        used, cur = 0.0, b0
        for x0, x1 in iv:
            x0 = max(x0, cur)
            if x1 > x0:
                used += x1 - x0
                cur = x1
        return max(0.0, (b1 - b0) - used)

    def _report_gap(self, e, s, old: Line, new: Line | None, zone=None):
        """Registra o trecho entre o fim de 'old' (e, em A) e o começo de 'new' (s)."""
        if new is not None and s < e:                      # bordas cruzadas: salto seco no meio
            e = s = (e + s) / 2
        self.cuts.append((e, s if new is not None else self.dur_a, old, new))
        bE = old(e)
        if new is not None and self.B.multi:
            kE, kS = self.B.locate(bE)[0], self.B.locate(new(s))[0]
            if kS == kE + 1:                               # passa para o vídeo seguinte do português
                self._report_switch(e, s, bE, new(s), old, new, kE, kS)
                return
        if new is None:                                    # original termina sem par
            s, bS = self.dur_a, self.dur_b
            gA = s - e
        else:
            gA, bS = s - e, new(s)
        gB = bS - bE
        if new is not None and max(abs(gA), abs(gB)) < 0.5 and abs(gB - gA) < 0.5:
            # só um pequeno ajuste de sincronia (frames repetidos/perdidos na cópia),
            # a imagem continua batendo: registra, mas não é "ponto que não bate"
            cp = Checkpoint(round(e, 3), round(bE, 3), True, None,
                            f"pequeno ajuste de sincronia ({gB - gA:+.2f} s)")
            self.report.checkpoints.append(cp)
            self.on_checkpoint(cp)
            return
        if new is not None and abs(gA) <= 0.6 and abs(gB) <= 2.0 and 0.5 <= abs(gB - gA) < 2.0:
            gB = gB - gA                                    # mudança líquida de posição
            # salto pequeno de sincronia: frames perdidos ou repetidos na cópia
            kind = "Pequeno salto de sincronia"
            como = (f" aos poucos, entre {tc(zone[0])} e {tc(zone[1])}" if zone else "")
            if gB < 0:
                desc = f"O português perde {-gB:.1f} s de imagem{como} (frames descartados na cópia): daqui em diante ele fica {-gB:.1f} s adiantado"
            else:
                desc = f"O português ganha {gB:.1f} s de imagem{como} (frames repetidos ou pausa na cópia): daqui em diante ele fica {gB:.1f} s atrasado"
            a_lo, a_hi = (zone if zone else (e, s))
            p = Problem(kind, round(a_lo, 3), round(a_hi, 3), round(old(a_lo), 3), round(new(a_hi), 3), desc,
                        preview_ok=(round(max(0, a_lo - 1.0), 3), round(old(max(0, a_lo - 1.0)), 3)),
                        preview_bad=(round(min(self.dur_a, a_hi + 1.0), 3), round(old(min(self.dur_a, a_hi + 1.0)), 3)))
            self.report.problems.append(p)
            self.on_problem(p)
            return
        far = abs(gB) > max(300.0, 3 * max(gA, 0.0) + 60)    # o português "pula" para longe
        if new is None:
            own = self._b_free(bE, self.dur_b)
            kind = "Final diferente" if own > 0.5 else "Final cortado no português"
            desc = (f"O final do original ({tc(e)} → {tc(s)}) não existe no português"
                    + (f"; o português tem {own:.1f} s próprios no fim" if own > 0.5 else ""))
        elif gA <= 0.25:                                    # o original segue direto
            free = self._b_free(bE, bS) if gB > 0 else 0.0
            if gB > 0.25 and not far and free >= 0.5:
                kind, desc = "Trecho extra no português", f"O português tem {free:.1f} s a mais que não existem no original"
                if gB - free > 1.0:
                    desc = (f"O português tem {gB:.1f} s a mais aqui: {gB - free:.1f} s deles aparecem em outro ponto "
                            f"do original (fora de ordem) e {free:.1f} s não existem no original")
            elif -30 <= gB < -0.25:
                kind = "Repetição / ordem diferente"
                desc = f"Depois deste ponto o português volta {-gB:.1f} s (conteúdo repetido ou fora de ordem)"
            else:
                kind = "Fora de ordem"
                desc = (f"Daqui o original continua em outro ponto do português: de {self._tb(bE)} pula para "
                        f"{self._tb(bS)} (montagem, resumo ou cenas em outra ordem)")
        else:                                               # há um pedaço do original sem par
            if abs(gB) <= 0.25 or (0 < gB < 1.5 and gB < 0.1 * gA):
                kind, desc = "Cena cortada no português", f"{gA:.1f} s do original não existem no português"
            elif gB > 0.25 and abs(gA - gB) <= max(1.0, 0.25 * max(gA, gB)):
                kind = "Imagem diferente"
                desc = f"{gA:.1f} s do original foram trocados por {gB:.1f} s diferentes no português"
            elif gB > 0.25 and not far:
                kind = "Cena cortada no português"
                desc = (f"{gA:.1f} s do original não existem no português "
                        f"(nesse meio, o português tem {gB:.1f} s próprios)")
            else:
                kind = "Fora de ordem"
                desc = (f"{gA:.1f} s do original não existem no português; depois o original continua em outro "
                        f"ponto do português (de {self._tb(bE)} pula para {self._tb(bS)})")
        if new is not None:
            kE = self.B.locate(bE)[0]
            if self.B.end(kE) - bE <= 1.5:                 # o vídeo do português acabou bem aqui
                desc += (". O vídeo em português acaba aqui" if not self.B.multi else
                         f". O {self.B.label(kE)} em português acaba aqui"
                         + (" (e é o último)" if kE == len(self.B.paths) - 1 else ""))
        p = Problem(kind, round(e, 3), round(s, 3), round(bE, 3), round(bS, 3), desc,
                    preview_ok=(round(max(0, e - 0.5), 3), round(old(max(0, e - 0.5)), 3)),
                    preview_bad=(round(min(self.dur_a, e + 0.5), 3), round(old(min(self.dur_a, e + 0.5)), 3)))
        self.report.problems.append(p)
        self.on_problem(p)

    def _report_switch(self, e, s, bE, bS, old: Line, new: Line, kE, kS):
        """O original passa de um vídeo do português (kE) para o seguinte (kS).
        Sempre vira um aviso (marcador lavanda); se no meio sobra português
        (créditos/chamada no fim de um, abertura/resumo no começo do outro) ou
        falta original, vira também um ponto que não bate."""
        B = self.B
        gA = s - e
        start_S = B.starts[kS]
        tail = self._b_free(bE, B.end(kE))                 # sobra no fim do vídeo kE
        head = self._b_free(start_S, bS)                   # sobra no começo do vídeo kS
        nE, nS = B.label(kE), B.label(kS)
        cp = Checkpoint(round(s, 3), round(bS, 3), True, None,
                        f"aqui o original passa para o {nS} em português ({Path(B.paths[kS]).name}), "
                        f"que entra em {tc(bS - start_S)}")
        self.report.checkpoints.append(cp)
        self.on_checkpoint(cp)
        extra = tail + head
        if gA <= 0.25 and extra < 0.5:                     # emenda limpa: nada falta, nada sobra
            return
        sobra = []
        if tail >= 0.5:
            sobra.append(f"o {nE} tem {tail:.1f} s no fim que não estão no original (créditos, chamada do próximo "
                         f"capítulo…)")
        if head >= 0.5:
            sobra.append(f"o {nS} começa com {head:.1f} s que não estão no original (abertura, resumo…)")
        onde = f"na passagem do {nE} para o {nS} em português"
        if gA <= 0.25:
            kind, desc = "Trecho extra no português", onde[0].upper() + onde[1:] + ": " + " e ".join(sobra)
        elif extra < 0.5:
            kind, desc = "Cena cortada no português", f"{gA:.1f} s do original não existem no português ({onde})"
        elif abs(gA - extra) <= max(1.0, 0.25 * max(gA, extra)):
            kind = "Imagem diferente"
            desc = (f"{gA:.1f} s do original foram trocados por {extra:.1f} s diferentes no português "
                    f"({onde}: " + " e ".join(sobra) + ")")
        else:
            kind = "Cena cortada no português"
            desc = f"{gA:.1f} s do original não existem no português ({onde}; " + " e ".join(sobra) + ")"
        t_ok = max(0.0, e - 0.5)
        t_bad = min(self.dur_a, e + 0.5)
        b_bad = old(t_bad) if tail >= 0.5 else (start_S + min(0.5, head / 2) if head >= 0.5 else old(t_bad))
        p = Problem(kind, round(e, 3), round(s, 3), round(bE, 3), round(bS, 3), desc,
                    preview_ok=(round(t_ok, 3), round(old(t_ok), 3)), preview_bad=(round(t_bad, 3), round(b_bad, 3)))
        self.report.problems.append(p)
        self.on_problem(p)

    def _two_way(self, t_from, n, o0, o1, fps=None, tol=1.0):
        """Para n frames do original a partir de t_from: semelhança com o
        português na posição antiga (t+o0) e na nova (t+o1). Retorna (tempos, so, sn).
        tol = até quantos frames do português em volta da posição prevista valem
        (1 = o previsto e os vizinhos; 0,5 = só o frame exato, quando as duas
        posições foram medidas com precisão — senão, num corte no meio de uma
        cena, o vizinho quase igual deixa 1 frame de ambiguidade)."""
        fa_, fb_ = (fps or self.infoA["fps"]), self.infoB["fps"]
        g = self.geo
        ja = self.pool.submit(grab, self.a, t_from, n, g.boxA, 0.0, geo_mod.grab_size(g, "A"), fps)
        jobs = []
        for o in (o0, o1):
            b_from = max(0.0, t_from + o - 0.1)
            nB = int((n / fa_ + 0.3) * fb_) + 2
            jobs.append((b_from, self.pool.submit(self.B.grab, b_from, nB, g.boxB, 0.0, geo_mod.grab_size(g, "B"))))
        PA, wA = geo_mod.fine_prepare(ja.result(), g)
        nA = len(PA)
        tA = (t_from if fps else math.ceil(t_from * fa_ - 1e-6) / fa_) + np.arange(nA) / fa_
        out = []
        for o, (b_from, jb) in zip((o0, o1), jobs):
            PB, wB = geo_mod.fine_prepare(jb.result(), g)
            sc = np.full(nA, -1.0)
            if nA and len(PB):
                tB = math.ceil(b_from * fb_ - 1e-6) / fb_ + np.arange(len(PB)) / fb_
                for k in range(nA):                        # só os frames vizinhos da posição prevista
                    near = np.flatnonzero(np.abs(tB - (tA[k] + o)) <= tol / fb_ + 1e-9)
                    if len(near):
                        sc[k] = geo_mod.fine_sim((PA[k:k + 1], wA[k:k + 1]), (PB[near], wB[near])).max()
            out.append(sc)
        return tA, out[0], out[1]

    @staticmethod
    def _split(tA, so, sn, dt):
        """Ponto de troca mais provável: posição antiga à esquerda, nova à direita.
        Retorna (e, s, lo, hi): corte (e == s) ou pedaço sem par (e < s), e o
        intervalo [lo, hi] entre a última evidência clara de cada lado."""
        dd = np.clip(so - sn, -0.5, 0.5)
        dd[np.abs(dd) < 0.05] = 0.0                        # plano parado: não é evidência
        cs = np.r_[0, np.cumsum(dd)]
        gain = 2 * cs - cs[-1]
        best = np.flatnonzero(gain >= gain.max() - 0.05)
        kk = int(best[len(best) // 2])                     # empate: meio do intervalo
        end = float(tA[-1] + dt)
        at = lambda i: float(tA[i]) if i < len(tA) else end
        lo = at(int(best[0]))
        hi = at(int(best[-1]))
        none = (so < FINE_OK - 0.1) & (sn < FINE_OK - 0.1)
        a = b = min(kk, len(tA) - 1)
        if none[a] or (a > 0 and none[a - 1]):
            while a > 0 and none[a - 1]:
                a -= 1
            while b < len(tA) and none[b]:
                b += 1
            if (b - a) * dt >= 0.25:
                return at(a), at(b), lo, hi
        return at(kk), at(kk), lo, hi

    def _locate_step(self, t0, o0, t1, o1, exact=False):
        """Entre t0 (português em t+o0) e t1 (em t+o1): onde exatamente muda?
        exact=True: as duas posições foram medidas com precisão de frame, e o
        corte final compara cada frame só com o frame exato do português.
        1) varre a janela toda a 10 quadros/s comparando com as duas posições —
           num plano parado as duas encaixam (nada se conclui); logo depois de
           um corte de cena só uma encaixa;
        2) entre a última evidência da posição antiga e a primeira da nova,
           repete em resolução total para cravar o frame.
        Retorna (e, s): fim da posição antiga e começo da nova (e == s num salto
        seco; e < s se há um pedaço que não existe em nenhuma das duas).
        O 3º valor é o intervalo (início, fim) quando a mudança é GRADUAL."""
        tA, so, sn = self._two_way(float(t0), int((t1 - t0) * 10) + 1, o0, o1, 10.0)
        if len(tA) < 3:
            return float((t0 + t1) / 2), float((t0 + t1) / 2), None
        e, s_, lo, hi = self._split(tA, so, sn, 0.1)
        # deslize gradual: evidência da posição NOVA antes de evidência da ANTIGA
        # (a posição real está no meio do caminho por alguns segundos)
        d = so - sn
        news, olds = np.flatnonzero(d < -0.2), np.flatnonzero(d > 0.2)
        zone = None
        if len(news) and len(olds) and news[0] < olds[-1] and abs(o1 - o0) < 2.0:
            zone = (float(tA[news[0]]), float(tA[olds[-1]]))
            mid = (zone[0] + zone[1]) / 2
            return mid, mid, zone
        if s_ - e > 0.3:                                    # pedaço sem par: crava as duas pontas
            lo, hi = e - 0.3, s_ + 0.3
        lo, hi = max(t0, lo - 0.15), min(t1, hi + 0.15)
        if hi - lo > 6:                                     # sem evidência por muito tempo: fica o meio
            return e, s_, None
        tF, soF, snF = self._two_way(float(lo), int((hi - lo) * self.infoA["fps"]) + 2, o0, o1,
                                     tol=0.5 if exact else 1.0)
        if len(tF) < 3:
            return e, s_, None
        e2, s2, _, _ = self._split(tF, soF, snF, 1 / self.infoA["fps"])
        return e2, s2, None

    def _cut_near(self, t, lo, hi, span=6.0):
        """Instante perto de t (±span s, dentro de [lo, hi]) em que a imagem mais
        muda — só ali a sincronia pode ser medida sem ambiguidade."""
        m = getattr(self, "_motion", None)
        if m is None:
            return t
        i0 = max(0, int(max(lo, t - span) * SAMPLE_FPS))
        i1 = min(len(m), int(min(hi, t + span) * SAMPLE_FPS))
        if i1 - i0 < 2:
            return None
        k = i0 + int(m[i0:i1].argmax())
        return (k + 1) / SAMPLE_FPS - 0.27 if m[k] >= 6 else None

    def measure_map(self, step=10.0, on_progress=None):
        """Mede a sincronia ponto a ponto (a cada `step` s) dentro de cada trecho
        que bate. Guarda em segments[i]["map"] = [(tA, tB - tA), ...]."""
        on_progress = on_progress or (lambda f, m: None)
        self.pool = ThreadPoolExecutor(4)
        segs = self.report.segments
        jobs = []
        for si, sg in enumerate(segs):
            a0, a1 = sg["a0"], sg["a1"]
            if a1 - a0 < 2.5:
                jobs.append((si, (a0 + a1) / 2 - 0.3))
                continue
            n = max(2, int((a1 - a0) / step) + 1)
            for t in np.linspace(a0 + 0.6, a1 - 1.2, n):
                t = self._cut_near(float(t), a0 + 0.4, a1 - 1.0)   # mede onde há corte de cena
                if t is not None:
                    jobs.append((si, t))

        def one(job):
            si, t = job
            sg = segs[si]
            tb, sim, sharp = self._precise(t, sg["v"] * t + sg["c"], win=1.5)
            return si, t, tb, sim, sharp
        res = []
        with ThreadPoolExecutor(3) as ex:
            for k, r in enumerate(ex.map(one, jobs), 1):
                self._check_cancel()
                res.append(r)
                on_progress(k / len(jobs), f"Medindo a sincronia ponto a ponto… {k}/{len(jobs)}")
        new_segs = []
        for si, sg in enumerate(segs):
            pts = sorted((t, tb - t) for sj, t, tb, sim, sharp in res
                         if sj == si and sim is not None and sim >= FINE_OK and sharp >= 0.03)
            if len(pts) >= 3:                        # tira pontos fora da curva (mediana local)
                o = np.array([p[1] for p in pts])
                med = np.array([np.median(o[max(0, i - 2):i + 3]) for i in range(len(o))])
                pts = [p for p, ok in zip(pts, np.abs(o - med) <= 0.1) if ok]
            if len(pts) >= 2 and sg["a1"] - sg["a0"] < 10 and np.ptp([p[1] for p in pts]) > 0.3:
                pts = [(pts[0][0], float(np.median([p[1] for p in pts])))]   # trecho curto incoerente
            # saltos entre pontos vizinhos = pequenas inserções/cortes dentro do trecho
            cur = dict(sg, map=[])
            for (t0, o0), (t1, o1) in zip([(None, None)] + pts[:-1], pts):
                # (com velocidades diferentes o offset muda o tempo todo: não é salto)
                if t0 is not None and abs(sg["v"] - 1) < 0.002 and abs(o1 - o0) > 0.2:
                    self._check_cancel()
                    on_progress(None, f"Pequeno salto de sincronia perto de {tc(t1)} — localizando…")
                    e, s_, zone = self._locate_step(t0, o0, t1, o1, exact=True)   # (pontos medidos frame a frame)
                    old_l, new_l = Line(1.0, o0), Line(1.0, o1)
                    self._report_gap(e, s_, old_l, new_l, zone)
                    cut_e, cut_s = (e, s_) if s_ >= e else ((e + s_) / 2,) * 2
                    cur["map"].append((cut_e - 0.05, old_l(cut_e) - cut_e))
                    cur["a1"] = cut_e
                    new_segs.append(cur)
                    cur = dict(sg, a0=cut_s, map=[(cut_s + 0.05, new_l(cut_s) - cut_s)])
                cur["map"].append((t1, o1))
            new_segs.append(cur)
        self.pool.shutdown(wait=False)
        for sg in new_segs:
            sg["map"] = [(round(t, 4), round(off, 4)) for t, off in sg["map"]]
        self.report.segments = [sg for sg in new_segs if sg["a1"] - sg["a0"] > 0.05]
        self.report.problems.sort(key=lambda p: p.a_start)
        return self.report.segments

    def conform(self, on_progress=None):
        """Sincronia QUADRO A QUADRO (conform.py), depois de measure_map: cada
        trecho vira pedaços com a sincronia exata (segments[i]["pieces"])."""
        import conform as cf
        import timeline_export as te
        speed = te.global_speed(self.report.segments, getattr(self.report, "speed", 1.0))
        return cf.conform(self, self.report.segments, speed, on_progress or (lambda f, m: None), self._check_cancel)

    # ------------------------------------------------------ enquadramento
    def _gray(self, path, t, w, h):
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{max(0, t):.3f}",
               "-i", path, "-frames:v", "1", "-an", "-vf", f"scale={w}:{h}:flags=area,format=gray",
               "-f", "rawvideo", "pipe:1"]
        d = subprocess.run(cmd, capture_output=True).stdout
        return np.frombuffer(d, np.uint8).reshape(h, w) if len(d) == w * h else None

    def _gray_b(self, t, w, h):
        """Como _gray, num tempo da linha virtual do português (None no vazio)."""
        at = self.B.at(t)
        return self._gray(at[0], at[1], w, h) if at else None

    def _refine_geometry(self, pairs, allow_lock=False) -> bool:
        """Mede escala/deslocamento exatos entre as versões com SIFT."""
        wa = 960
        ha = round(wa * self.infoA["h"] / (self.infoA["w"] * self.infoA.get("sar", 1.0)))
        wb = min(960, self.infoB["w"])
        hb = round(wb * self.infoB["h"] / (self.infoB["w"] * self.infoB.get("sar", 1.0)))
        sift, bf = cv2.SIFT_create(1500), cv2.BFMatcher()

        def mask(box, w, h):
            m = np.zeros((h, w), np.uint8)
            m[int(box[1] * h):int(box[3] * h), int(box[0] * w):int(box[2] * w)] = 255
            return m
        mA, mB = mask(self.contentA, wa, ha), mask(self.contentB, wb, hb)

        def one(pair):
            tA, tB = pair
            fa, fb = self._gray(self.a, tA, wa, ha), self._gray_b(tB, wb, hb)
            if fa is None or fb is None:
                return None
            ka, da = sift.detectAndCompute(fa, mA)
            kb, db = sift.detectAndCompute(fb, mB)
            if da is None or db is None or len(ka) < 10 or len(kb) < 10:
                return None
            good = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < 0.75 * n.distance]
            if len(good) < 10:
                return None
            pa = np.float32([ka[m.queryIdx].pt for m in good])
            pb = np.float32([kb[m.trainIdx].pt for m in good])
            M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=2.0)
            if M is None or inl.sum() < 12 or abs(np.degrees(np.arctan2(M[1, 0], M[0, 0]))) > 2:
                return None
            sc = float(np.hypot(M[0, 0], M[1, 0]))
            if not 0.2 < sc < 5:
                return None
            return sc, float(M[0, 2]), float(M[1, 2])
        est = [e for e in self.pool.map(one, pairs) if e is not None]
        if est:                                    # descarta estimativas fora da curva
            med = np.median([e[0] for e in est])
            est = [e for e in est if abs(e[0] / med - 1) < 0.05]
        new = geo_mod.refine(self.geo, est, self.contentA, self.contentB, wa, ha, wb, hb, allow_lock)
        if new is None:
            return False
        self.geo = new
        return True

    def _frag_offset(self, ts, te, line: Line):
        """Posição exata (c de tB = v·tA + c) de um trecho curto: alguns frames
        do meio do trecho são comparados com todos os frames do português em
        ±0,35 s da posição estimada; vale a mediana dos melhores encaixes."""
        fa_, fb_ = self.infoA["fps"], self.infoB["fps"]
        inner0, inner1 = ts + 0.1, te - 0.1
        if inner1 - inner0 < 2 / fa_:
            inner0, inner1 = ts, te
        n = int(min(12, max(3, (inner1 - inner0) * fa_)))
        tA = np.linspace(inner0, max(inner0, inner1 - 1 / fa_), n)
        offs, sims = [], []
        for t in tA:
            PA = self._fine_frames("A", float(t), 1)
            if not len(PA[0]) or geo_mod.frame_weight(PA[1])[0] == 0:
                continue
            b0 = max(0.0, line(t) - 0.35)
            PB = self._fine_frames("B", b0, int(0.7 * fb_) + 2)
            if not len(PB[0]):
                continue
            y = geo_mod.fine_sim(PA, PB)[0]
            m = int(y.argmax())
            if y[m] < 0.8 or (y.max() - np.median(y)) < 0.02:      # sem pico: plano parado
                continue
            tA0 = math.ceil(t * fa_ - 1e-6) / fa_
            tb = math.ceil(b0 * fb_ - 1e-6) / fb_ + m / fb_
            offs.append(tb - self.v * tA0)
            sims.append(float(y[m]))
        if len(offs) < 2:
            return None
        return float(np.median(offs))

    def _frag_ok(self, f, v, fps=SAMPLE_FPS) -> bool:
        """Confere um fragmento da 2ª passada com frames reais (alta resolução)."""
        ts, te = f["start"] / fps, (f["end"] + 1) / fps
        sims = []
        for t in np.linspace(ts + 0.15, te - 0.15, 3 if te - ts > 1.2 else 2):
            PA = self._fine_frames("A", float(t), 1)
            if not len(PA[0]) or geo_mod.frame_weight(PA[1])[0] == 0:
                continue
            tb = v * t + f["o_start"] / fps
            PB = self._fine_frames("B", max(0.0, tb - 0.2), int(0.4 * self.infoB["fps"]) + 2)
            if len(PB[0]):
                sims.append(float(geo_mod.fine_sim(PA, PB).max()))
        if not (sims and float(np.median(sims)) >= 0.82 and max(sims) >= 0.85):
            return False
        if te - ts >= 4.0:
            return True
        # trecho curto: exige também pontos-chave casados (imagem escura ou lisa
        # engana a comparação por blocos; pontos-chave não)
        best = 0
        for t in (ts + (te - ts) / 3, ts + 2 * (te - ts) / 3):
            best = max(best, self._kp_inliers(t, v * t + f["o_start"] / fps))
            if best >= 25:
                return True
        return False

    def _drop_double_claims(self, segs, v, fps=SAMPLE_FPS):
        """Dois trechos do original apontando para os MESMOS frames do português.
        Acontece num plano quase parado: o começo do plano no português "casa"
        também com o pedaço anterior do mesmo plano no original (que o português
        cortou). O trecho curto (<= 10 s) que casa claramente PIOR nos frames em
        comum é descartado — aquele pedaço do original fica sem par, que é o que
        de fato acontece. Filmagem repetida de verdade casa igualmente bem nos
        dois lugares e fica."""
        def span(s):
            ts, te = s["start"] / fps, (s["end"] + 1) / fps
            return ts, te, v * ts + s["o_start"] / fps, v * te + s["o_end"] / fps

        def ta(sp_, tb):                                   # tempo do original que o trecho põe em tb
            ts, te, b0, b1 = sp_
            return ts + (tb - b0) / max(1e-6, b1 - b0) * (te - ts)
        spans = [span(s) for s in segs]
        drop = set()
        for i, x in enumerate(segs):
            sx_ = spans[i]
            if sx_[1] - sx_[0] > 10 or sx_[3] - sx_[2] <= 0:
                continue
            for j, y in enumerate(segs):
                if j == i or j in drop:
                    continue
                sy_ = spans[j]
                ov0, ov1 = max(sx_[2], sy_[2]), min(sx_[3], sy_[3])
                if ov1 - ov0 < 0.5 * (sx_[3] - sx_[2]):
                    continue
                simx, simy = [], []
                for tb in np.linspace(ov0 + 0.1, ov1 - 0.1, 4):
                    PB = self._fine_frames("B", max(0.0, float(tb) - 0.1), int(0.2 * self.infoB["fps"]) + 2)
                    PX = self._fine_frames("A", float(ta(sx_, tb)), 1)
                    PY = self._fine_frames("A", float(ta(sy_, tb)), 1)
                    if not (len(PB[0]) and len(PX[0]) and len(PY[0])) or \
                            geo_mod.frame_weight(PX[1])[0] == 0 or geo_mod.frame_weight(PY[1])[0] == 0:
                        continue
                    simx.append(float(geo_mod.fine_sim(PX, PB).max()))
                    simy.append(float(geo_mod.fine_sim(PY, PB).max()))
                if len(simx) >= 2 and np.median(simy) >= 0.85 and np.median(simy) - np.median(simx) >= 0.03:
                    drop.add(i)
                    break
        return [s for k, s in enumerate(segs) if k not in drop]

    def _kp_inliers(self, tA, tB, w=480):
        """Pontos-chave (ORB) casados entre o frame de A em tA e o de B em tB,
        consistentes com uma única transformação (RANSAC)."""
        h = round(w * 9 / 16)
        fa, fb = self._gray(self.a, tA, w, h), self._gray_b(tB, w, h)
        if fa is None or fb is None:
            return 0
        orb = cv2.ORB_create(1500)
        ka, da = orb.detectAndCompute(fa, None)
        kb, db = orb.detectAndCompute(fb, None)
        if da is None or db is None or len(ka) < 8 or len(kb) < 8:
            return 0
        pairs = [m for m in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2) if len(m) == 2]
        good = [m for m, n in pairs if m.distance < 0.75 * n.distance]
        if len(good) < 8:
            return len(good)
        H, mask = cv2.findHomography(np.float32([ka[m.queryIdx].pt for m in good]),
                                     np.float32([kb[m.trainIdx].pt for m in good]), cv2.RANSAC, 4.0)
        return int(mask.sum()) if mask is not None else 0

    def _jump_supported(self, cut, t_end, o0, o1) -> bool:
        """O salto em `cut` se sustenta? Só NÃO se sustenta quando a posição
        antiga continua encaixando depois do corte e nenhum frame mostra a nova
        claramente melhor (ex.: plano parado, ou a mesma filmagem que aparece em
        dois lugares do português) — aí vale a continuidade."""
        span = min(30.0, t_end - cut)
        if span < 0.4:
            return True
        tA, so, sn = self._two_way(float(cut), int(span * 5) + 1, o0, o1, 5.0)
        if not len(tA):
            return True
        if ((sn - so > 0.2) & (sn >= FINE_OK - 0.1)).sum() >= 1:
            return True                                     # a nova posição é a certa
        valid = so > -1
        if valid.sum() == 0:
            return True
        return float((so[valid] >= FINE_OK - 0.1).mean()) < 0.6      # antiga não continua: mantém

    def _overlay_same(self, e, s_, old: Line, new: Line) -> bool:
        """O pedaço [e, s_] é a mesma filmagem com algo diferente POR CIMA
        (letreiros, créditos, selos)? Compara usando só a metade dos blocos que
        mais batem — uma sobreposição cobre parte da tela, não a tela toda."""
        gap = s_ - e
        sims = []
        for f in np.linspace(0.15, 0.85, int(min(6, max(2, gap * 2)))):
            t = e + f * gap
            tb = old(t) + f * (new(t) - old(t))
            PA = self._fine_frames("A", float(t), 1)
            if not len(PA[0]) or geo_mod.frame_weight(PA[1])[0] == 0:
                continue
            PB = self._fine_frames("B", max(0.0, tb - 1.5 / self.infoB["fps"]), 4)
            if len(PB[0]):
                sims.append(float(geo_mod.fine_sim(PA, PB, keep=0.5).max()))
        return len(sims) >= 2 and float(np.median(sims)) >= 0.88 and min(sims) >= 0.75

    def _zoom_same(self, e, s_, old: Line, new: Line, width=240) -> bool:
        """O pedaço [e, s_] do original é a mesma cena do português, só com outro
        zoom? Procura a imagem de um dentro da do outro em vários tamanhos."""
        g = self.geo
        arA, arB = geo_mod.aspect(g.boxA, self.infoA), geo_mod.aspect(g.boxB, self.infoB)

        def gray(fetch, t, box, ar, n=1):
            fr = fetch(t, n, box, 0.0, (width, max(8, int(round(width / ar)))))
            return [cv2.GaussianBlur(cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2GRAY).astype(np.float32),
                                     (0, 0), 1.5) for f in fr]
        grab_a = lambda *x: grab(self.a, *x)                # noqa: E731

        def inside(big, small, ar_small):
            best = -1.0
            for k in np.arange(0.5, 1.001, 0.05):
                w = int(round(width * k))
                h = int(round(w / ar_small))
                if h > big.shape[0] or w > big.shape[1] or h < 8:
                    continue
                tpl = cv2.resize(small, (w, h), interpolation=cv2.INTER_AREA)
                best = max(best, float(cv2.matchTemplate(big, tpl, cv2.TM_CCOEFF_NORMED).max()))
            return best
        scores = []
        gap = s_ - e
        for f in np.linspace(0.2, 0.8, min(5, max(2, int(gap)))):
            t = e + f * gap
            tb = old(t) + f * (new(t) - old(t))
            fa = gray(grab_a, t, g.boxA, arA)
            fbs = gray(self.B.grab, max(0.0, tb - 1.5 / self.infoB["fps"]), g.boxB, arB, 3)
            fbs = [f for f in fbs if f.std() >= 1]          # (preto do vazio entre dois vídeos)
            if not fa or not fbs or fa[0].std() < 6:        # frame liso: não conta
                continue
            scores.append(max(max(inside(fb, fa[0], arA), inside(fa[0], fb, arB)) for fb in fbs))
        return len(scores) >= 2 and float(np.median(scores)) >= 0.7

    # ------------------------------------------------------------------ run

    def _initial_alignment(self, thA, thB):
        """Testa as hipóteses de enquadramento em pontos espalhados do original,
        procurando cada um no português inteiro. Fixa self.geo; retorna (tA, tB)."""
        cands = geo_mod.candidates(self.contentA, self.contentB, self.infoA, self.infoB)
        n = int(CLIP * SAMPLE_FPS)
        fb = {}
        wins = {g.key(): [] for g in cands}
        first = {}
        starts = np.linspace(5, max(6, len(thA) - n - 5), 16).astype(int)
        for i in starts:
            self._check_cancel()
            best = None
            for g in cands:
                FA, wA = geo_mod.thumb_features(thA[i:i + n], g, "A")
                if len(FA) < n or geo_mod.frame_weight(wA).mean() < 0.6:
                    continue
                if g.key() not in fb:
                    fb[g.key()] = geo_mod.thumb_features(thB, g, "B", np.float16)
                o, sc, sec = self._locate(FA, wA, *fb[g.key()])
                if o is not None and sc >= MATCH and sc - sec >= 0.02 and (best is None or sc > best[0]):
                    best = (sc, g, i / SAMPLE_FPS, o / SAMPLE_FPS)
            if best:
                sc, g, ta, tb = best
                wins[g.key()].append(sc)
                first.setdefault(g.key(), (g, ta, tb))
                if max(len(w) for w in wins.values()) >= 4:
                    break
        if not first:
            return None
        key = max(first, key=lambda k: (len(wins[k]), sum(wins[k])))
        self.geo, ta, tb = first[key]
        return ta, tb

    # ------------------------------------------------------------------ run
    def run(self) -> Report:
        t_start = time.time()
        fps = SAMPLE_FPS
        self.infoA = probe(self.a)
        conversions = []
        original_bs = list(self.bs)
        if self.normalize_pt_fps:
            target_fps = self.infoA["fps"]
            converted_bs = []
            for i, path in enumerate(original_bs, 1):
                self._check_cancel()
                label = f"Convertendo português {i}/{len(original_bs)} para {target_fps:.3f} fps…"

                def conversion_progress(x, label=label):
                    self._check_cancel()
                    self.on_progress(0.04 * x, label)

                converted = convert_fps(path, target_fps, conversion_progress, self.infoA["fps_expr"])
                converted_bs.append(converted)
                if converted != path:
                    conversions.append(dict(source=path, output=converted, target_fps=target_fps))
            self.bs = converted_bs
        self.B = Sequencia(self.bs, fps)                   # 1 ou mais vídeos em português, em sequência
        self.infoB = dict(self.B.infos[0], duration=self.B.duration)
        self.dur_a, self.dur_b = self.infoA["duration"], self.B.duration
        parts = [dict(part, name=Path(original_bs[i]).name)
                 for i, part in enumerate(self.B.parts)]
        self.report = Report(self.a, self.b, self.dur_a, self.dur_b,
                             fps_conversions=conversions, parts=parts)
        self.v, self.cuts = 1.0, []

        # ---- 1. leitura completa (em paralelo; em cache nas próximas vezes)
        prog = {"A": 0.0, "B": 0.0}

        def reader(side):
            def f(x):
                if self.cancel.is_set():
                    raise Cancelled()
                prog[side] = x
                tot = (prog["A"] * self.dur_a + prog["B"] * self.dur_b) / (self.dur_a + self.dur_b)
                pt = f"português ({len(self.bs)} vídeos)" if self.B.multi else "português"
                self.on_progress(0.55 * tot, f"Lendo os vídeos…  original {prog['A'] * 100:.0f}%  ·  "
                                             f"{pt} {prog['B'] * 100:.0f}%")
            return f
        ja = self.pool.submit(extract_thumbs, self.a, fps, self.infoA, "A", False, reader("A"))
        jb = self.pool.submit(self.B.thumbs, reader("B"))
        thA, thB = ja.result(), jb.result()
        NA = len(thA)
        self.contentA, self.contentB = detect_bars(thA), detect_bars(self.B.sample)

        # ---- 2. enquadramento
        self.on_progress(0.56, "Descobrindo o enquadramento entre as versões…")
        found = self._initial_alignment(thA, thB)
        if found is None:                                  # pouco em comum: segue com a imagem inteira
            self.geo = geo_mod.candidates(self.contentA, self.contentB, self.infoA, self.infoB)[0]
        else:
            self._refine_geometry([(found[0] + k, found[1] + k) for k in (0.0, 1.0, 2.0)])

        # ---- 3. varredura completa
        def feats():
            FA, wA = geo_mod.thumb_features(thA, self.geo, "A", np.float16)
            FB, wB = geo_mod.thumb_features(thB, self.geo, "B", np.float16)
            return FA, wA, FB, wB

        def mp(x):
            self._check_cancel()
            self.on_progress(0.60 + 0.10 * x, "Procurando cada trecho do original no português…")
        FA, wA, FB, wB = feats()
        best, score, second = dense.dense_match(FA, wA, FB, wB, progress=mp)
        idx = dense.find_anchors(best, score, second)
        v = estimate_speed(idx, best[idx], np.random.default_rng(0)) if len(idx) >= 10 else 1.0
        self.v = self.report.speed = v
        # enquadramento refinado com cenas espalhadas pelo vídeo
        order = idx[np.argsort(-(score[idx] - second[idx]))]
        picks = []
        for i in order[:4000]:
            if all(abs(i - q) > NA / 14 for q in picks):
                picks.append(int(i))
            if len(picks) == 8:
                break
        key = self.geo.key()
        if len(picks) >= 2:
            self._refine_geometry([(i / fps, best[i] / fps) for i in picks], allow_lock=True)
        if self.geo.key() != key:
            FA, wA, FB, wB = feats()
        self.report.geometry = self.geo.name
        self.on_progress(0.72, "Rastreando os trechos que batem…")
        segs = dense.track(FA, wA, FB, wB, best, score, second, v) if len(idx) >= 10 else []

        # ---- 3b. segunda passada: o que ficou sem par é procurado quadro a quadro
        # no português inteiro (vinheta em outra posição, montagens, resumos,
        # planos curtos fora de ordem, o mesmo plano em dois lugares)
        def fp(x):
            self._check_cancel()
            self.on_progress(0.73 + 0.02 * x, "Procurando pedaços curtos e fora de ordem (vinheta, montagens, resumos)…")
        cov = np.zeros(NA, bool)
        for sg in segs:
            cov[sg["start"]:sg["end"] + 1] = True
        ranges, i = [], 0
        while i < NA:
            if cov[i]:
                i += 1
                continue
            j = i
            while j < NA and not cov[j]:
                j += 1
            if j - i >= 3:
                ranges.append((i, j))
            i = j
        frags = dense.find_fragments(FA, wA, FB, wB, ranges, v, progress=fp)
        with ThreadPoolExecutor(3) as ex:
            ok = list(ex.map(lambda f: self._frag_ok(f, v), frags))
        frags = [f for f, k in zip(frags, ok) if k]
        if frags:
            segs = sorted(segs + frags, key=lambda sg: sg["start"])
        segs = self._drop_double_claims(segs, v)
        if not segs:
            raise RuntimeError("Não encontrei nenhum trecho do original no vídeo em português "
                               "(procurado quadro a quadro no arquivo inteiro).")

        # ---- 4. fronteiras no frame exato
        motion = np.abs(np.diff(np.asarray(thA[:, ::2, ::2], np.int16), axis=0)).mean(axis=(1, 2))
        self._motion = motion

        def ref_time(i0, i1):
            """Instante, entre as amostras i0..i1, onde a imagem mais muda (corte de
            cena): é onde a sincronia pode ser medida sem ambiguidade."""
            i0, i1 = max(0, int(i0)), min(len(motion), int(i1))
            if i1 - i0 < 2:
                return None
            k = i0 + int(motion[i0:i1].argmax())
            return (k + 1) / fps - 0.27 if motion[k] >= 6 else None

        def local_line(i0, i1, o):
            """Reta tB = v·tA + c medida com frames reais perto de um corte de cena.
            Só aceita medição com pico nítido e coerente com a varredura (±0,45 s)."""
            l = Line(v, o / fps)
            t_ref = ref_time(i0, i1)
            if t_ref is None or not (0 <= t_ref < self.dur_a - 1):
                return l, False
            tb, sim, sharp = self._precise(t_ref, l(t_ref), win=0.6)
            if sim is None or sim < FINE_OK or sharp < 0.03 or abs(tb - l(t_ref)) > 0.45:
                return l, False
            return Line(v, tb - v * t_ref), True

        def prep(s):
            self._check_cancel()
            s["ts"], s["te"] = s["start"] / fps, (s["end"] + 1) / fps
            if s.get("frag"):                               # fragmento: mede quadro a quadro
                l = Line(v, s["o_start"] / fps)
                o = self._frag_offset(s["ts"], s["te"], l)
                ok = o is not None
                if ok:
                    l = Line(v, o)
                s["line_s"] = s["line_e"] = l
                s["fine_s"] = s["fine_e"] = ok
                return
            n = s["end"] - s["start"] + 1
            span = min(n, 150)                              # procura um corte nos 30 s de cada ponta
            m = 8 if n > 30 else 2                          # longe o bastante da borda
            s["line_s"], s["fine_s"] = local_line(s["start"] + m, s["start"] + span, s["o_start"])
            s["line_e"], s["fine_e"] = local_line(s["end"] - span, s["end"] - m, s["o_end"])
            # uma ponta sem medida fina (sem corte de cena nítido ali) usa a medida
            # da outra ponta do MESMO trecho — melhor que a grade de 0,2 s das
            # miniaturas (o "fine" continua falso: a borda não vira "exata")
            if not s["fine_s"] and s["fine_e"] and abs(s["line_e"](s["ts"]) - s["line_s"](s["ts"])) <= 0.25:
                s["line_s"] = s["line_e"]
            elif not s["fine_e"] and s["fine_s"] and abs(s["line_s"](s["te"]) - s["line_e"](s["te"])) <= 0.25:
                s["line_e"] = s["line_s"]

        def edge(kind, t, line):
            lo, hi = (t - 1.2, t - 0.6) if kind == "last" else (t, t + 6.0)
            r = self._edge(lo, hi, line, kind)
            return t if r in (lo, hi) else r                 # sem medida: fica o valor da varredura

        def boundary(n):
            self._check_cancel()
            p, q = segs[n], segs[n + 1]
            if q["start"] - p["end"] <= 3:                   # encostados: um salto de posição
                tm = p["te"]
                t0, t1 = max(p["ts"] + 0.3, tm - 8), min(q["te"] - 0.3, tm + 8)
                o0, o1 = p["line_e"](tm) - tm, q["line_s"](tm) - tm
                if abs(o1 - o0) < 0.02:                      # mesma posição: é o mesmo trecho
                    return tm, tm, "sem evidência"
                if t1 - t0 > 0.6:
                    e_, s_, zone = self._locate_step(t0, o0, t1, o1, exact=p["fine_e"] and q["fine_s"])
                    if s_ - e_ < 0.3 and not self._jump_supported(e_, q["te"], o0, o1):
                        return e_, s_, "sem evidência"
                    return e_, s_, zone
                return tm, tm, None
            return edge("last", p["te"], p["line_e"]), edge("first", q["ts"], q["line_s"]), None

        with ThreadPoolExecutor(3) as ex:
            for k, _ in enumerate(ex.map(prep, segs), 1):
                self.on_progress(0.74 + 0.10 * k / len(segs), "Medindo a sincronia de cada trecho…")
        supported, rejected = [], []
        for sg in segs:
            if self._segment_supported(sg):
                supported.append(sg)
            else:
                rejected.append(sg)
        segs = supported
        if rejected:
            self.on_progress(0.84, f"Rebuscando {len(rejected)} trecho(s) curto(s) não confirmados em outras posições…")
            retry_frags = self._retry_rejected_fragments(rejected, FA, wA, FB, wB, v, NA, prep)
            segs = sorted(segs + retry_frags, key=lambda sg: sg["start"])
            segs = self._drop_double_claims(segs, v)
            self.on_progress(0.84, f"Rebusca recuperou {len(retry_frags)} trecho(s) curto(s) em outra posição.")
        if not segs:
            raise RuntimeError("Os trechos encontrados não passaram na confirmação visual por sequência.")
        with ThreadPoolExecutor(3) as ex:
            # continuidade: se o trecho seguinte também encaixa na posição do anterior
            # (mesma filmagem em dois lugares do português, ou plano parado), fica na
            # posição do anterior — só se "pula" quando a imagem obriga
            for n in range(len(segs) - 1):
                self._check_cancel()
                p_, q_ = segs[n], segs[n + 1]
                t_q = q_["ts"]
                o0, o1 = p_["line_e"](t_q) - t_q, q_["line_s"](t_q) - t_q
                if abs(o1 - o0) > 2.0 and q_["te"] - q_["ts"] < 120 and \
                        not self._jump_supported(t_q + 0.1, q_["te"], o0, o1):
                    q_["line_s"] = q_["line_e"] = p_["line_e"]
                    q_["fine_s"] = q_["fine_e"] = p_["fine_e"]
                    q_["o_start"] = q_["o_end"] = p_["o_end"]
            cuts = []
            for k, c in enumerate(ex.map(boundary, range(len(segs) - 1)), 1):
                cuts.append(c)
                self.on_progress(0.84 + 0.14 * k / max(1, len(segs) - 1), "Cravando cada corte no frame exato…")
            # bordas que se CRUZAM: o fim medido de um trecho passa do começo medido
            # do seguinte (montagem com imagens parecidas dos dois lados, plano
            # parado...). Sem isto os dois clipes do português ficavam SOBREPOSTOS
            # na timeline e o Resolve cortava um deles ao importar ("Trimming item
            # ... overlaps previous items") — um pedaço sumia. A troca é cravada no
            # frame exato entre as duas posições.
            for n, (e_, s_, z_) in enumerate(cuts):
                if s_ >= e_ - 1e-6:
                    continue
                p_, q_ = segs[n], segs[n + 1]
                tm = (e_ + s_) / 2
                o0, o1 = p_["line_e"](tm) - tm, q_["line_s"](tm) - tm
                e2 = s2 = tm
                if abs(o1 - o0) >= 0.02:
                    lo_, hi_ = s_ - 0.5, e_ + 0.5
                    e2, s2 = self._locate_step(lo_, o0, hi_, o1, exact=p_["fine_e"] and q_["fine_s"])[:2]
                    if not (lo_ <= e2 <= s2 <= hi_):
                        e2 = s2 = tm
                cuts[n] = (e2, s2, z_)
            first_ok = 0.0 if segs[0]["start"] <= 2 else edge("first", segs[0]["ts"], segs[0]["line_s"])
            last_end = self.dur_a if segs[-1]["end"] >= NA - 3 else edge("last", segs[-1]["te"], segs[-1]["line_e"])
        starts = [first_ok] + [c[1] for c in cuts]
        ends = [c[0] for c in cuts] + [last_end]

        # pedaço que "não bate" mas tem a mesma duração dos dois lados: pode ser a
        # MESMA cena com zoom diferente (remaster reenquadrado) — testa vários zooms
        joined = set()
        for n in range(len(segs) - 1):
            self._check_cancel()
            e_, s_ = ends[n], starts[n + 1]
            lo_, ln_ = segs[n]["line_e"], segs[n + 1]["line_s"]
            # passagem de um vídeo do português para outro: nunca se junta
            troca = self.B.multi and self.B.locate(lo_(e_))[0] != self.B.locate(ln_(s_))[0]
            if cuts[n][2] == "sem evidência" and not troca:  # salto que nenhuma imagem confirma: ignora
                joined.add(n)                               # e o trecho seguinte continua na posição antiga
                segs[n + 1]["line_s"] = segs[n + 1]["line_e"] = segs[n]["line_e"]
                segs[n + 1]["fine_s"] = segs[n + 1]["fine_e"] = segs[n]["fine_e"]
                continue
            if troca:
                continue
            gA, gB = s_ - e_, ln_(s_) - lo_(e_)
            if gA >= 0.3 and abs(gB - gA) <= 0.5 and self._overlay_same(e_, s_, lo_, ln_):
                # mesma filmagem, só com letreiros/créditos/selos diferentes por cima:
                # para a sincronia, BATE
                joined.add(n)
                self.report.zoom_spans.append((round(e_, 3), round(s_, 3)))
                cp = Checkpoint(round(e_, 3), round(lo_(e_), 3), True, None,
                                f"mesma imagem com letreiros/sobreposição diferente até {tc(s_)} — bate")
                self.report.checkpoints.append(cp)
                self.on_checkpoint(cp)
                continue
            if gA >= 0.8 and abs(gB - gA) <= 0.5:
                self.on_progress(0.985, "Conferindo cenas com zoom diferente…")
                if self._zoom_same(e_, s_, lo_, ln_):
                    joined.add(n)
                    self.report.zoom_spans.append((round(e_, 3), round(s_, 3)))
                    cp = Checkpoint(round(e_, 3), round(lo_(e_), 3), True, None,
                                    f"mesma cena com zoom diferente até {tc(s_)} — bate")
                    self.report.checkpoints.append(cp)
                    self.on_checkpoint(cp)

        # ---- 5. relatório
        # partes do português usadas por algum trecho (para não chamar de "extra"
        # o que só aparece em outro ponto do original)
        self._bcov = [(sg["line_s"](a0), sg["line_e"](a1)) for sg, a0, a1 in zip(segs, starts, ends) if a1 > a0]
        line0 = segs[0]["line_s"]
        if first_ok > 0.25 or line0(first_ok) > 0.3:
            gA, gB = first_ok, self._b_free(0.0, line0(first_ok))
            b_first = line0(first_ok)
            if gA > 0.25 and gB > 0.3:
                kind, desc = "Início diferente", f"Os primeiros {gA:.1f} s do original não estão no português, que tem {gB:.1f} s próprios"
            elif gA > 0.25:
                kind, desc = "Início cortado no português", f"Os primeiros {gA:.1f} s do original não estão no português"
            else:
                kind, desc = "Trecho extra no início do português", f"O português começa com {gB:.1f} s que não existem no original"
            p = Problem(kind, 0.0, round(first_ok, 3), 0.0, round(max(0, b_first), 3), desc,
                        preview_ok=(round(first_ok + 0.5, 3), round(line0(first_ok + 0.5), 3)),
                        preview_bad=(round(max(0, first_ok - 0.5), 3), round(max(0, line0(first_ok) - 0.5), 3)))
            self.report.problems.append(p)
            self.on_problem(p)
        for n in range(len(segs) - 1):
            if n not in joined:
                self._report_gap(ends[n], starts[n + 1], segs[n]["line_e"], segs[n + 1]["line_s"], cuts[n][2])
        line = segs[-1]["line_e"]
        if self.dur_a - last_end > 0.5:
            k_last = self.B.locate(line(last_end))[0]
            b_stop = self.B.end(k_last)                      # fim do vídeo do português em que estava
            if line(last_end) >= b_stop - 1.5:               # o português acabou antes
                self.cuts.append((last_end, self.dur_a, line, None))
                falta = (f"Falta no português: o original de {tc(last_end)} até o fim "
                         f"({(self.dur_a - last_end) / 60:.1f} min)")
                nome = Path(self.B.paths[k_last]).name
                if not self.B.multi:
                    desc = f"O vídeo em português acabou ({tc(self.dur_b)}). {falta}"
                elif k_last == len(self.B.paths) - 1:
                    desc = f"O último vídeo em português ({nome}) acabou ({tc(self.B.durs[k_last])}). {falta}"
                else:
                    desc = (f"O {self.B.label(k_last)} em português ({nome}) acabou ({tc(self.B.durs[k_last])}) e o "
                            f"resto do original não foi achado nos vídeos seguintes. {falta}")
                p = Problem("Final cortado no português", round(last_end, 3), round(self.dur_a, 3),
                            round(line(last_end), 3), round(b_stop, 3), desc,
                            preview_ok=(round(max(0, last_end - 0.5), 3), round(line(max(0, last_end - 0.5)), 3)),
                            preview_bad=(round(min(self.dur_a, last_end + 0.5), 3), round(b_stop - 0.1, 3)))
                self.report.problems.append(p)
                self.on_problem(p)
            else:
                self._report_gap(last_end, self.dur_a, line, None)
        else:
            tail = self.B.real(line(self.dur_a), self.dur_b)  # (o vazio entre vídeos não conta)
            if tail > 0.5:
                p = Problem("Trecho extra no final do português", round(self.dur_a, 3), round(self.dur_a, 3),
                            round(line(self.dur_a), 3), round(self.dur_b, 3),
                            f"O português continua por mais {tail:.1f} s depois do fim do original",
                            preview_ok=(round(self.dur_a - 1, 3), round(line(self.dur_a - 1), 3)),
                            preview_bad=(round(self.dur_a - 0.1, 3), round(min(self.dur_b - 0.1, line(self.dur_a) + 1), 3)))
                self.report.problems.append(p)
                self.on_problem(p)

        out, n = [], 0
        while n < len(segs):
            m = n
            while m in joined:                              # une trechos separados só por zoom
                m += 1
            s0, s1, a0, a1 = segs[n], segs[m], starts[n], ends[m]
            n = m + 1
            if a1 - a0 < 0.3:
                continue
            vs, c = v, s0["line_s"].c
            if a1 - a0 > 10:                                # reta pelas duas pontas do trecho
                v2 = (s1["line_e"](a1) - s0["line_s"](a0)) / (a1 - a0)
                if abs(v2 - v) < 0.01:
                    vs, c = v2, s0["line_s"](a0) - v2 * a0
            out.append(dict(a0=round(a0, 4), a1=round(a1, 4), v=vs, c=c))
        # trecho curto que só bate "mais ou menos": mesma imagem de fundo com
        # letreiros/sobreposições diferentes (típico de abertura)
        def quality(sg):
            sims = []
            for f in (0.25, 0.5, 0.75):
                t = sg["a0"] + f * (sg["a1"] - sg["a0"])
                tb = sg["v"] * t + sg["c"]
                PA = self._fine_frames("A", t, 1)
                PB = self._fine_frames("B", max(0.0, tb - 0.3), int(0.6 * self.infoB["fps"]) + 2)
                if len(PA[0]) and len(PB[0]) and geo_mod.frame_weight(PA[1])[0]:
                    sims.append(float(geo_mod.fine_sim(PA, PB).max()))
            return float(np.median(sims)) if sims else 1.0
        for sg in out:
            if sg["a1"] - sg["a0"] < 30 and quality(sg) < 0.8:
                sg["weak"] = True
                cp = Checkpoint(sg["a0"], round(sg["v"] * sg["a0"] + sg["c"], 3), True, None,
                                f"bate em parte até {tc(sg['a1'])} (mesma imagem, letreiros diferentes)")
                self.report.checkpoints.append(cp)
                self.on_checkpoint(cp)
        self.report.segments = out

        # resumo a cada N minutos (bate / não bate)
        for t in np.arange(self.interval, self.dur_a, self.interval):
            sg = next((x for x in out if x["a0"] <= t <= x["a1"]), None)
            if sg is None:
                cp = Checkpoint(round(float(t), 3), None, False, None, "não bate")
            else:
                tb = sg["v"] * t + sg["c"]
                ii = np.arange(max(0, int(t * fps) - 5), min(NA, int(t * fps) + 6))
                sc = dense.pair_score(FA, wA, FB, wB, ii, np.rint((sg["v"] * ii / fps + sg["c"]) * fps).astype(int))
                sc = float(np.median(sc[sc >= 0])) if (sc >= 0).any() else None
                cp = Checkpoint(round(float(t), 3), round(float(tb), 3), True, sc)
            self.report.checkpoints.append(cp)
            self.on_checkpoint(cp)
        self.report.checkpoints.sort(key=lambda c: c.t_a)
        self.report.problems.sort(key=lambda p: p.a_start)
        self._group_montages()
        self.report.info_a, self.report.info_b = dict(self.infoA), dict(self.infoB)
        self.report.elapsed = round(time.time() - t_start, 1)
        self.on_progress(1.0, "Concluído")
        self.pool.shutdown(wait=False)
        return self.report


def preview_frames(a, b, tA, tB, size=(320, 180)):
    """Um frame de cada vídeo (RGB) para a prévia visual."""
    with ThreadPoolExecutor(2) as ex:
        ja = ex.submit(grab, a, max(0, tA), 1, (0, 0, 1, 1), 0.0, size)
        jb = ex.submit(grab, b, max(0, tB), 1, (0, 0, 1, 1), 0.0, size)
        A, B = ja.result(), jb.result()
    blank = np.zeros((size[1], size[0], 3), np.uint8)
    return (A[0] if len(A) else blank), (B[0] if len(B) else blank)


if __name__ == "__main__":                       # uso: sync_engine.py ORIGINAL PORTUGUES [PORTUGUES2 ...]
    import sys
    eng = Engine(sys.argv[1], sys.argv[2:] if len(sys.argv) > 3 else sys.argv[2], 5,
                 on_progress=lambda f, m: print(f"  … {m}", file=sys.stderr),
                 on_checkpoint=lambda c: print(f"  {'✓' if c.ok else '✗'} {tc(c.t_a)} → "
                                               f"{tc(c.t_b) if c.t_b is not None else '—'}  "
                                               f"{'' if c.score is None else f'nota {c.score:.2f}'}  {c.note}",
                                               file=sys.stderr))
    r = eng.run()
    g = eng.geo
    print(f"\nEnquadramento: {r.geometry}  | A {np.round(g.boxA, 3).tolist()}  B {np.round(g.boxB, 3).tolist()}"
          f"  faixa={g.strip or '-'} {g.axis} {g.frac:.3f}")
    print(f"Velocidade: {r.speed:.5f}   tempo: {r.elapsed} s")
    for p in r.problems:
        print(f"✗ {p.kind}: original {tc(p.a_start)} → {tc(p.a_end)} | português {r.tcb(p.b_start)} → {r.tcb(p.b_end)} | {p.desc}")
    if not r.problems:
        print("✓ As imagens batem do início ao fim.")
