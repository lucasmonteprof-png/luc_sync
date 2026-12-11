#!/usr/bin/env python3
"""
verificar — confere o resultado do comparador contra os FRAMES REAIS.

Uso:
    python3 testes/verificar.py ORIGINAL.mp4 PORTUGUES.mkv [PORTUGUES2.mkv ...]
        [--converter-fps] [--exportar SAIDA [--audio] [--old]]
    (vários vídeos em português = tocados em sequência; --audio = com as caixas
    "Sincronizar o áudio" e "Gerar FLAC": confere a camada de áudio do FCPXML e o
    FLAC contra o som do original; --old = timeline do jeito anterior)

Faz a comparação completa (e, com --exportar, a medição ponto a ponto e a
timeline) e depois confere, de forma independente:
  * pontos sorteados DENTRO de cada trecho que "bate": o frame do original tem
    que bater com o frame do português na posição indicada;
  * cada SALTO: não pode haver frames com evidência do lado errado do corte;
  * cada BURACO ("não bate"): o meio do buraco não pode bater com nenhum dos
    dois lados (senão é um falso "não bate");
  * com --exportar: a sincronia da timeline (quanto do tempo fica dentro de 1
    e de 2 frames).
Imprime "NENHUMA anomalia" ou a lista do que está errado.
"""
from __future__ import annotations

import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

os.environ["NOVELA_SEM_HISTORICO"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import geometry as G               # noqa: E402
import sync_engine as se           # noqa: E402
from novela_sync import grab, tc   # noqa: E402


def near_sim(e, t, tb, win):
    """Melhor semelhança do frame de A em t com frames de B em tb±win.
    None = frame liso/escuro (não dá para comparar)."""
    if tb < -win or tb > e.dur_b + win:
        return -1.0
    PA = e._fine_frames("A", t, 1)
    b0 = max(0.0, tb - win)
    PB = e._fine_frames("B", b0, int(2 * win * e.infoB["fps"]) + 2)
    if not len(PA[0]) or not len(PB[0]):
        return -1.0
    if G.frame_weight(PA[1])[0] == 0:
        return None
    raw = grab(e.a, t, 1, e.geo.boxA, 0.0, (64, 36))
    if len(raw) and raw.mean() < 30:
        return None
    return float(G.fine_sim(PA, PB).max())


def check(e, r, seed=1):
    rnd = random.Random(seed)
    flags, sims = [], []
    segs = r.segments
    for s in segs:                                   # A) dentro dos trechos
        if s.get("weak"):
            continue
        n = max(2, min(12, int((s["a1"] - s["a0"]) / 45) + 2))
        for _ in range(n):
            t = (s["a0"] + s["a1"]) / 2 if s["a1"] - s["a0"] < 1.0 else rnd.uniform(s["a0"] + 0.4, s["a1"] - 0.4)
            if any(z0 - 0.3 <= t <= z1 + 0.3 for z0, z1 in getattr(r, "zoom_spans", [])):
                continue
            sim = near_sim(e, t, s["v"] * t + s["c"], 0.6)
            if sim is None:
                continue
            sims.append(sim)
            if sim < 0.75:
                flags.append(f"DENTRO de trecho não bate: original {tc(t)} ↔ português {tc(s['v'] * t + s['c'])} "
                             f"(semelhança {sim:.2f})")
    for p, q in zip(segs, segs[1:]):                 # B) saltos e C) buracos
        gap = q["a0"] - p["a1"]
        o0 = lambda t: p["v"] * t + p["c"] - t
        o1 = lambda t: q["v"] * t + q["c"] - t
        cut = (p["a1"] + q["a0"]) / 2
        if gap < 0.3:
            t0, t1 = max(p["a0"], cut - 4), min(q["a1"], cut + 4)
            tA, so, sn = e._two_way(t0, int((t1 - t0) * 10) + 1, o0(cut), o1(cut), 10.0)
            d = so - sn
            wrong = int(((d < -0.2) & (tA < cut - 0.25)).sum() + ((d > 0.2) & (tA > cut + 0.25)).sum())
            right = int(((d > 0.2) & (tA < cut)).sum() + ((d < -0.2) & (tA > cut)).sum())
            gradual = any("aos poucos" in pr.desc and pr.a_start - 0.5 <= cut <= pr.a_end + 0.5 for pr in r.problems)
            if wrong > 1 and not gradual:
                flags.append(f"SALTO em {tc(cut)} parece no lugar errado ({wrong} frames do lado errado, {right} do certo)")
            if right == 0 and abs(o1(cut) - o0(cut)) > 0.3:
                flags.append(f"SALTO em {tc(cut)} ({o1(cut) - o0(cut):+.2f} s) sem nenhuma evidência visual em volta")
        else:
            for f in (0.25, 0.5, 0.75):
                t = p["a1"] + f * gap
                a, b = near_sim(e, t, t + o0(p["a1"]), 0.4), near_sim(e, t, t + o1(q["a0"]), 0.4)
                if a is None or b is None:
                    continue
                if max(a, b) >= 0.8 and gap > 1.0:
                    flags.append(f"BURACO {tc(p['a1'])}–{tc(q['a0'])}: em {tc(t)} o português BATE ({max(a, b):.2f}) "
                                 f"— falso 'não bate'?")
    sims = np.array(sims) if sims else np.array([1.0])
    print(f"  verificação: {len(sims)} pontos dentro dos trechos — mediana {np.median(sims):.3f}, mínima {sims.min():.3f}; "
          f"{len(segs)} trechos, {len(r.problems)} problemas")
    print("  " + ("NENHUMA anomalia" if not flags else f"{len(flags)} ANOMALIA(S):"))
    for f in flags:
        print("    ⚠", f)
    return flags


def check_fcpxml(e, r, path, speed=1.0):
    """Confere a timeline COMO O RESOLVE VAI LER: cada clipe do português
    (lane 1) tem que ser um clipe simples — <timeMap> (velocidade) o Resolve
    transforma em clipe COMPOSTO que começa no frame 0 do arquivo — e, no
    começo, no meio e no fim, mostrar a mesma imagem que o original naquele
    ponto da timeline (±2 frames)."""
    import re
    import xml.etree.ElementTree as ET
    from fractions import Fraction
    from urllib.parse import unquote

    def T(s):
        return float(Fraction(s[:-1])) if s else 0.0
    root = ET.parse(path).getroot()
    flags, sims, n = [], [], 0
    parts = r.pt_parts()
    # qual vídeo do português cada asset é (pelo arquivo), e onde ele começa na linha virtual
    where = {}
    for asset in root.iter("asset"):
        mr = asset.find("media-rep")
        src = unquote(mr.get("src", "")[len("file://"):]) if mr is not None else ""
        for k, p in enumerate(parts):
            if src and Path(src).resolve() == Path(p["path"]).resolve():
                where[asset.get("id")] = (k, p["start"])
    used, pontas = set(), []
    for ac in root.iter("asset-clip"):
        if ac.get("lane") != "1":
            continue
        n += 1
        name = ac.get("name", "")
        if len(ac):
            flags.append(f"{name}: clipe com elementos internos ({', '.join(c.tag for c in ac)}) — o Resolve importa errado")
        if ac.get("ref") not in where:
            flags.append(f"{name}: aponta para um arquivo que não é nenhum dos vídeos em português ({ac.get('ref')})")
            continue
        kf, st = where[ac.get("ref")]
        used.add(kf)
        k = re.match(r"PT (\d+)", name)
        seg = r.segments[int(k.group(1)) - 1] if k and int(k.group(1)) <= len(r.segments) else {}
        if seg.get("weak"):
            continue
        off, start, dur = T(ac.get("offset")), T(ac.get("start")), T(ac.get("duration"))
        if start + dur * max(1.0, speed) > parts[kf]["dur"] + 0.05:
            flags.append(f"{name}: passa do fim do arquivo ({tc(start + dur)} > {tc(parts[kf]['dur'])})")
        # pontas: o 1º e o último frame do clipe têm que mostrar EXATAMENTE o
        # frame do português que bate (um vizinho batendo claramente melhor =
        # clipe 1 frame adiantado/atrasado)
        fa_, fb_ = e.infoA["fps"], e.infoB["fps"]
        i0, i1 = int(round(off * fa_)), int(round((off + dur) * fa_)) - 1
        mesmo_fps = abs(fa_ - fb_) < 0.01 and speed == 1.0      # (só aí existe "o" frame certo)
        for i in ((i0, i1) if mesmo_fps else ()):
            t = i / fa_
            if any(z0 - 0.3 <= t <= z1 + 0.3 for z0, z1 in getattr(r, "zoom_spans", [])):
                continue
            j = int(round((start + (t - off) * speed) * fb_))     # frame do português no arquivo
            PA = e._fine_frames("A", t, 1)
            PB = e._fine_frames("B", st + max(0, j - 2) / fb_, 5)
            if not len(PA[0]) or len(PB[0]) < 3 or G.frame_weight(PA[1])[0] == 0:
                continue
            y = G.fine_sim(PA, PB)[0]
            m, me = int(y.argmax()), min(j, 2)                     # me = posição do frame do clipe em y
            if me < len(y) and m != me and y[m] - y[me] > 0.02 and y[m] >= 0.8:
                flags.append(f"{name}: na ponta {'inicial' if i == i0 else 'final'} ({tc(t)}) o frame certo do português "
                             f"é {m - me:+d} frame(s) do que está no clipe ({y[m]:.3f} contra {y[me]:.3f})")
            pontas.append(m == me or y[m] - y[me] <= 0.02)
        for f in (0.08, 0.5, 0.92):
            t = off + f * dur
            if any(z0 - 0.3 <= t <= z1 + 0.3 for z0, z1 in getattr(r, "zoom_spans", [])):
                continue
            tb = st + start + (t - off) * speed                    # na linha virtual do português
            sim = near_sim(e, t, tb, 0.05)
            if sim is None:
                continue
            sims.append(sim)
            if sim < 0.75:
                flags.append(f"{name}: em {tc(t)} da timeline o português ({r.tcb(tb)}) NÃO mostra a imagem do original "
                             f"(semelhança {sim:.2f})")
    # clipes do português sobrepostos: o Resolve corta um deles ao importar
    spans = sorted((T(ac.get("offset")), T(ac.get("offset")) + T(ac.get("duration")), ac.get("name", ""))
                   for ac in root.iter("asset-clip") if ac.get("lane") == "1")
    for (o0, e0, n0), (o1, e1, n1) in zip(spans, spans[1:]):
        if o1 < e0 - 1e-6:
            flags.append(f"{n0} e {n1} se SOBREPÕEM ({tc(o1)} → {tc(min(e0, e1))}): o Resolve corta um deles ao importar")
    sims = np.array(sims) if sims else np.array([1.0])
    print(f"  FCPXML: {n} clipes do português ({len(used)} de {len(parts)} arquivo(s)), {len(sims)} pontos conferidos "
          f"no ponto exato da timeline — mediana {np.median(sims):.3f}, mínima {sims.min():.3f}; "
          f"pontas no frame exato: {sum(pontas)} de {len(pontas)}")
    print("  " + ("FCPXML OK" if not flags else f"FCPXML com {len(flags)} PROBLEMA(S):"))
    for f in flags:
        print("    ⚠", f)
    return flags


def audit_fcpxml(e, r, path, chunk=600):
    """Auditoria QUADRO A QUADRO da timeline exportada: em cada frame da timeline
    coberto por um clipe do português, o frame do português que o Resolve mostra
    (o mais próximo no tempo, como no "Nearest") contra o frame do original. Conta
    os frames com movimento em que um VIZINHO do português bateria claramente
    melhor (= dessincronia visível) e as sequências disso."""
    import math
    import xml.etree.ElementTree as ET
    from fractions import Fraction
    from urllib.parse import unquote

    def T(s):
        return Fraction(s[:-1]) if s else Fraction(0)
    root = ET.parse(path).getroot()
    parts = r.pt_parts()
    fa, fb = e.infoA["fps"], e.infoB["fps"]
    where = {}
    for asset in root.iter("asset"):
        mr = asset.find("media-rep")
        src = unquote(mr.get("src", "")[len("file://"):]) if mr is not None else ""
        for k, p in enumerate(parts):
            if src and Path(src).resolve() == Path(p["path"]).resolve():
                where[asset.get("id")] = int(round(p["start"] * fb))      # frame virtual onde o arquivo começa
    dec = bad = 0
    runs, cur, last = [], None, None
    clips = sorted((ac for ac in root.iter("asset-clip") if ac.get("lane") == "1" and ac.get("ref") in where),
                   key=lambda ac: T(ac.get("offset")))
    for ac in clips:
        import re
        m = re.match(r"PT (\d+)", ac.get("name", ""))
        if m and int(m.group(1)) <= len(r.segments) and r.segments[int(m.group(1)) - 1].get("weak"):
            continue
        g_file = where[ac.get("ref")]
        off, start, dur = T(ac.get("offset")), T(ac.get("start")), T(ac.get("duration"))
        i0, n = int(round(off * Fraction(fa))), int(round(dur * Fraction(fa)))
        for c0 in range(0, n, chunk):
            cn = min(chunk, n - c0)
            PA = e._fine_frames("A", (i0 + c0) / fa, cn)
            shown = [g_file + int(math.floor(float((start + Fraction(i0 + c0 + q) / Fraction(fa) - off) * Fraction(fb)) + 0.5 + 1e-7))
                     for q in range(cn)]
            g0 = max(0, min(shown) - 4)
            PB = e._fine_frames("B", g0 / fb, max(shown) + 5 - g0)
            for q in range(min(cn, len(PA[0]))):
                if G.frame_weight(PA[1][q:q + 1])[0] == 0:
                    continue
                lo, hi = max(0, shown[q] - 3 - g0), min(len(PB[0]), shown[q] + 4 - g0)
                if not lo <= shown[q] - g0 < hi:
                    continue
                y = G.fine_sim((PA[0][q:q + 1], PA[1][q:q + 1]), (PB[0][lo:hi], PB[1][lo:hi]))[0]
                b = int(y.argmax())
                far = [y[j] for j in range(len(y)) if abs(j - b) >= 2]
                if not (y[b] >= 0.85 and far and y[b] - max(far) >= 0.03):
                    continue                                   # sem movimento: não dá para dizer
                dec += 1
                i = i0 + c0 + q
                if y[b] - y[shown[q] - g0 - lo] >= 0.02:
                    bad += 1
                    if cur and last is not None and i - cur[1] <= 4:
                        cur[1] = i
                        cur[2] += 1
                    else:
                        cur = [i, i, 1]
                        runs.append(cur)
                    last = i
    longos = sorted((x for x in runs if x[2] >= 4), key=lambda x: -x[2])
    print(f"  QUADRO A QUADRO: {dec} frames com movimento conferidos; {(1 - bad / max(1, dec)) * 100:.1f}% no frame "
          f"exato do português; {len(longos)} sequência(s) de 4+ frames fora"
          + (": " + ", ".join(f"{tc(a / fa)} ({k})" for a, b, k in longos[:8]) if longos else ""))
    return [f"QUADRO A QUADRO: {k} frames seguidos fora em {tc(a / fa)}" for a, b, k in longos if k >= 8]


def _audit_windows(a, dA, get_y, spans, label):
    """Em cada janela de 6 s dos trechos `spans`, o som do original contra o som
    que vai tocar (get_y): o pico da correlação tem que estar em 0 ms."""
    import audio_sync as asy
    M = int(0.05 * asy.SR)
    nw = int(6.0 * asy.SR)
    rows = []
    for a0, a1, how in spans:
        for t in np.arange(a0 + 0.3, a1 - 6.3, 3.0):
            i0 = int(round((t - dA) * asy.SR))
            y = get_y(t, nw + 2 * M, M)
            if i0 < 0 or i0 + nw > len(a) or y is None or len(y) < nw + 2 * M:
                continue
            x = a[i0:i0 + nw].astype(np.float32)
            y = y.astype(np.float32)
            if x.std() < 30 or y.std() < 30:
                continue
            z = asy._curve(x, y, 2 * M)
            k, zmax = asy._peak(z, int(np.argmax(z)), 2)
            zero = asy._peak(z, M, int(0.001 * asy.SR))[1]
            rows.append((t, (k - M) / asy.SR * 1000, zmax, zero, how))
    sharp = [x for x in rows if x[2] >= 8]
    if not sharp:
        print(f"  {label}: nenhuma janela com som em comum para conferir")
        return
    exato = sum(abs(x[1]) <= 0.5 for x in sharp) / len(sharp) * 100
    presente = sum(x[3] >= 5 for x in sharp) / len(sharp) * 100
    err = np.array([abs(x[1]) for x in sharp if abs(x[1]) <= 5])
    print(f"  {label}: {len(sharp)} janelas com som em comum · {exato:.1f}% com o pico em 0 ms (±0,5 ms) · "
          f"{presente:.1f}% com o som em comum presente em 0 ms · erro mediano {np.median(err) if len(err) else 0:.2f} ms")
    for t, lag, zmax, zero, how in sharp:
        if zero < 5:
            print(f"    ⚠ {label} {tc(t)}: pico em {lag:+.1f} ms e nada em 0 ms (pedaço {how})")


def audit_audio(r, st, fx):
    """Confere o som sincronizado contra o som do ORIGINAL, de forma independente
    da medição: (1) a CAMADA DE ÁUDIO como está escrita no FCPXML (ponto de
    entrada de cada clipe só de áudio), tocada a partir dos arquivos do
    português; (2) o FLAC, se gerado."""
    import xml.etree.ElementTree as ET
    from fractions import Fraction
    from urllib.parse import unquote
    import audio_sync as asy
    som = st.get("som") or {}
    if not st.get("audio_layer"):
        print("  SOM: não sincronizado —", som.get("skipped"))
        return
    parts = r.pt_parts()
    for pc in som["pieces"]:
        print(f"    som {tc(pc['a0'])} → {tc(pc['a1'])}: {pc['how']:9s} deslocamento no arquivo "
              f"{(pc['off'] - parts[pc['k']]['start']) * 1000:+10.2f} ms ({pc['k'] + 1}º vídeo)")
    T = lambda v: Fraction(v.rstrip("s"))                        # noqa: E731
    root = ET.parse(fx).getroot()
    src = {a.get("id"): unquote(a.find("media-rep").get("src")[len("file://"):]) for a in root.iter("asset")}
    clips = [c for c in root.iter("asset-clip") if c.get("srcEnable") == "audio"]
    # (a) conta: o ponto de entrada de cada clipe = a sincronia medida do pedaço
    worst = 0.0
    for c in clips:
        o, st_ = float(T(c.get("offset"))), float(T(c.get("start")))
        k = next(i for i, p in enumerate(parts) if os.path.realpath(p["path"]) == os.path.realpath(src[c.get("ref")]))
        pc = next(p for p in som["pieces"] if p["k"] == k and p["a0"] - 0.05 <= o < p["a1"])
        worst = max(worst, abs((st_ - o) - (pc["off"] - parts[k]["start"])))
    print(f"  CAMADA DE ÁUDIO: {len(clips)} clipes só de áudio no FCPXML · ponto de entrada × sincronia medida: "
          f"diferença máxima {worst * 1000:.3f} ms")
    a = asy._decode_all(r.a)
    dA = asy.probe(r.a)["d"]
    pcm = {}

    def layer_y(t, n, M):
        c = next((c for c in clips if float(T(c.get("offset"))) <= t
                  and t + 6.0 <= float(T(c.get("offset")) + T(c.get("duration")))), None)
        if c is None:
            return None
        path = src[c.get("ref")]
        if path not in pcm:
            pcm[path] = (asy._decode_all(path), asy.probe(path)["d"])
        b, dB = pcm[path]
        tau = float(T(c.get("start"))) + (t - float(T(c.get("offset"))))     # tempo no arquivo do português
        j0 = int(round((tau - dB) * asy.SR)) - M
        return b[j0:j0 + n] if j0 >= 0 else None
    spans = [(float(T(c.get("offset"))), float(T(c.get("offset")) + T(c.get("duration"))), "camada") for c in clips]
    _audit_windows(a, dA, layer_y, spans, "CAMADA × original")
    if st.get("flac"):
        w = asy._decode_all(st["flac"])

        def flac_y(t, n, M):
            j0 = int(round(t * asy.SR)) - M
            return w[j0:j0 + n] if j0 >= 0 else None
        _audit_windows(a, dA, flac_y, [(p["a0"], p["a1"], p["how"]) for p in som["pieces"]], "FLAC × original")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = None
    if "--exportar" in sys.argv:
        out = sys.argv[sys.argv.index("--exportar") + 1]
        args = [a for a in args if a != out]
    A, Bs = args[0], args[1:]
    e = se.Engine(A, Bs if len(Bs) > 1 else Bs[0], 5)
    e.normalize_pt_fps = "--converter-fps" in sys.argv
    t = time.time()
    r = e.run()
    print(f"== {Path(A).name} × {' + '.join(Path(b).name for b in Bs)}   (comparar {time.time() - t:.0f}s)  "
          f"v={r.speed:.5f}  {r.geometry}")
    for conversion in r.fps_conversions:
        print(f"  conversão lossless: {conversion['source']} → {conversion['output']}")
    for p in r.problems:
        print(f"  ✗ {p.kind}: {tc(p.a_start)} → {tc(p.a_end)} | PT {r.tcb(p.b_start)} → {r.tcb(p.b_end)} | {p.desc}")
    for c in r.checkpoints:
        if c.note and not c.note.startswith("não bate") and c.note != "":
            print(f"  · {tc(c.t_a)} {c.note}")
    if len(Bs) > 1:
        for s in r.segments:
            print(f"  = original {tc(s['a0'])} → {tc(s['a1'])}  ↔  PT {r.tcb(s['v'] * s['a0'] + s['c'])}")
    e.pool = ThreadPoolExecutor(4)
    if out:
        import timeline_export as te
        t = time.time()
        e.measure_map()
        e.pool = ThreadPoolExecutor(4)
        if "--sem-quadro" not in sys.argv and "--old" not in sys.argv:
            e.conform()
        fx, edl, st = te.export(r, out, audio_sync="--audio" in sys.argv, flac="--audio" in sys.argv,
                                old="--old" in sys.argv)
        s = st["sync"]
        print(f"  TIMELINE ({time.time() - t:.0f}s): {st['chunks']} clipes · {st['markers']} marcadores · "
              f"SINCRONIA {s['within1']:.1f}% dentro de 1 frame · {s['within2']:.1f}% dentro de 2 · pior {s['worst_ms']:.0f} ms"
              f" · velocidade {st['speed']:.5f}")
        check_fcpxml(e, r, fx, st["speed"])
        if st["speed"] == 1.0 and not st.get("old"):
            for f in audit_fcpxml(e, r, fx):
                print("    ⚠", f)
        if st.get("quadro"):
            print("  " + st["summary"].split("\n")[0 if not st.get("switches") else len(st["switches"])])
        if "--audio" in sys.argv:
            for ln in st["summary"].split("\n"):
                if "SOM" in ln or "som" in ln.split(" ")[0:3] or "ajuste(s) fino" in ln or "conferir de ouvido" in ln:
                    print("  " + ln)
            for f, d, col, title, note in st["marker_list"]:
                if title.startswith("Som"):
                    print(f"    · marcador {tc(f / float(e.infoA['fps']))} ({d} frames): {note[:110]}…")
            audit_audio(r, st, fx)
    check(e, r)


if __name__ == "__main__":
    main()
