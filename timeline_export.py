"""
timeline_export — transforma o resultado da comparação numa timeline editável.

Gera dois arquivos:
  * <nome>.fcpxml          timeline (DaVinci Resolve / Final Cut; Premiere via conversor)
      V1/A1  vídeo ORIGINAL inteiro, intacto
      V2/A2  PORTUGUÊS, um clipe por trecho contínuo, no lugar em que bate
             (o vídeo do português fica por cima só como referência).
             Sempre clipes simples a 100%: o Resolve transforma clipe com
             ajuste de velocidade (<timeMap>) num clipe composto que começa
             no frame 0 do arquivo, ou seja, no lugar errado.
  * <nome>_marcadores.edl  marcadores COLORIDOS para o Resolve
      (Timeline > Import > Timeline Markers from EDL)
  Com a caixa "Sincronizar o áudio": uma CAMADA DE ÁUDIO editada (lane -1,
      abaixo do original) com clipes só de áudio dos próprios arquivos do
      português, cortados só onde o som muda e com o ponto de entrada na
      amostra exata (medido pelo som em comum com o original, DEPOIS da
      imagem). Ficam as três camadas de áudio: o som do original, o som dos
      clipes do português (com os cortes) e esta, sincronizada pelo som.
  * <nome>_audio_pt_sincronizado.flac  só com a caixa "Gerar FLAC": o mesmo som
      num arquivo do tamanho da timeline (não entra na timeline)
  Caixa "(old)": a timeline do jeito anterior — um clipe por trecho, sem o
      corte quadro a quadro (bem menos cortes; faixas azuis dizem quanto mover).

O português entra com UM clipe por trecho contínuo — só há corte onde o
conteúdo realmente muda (cena cortada, trecho extra...). Nada de cortes
automáticos: os marcadores mostram onde você deve agir.
Com vários vídeos em português (o original junta dois capítulos), cada
clipe aponta para o próprio arquivo; nenhum arquivo é emendado.
  Verde (com duração)  bate do começo ao fim da faixa
  Azul (com duração)   faixa > 2 frames fora de sincronia: cortar e mover X ms
  Areia                conferir de ouvido (a fala dublada foge do padrão ali)
  Lavanda              aqui entra o vídeo seguinte do português
  Vermelho/Amarelo/Rosa/Roxo  conteúdo que não bate (falta/sobra/diferente/repetido)
"""
from __future__ import annotations

import json
import math
import subprocess
from fractions import Fraction

import numpy as np
from pathlib import Path
from urllib.parse import quote
from xml.sax.saxutils import escape, quoteattr

import sequencia
from novela_sync import tc

SWITCH_NOTE = "aqui o original passa para o "        # aviso do motor: entra o vídeo seguinte do português

# cor do marcador por tipo de problema (nomes de cor do Resolve)
COLORS = {
    "Cena cortada no português": "Red",
    "Início cortado no português": "Red",
    "Final cortado no português": "Red",
    "Trecho extra no português": "Yellow",
    "Trecho extra no início do português": "Yellow",
    "Trecho extra no final do português": "Yellow",
    "Imagem diferente": "Pink",
    "Início diferente": "Pink",
    "Final diferente": "Pink",
    "Repetição / ordem diferente": "Purple",
    "Fora de ordem": "Purple",
    "Montagem / fora de ordem": "Purple",
    "Pequeno salto de sincronia": "Blue",
}


# ------------------------------------------------------------------ mídia
def _stream_info(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "stream=codec_type,r_frame_rate,channels,sample_rate,width,height:format=duration",
                          "-of", "json", path], capture_output=True, text=True, check=True)
    d = json.loads(out.stdout)
    v = next((s for s in d["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in d["streams"] if s["codec_type"] == "audio"), None)
    num, den = (int(x) for x in v["r_frame_rate"].split("/"))
    return dict(rate=Fraction(num, den), dur=float(d["format"]["duration"]),
                w=int(v.get("width") or 1920), h=int(v.get("height") or 1080),
                ch=int(a["channels"]) if a else 0, sr=int(a["sample_rate"]) if a else 48000)


# ---------------------------------------------------------------- pedaços
def offset_fn(seg, smooth=False, slope=None):
    """Offset (tB - tA) em função de tA dentro do trecho: mapa medido ponto a
    ponto quando existe; senão a reta do trecho. smooth=True tira o ruído de
    medição (mediana móvel de 5 pontos, ~1 min) — só sobra deriva de verdade.
    Antes do primeiro e depois do último ponto medido o offset segue a
    inclinação `slope` (velocidade - 1; padrão: a do trecho) — não fica
    parado, senão com velocidade diferente de 1 o fim do trecho sai errado."""
    m = seg.get("map") or []
    k = (seg["v"] - 1 if abs(seg.get("v", 1.0) - 1) < 0.1 else 0.0) if slope is None else slope
    if len(m) >= 2:
        ts = np.array([p[0] for p in m])
        os_ = np.array([p[1] for p in m])
        if smooth and len(os_) >= 5:                 # sem a inclinação, senão as pontas entortam
            dt_ = os_ - k * ts
            os_ = np.array([np.median(dt_[max(0, i - 2):i + 3]) for i in range(len(dt_))]) + k * ts

        def f(t):
            if t < ts[0]:
                return float(os_[0] + k * (t - ts[0]))
            if t > ts[-1]:
                return float(os_[-1] + k * (t - ts[-1]))
            return float(np.interp(t, ts, os_))
        return f
    if len(m) == 1:
        return lambda t, t1=m[0][0], o=m[0][1]: o + k * (t - t1)
    v, c = seg["v"], seg["c"]
    return lambda t: (v - 1) * t + c


def global_speed(segments, engine_v=1.0, min_dev=5e-4):
    """Velocidade do português em relação ao original (1.0 = mesma velocidade).
    Medida nos mapas ponto a ponto: inclinação robusta (mediana das inclinações
    entre pontos a >= 60 s) de cada trecho com >= 2 min, mediana ponderada pela
    duração. Uma diferença menor que `min_dev` (0,05% = 1,8 s por hora) é ruído
    de medição e vira 1.0. NUNCA se usa a inclinação de um trecho curto: em
    poucos segundos, 1 frame de erro de medição já parece "velocidade"."""
    sl, wt = [], []
    for s in segments:
        m = s.get("map") or []
        if len(m) < 3 or s.get("weak") or m[-1][0] - m[0][0] < 120:
            continue
        t = np.array([p[0] for p in m], float)
        o = np.array([p[1] for p in m], float)
        i, j = np.triu_indices(len(t), 1)
        dt = t[j] - t[i]
        ok = dt >= 60
        if ok.sum() >= 3:
            sl.append(float(np.median((o[j] - o[i])[ok] / dt[ok])))
            wt.append(float(t[-1] - t[0]))
    if sl:
        order = np.argsort(sl)
        cw = np.cumsum(np.array(wt)[order])
        slope = float(np.array(sl)[order][np.searchsorted(cw, cw[-1] / 2)])
    else:
        slope = float(engine_v) - 1.0
    return 1.0 if abs(slope) < min_dev else 1.0 + slope


def plan_clips(segments, rate_a: Fraction, speed=1.0, max_err_frames=2.0):
    """UM clipe do português por trecho contínuo (só há corte onde o conteúdo
    realmente muda). O clipe é posicionado pelo valor CENTRAL da sincronia do
    trecho (o que deixa o erro o menor possível sem cortar). As faixas em que
    a sincronia fica mais de `max_err_frames` fora, por pelo menos 10 s, são
    devolvidas para virar marcador — é onde VOCÊ decide cortar.
    `speed` é a velocidade GLOBAL (global_speed): igual para todos os clipes,
    nunca estimada trecho a trecho. Com speed != 1 o português de cada clipe é
    previsto como b(t) = b0 + (t - a0) * speed (depois de aplicada a velocidade).
    Retorna (clipes, faixas_ok, faixas_fora, erros): erros = |erro| em s a cada 0,25 s."""
    clips, greens, bads, errs = [], [], [], []
    tol = max_err_frames / float(rate_a)
    for si, s in enumerate(segments):
        a0, a1 = s["a0"], s["a1"]
        off = offset_fn(s, smooth=True, slope=speed - 1)
        grid = np.arange(a0, max(a1, a0 + 0.25), 0.25)
        og = np.array([off(t) for t in grid]) - (speed - 1) * (grid - a0)
        ref = float(np.median(og))
        clips.append(dict(a0=a0, a1=a1, b0=a0 + ref, speed=speed, seg=si, off=ref))
        d = og - ref
        if not s.get("weak"):
            errs.append(np.abs(d))
        bad = np.abs(d) > tol + 1e-6                     # (exatamente 2 frames ainda está dentro)
        # junta buracos curtos (< 5 s) entre faixas ruins; descarta faixas ruins < 10 s
        runs, i = [], 0
        while i < len(bad):
            if bad[i]:
                j = i
                while j + 1 < len(bad) and (bad[j + 1] or bad[j + 1:j + 21].any()):
                    j += 1
                while not bad[j]:
                    j -= 1
                if j - i + 1 >= 40:
                    runs.append((i, j))
                i = j + 1
            else:
                i += 1
        cur = a0
        for i, j in runs:
            t0, t1 = float(grid[i]), float(min(a1, grid[j] + 0.25))
            if t0 - cur > 0.3:
                greens.append((cur, t0, ref, si))
            bads.append((t0, t1, float(np.median(d[i:j + 1])), si))
            cur = t1
        if a1 - cur > 0.3:
            greens.append((cur, a1, ref, si))
    return clips, greens, bads, (np.concatenate(errs) if errs else np.zeros(1))


# ---------------------------------------------------------------- FCPXML
def _t(frames: int, rate: Fraction) -> str:
    """Tempo racional do FCPXML para um número inteiro de frames."""
    x = Fraction(frames) / rate
    return f"{x.numerator}/{x.denominator}s" if x.denominator != 1 else f"{x.numerator}s"


def _url(path):
    return "file://" + quote(str(Path(path).resolve()))


def export(report, out_path, log=lambda m: None, audio_sync=False, flac=False, old=False, progress=None, cancel=None):
    """Escreve <out_path>.fcpxml e <out_path>_marcadores.edl. Retorna os caminhos.
    audio_sync=True (caixa marcada): DEPOIS da imagem, mede o som e põe na
    timeline uma camada de áudio editada com o som do português no lugar exato.
    flac=True: grava também <out_path>_audio_pt_sincronizado.flac com esse som.
    old=True (caixa "(old)"): um clipe do português por trecho, como antes do
    corte quadro a quadro."""
    progress = progress or (lambda f, m: log(m))
    cancel = cancel or (lambda: None)
    out_path = Path(out_path)
    if out_path.suffix.lower() == ".fcpxml":
        out_path = out_path.with_suffix("")
    A = _stream_info(report.a)
    parts = report.pt_parts()                            # vídeos em português, na sequência
    Bs = [_stream_info(p["path"]) for p in parts]
    multi = len(parts) > 1
    ra, rb = A["rate"], Bs[0]["rate"]
    fa = lambda t: int(round(t * ra))                    # segundos -> frames do original
    tcb = lambda t: sequencia.tc_pt(parts, t)            # tempo do português (com vários vídeos, diz qual)
    ia = report.info_a

    speed = global_speed(report.segments, getattr(report, "speed", 1.0))
    frame_level = speed == 1.0 and not old           # clipes cortados quadro a quadro (conform)
    chunks, greens, drifts, errs = plan_clips(report.segments, ra, speed)
    log(f"{len(chunks)} clipes do português (um por trecho)"
        + (f" — velocidade {speed * 100:.3f}% a aplicar" if speed != 1.0 else ""))
    fps = float(ra)
    sync = dict(within1=float((errs <= 1.0 / fps + 1e-6).mean() * 100),
                within2=float((errs <= 2.0 / fps + 1e-6).mean() * 100),
                worst_ms=float(errs.max() * 1000))

    # ---- marcadores (tempo do original = tempo da timeline)
    markers = []
    for g0, g1, o, si in greens:                     # verde: bate do começo ao fim da faixa
        if fa(g1) - fa(g0) >= 1:
            weak = report.segments[si].get("weak")
            ch = chunks[si]                          # posição no português = a do clipe (com a velocidade)
            pt = lambda t, ch=ch: ch["b0"] + (t - ch["a0"]) * ch["speed"]
            markers.append((fa(g0), fa(g1) - fa(g0), "Cyan" if weak else "Green",
                            "Bate em parte" if weak else "Bate",
                            f"Original {tc(g0)} → {tc(g1)} bate com o português {tcb(pt(g0))} → {tcb(pt(g1))}"
                            + (" — mesma imagem de fundo, mas letreiros/sobreposições diferentes" if weak else "")))
    for t0, t1, d, si in drifts:                     # azul: faixa fora de sincronia
        if frame_level and report.segments[si].get("pieces"):
            continue                                 # (já cortado quadro a quadro: não há o que mover)
        lado = "para a ESQUERDA (mais cedo)" if d > 0 else "para a DIREITA (mais tarde)"
        markers.append((fa(t0), max(1, fa(t1) - fa(t0)), "Blue", "Fora de sincronia",
                        f"De {tc(t0)} a {tc(t1)} o português está {abs(d) * 1000:.0f} ms ({abs(d) * fps:.1f} frames) "
                        f"{'atrasado' if d > 0 else 'adiantado'}. Para corrigir: corte o português no começo e no fim "
                        f"desta faixa e mova o pedaço {abs(d) * 1000:.0f} ms {lado}."))

    # ---- (opcional, caixa marcada) sincronia do SOM, depois da imagem: o áudio do
    # português é medido contra o som do original perto da posição que a imagem
    # deu; vira uma camada de áudio editada (e, se pedido, um FLAC)
    som = None
    if audio_sync:
        try:
            som = _sync_audio(report, chunks, speed, out_path, float(Fraction(fa(A["dur"])) / ra), float(ra), flac,
                              progress, cancel, log)
        except Exception as e:                       # noqa: BLE001
            if type(e).__name__ == "Cancelled":
                raise
            log(f"Sincronia do som não pôde rodar: {e}")
            som = dict(skipped=f"erro ao medir/gravar o som ({e})")
    layer = bool(som and som.get("pieces"))
    for t0, t1, txt in (som or {}).get("notes", []):
        markers.append((fa(t0), max(1, fa(t1) - fa(t0)), "Sand", "Som: conferir de ouvido", txt))

    # ---- conferência independente pelo áudio (não impede a exportação se falhar);
    # com o som já sincronizado pela camada de áudio ela não se aplica (fala dos clipes)
    audio = None
    if not layer:
        try:
            import audio_check
            log("Conferindo pelo áudio (ritmo da fala dublada)…")
            offs = {id(sg): c for sg, c in zip(report.segments, chunks)}
            audio = audio_check.check(report, lambda sg: (
                lambda t, c=offs[id(sg)]: c["off"] + (c["speed"] - 1) * (t - c["a0"])))
            for t0, t1, dev in audio["flags"]:
                markers.append((fa(t0), max(1, fa(t1) - fa(t0)), "Sand", "Conferir de ouvido",
                                f"De {tc(t0)} a {tc(t1)} a fala dublada está ~{abs(dev):.0f} ms mais "
                                f"{'atrasada' if dev > 0 else 'adiantada'} que no resto do capítulo. Indício (não certeza) de que "
                                f"aqui a imagem da cópia perdeu/repetiu frames sem o áudio acompanhar. Se o som parecer fora, "
                                f"mova o áudio ~{abs(dev):.0f} ms {'para a ESQUERDA' if dev > 0 else 'para a DIREITA'}."))
        except Exception as e:                       # noqa: BLE001
            log(f"Conferência pelo áudio não pôde rodar: {e}")
    for p in report.problems:                        # onde o conteúdo não bate
        col = COLORS.get(p.kind, "Red")
        dur = max(1, fa(p.a_end) - fa(p.a_start)) if col in ("Red", "Pink") else 1
        note = (f"{p.desc}. Português {tcb(p.b_start)} → {tcb(p.b_end)}"
                + (" (não está na timeline)" if col == "Yellow" else ""))
        markers.append((fa(p.a_start), dur, col, p.kind, note))
    switches = []
    for c in report.checkpoints:
        if c.note.startswith("pequeno ajuste"):
            markers.append((fa(c.t_a), 1, "Blue", "Pequeno ajuste de sincronia",
                            f"{c.note} — o português já está cortado aqui"))
        elif c.note.startswith(SWITCH_NOTE):          # lavanda: entra o vídeo seguinte do português
            txt = c.note[0].upper() + c.note[1:]
            markers.append((fa(c.t_a), 1, "Lavender", "Troca de vídeo do português", txt))
            switches.append((c.t_a, txt))
    markers.sort()

    # ---- FCPXML
    dur_a_fr = fa(A["dur"])
    name = out_path.name
    # ids: r1/r3 = original; r2/r4 = 1º vídeo em português; r5/r6, r7/r8... = os seguintes
    fmt_ids = ["r2"] + [f"r{3 + 2 * k}" for k in range(1, len(parts))]
    asset_ids = ["r4"] + [f"r{4 + 2 * k}" for k in range(1, len(parts))]
    xa, xm = [], []                                   # clipes conectados, depois marcadores (ordem do DTD)
    for f, d, col, title, note in markers:
        xm.append(f'          <marker start="{_t(f, ra)}" duration="{_t(d, ra)}" '
                  f'value={quoteattr(f"[{col}] {title}")} note={quoteattr(note)}/>')
    # posição de cada clipe na timeline (frames do original): um clipe por trecho,
    # ou um por PEDAÇO quando a sincronia quadro a quadro (conform) cortou o trecho
    cl = []
    same_fps = abs(float(ra) - float(rb)) < 0.01
    for n, ch in enumerate(chunks, 1):
        pcs = report.segments[ch["seg"]].get("pieces") if frame_level else None
        if not pcs:
            o, e = fa(ch["a0"]), fa(ch["a1"])
            if e > o:
                cl.append([o, e, f"PT {n:03d}", ch])
            continue
        k_seg, _ = sequencia.locate(parts, (pcs[0][0] + pcs[-1][1]) / 2 + pcs[0][2])
        st_seg = parts[k_seg]["start"]

        def phase_err(o, x):                           # erro de fase do clipe que começa em o
            v = (o / float(ra) + x - st_seg) * float(rb)
            return math.floor(v + 0.5 + 1e-7) / float(rb) - v / float(rb)
        E = fa(pcs[-1][1])
        starts = []                                    # (o, sincronia) de cada clipe do trecho
        for j, (a, b, x) in enumerate(pcs):
            if j == 0:
                o = fa(a)                              # ponta de conteúdo: não anda
                starts.append((o, x))
                if not same_fps and abs(phase_err(o, x)) > 0.0035:
                    # entrada de até 5 frames: o clipe principal começa no 1º frame em
                    # que esta sincronia cai exata na grade do português
                    o2 = next((q for q in range(o + 1, o + 7) if abs(phase_err(q, x)) <= 0.0035), None)
                    if o2 is not None and o2 < fa(b):
                        starts.append((o2, x))
                continue
            o_nom = fa(a)
            lo = starts[-1][0] + 1
            cands = [q for q in range(o_nom - 2, o_nom + 4) if lo <= q < E] or [max(lo, min(o_nom, E - 1))]
            o = cands[0] if same_fps else min(cands, key=lambda q: (abs(phase_err(q, x)), abs(q - o_nom)))
            if same_fps:
                o = min(max(o_nom, lo), E - 1)
            starts.append((o, x))
        for j, (o, x) in enumerate(starts):
            e = starts[j + 1][0] if j + 1 < len(starts) else E
            if e > o:
                cl.append([o, e, f"PT {n:03d}.{j + 1:02d}",
                           dict(a0=o / float(ra), a1=e / float(ra), b0=o / float(ra) + x, speed=1.0)])
    # dois clipes do português NUNCA se sobrepõem: o Resolve cortaria um deles ao
    # importar ("Trimming item ... overlaps previous items") e um pedaço sumiria.
    # (O motor já crava essas trocas; isto é a última trava.) Divide no meio:
    # cada clipe continua sincronizado no pedaço que fica com ele.
    cl.sort(key=lambda c: c[0])
    prev = None
    for c in cl:
        if prev is not None and c[0] < prev[1]:
            if c[1] <= prev[1]:                        # inteiro dentro do anterior: sai
                c[1] = c[0]
                continue
            m = (c[0] + prev[1]) // 2
            prev[1], c[0] = max(prev[0], m), m
        prev = c
    for o, e, n, ch in cl:
        if e <= o:
            continue
        sp = ch["speed"]
        b_at = lambda t, ch=ch: ch["b0"] + (t - ch["a0"]) * ch["speed"]   # português (linha virtual) em t
        k, _ = sequencia.locate(parts, b_at((ch["a0"] + ch["a1"]) / 2))   # arquivo deste clipe
        st, Bk = parts[k]["start"], Bs[k]
        dur_k_fr = int(round(Bk["dur"] * rb))
        # 1º frame do português = o que corresponde ao frame EXATO da timeline
        # em que o clipe começa (não ao início teórico do trecho); arredonda para o
        # frame mais próximo, como o Resolve ("Nearest") faz com fps diferentes
        b_fr = lambda o: int(math.floor((b_at(float(Fraction(o) / ra)) - st) * float(rb) + 0.5 + 1e-7))   # noqa: E731
        b0 = b_fr(o)
        if b0 < 0:                                    # começa uma fração antes do arquivo: apara a
            o += math.ceil(-b0 / float(rb) / sp * float(ra))   # cabeça do clipe (não desloca nada)
            b0 = max(0, b_fr(o))
        if e <= o:
            continue
        b0 = min(dur_k_fr - 1, b0)
        cname = f"{n}  ({sequencia.label(k) if multi else 'português'} {tc(float(b0 / rb))})"
        # SEMPRE um clipe simples a 100%: o Resolve transforma clipe com <timeMap>
        # (ajuste de velocidade) em clipe COMPOSTO que começa no frame 0 do
        # arquivo — o português aparecia do começo, no lugar errado.
        # Velocidade diferente de 1 (raro, ex.: PAL) fica para aplicar à mão
        # (ver summary_text); o ponto de entrada já é o certo para isso.
        sp_m = max(1.0, sp)                            # quanto de material o clipe consome
        if b0 / rb + Fraction(e - o) / ra * Fraction(sp_m) > Bk["dur"]:   # não passa do fim do arquivo
            e = o + int((Fraction(dur_k_fr - b0) / rb) / Fraction(sp_m) * ra)
        if e <= o:
            continue
        xa.append(f'          <asset-clip ref="{asset_ids[k]}" lane="1" offset="{_t(o, ra)}" name={quoteattr(cname)} '
                  f'start="{_t(b0, rb)}" duration="{_t(e - o, ra)}" tcFormat="NDF"/>')

    # ---- (caixa "Sincronizar o áudio") CAMADA DE ÁUDIO editada: clipes só de áudio
    # dos próprios arquivos do português (lane -1, abaixo do original), cortados só
    # onde o som muda; a posição na timeline cai num frame e o ponto de entrada no
    # arquivo cai na AMOSTRA exata — é ele que faz o som bater
    xs, layer_info = [], []
    if layer:
        for n, pc in enumerate(som["pieces"], 1):
            k = pc["k"]
            Bk = Bs[k]
            sr_k = Bk["sr"] or 48000
            x = pc["off"] - parts[k]["start"]               # tB - tA no arquivo do português
            o, e = fa(pc["a0"]), fa(pc["a1"])
            o = max(o, math.ceil(-x * float(ra) - 1e-9))     # não começa antes do arquivo
            e = min(e, math.floor((Bk["dur"] - x) * float(ra) + 1e-9))   # nem passa do fim
            if e <= o:
                continue
            src = Fraction(int(round((float(Fraction(o) / ra) + x) * sr_k)), sr_k)
            lbl = sequencia.label(k) if multi else "português"
            xs.append(f'          <asset-clip ref="{asset_ids[k]}" lane="-1" offset="{_t(o, ra)}" '
                      f'name={quoteattr(f"SOM PT {n:03d}  ({lbl} {tc(float(src))})")} start="{_frac_s(src)}" '
                      f'duration="{_t(e - o, ra)}" srcEnable="audio" tcFormat="NDF"/>')
            layer_info.append(dict(o=o, e=e, k=k, src=float(src), path=parts[k]["path"]))

    def fmt_id(rate):
        return f'frameDuration="{_frac_s(1 / rate)}"'
    res_pt = []
    for k, (p, Bk) in enumerate(zip(parts, Bs)):
        res_pt.append(f'    <format id="{fmt_ids[k]}" name="Portugues{k + 1 if multi else ""}" {fmt_id(Bk["rate"])} '
                      f'width="{Bk["w"]}" height="{Bk["h"]}"/>')
    for k, (p, Bk) in enumerate(zip(parts, Bs)):
        res_pt.append(f'    <asset id="{asset_ids[k]}" name={quoteattr(Path(p["path"]).stem)} start="0s" '
                      f'duration="{_t(int(round(Bk["dur"] * Bk["rate"])), Bk["rate"])}" hasVideo="1" '
                      f'format="{fmt_ids[k]}"{_audio_attrs(Bk)}>\n'
                      f'      <media-rep kind="original-media" src={quoteattr(_url(p["path"]))}/>\n'
                      f'    </asset>')

    xml = f'''<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE fcpxml>
<fcpxml version="1.10">
  <resources>
    <format id="r1" name="Original" {fmt_id(ra)} width="{ia.get('w', A['w'])}" height="{ia.get('h', A['h'])}"/>
    <asset id="r3" name={quoteattr(Path(report.a).stem)} start="0s" duration="{_t(dur_a_fr, ra)}" hasVideo="1" format="r1"{_audio_attrs(A)}>
      <media-rep kind="original-media" src={quoteattr(_url(report.a))}/>
    </asset>
{chr(10).join(res_pt)}
  </resources>
  <library>
    <event name="luc_sync">
      <project name={quoteattr(name)}>
        <sequence format="r1" duration="{_t(dur_a_fr, ra)}" tcStart="0s" tcFormat="NDF" audioLayout="stereo" audioRate="48k">
          <spine>
            <asset-clip ref="r3" offset="0s" name={quoteattr("ORIGINAL - " + Path(report.a).stem)} start="0s" duration="{_t(dur_a_fr, ra)}" tcFormat="NDF">
{chr(10).join(xa + xs + xm)}
            </asset-clip>
          </spine>
        </sequence>
      </project>
    </event>
  </library>
</fcpxml>
'''
    fcpxml = out_path.with_name(out_path.name + ".fcpxml")      # (nome com pontos: não corta nada)
    fcpxml.write_text(xml, encoding="utf-8")

    # ---- EDL de marcadores coloridos (Resolve)
    nominal = round(float(ra))

    def tcode(frames):
        f = frames % nominal
        s = frames // nominal
        return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}:{f:02d}"
    lines = [f"TITLE: {name} - marcadores", "FCM: NON-DROP FRAME", ""]
    for n, (f, d, col, title, note) in enumerate(markers, 1):
        text = f"{title}: {note}".replace("|", "/").replace("\n", " ")
        lines.append(f"{n:03d}  001      V     C        {tcode(f)} {tcode(f + 1)} {tcode(f)} {tcode(f + 1)}  ")
        lines.append(f" |C:ResolveColor{col} |M:{text[:250]} |D:{d}")
        lines.append("")
    edl = out_path.parent / (out_path.name + "_marcadores.edl")
    edl.write_text("\n".join(lines), encoding="utf-8")
    # resultado da sincronia quadro a quadro (conform), se ela rodou
    qq = None
    cs = [sg["conform"] for sg in report.segments if sg.get("conform")]
    if cs and frame_level:
        qq = dict(decisive=sum(c["decisive"] for c in cs), wrong=sum(c["wrong"] for c in cs),
                  runs=sorted((r for c in cs for r in c["runs"]), key=lambda r: -r[2]),
                  clips=len(xa), fps_iguais=same_fps)
    drifts_left = [d for d in drifts if not (frame_level and report.segments[d[3]].get("pieces"))]
    return fcpxml, edl, dict(chunks=len(xa), markers=len(markers), drifts=len(drifts_left), marker_list=markers,
                             sync=sync, audio=audio, speed=speed, switches=switches, quadro=qq, som=som,
                             audio_layer=layer_info, flac=(som or {}).get("flac"), fps=float(ra), old=old,
                             pt_paths=[p["path"] for p in parts],
                             summary=summary_text(sync, drifts_left, audio, speed, switches, qq, som, len(parts),
                                                  len(layer_info), old))


def _sync_audio(report, chunks, speed, out_path, timeline_s, fps, flac, progress, cancel, log):
    """Sincronia do som (caixa marcada). Retorna o resultado de audio_sync.decide
    (+ flac = caminho do FLAC, se pedido) ou dict(skipped=motivo)."""
    if speed != 1.0:
        return dict(skipped="o português corre em outra velocidade que o original; aplique a velocidade no "
                            "Resolve (ver acima) e use o som dos clipes")
    import audio_sync as asy
    offs = {id(sg): c for sg, c in zip(report.segments, chunks)}
    log("Sincronizando o som do português (depois da imagem)…")
    meas = asy.measure(report, lambda sg: (lambda t, c=offs[id(sg)]: c["off"]), cancel, progress, fps)
    res = asy.decide(meas)
    if res["typical_all"] is None:
        return dict(skipped="não há som em comum entre o português e o original (nem música nem efeitos) para medir")
    if flac:
        f = out_path.with_name(out_path.name + "_audio_pt_sincronizado.flac")
        asy.render_flac(report, res["pieces"], f, int(math.ceil(timeline_s * asy.OUT_SR)), progress, cancel)
        res["flac"] = f
    return res


def _som_lines(som, nparts, nclips=0):
    if not som:
        return []
    if som.get("skipped"):
        return [f"Sincronia do SOM (caixa marcada) NÃO foi feita: {som['skipped']}. A timeline usa o som dos clipes."]
    typ = som["typical"]

    def atraso(x):
        return f"{abs(x) * 1000:.0f} ms {'atrasado' if x > 0 else 'adiantado'}"
    if nparts > 1 and len(typ) > 1:
        quanto = "; ".join(f"no {k + 1}º vídeo {atraso(v)}" for k, v in sorted(typ.items()))
    else:
        quanto = atraso(next(iter(typ.values())) if typ else som["typical_all"])
    out = [f"SOM sincronizado (caixa marcada): o som do português entra numa CAMADA DE ÁUDIO própria, abaixo do "
           f"original, em {nclips} clipe(s) só de áudio dos próprios arquivos do português — cortados só onde o som muda, "
           f"com o ponto de entrada na amostra exata. Ficam três camadas de áudio: o som do original, o som dos clipes do "
           f"português (com os cortes da imagem) e esta, sincronizada pelo som — deixe tocando só a que quiser. O som do "
           f"português estava {quanto} em relação à imagem (já corrigido nesta camada)."]
    if som.get("flac"):
        out.append(f"FLAC gerado: {Path(som['flac']).name} — o mesmo som num arquivo só, do tamanho da timeline "
                   f"(começa no 0 dela). Ele não entra na timeline.")
    extra = []
    if som["cuts"]:
        extra.append(f"{som['cuts']} ajuste(s) fino(s) dentro dos trechos, onde o próprio som mostrou que mudou")
    if som["unmeasured"]:
        tot = sum(b - a for a, b in som["unmeasured"])
        extra.append(f"{len(som['unmeasured'])} trecho(s) ({tot:.0f} s) sem som em comum para medir ficaram com o atraso típico")
    if extra:
        out.append("; ".join(extra).capitalize() + ".")
    if som["notes"]:
        out.append(f"{len(som['notes'])} ponto(s) do som para conferir de ouvido (marcador areia \"Som\").")
    return out


def summary_text(sync, drifts, audio, speed=1.0, switches=(), quadro=None, som=None, nparts=1, nclips=0,
                 old=False) -> str:
    """Resumo da qualidade da sincronia, para mostrar no painel."""
    lines = []
    if old:
        lines.append("Timeline do jeito anterior (old): um clipe do português por trecho, sem o corte quadro a quadro.")
    for t, txt in switches:
        lines.append(f"Em {tc(t)} da timeline: {txt[0].lower() + txt[1:]} (marcador lavanda).")
    if speed != 1.0:
        lines.append(f"ATENÇÃO: o português corre a {speed * 100:.3f}% da velocidade do original. Os clipes entram a 100% "
                     f"(o Resolve estraga clipe importado com velocidade). No Resolve, selecione todos os clipes do "
                     f"português (V2 e A2), botão direito > Alterar velocidade do clipe (tecla R) > {speed * 100:.3f}%, "
                     f"com \"Ripple Sequence\" DESLIGADO. A sincronia abaixo já conta com isso.")
    if quadro and quadro["decisive"]:
        ok = (1 - quadro["wrong"] / quadro["decisive"]) * 100
        lines.append(f"Sincronia conferida QUADRO A QUADRO: o português entrou em {quadro['clips']} clipes, cortado onde a "
                     f"sincronia muda; {ok:.1f}% dos frames com movimento mostram exatamente o frame certo do português"
                     + ("." if quadro["fps_iguais"] else
                        " (os outros ficam a 1 frame: o português tem outro fps e não tem frame para todo instante)."))
        if quadro["runs"]:
            r = quadro["runs"][0]
            lines.append(f"{len(quadro['runs'])} sequência(s) de 4+ frames continuam fora (a maior em {tc(r[0])}, "
                         f"{r[2]} frames): confira ali.")
    else:
        lines.append(f"Sincronia da timeline (português posicionado pela imagem): {sync['within1']:.0f}% do tempo dentro de "
                     f"1 frame, {sync['within2']:.0f}% dentro de 2 frames (pior ponto: {sync['worst_ms']:.0f} ms).")
    lines.append(f"{len(drifts)} faixa(s) azul(is) marcam onde passa de 2 frames — ali está escrito quanto mover."
                 if drifts else "Nenhuma faixa passa de 2 frames.")
    if audio and audio.get("typical_ms") is not None:
        t = audio["typical_ms"]
        lines.append(f"Conferência pelo áudio: a fala dublada entra em média {t:+.0f} ms em relação à fala original"
                     + (f"; {len(audio['flags'])} trecho(s) fogem desse padrão (marcador areia: conferir de ouvido)."
                        if audio["flags"] else "; nenhum trecho foge desse padrão."))
        if audio.get("others"):
            vals = list(audio["others"].values())
            med = float(np.median(vals))
            lines.append(f"Nos outros {len(vals)} capítulo(s) já analisados a média foi {med:+.0f} ms."
                         + (f" Este está {abs(t - med):.0f} ms {'mais atrasado' if t > med else 'mais adiantado'}: é possível "
                            f"que o áudio deste arquivo esteja deslocado em relação à própria imagem. Se soar fora, mova "
                            f"TODO o áudio em português {abs(t - med):.0f} ms {'para a esquerda' if t > med else 'para a direita'}."
                            if abs(t - med) >= 60 else " Este capítulo está dentro do normal."))
    lines += _som_lines(som, nparts, nclips)
    return "\n".join(lines)


def _frac_s(x: Fraction) -> str:
    x = Fraction(x)
    return f"{x.numerator}/{x.denominator}s" if x.denominator != 1 else f"{x.numerator}s"


def _audio_attrs(info):
    if not info["ch"]:
        return ""
    return f' hasAudio="1" audioSources="1" audioChannels="{info["ch"]}" audioRate="{info["sr"]}"'
