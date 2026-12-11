#!/usr/bin/env python3
"""
novela_sync — sincroniza duas versões do mesmo vídeo (ex.: dois masters de
um capítulo de novela) usando frames semelhantes.

Responde:
  * a versão B passa mais rápida/lenta que A? (ex.: PAL speedup de 4%)
  * quais trechos de A correspondem a quais trechos de B, com offset exato
  * o que existe só em A e só em B (cortes, aberturas, vinhetas, intervalos)

Etapas:
  1. Impressão digital: o ffmpeg decodifica cada vídeo a 5 fps em miniaturas
     cinza 64x36, gravadas num cache em disco (memmap -> quase zero de RAM).
     Faixas pretas são detectadas e cortadas; os cantos (logos de emissora)
     são ignorados; brilho/contraste são normalizados.
  2. Casamento: cada instante de A é comparado com TODOS de B, mas pela média
     de uma janela de ±2 amostras (~1 s) — um frame isolado é ambíguo, uma
     sequência não é. Feito em blocos para não estourar RAM.
  3. Geometria: os pares bons formam retas  tB = v·tA + offset. Estima-se a
     velocidade v, depois os trechos com offset constante, e as fronteiras de
     cada trecho são refinadas frame a frame.
  4. Verificação: em cada trecho, alguns pontos são conferidos em resolução
     real com o framecmp (SSIM etc.), o que dá precisão de 1 frame.

Uso:
  python novela_sync.py versaoA.mp4 versaoB.mkv
  python novela_sync.py A.mp4 B.mp4 --out sync.json --hw
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import resource
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import framecmp

THUMB_W, THUMB_H = 96, 54      # miniatura extraída pelo ffmpeg (folga p/ recortes)
FEAT_W, FEAT_H = 32, 18        # assinatura usada no casamento
CACHE = Path.home() / ".cache" / "novela_sync"
TAU = 0.6                      # similaridade mínima de um frame isolado


# --------------------------------------------------------------------------
# ffmpeg helpers
# --------------------------------------------------------------------------
def probe(path: str) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,sample_aspect_ratio:format=duration",
         "-of", "json", path], capture_output=True, text=True, check=True)
    d = json.loads(out.stdout)
    st = d["streams"][0]

    def rate(value):
        try:
            num, den = value.split("/")
            value = float(num) / float(den)
            return value if math.isfinite(value) and value > 0 else 0.0
        except (AttributeError, ValueError, ZeroDivisionError):
            return 0.0

    fps_expr = st.get("avg_frame_rate", "")
    fps = rate(fps_expr)
    if not fps:
        fps_expr = st.get("r_frame_rate", "")
        fps = rate(fps_expr)
    if not fps:
        raise ValueError(f"não consegui determinar o fps de {path}")
    sar = 1.0
    try:
        sn, sd = (int(x) for x in st.get("sample_aspect_ratio", "1:1").split(":"))
        sar = sn / sd if sn > 0 and sd > 0 else 1.0
    except ValueError:
        pass
    return dict(w=int(st["width"]), h=int(st["height"]), sar=sar, fps=fps,
                fps_expr=fps_expr, duration=float(d["format"]["duration"]))


def _run_ffmpeg(cmd: list[str], duration: float, label: str, progress=None) -> None:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        for line in proc.stdout:
            if line.startswith("out_time_us="):
                v = line.split("=", 1)[1].strip()
                if v.isdigit() and duration > 0:
                    frac = min(1.0, int(v) / 1e6 / duration)
                    if progress:
                        progress(frac)                 # pode levantar exceção para cancelar
                    else:
                        print(f"\r  extraindo {label}: {frac * 100:5.1f}%", end="", file=sys.stderr)
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    proc.wait()
    if not progress:
        print(file=sys.stderr)
    if proc.returncode:
        raise RuntimeError(proc.stderr.read())


def convert_fps(path: str, fps: float, progress=None, fps_expr: str | None = None) -> str:
    """Cria ao lado do original uma cópia FFV1 lossless na cadência pedida."""
    source = Path(path)
    info = probe(path)
    if abs(info["fps"] - fps) < 1e-6:
        return str(source)
    st = source.stat()
    rate = fps_expr or f"{fps:.12g}"
    key = hashlib.sha256(
        f"{source.resolve()}|{st.st_size}|{st.st_mtime_ns}|{rate}|ffv1-v1".encode()
    ).hexdigest()[:12]
    target = source.with_name(f"{source.stem}_fps{fps:.3f}_{key}.mkv")
    if target.exists():
        converted = probe(str(target))
        if abs(converted["fps"] - fps) / fps <= 1e-4:
            return str(target)
        raise RuntimeError(f"a cópia convertida já existe, mas tem fps inválido: {target}")

    tmp = target.with_name(f"{target.stem}.{os.getpid()}.{threading.get_ident()}.part.mkv")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
           "-progress", "pipe:1", "-nostats", "-i", path, "-map", "0:v:0", "-map", "0:a?",
           "-map", "0:s?", "-map_metadata", "0", "-map_chapters", "0", "-vf", f"fps={rate}",
           "-fps_mode", "passthrough", "-c:v", "ffv1", "-level", "3", "-c:a", "copy",
           "-c:s", "copy", "-f", "matroska", str(tmp)]
    try:
        _run_ffmpeg(cmd, info["duration"], source.name, progress)
        converted = probe(str(tmp))
        if abs(converted["fps"] - fps) / fps > 1e-4:
            raise RuntimeError(f"FFmpeg gerou {converted['fps']:.6f} fps; esperado {fps:.6f} fps")
        if (converted["w"], converted["h"]) != (info["w"], info["h"]):
            raise RuntimeError("a conversão alterou a resolução do vídeo")
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    if progress:
        progress(1.0)
    return str(target)


def _prune_cache(limit_bytes: int = 3 << 30) -> None:
    """Mantém o cache de miniaturas abaixo de ~3 GB (apaga os mais antigos)."""
    files = sorted(CACHE.glob("*.gray"), key=lambda f: f.stat().st_atime)
    total = sum(f.stat().st_size for f in files)
    for f in files[:-2]:
        if total <= limit_bytes:
            break
        total -= f.stat().st_size
        f.unlink(missing_ok=True)


def extract_thumbs(path: str, fps: float, info: dict, label: str, hw: bool = False, progress=None) -> np.memmap:
    """Miniaturas cinza do vídeo inteiro, em cache no disco (memmap)."""
    st = Path(path).stat()
    key = hashlib.sha1(f"{Path(path).resolve()}|{st.st_size}|{st.st_mtime}|{fps}|"
                       f"{THUMB_W}x{THUMB_H}".encode()).hexdigest()[:16]
    CACHE.mkdir(parents=True, exist_ok=True)
    raw = CACHE / f"{key}.gray"
    if not raw.exists():
        # arquivo temporário PRÓPRIO desta leitura: duas leituras do mesmo vídeo ao
        # mesmo tempo (duas janelas abertas, ou o mesmo arquivo dos dois lados) não
        # escrevem mais uma por cima da outra — antes isso podia embaralhar o cache
        tmp = CACHE / f"{key}.{os.getpid()}.{threading.get_ident()}.part"
        vf = f"fps={fps},scale={THUMB_W}:{THUMB_H}:flags=area,format=gray"
        base = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-progress", "pipe:1", "-nostats"]
        tail = ["-skip_loop_filter", "all", "-i", path, "-an", "-sn", "-dn", "-vf", vf, "-f", "rawvideo", str(tmp)]
        try:
            try:
                _run_ffmpeg(base + (["-hwaccel", "videotoolbox"] if hw else []) + tail,
                            info["duration"], label, progress)
            except RuntimeError:
                if not hw:
                    raise
                _run_ffmpeg(base + tail, info["duration"], label + " (sem hwaccel)", progress)
        except BaseException:
            tmp.unlink(missing_ok=True)                 # leitura cancelada/com erro: não deixa resto
            raise
        os.replace(tmp, raw)                            # só entra no cache depois de completa
        _prune_cache()
    if progress:
        progress(1.0)
    n = raw.stat().st_size // (THUMB_W * THUMB_H)
    return np.memmap(raw, dtype=np.uint8, mode="r", shape=(n, THUMB_H, THUMB_W))


def cache_usage() -> tuple[int, int]:
    """(nº de arquivos, bytes) do cache de miniaturas — inclui restos de leituras
    interrompidas (.part)."""
    files = [f for pat in ("*.gray", "*.part") for f in CACHE.glob(pat)] if CACHE.exists() else []
    size = 0
    for f in files:
        try:
            size += f.stat().st_size
        except OSError:
            pass
    return len(files), size


def clear_cache() -> tuple[int, int]:
    """Apaga TODO o cache de miniaturas. Só roda quando o usuário aperta o botão
    "Apagar cache…" (nunca sozinho). O histórico do atraso da fala
    (atraso_fala.json) e o log ficam. Retorna (arquivos apagados, bytes)."""
    n = size = 0
    if CACHE.exists():
        for pat in ("*.gray", "*.part"):
            for f in CACHE.glob(pat):
                try:
                    s = f.stat().st_size
                    f.unlink()
                    n, size = n + 1, size + s
                except OSError:
                    pass
    _src_fps_of.cache_clear()
    return n, size


def _src_fps(path: str) -> float:
    """fps do arquivo (lembrado por arquivo E tamanho/data: se outro vídeo for
    salvo com o mesmo nome, vale o do novo)."""
    try:
        st = os.stat(path)
    except OSError:
        return 0.0
    return _src_fps_of(path, st.st_size, st.st_mtime)


@functools.lru_cache(maxsize=64)
def _src_fps_of(path: str, size: int, mtime: float) -> float:
    try:
        f = probe(path)["fps"]
        return f if 1 < f < 121 else 0.0
    except Exception:                                  # noqa: BLE001
        return 0.0


def grab(path: str, t: float, nframes: int, box, margin: float,
         size=(384, 216), fps: float | None = None) -> np.ndarray:
    """Frames RGB a partir de t (seek preciso), recortados e reduzidos.
    O 1º frame entregue é SEMPRE o frame ceil(t·fps) do arquivo. (O ffmpeg
    descarta frames com tempo < t; pedindo exatamente no tempo de um frame, o
    arredondamento — tempos em ms no MKV, 4 casas no -ss — às vezes descartava
    esse frame e entregava o seguinte: 1 frame de erro em até 1/3 dos pedidos.
    Por isso o pedido vai meio frame antes.)
    E os seguintes são os frames do arquivo, um a um, sem repetir nem pular:
    "-fps_mode passthrough". Sem isso a saída bruta segue a regra de "fps
    constante" e, logo depois do salto, às vezes REPETIA um frame (vídeos de
    streaming): tudo o que vinha depois na sequência ficava 1 frame atrasado."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    x0, y0, w, h = x0 + w * margin, y0 + h * margin, w * (1 - 2 * margin), h * (1 - 2 * margin)
    vf = ((f"fps={fps}," if fps else "") + f"crop=iw*{w:.5f}:ih*{h:.5f}:iw*{x0:.5f}:ih*{y0:.5f},"
          f"scale={size[0]}:{size[1]}:flags=area,format=rgb24")
    t = max(0.0, t)
    src = 0.0 if fps else _src_fps(path)
    if src:
        t = max(0.0, (math.ceil(t * src - 1e-6) - 0.5) / src)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
           "-skip_loop_filter", "all", "-ss", f"{t:.4f}", "-i", path, "-frames:v", str(nframes),
           "-an", "-sn", "-vf", vf, "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"]
    data = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(data, np.uint8).reshape(-1, size[1], size[0], 3)


# --------------------------------------------------------------------------
# Assinaturas
# --------------------------------------------------------------------------
def _span(p: np.ndarray) -> tuple[int, int]:
    """Maior faixa contínua 'viva' de um perfil de variação temporal."""
    n = len(p)
    edge = max(1, n // 20)
    hi = float(np.median(p[n // 4: 3 * n // 4]))
    lo = float(min(np.median(p[:edge]), np.median(p[-edge:])))
    if hi < 6 or lo > 0.6 * hi:                       # sem faixas
        return 0, n
    ok = p >= (hi + lo) / 2
    best, cur, start, bstart = 0, 0, 0, 0
    for i, v in enumerate(ok):
        if v:
            if cur == 0:
                start = i
            cur += 1
            if cur > best:
                best, bstart = cur, start
        else:
            cur = 0
    if best < n * 0.4:
        return 0, n
    return bstart, bstart + best


def detect_bars(th: np.ndarray) -> tuple[float, float, float, float]:
    """Área útil (x0,y0,x1,y1 em fração). Faixas laterais/superiores são achadas
    pela VARIAÇÃO ao longo do tempo: faixa (preta, cinza, com logo ou marca
    d'água) quase não muda; a imagem da novela muda o tempo todo."""
    sub = np.asarray(th[:: max(1, len(th) // 400)], dtype=np.float32)
    h, w = sub.shape[1:]
    if len(sub) < 8:
        return (0.0, 0.0, 1.0, 1.0)
    # variação robusta (desvio absoluto mediano): fades/transições para preto,
    # que também escurecem as faixas, são poucos frames e não contam
    sd = np.median(np.abs(sub - np.median(sub, axis=0)), axis=0)
    c0, c1 = _span(np.median(sd, axis=0))
    r0, r1 = _span(np.median(sd, axis=1))
    return (c0 / w, r0 / h, c1 / w, r1 / h)


def features(th: np.ndarray, box, mask_corners: bool) -> tuple[np.ndarray, np.ndarray]:
    th_h, th_w = th.shape[1:]
    x0, y0 = round(box[0] * th_w), round(box[1] * th_h)
    x1, y1 = round(box[2] * th_w), round(box[3] * th_h)
    mask = np.ones((FEAT_H, FEAT_W), bool)
    if mask_corners:
        cw, ch = FEAT_W // 5, FEAT_H // 4
        for ys in (slice(0, ch), slice(-ch, None)):
            for xs in (slice(0, cw), slice(-cw, None)):
                mask[ys, xs] = False
    n = len(th)
    F = np.empty((n, int(mask.sum())), np.float32)
    for i in range(n):
        f = cv2.resize(np.asarray(th[i, y0:y1, x0:x1]), (FEAT_W, FEAT_H),
                       interpolation=cv2.INTER_AREA).astype(np.float32)[mask]
        F[i] = f - f.mean()
    std = np.sqrt((F * F).mean(axis=1))
    informative = std >= 4.0                      # descarta preto/tela lisa
    F /= np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-6)
    F[~informative] = 0
    return F, informative.astype(np.float32)


# --------------------------------------------------------------------------
# Casamento com contexto temporal
# --------------------------------------------------------------------------
def match(FA, wA, FB, wB, k: int = 2, chunk: int = 256, excl: int = 10):
    """Para cada amostra de A: melhor amostra de B, nota e 2ª melhor nota
    (fora de ±excl amostras), usando a média de uma janela de 2k+1."""
    NA, d = FA.shape
    NB = FB.shape[0]
    zA, zB = np.zeros((k, d), np.float32), np.zeros(k, np.float32)
    FAp, FBp = np.vstack([zA, FA, zA]), np.vstack([zA, FB, zA])
    wAp, wBp = np.concatenate([zB, wA, zB]), np.concatenate([zB, wB, zB])
    best = np.zeros(NA, np.int64)
    score = np.full(NA, -1.0, np.float32)
    second = np.full(NA, -1.0, np.float32)
    cols = np.arange(NB)
    for i0 in range(0, NA, chunk):
        i1 = min(NA, i0 + chunk)
        n = i1 - i0
        S = FAp[i0:i1 + 2 * k] @ FBp.T
        W = np.outer(wAp[i0:i1 + 2 * k], wBp).astype(np.float32)
        acc = np.zeros((n, NB), np.float32)
        wacc = np.zeros((n, NB), np.float32)
        for dd in range(-k, k + 1):
            acc += S[k + dd:k + dd + n, k + dd:k + dd + NB]
            wacc += W[k + dd:k + dd + n, k + dd:k + dd + NB]
        del S, W
        C = np.where(wacc >= k + 1, acc / np.maximum(wacc, 1), -1.0)
        del acc, wacc
        j1 = C.argmax(axis=1)
        best[i0:i1] = j1
        score[i0:i1] = C[np.arange(n), j1]
        C[np.abs(cols[None, :] - j1[:, None]) <= excl] = -1.0
        second[i0:i1] = C.max(axis=1)
        print(f"\r  casando: {i1 / NA * 100:5.1f}%", end="", file=sys.stderr)
    print(file=sys.stderr)
    return best, score, second


# --------------------------------------------------------------------------
# Geometria: velocidade, trechos, fronteiras
# --------------------------------------------------------------------------
@dataclass
class Segment:
    off: float                     # offset em amostras:  jB = v·iA + off
    members: np.ndarray            # amostras de A com casamento confiável
    start: int = 0                 # faixa de A coberta (amostras, inclusive)
    end: int = 0
    off_sec: float | None = None   # offset refinado em segundos
    t_start: float | None = None   # bordas refinadas no frame (segundos de A)
    t_end: float | None = None
    checks: list = field(default_factory=list)


def estimate_speed(i, j, rng) -> float:
    if len(i) < 20:
        return 1.0
    a, b = rng.integers(0, len(i), 60000), rng.integers(0, len(i), 60000)
    di, dj = (i[b] - i[a]).astype(float), (j[b] - j[a]).astype(float)
    ok = (di >= 20) & (di <= 900)
    s = dj[ok] / di[ok]
    s = s[(s > 0.8) & (s < 1.25)]
    if len(s) < 10:
        return 1.0
    hist, edges = np.histogram(s, bins=900, range=(0.8, 1.25))
    mode = edges[hist.argmax()] + 0.00025
    return float(np.median(s[np.abs(s - mode) < 0.003]))


def find_segments(best, score, second, v, thr, tol, min_members) -> list[Segment]:
    good = (score >= thr) & (score - second >= 0.02)
    idx = np.nonzero(good)[0]
    if len(idx) == 0:
        return []
    o = best[idx] - v * idx
    pad = 4
    om = np.median(np.lib.stride_tricks.sliding_window_view(
        np.pad(o, pad, mode="edge"), 2 * pad + 1), axis=1)
    runs = np.split(np.arange(len(idx)), np.nonzero(np.abs(np.diff(om)) > tol)[0] + 1)
    segs: list[Segment] = []
    for r in runs:
        mem = r[np.abs(o[r] - om[r]) <= tol]
        if len(mem) < min_members:
            continue
        med = float(np.median(o[mem]))
        if segs and abs(segs[-1].off - med) <= tol:          # mesmo trecho, só teve um buraco
            segs[-1].members = np.concatenate([segs[-1].members, idx[mem]])
        else:
            segs.append(Segment(med, idx[mem]))
    for s in segs:
        s.off = float(np.median(best[s.members] - v * s.members))
        s.start, s.end = int(s.members.min()), int(s.members.max())
    return segs


def refine_speed(segs, best) -> float:
    num = den = 0.0
    for s in segs:
        i = s.members.astype(float)
        j = best[s.members].astype(float)
        di, dj = i - i.mean(), j - j.mean()
        num += (di * dj).sum()
        den += (di * di).sum()
    return num / den if den else 1.0


def _line_sim(FA, wA, FB, wB, ii, v, off):
    j = np.rint(v * ii + off).astype(int)
    out = np.full(len(ii), -1.0)                  # fora de B: penaliza
    ok = (j >= 0) & (j < len(FB))
    a, b = ii[ok], j[ok]
    val = np.einsum("ij,ij->i", FA[a], FB[b])
    inf = (wA[a] > 0) & (wB[b] > 0)
    out[ok] = np.where(inf, val, TAU + 0.01)      # tela lisa: neutro, gruda no trecho
    return out - TAU


def extend_boundaries(segs, FA, wA, FB, wB, v) -> None:
    """Empurra as bordas de cada trecho até o ponto exato do corte (em amostras)."""
    NA = len(FA)
    for g in range(len(segs) + 1):
        p = segs[g - 1] if g > 0 else None
        q = segs[g] if g < len(segs) else None
        g0 = p.end + 1 if p else 0
        g1 = q.start if q else NA
        L = g1 - g0
        if L <= 0:
            continue
        ii = np.arange(g0, g1)
        P1 = np.concatenate([[0], np.cumsum(_line_sim(FA, wA, FB, wB, ii, v, p.off))]) if p else None
        S2 = np.concatenate([np.cumsum(_line_sim(FA, wA, FB, wB, ii, v, q.off)[::-1])[::-1], [0]]) if q else None
        k1 = int(np.flatnonzero(P1 == P1.max())[-1]) if p else 0
        k2 = int(S2.argmax()) if q else L
        if k1 > k2:
            k1 = k2 = int((P1 + S2).argmax())
        if p:
            p.end = g0 + k1 - 1
        if q:
            q.start = g0 + k2


# --------------------------------------------------------------------------
# Verificação em resolução real (precisão de frame)
# --------------------------------------------------------------------------
def verify(seg, a, b, infoA, infoB, fps, v, boxA, boxB, margin, points=5, n_seq=8) -> None:
    mem = np.sort(seg.members)
    picks = mem[np.linspace(0, len(mem) - 1, points + 2)[1:-1].astype(int)]
    """Mede o offset com precisão sub-frame: n_seq frames seguidos de A são
    comparados com uma janela de B; o pico da curva de SSIM de cada um é
    interpolado (parábola) e o offset final é a mediana."""
    fa_, fb_ = infoA["fps"], infoB["fps"]
    offs = []
    work = 256
    for i in picks:
        tA0 = math.ceil(i / fps * fa_ - 1e-6) / fa_                 # frame real de A
        a_frames = grab(a, tA0, n_seq, boxA, margin)
        if not len(a_frames):
            continue
        tA = tA0 + np.arange(len(a_frames)) / fa_
        b_from = max(0.0, v * tA[0] + seg.off / fps - 0.5)
        nwin = int(math.ceil((v * (tA[-1] - tA[0]) + 1.0) * fb_)) + 1
        b_frames = grab(b, b_from, nwin, boxB, margin)
        if len(b_frames) < 3:
            continue
        tB = math.ceil(b_from * fb_ - 1e-6) / fb_ + np.arange(len(b_frames)) / fb_
        fbs = [framecmp.prepare(Image.fromarray(fr), work) for fr in b_frames]
        local, best_mid = [], None
        for k, fr in enumerate(a_frames):
            fa = framecmp.prepare(Image.fromarray(fr), work)
            res = [framecmp.compare(fa, fb) for fb in fbs]
            y = np.array([r.ssim for r in res])
            m = int(y.argmax())
            if k == len(a_frames) // 2:
                best_mid = (res[m], tB[m], tA[k])
            if y[m] < 0.5:
                continue
            frac = 0.0
            if 0 < m < len(y) - 1:                               # pico sub-frame
                den = y[m - 1] - 2 * y[m] + y[m + 1]
                if den < 0:
                    frac = float(np.clip(0.5 * (y[m - 1] - y[m + 1]) / den, -0.5, 0.5))
            local.append(tB[m] + frac / fb_ - v * tA[k])
        if best_mid is None:
            continue
        r, tb, ta = best_mid
        seg.checks.append(dict(a=round(ta, 3), b=round(tb, 3), ssim=r.ssim,
                               status=match_status(r.ssim),
                               framecmp_verdict=r.verdict, color_diff=r.color_diff))
        if local:
            offs.append(float(np.median(local)))
    seg.off_sec = float(np.median(offs)) if offs else seg.off / fps


def match_status(ssim: float) -> str:
    # Para sincronizar importa a ESTRUTURA (SSIM); cor/brilho podem diferir entre masters.
    return "confirmado" if ssim >= 0.90 else "provável" if ssim >= 0.70 else "duvidoso"


def refine_edge(seg, side, a, b, infoA, infoB, fps, v, boxA, boxB, margin,
                half: float = 0.45, ok_ssim: float = 0.6) -> None:
    """Acha o frame exato onde o trecho começa/termina (o corte)."""
    off = seg.off_sec
    t0 = seg.start / fps if side == "start" else (seg.end + 1) / fps
    fa_, fb_ = infoA["fps"], infoB["fps"]
    a_from = max(0.0, t0 - half)
    a_frames = grab(a, a_from, int(2 * half * fa_) + 1, boxA, margin, size=(192, 108))
    if not len(a_frames):
        return
    tA = math.ceil(a_from * fa_ - 1e-6) / fa_ + np.arange(len(a_frames)) / fa_
    b_from = max(0.0, v * tA[0] + off - 0.1)
    b_frames = grab(b, b_from, int((v * (tA[-1] - tA[0]) + 0.2) * fb_) + 2, boxB, margin, size=(192, 108))
    if not len(b_frames):
        return
    tB = math.ceil(b_from * fb_ - 1e-6) / fb_ + np.arange(len(b_frames)) / fb_
    ok = np.zeros(len(tA), bool)
    for k, t in enumerate(tA):
        m = int(np.abs(tB - (v * t + off)).argmin())
        if abs(tB[m] - (v * t + off)) > 0.75 / fb_:
            continue                                     # fora da janela de B
        fa = framecmp.prepare(Image.fromarray(a_frames[k]), 192)
        ok[k] = framecmp.compare(fa, framecmp.prepare(Image.fromarray(b_frames[m]), 192)).ssim >= ok_ssim
    pairs = ok[:-1] & ok[1:]                             # 2 frames seguidos = sem ruído
    if not pairs.any():
        return
    if side == "start":
        seg.t_start = float(tA[int(np.argmax(pairs))])
    else:
        seg.t_end = float(tA[len(pairs) - int(np.argmax(pairs[::-1]))] + 1 / fa_)


# --------------------------------------------------------------------------
# Relatório
# --------------------------------------------------------------------------
def tc(t: float) -> str:
    if -0.0005 < t < 0:                      # arredondamento: não mostra "-00:00:00.000"
        t = 0.0
    sign = "-" if t < 0 else ""
    t = abs(t)
    return f"{sign}{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{t % 60:06.3f}"


def speed_note(v: float) -> str:
    known = {25 / 24: "PAL speedup (24→25 fps)", 24 / 25: "PAL slowdown (25→24 fps)",
             25 / 23.976: "PAL speedup (23,976→25 fps)", 23.976 / 25: "PAL slowdown (25→23,976 fps)",
             1001 / 1000: "NTSC 1000/1001", 1000 / 1001: "NTSC 1000/1001"}
    if abs(v - 1) < 0.0005:
        return "mesma velocidade"
    rate = 1 / v
    for r, name in known.items():
        if abs(rate - r) < 0.003:
            return f"B passa {abs(rate - 1) * 100:.2f}% {'mais rápido' if rate > 1 else 'mais devagar'} — provável {name}"
    return f"B passa {abs(rate - 1) * 100:.2f}% {'mais rápido' if rate > 1 else 'mais devagar'}"


def complement(intervals, total):
    out, cur = [], 0.0
    for s, e in sorted(intervals):
        if s - cur > 0.25:
            out.append((cur, s))
        cur = max(cur, e)
    if total - cur > 0.25:
        out.append((cur, total))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Sincroniza duas versões de um vídeo por frames semelhantes.")
    p.add_argument("a", help="versão A (referência)")
    p.add_argument("b", help="versão B")
    p.add_argument("--fps", type=float, default=5.0, help="amostras por segundo para a assinatura (padrão 5)")
    p.add_argument("--thr", type=float, default=0.80, help="nota mínima de casamento (0-1)")
    p.add_argument("--min-seg", type=float, default=2.0, help="duração mínima de um trecho, em segundos")
    p.add_argument("--margin", type=float, default=0.12, help="margem ignorada na verificação (logos)")
    p.add_argument("--no-corner-mask", action="store_true", help="não ignora os cantos na assinatura")
    p.add_argument("--no-verify", action="store_true", help="pula a verificação em resolução real")
    p.add_argument("--hw", action="store_true", help="decodifica com VideoToolbox (mais rápido no Mac)")
    p.add_argument("--out", help="arquivo JSON de saída")
    args = p.parse_args()

    t0 = time.time()
    infoA, infoB = probe(args.a), probe(args.b)
    TA = extract_thumbs(args.a, args.fps, infoA, "A", args.hw)
    TB = extract_thumbs(args.b, args.fps, infoB, "B", args.hw)
    boxA, boxB = detect_bars(TA), detect_bars(TB)
    FA, wA = features(TA, boxA, not args.no_corner_mask)
    FB, wB = features(TB, boxB, not args.no_corner_mask)

    best, score, second = match(FA, wA, FB, wB)
    min_members = max(3, int(args.min_seg * args.fps * 0.5))
    good = (score >= args.thr) & (score - second >= 0.02)
    gi = np.nonzero(good)[0]
    v = estimate_speed(gi, best[gi], np.random.default_rng(0))
    segs = find_segments(best, score, second, v, args.thr, 1.5, min_members)
    if segs:
        v = refine_speed(segs, best)
        segs = find_segments(best, score, second, v, args.thr, 1.5, min_members)
    if not segs:
        sys.exit("Nenhum trecho em comum encontrado. Os vídeos são mesmo do mesmo conteúdo?")
    extend_boundaries(segs, FA, wA, FB, wB, v)

    if not args.no_verify:
        for n, s in enumerate(segs, 1):
            print(f"\r  verificando trecho {n}/{len(segs)}", end="", file=sys.stderr)
            verify(s, args.a, args.b, infoA, infoB, args.fps, v, boxA, boxB, args.margin)
        for n, s in enumerate(segs, 1):
            print(f"\r  refinando bordas {n}/{len(segs)}", end="", file=sys.stderr)
            for side in ("start", "end"):
                refine_edge(s, side, args.a, args.b, infoA, infoB, args.fps, v, boxA, boxB, args.margin)
        print(file=sys.stderr)

    # ---------- relatório ----------
    f = args.fps
    durA, durB = len(TA) / f, len(TB) / f
    rows, covA, covB = [], [], []
    for s in segs:
        off = s.off_sec if s.off_sec is not None else s.off / f
        a0 = s.t_start if s.t_start is not None else s.start / f
        a1 = s.t_end if s.t_end is not None else (s.end + 1) / f
        b0, b1 = v * a0 + off, v * a1 + off
        covA.append((a0, a1))
        covB.append((max(0, b0), min(durB, b1)))
        ss = [c["ssim"] for c in s.checks]
        rows.append(dict(a_start=round(a0, 3), a_end=round(a1, 3), b_start=round(b0, 3),
                         b_end=round(b1, 3), offset=round(off, 4),
                         min_ssim=round(min(ss), 4) if ss else None, checks=s.checks))

    print(f"\nA: {args.a}  ({tc(infoA['duration'])}, {infoA['w']}x{infoA['h']} @ {infoA['fps']:.3f} fps)")
    print(f"B: {args.b}  ({tc(infoB['duration'])}, {infoB['w']}x{infoB['h']} @ {infoB['fps']:.3f} fps)")
    print(f"\nVelocidade: tB = {v:.5f} × tA + offset   ({speed_note(v)})")
    print(f"\n{'#':>3}  {'A início':>12} {'A fim':>12}   {'B início':>12} {'B fim':>12}   {'offset':>9}  verificação")
    for n, r in enumerate(rows, 1):
        chk = "—"
        if r["checks"]:
            chk = f"{match_status(r['min_ssim'])}  (SSIM mín. {r['min_ssim']:.3f})"
        print(f"{n:>3}  {tc(r['a_start'])} {tc(r['a_end'])}   {tc(r['b_start'])} {tc(r['b_end'])}   "
              f"{r['offset']:+9.3f}  {chk}")
    onlyA, onlyB = complement(covA, durA), complement(covB, durB)
    print("\nSó em A (cortado em B):" if onlyA else "\nSó em A: nada")
    for s_, e_ in onlyA:
        print(f"     {tc(s_)} → {tc(e_)}   ({e_ - s_:.1f} s)")
    print("Só em B (extra em B):" if onlyB else "Só em B: nada")
    for s_, e_ in onlyB:
        print(f"     {tc(s_)} → {tc(e_)}   ({e_ - s_:.1f} s)")

    out = args.out or f"{Path(args.a).stem}__{Path(args.b).stem}.sync.json"
    Path(out).write_text(json.dumps(dict(
        a=args.a, b=args.b, speed=v, segments=rows,
        only_in_a=[dict(start=round(s_, 3), end=round(e_, 3)) for s_, e_ in onlyA],
        only_in_b=[dict(start=round(s_, 3), end=round(e_, 3)) for s_, e_ in onlyB],
        note="tB = speed * tA + offset, válido dentro de cada segmento"), indent=2, ensure_ascii=False))
    ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024 if sys.platform == "darwin" else 1024)
    print(f"\nMapa salvo em {out}   |   {time.time() - t0:.1f} s, pico de RAM {ram:.0f} MB")


if __name__ == "__main__":
    main()
