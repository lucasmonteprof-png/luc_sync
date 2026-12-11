#!/usr/bin/env python3
"""
Gera pares de vídeos sintéticos com diferenças CONHECIDAS (gabarito), para
testar o comparador sem depender de capítulos reais.

    python3 testes/gerar_sinteticos.py PASTA

curto/  (3 min)  A: 640x360 @ 29,97 com logo no canto.
                 B: 640x480 @ 25 com faixas pretas, imagem 4% mais rápida,
                    cor/brilho diferentes, outro logo, 8 s de abertura própria,
                    e a cena de A[60 s, 75 s) cortada.
                 Gabarito: extra no início do português 8,0 s; cena cortada
                 A[60,027; 75,008); velocidade 0,96154.
medio/  (12 min) A: 640x360 @ 25.  B: 960x540 @ 25 (maior), 6 s inseridos
                 em 7:10 e os últimos 20 s do original cortados.
                 Gabarito: trecho extra de 6,0 s em 7:10,000; final cortado
                 a partir de 11:40,000. (A × A deve dar "bate do início ao fim".)

Português em DOIS vídeos (o original junta o fim de um capítulo com o começo
do seguinte), frames exatos (29,97 fps), A em MP4 e o português em MKV:
capitulos/ (6 min) B1 = abertura (150 frames) + A[0, 5694) + chamada do
                 próximo capítulo (cenas de A[7500..] e A[9000..], 180 frames)
                 + vinheta (120). B2 = a mesma abertura (150) + resumo (cenas
                 de A[3000..] e A[4500..], 240) + A[5694, 10789) + créditos (150).
                 Gabarito: troca de vídeo em A = 5694 frames (3:09,989), o 2º
                 vídeo entra no frame 390 (0:13,013); extra no início 5,0 s;
                 na passagem, 10,0 s no fim do 1º e 13,0 s no começo do 2º;
                 extra no final 5,0 s. A chamada e o resumo NÃO podem ser usados.
divisa/   (3 min) B1 = A[0, 3119), B2 = A[3119, 5394): cortados no meio de
                 uma cena, nada entre eles. Gabarito: troca de vídeo em A =
                 3119 frames (1:44,071), 2º vídeo entra no frame 0, nenhum
                 problema; os clipes encostam sem perder nem repetir frame.

    python3 testes/gerar_sinteticos.py PASTA [curto medio capitulos divisa quadro cadencia som]

som/      (3 min) com SOM: ver a função som() — gabarito da sincronia do áudio.
"""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

W, H = 640, 360


def scenes(seed, total):
    rng = np.random.default_rng(seed)
    t, out = 0.0, []
    while t < total:
        d = float(rng.uniform(3, 9))
        tex = cv2.resize(rng.integers(0, 255, (6, 10, 3)).astype(np.uint8), (W, H), interpolation=cv2.INTER_CUBIC)
        shapes = [(rng.uniform(0, W), rng.uniform(0, H), rng.uniform(-60, 60), rng.uniform(-40, 40),
                   int(rng.uniform(15, 70)), tuple(int(c) for c in rng.integers(0, 255, 3))) for _ in range(7)]
        out.append((t, t + d, tex, shapes))
        t += d
    return out


def render(sc, t):
    for s0, s1, tex, shapes in sc:
        if s0 <= t < s1:
            break
    img = tex.copy()
    dt = t - s0
    for x, y, vx, vy, r, c in shapes:
        cv2.circle(img, (int((x + vx * dt) % W), int((y + vy * dt) % H)), r, c, -1)
    cv2.putText(img, f"{int(t * 10)}", (250, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    return img


def write(path, fps, size, nframes, fn, crf, audio=None, aoff=0.0):
    """audio = WAV para juntar (AAC); aoff = o som começa aoff s depois da imagem no arquivo."""
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-"]
    if audio:
        cmd += ["-itsoffset", f"{aoff:.6f}", "-i", str(audio), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k"]
    p = subprocess.Popen(cmd + ["-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", str(path)],
                         stdin=subprocess.PIPE)
    for k in range(nframes):
        p.stdin.write(fn(k / fps).tobytes())
    p.stdin.close()
    p.wait()


def curto(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    main, intro = scenes(1, 181), scenes(99, 9)

    def fa(t):
        img = render(main, t)
        cv2.putText(img, "TV1", (560, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)
        return img

    def fb(tb):
        if tb < 8:
            c = render(intro, tb)
        else:
            tc = (tb - 8) * 1.04
            if tc >= 60:
                tc += 15
            c = render(main, tc)
        c = np.clip(c.astype(np.float32) * [0.85, 0.95, 1.05] + 18, 0, 255).astype(np.uint8)
        img = np.zeros((480, 640, 3), np.uint8)
        img[60:420] = c
        cv2.putText(img, "CANAL 2", (20, 400), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        return img
    write(out / "A.mp4", 30000 / 1001, (640, 360), int(180 * 30000 / 1001), fa, 18)
    write(out / "B.mp4", 25, (640, 480), int((8 + 165 / 1.04) * 25), fb, 30)


def medio(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    main, intro = scenes(7, 725), scenes(55, 9)

    def fa(t):
        img = render(main, t)
        cv2.putText(img, "TV1", (560, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)
        return img

    def fb(tb):
        c = render(intro, tb - 430) if 430 <= tb < 436 else render(main, tb if tb < 430 else tb - 6)
        return cv2.resize(c, (960, 540))
    write(out / "A.mp4", 25, (640, 360), 720 * 25, fa, 20)
    write(out / "B.mp4", 25, (960, 540), 706 * 25, fb, 26)


FPS_NTSC = 30000 / 1001


def _pt_look(img, size):
    """Cara de cópia brasileira: outra cor, outro tamanho, outro logo."""
    img = np.clip(img.astype(np.float32) * [0.9, 1.0, 1.08] + 10, 0, 255).astype(np.uint8)
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    cv2.putText(img, "BR", (20, size[1] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    return img


def _write_seq(path, seq, size, content, extra):
    """seq = [(tipo, i)]: ("A", i) = frame i do original; senão cena própria."""
    def fn(t):
        kind, i = seq[min(len(seq) - 1, int(round(t * FPS_NTSC)))]
        img = content(i) if kind == "A" else render(extra[kind], i / FPS_NTSC)
        return _pt_look(img, size)
    write(path, FPS_NTSC, size, len(seq), fn, 26)


def capitulos(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    main = scenes(21, 365)
    extra = dict(intro=scenes(77, 10), end=scenes(88, 6), cred=scenes(99, 7))
    NA, S = 10789, 5694
    content = lambda i: render(main, i / FPS_NTSC)               # noqa: E731

    def fa(t):
        img = content(int(round(t * FPS_NTSC)))
        cv2.putText(img, "TV1", (560, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)
        return img
    A = lambda r: [("A", i) for i in r]                          # noqa: E731
    seq1 = [("intro", j) for j in range(150)] + A(range(S)) + A(range(7500, 7590)) + A(range(9000, 9090)) \
        + [("end", j) for j in range(120)]
    seq2 = [("intro", j) for j in range(150)] + A(range(3000, 3120)) + A(range(4500, 4620)) + A(range(S, NA)) \
        + [("cred", j) for j in range(150)]
    write(out / "A.mp4", FPS_NTSC, (640, 360), NA, fa, 18)
    _write_seq(out / "B1.mkv", seq1, (854, 480), content, extra)
    _write_seq(out / "B2.mkv", seq2, (854, 480), content, extra)


def divisa(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    main = scenes(31, 185)
    NA, S = 5394, 3119
    content = lambda i: render(main, i / FPS_NTSC)               # noqa: E731

    def fa(t):
        img = content(int(round(t * FPS_NTSC)))
        cv2.putText(img, "TV1", (560, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)
        return img
    write(out / "A.mp4", FPS_NTSC, (640, 360), NA, fa, 18)
    _write_seq(out / "B1.mkv", [("A", i) for i in range(S)], (960, 540), content, {})
    _write_seq(out / "B2.mkv", [("A", i) for i in range(S, NA)], (960, 540), content, {})


def _mov_scene(seed):
    """Imagem com MUITO movimento (textura em blocos rolando 5 px por frame):
    frames vizinhos são bem diferentes — dá para conferir quadro a quadro."""
    rng = np.random.default_rng(seed)
    tex = cv2.resize(rng.integers(0, 255, (40, 160, 3)).astype(np.uint8), (2560, 640), interpolation=cv2.INTER_NEAREST)
    main = scenes(seed + 1, 200)

    def frame(i, fps):
        x = int(i * 5 * 30 / fps) % 1920                   # 150 px/s, em qualquer fps
        img = np.ascontiguousarray(tex[140:500, x:x + 640]).copy()
        over = render(main, i / fps)
        img = (0.6 * img + 0.4 * over).astype(np.uint8)
        cv2.putText(img, f"{i}", (20, 340), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        return img
    return frame


def quadro(out: Path):
    """Mesmo fps (29,97), português com frames PERDIDOS e REPETIDOS como numa
    captura de TV. Gabarito (frames do original): até 900 o português = original;
    perde o frame 900 (daí em diante 1 frame adiantado); repete o 1800 (volta a 0);
    perde 2400 e 2401 (2 frames adiantado até o fim)."""
    out.mkdir(parents=True, exist_ok=True)
    fr = _mov_scene(41)
    NA = 2700
    seq = [i for i in range(NA) if i not in (900, 2400, 2401)]
    seq.insert(seq.index(1800), 1800)
    write(out / "A.mp4", FPS_NTSC, (640, 360), NA, lambda t: fr(int(round(t * FPS_NTSC)), FPS_NTSC), 18)
    write(out / "B.mkv", FPS_NTSC, (854, 480), len(seq),
          lambda t: _pt_look(fr(seq[min(len(seq) - 1, int(round(t * FPS_NTSC)))], FPS_NTSC), (854, 480)), 24)


def cadencia(out: Path):
    """Original 30 fps, português 25 fps (conversão que descarta 1 de cada 6
    frames, como a captura da TLN). Gabarito: o frame k do português mostra o
    instante k/25 do original, EXCETO de 40 s a 44 s, onde mostra 1 frame (1/30 s)
    mais antigo — a timeline tem que cortar ali para continuar no frame certo."""
    out.mkdir(parents=True, exist_ok=True)
    fr = _mov_scene(43)
    write(out / "A.mp4", 30, (640, 360), 2700, lambda t: fr(int(round(t * 30)), 30), 18)

    def fb(t):
        k = int(round(t * 25))
        i = int(round(k * 30 / 25)) - (1 if 1000 <= k < 1100 else 0)
        return _pt_look(fr(i, 30), (854, 480))
    write(out / "B.mkv", 25, (854, 480), 2250, fb, 24)


SRA = 48000


def _efeitos(seed, dur):
    """"Efeitos": batidas e estalos (ruído largo com decaimento rápido) em instantes aleatórios."""
    rng = np.random.default_rng(seed)
    n = int(dur * SRA)
    out = np.zeros(n, np.float32)
    t = 0.0
    while True:
        t += rng.exponential(0.45)
        if t >= dur:
            return out
        L, i = int(rng.uniform(0.03, 0.15) * SRA), int(t * SRA)
        env = np.exp(-np.arange(L) / (rng.uniform(0.01, 0.05) * SRA))
        m = min(L, n - i)
        out[i:i + m] += (rng.standard_normal(L) * env * rng.uniform(0.3, 1.0))[:m].astype(np.float32)


def _musica(seed, dur):
    """"Música": notas com harmônicos + uma parte ruidosa (cordas/pratos)."""
    rng = np.random.default_rng(seed)
    n = int(dur * SRA)
    out = np.zeros(n, np.float32)
    t = 0.0
    while t < dur:
        d = rng.uniform(0.2, 0.8)
        i0, i1 = int(t * SRA), min(n, int((t + d) * SRA))
        tt = np.arange(i1 - i0) / SRA
        f0 = 110 * 2 ** (rng.integers(0, 36) / 12)
        env = np.minimum(1, tt / 0.01) * np.exp(-tt / (0.6 * d))
        tone = sum(0.6 ** h * np.sin(2 * np.pi * f0 * (h + 1) * tt + rng.uniform(0, 6.3)) for h in range(6))
        out[i0:i1] += ((tone + 0.4 * rng.standard_normal(i1 - i0)) * env).astype(np.float32)
        t += d
    return out


def _fala(seed, dur):
    """"Fala": ruído na faixa da voz com sílabas e pausas (cada idioma, uma semente)."""
    rng = np.random.default_rng(seed)
    n = int(dur * SRA)
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SRA)
    X[(f < 200) | (f > 3500)] = 0
    x = np.fft.irfft(X, n)
    x /= x.std()
    env = np.zeros(n)
    t = 0.0
    while t < dur:
        if rng.random() < 0.15:
            t += rng.uniform(0.3, 1.2)
            continue
        d = rng.uniform(0.12, 0.3)
        i0, i1 = int(t * SRA), min(n, int((t + d) * SRA))
        env[i0:i1] = np.sin(np.pi * np.arange(i1 - i0) / max(1, i1 - i0))
        t += d
    return (x * env).astype(np.float32)


def _wav(path, x):
    import wave
    x = np.clip(x / max(1e-9, np.abs(x).max()) * 0.8, -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SRA)
        w.writeframes(np.repeat((x * 32767).astype("<i2")[:, None], 2, 1).tobytes())


def som(out: Path):
    """SOM. Original 30 fps (MP4) com música + efeitos + fala em espanhol;
    português em DOIS vídeos 25 fps (MKV) com a MESMA música e efeitos, outra
    fala, e o som fora do lugar como numa captura de TV:
      B1 = 6 s de abertura própria + A[0, 100 s). Som do conteúdo 104 ms atrasado
           em relação à imagem e o arquivo ainda guarda o som começando 40 ms
           depois da imagem: total +144 ms. De A 40 s a 60 s o som INTEIRO está
           42 ms mais cedo (+102 ms).
      B2 = 3 s de vinheta + A[100 s, 180 s). Som +80 ms. De A 130 s a 150 s uma cena
           "só de música" em que a MÚSICA foi posta 132 ms mais cedo na mixagem
           (−52 ms); os efeitos continuam em +80 ms.
    Gabarito: som do 1º vídeo +144 ms (e +102 ms de A 40 a 60 s, marcador
    "deslocado"); 2º vídeo +80 ms o tempo todo (A 130–150 s: "dois sons", fica +80).
    O WAV gerado tem que bater com o som do original em 0 ms."""
    out.mkdir(parents=True, exist_ok=True)
    fr = _mov_scene(51)
    intro, vin = scenes(52, 8), scenes(53, 5)
    T = 181.0
    e, m, fes = _efeitos(61, T), _musica(62, T), _fala(63, T)
    t = np.arange(int(T * SRA)) / SRA
    we = np.where((t >= 130) & (t < 150), 0.4, 1.0).astype(np.float32)
    wm = np.where((t >= 130) & (t < 150), 2.5, 1.0).astype(np.float32)
    e, m = e * we, m * wm
    nA = int(180 * SRA)
    _wav(out / "a.wav", 0.5 * e[:nA] + 0.3 * m[:nA] + 0.5 * fes[:nA])

    def pt_audio(dur, lead, c0, d_e, d_m, own_seed):
        """Som do português: u < lead = abertura própria; depois o conteúdo do instante
        c0 + (u - lead), com efeitos atrasados d_e(u) e música d_m(u) (segundos)."""
        n = int(dur * SRA)
        u = np.arange(n) / SRA
        x = 0.5 * _fala(own_seed, dur)
        L = int(lead * SRA)
        x[:L] += 0.3 * _musica(own_seed + 1, lead)[:L] + 0.3 * _efeitos(own_seed + 2, lead)[:L]
        ie = np.round((c0 + u - lead - d_e(u)) * SRA).astype(int)
        im = np.round((c0 + u - lead - d_m(u)) * SRA).astype(int)
        ok = (u >= lead) & (ie >= 0) & (ie < len(e)) & (im >= 0) & (im < len(m))
        x[ok] += 0.5 * e[ie[ok]] + 0.3 * m[im[ok]]
        return x
    d1 = lambda u: np.where((u >= 46.08) & (u < 66.08), 0.062, 0.104)              # noqa: E731
    _wav(out / "b1.wav", pt_audio(106.0, 6.0, 0.0, d1, d1, 71))
    d2e = lambda u: np.full_like(u, 0.080)                                         # noqa: E731
    d2m = lambda u: np.where((u >= 33.08) & (u < 53.08), 0.080 - 0.132, 0.080)     # noqa: E731
    _wav(out / "b2.wav", pt_audio(83.0, 3.0, 100.0, d2e, d2m, 81))

    def fa(tt):
        return fr(int(round(tt * 30)), 30)

    def fb(lead, c0, own):
        def f(tt):
            k = int(round(tt * 25))
            if k < lead * 25:
                return _pt_look(render(own, k / 25), (854, 480))
            return _pt_look(fr(int(round((c0 + k / 25 - lead) * 30)), 30), (854, 480))
        return f
    write(out / "A.mp4", 30, (640, 360), 180 * 30, fa, 18, audio=out / "a.wav")
    write(out / "B1.mkv", 25, (854, 480), 106 * 25, fb(6.0, 0.0, intro), 24, audio=out / "b1.wav", aoff=0.040)
    write(out / "B2.mkv", 25, (854, 480), 83 * 25, fb(3.0, 100.0, vin), 24, audio=out / "b2.wav")
    for f in ("a.wav", "b1.wav", "b2.wav"):
        (out / f).unlink()


if __name__ == "__main__":
    base = Path(sys.argv[1])
    cases = sys.argv[2:] or ["curto", "medio", "capitulos", "divisa"]
    for name in cases:
        globals()[name](base / name)
    print("ok:", base, cases)
