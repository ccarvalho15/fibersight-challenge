from pathlib import Path
import time
import warnings

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft

from config import BLOCK, CACHE, GOOD, MAX_SHIFT, MIN_USABLE_PER_TIME, POS_START, R_MIN


def estimate_shift_block(
    spec: np.ndarray, ref: np.ndarray, max_shift: int = MAX_SHIFT
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

    # Estimar um lag e o respetivo r de Pearson por instante para um bloco de posições.
    spec = np.asarray(spec, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)

    # Subtrair a média a cada espectro para que a correlação seja um r de Pearson.
    spec = spec - spec.mean(axis=1, keepdims=True)
    ref = ref - ref.mean()

    norm_spec = np.linalg.norm(spec, axis=1)
    norm_ref = np.linalg.norm(ref)

    n_times = spec.shape[0]
    if norm_ref == 0:
        # Uma referência plana não tem correlação definida.
        nan = np.full(n_times, np.nan, dtype=np.float32)
        return nan, nan.copy(), nan.copy(), np.zeros(n_times, dtype=bool)

    # Correlação cruzada via FFT: irfft(FFT(spec) * conj(FFT(ref))).
    # n_fft >= 2*n_freq-1 evita a repetição circular entre espectros vizinhos.
    n_fft = next_fast_len(2 * spec.shape[1] - 1)
    spec_fft = rfft(spec, n=n_fft, axis=1)
    ref_fft = rfft(ref, n=n_fft)
    corr = irfft(spec_fft * np.conj(ref_fft), n=n_fft, axis=1)

    # Dividir pelas normas transforma a sobreposição bruta numa correlação de Pearson.
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = corr / (norm_spec[:, None] * norm_ref)

    # Na saída circular, os lags negativos ficam no fim do array.
    # Manter o lag 0, os positivos 1..max_shift e os negativos -max_shift..-1.
    lag_cols = np.r_[0 : max_shift + 1, n_fft - max_shift : n_fft]
    lag_values = np.r_[0 : max_shift + 1, -max_shift:0].astype(np.int16)
    window = corr[:, lag_cols]

    # Melhor lag e respetiva correlação para cada instante.
    best = np.argmax(window, axis=1)
    shift = lag_values[best].astype(np.float32)
    r_peak = window[np.arange(n_times), best].astype(np.float32)
    r_zero = corr[:, 0].astype(np.float32)
    at_limit = np.abs(shift) >= (max_shift - 0.5)

    # Um espectro com variância zero não tem correlação definida.
    bad = norm_spec == 0
    shift[bad] = np.nan
    r_peak[bad] = np.nan
    r_zero[bad] = np.nan
    at_limit[bad] = False

    return shift, r_peak, r_zero, at_limit

def prepare_results(res):
    # Calcular as quantidades partilhadas pelas etapas da boa zona.
    # Trabalhar sobre uma cópia para não alterar os arrays em cache.
    res = dict(res)

    # Manter apenas estimativas com um pico suficientemente forte e não fixadas no limite.
    res["usable"] = (res["r_peak"] >= R_MIN) & ~res["at_limit"]
    masked = np.where(res["usable"], res["shift"], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)

        # Um shift mediano por instante, ignorando posições NaN.
        res["shift_med"] = np.nanmedian(masked, axis=1)
    res["n_usable"] = res["usable"].sum(axis=1)

    # Não usar instantes com poucas posições válidas.
    res["shift_med"][res["n_usable"] < MIN_USABLE_PER_TIME] = np.nan

    # Sensibilidade global (bins/°C): shift mediano da boa zona vs sensor elétrico.
    ok = np.isfinite(res["shift_med"]) & np.isfinite(res["electrical"])
    res["slope"], _ = np.polyfit(res["electrical"][ok], res["shift_med"][ok], 1)
    return res


def load_results(cache=CACHE):
    # Carregar a cache da boa zona e calcular as quantidades partilhadas.
    return prepare_results(dict(np.load(cache)))


def load_full(cache):
    # Carregar a cache da fibra completa sem a reduzir a um shift mediano.
    return dict(np.load(cache))


def subset_good(res):
    # Manter apenas as colunas da boa zona de um resultado da fibra completa.
    good = res["good"]
    out = dict(res)
    for key in ("shift", "r_peak", "at_limit"):
        out[key] = res[key][:, good]
    out["position_m"] = res["position_m"][good]
    out["valid_indices"] = res["valid_indices"][good]
    out.pop("good", None)
    return out


def _ranges(mask):
    # Devolver as sequências contínuas de True como [(início, fim), ...].
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]]
    return list(zip(starts.tolist(), ends.tolist()))


def _compute(tp, tt, ee, cache, ranges, block, **extra):
    # Calcular shift(t, z) para intervalos contíguos de posições e guardar a cache.
    t0 = time.time()
    t_cold, t_warm = int(np.nanargmin(ee)), int(np.nanargmax(ee))

    # Achatar os intervalos contíguos num único vetor de índices de posição.
    positions = (
        np.concatenate([np.arange(a, b + 1) for a, b in ranges]).astype(np.int32)
        if ranges
        else np.array([], dtype=np.int32)
    )
    n_t, n_p = tp.shape[1], positions.size

    # Matrizes de saída: uma linha por instante, uma coluna por posição.
    shift = np.full((n_t, n_p), np.nan, np.float32)
    r_peak = np.full_like(shift, np.nan)
    at_limit = np.zeros((n_t, n_p), bool)

    col = 0
    for a, b in ranges:
        # Referência: espectro frio de cada posição deste intervalo.
        ref = np.asarray(tp[:, t_cold, a : b + 1], dtype=np.float64)
        for s in range(a, b + 1, block):
            e = min(s + block, b + 1)

            # Fazer slicing no eixo das posições, não indexação fancy: muito mais rápido no HDF5.
            blk = np.asarray(tp[:, :, s:e], dtype=np.float32)
            for k in range(e - s):

                # blk[:, :, k].T -> (n_tempo, n_freq); ref[:, s-a+k] -> (n_freq,).
                sft, rpk, _, lim = estimate_shift_block(
                    blk[:, :, k].T, ref[:, s - a + k]
                )
                shift[:, col + k] = sft
                r_peak[:, col + k] = rpk
                at_limit[:, col + k] = lim
            col += e - s
            print(f"  {col:4d}/{n_p} positions", flush=True)

    Path(cache).parent.mkdir(parents=True, exist_ok=True)

    # A cache contém a matriz, os eixos e os instantes usados como referência.
    np.savez_compressed(
        cache,
        shift=shift,
        r_peak=r_peak,
        at_limit=at_limit,
        times=tt,
        electrical=ee,
        position_m=(POS_START + positions).astype(np.float32),
        valid_indices=positions,
        t_cold=np.int32(t_cold),
        t_warm=np.int32(t_warm),
        **extra,
    )
    print(f"computed in {(time.time() - t0) / 60:.1f} min -> {cache}")


def compute_shifts(tp, tt, ee, cache, good, block=BLOCK):
    # Calcular shift(t, z) para a boa zona e guardar a cache.
    a, b = good
    _compute(tp, tt, ee, cache, [(a, b)], block)


def compute_shifts_full(tp, tt, ee, cache, block=BLOCK):
    # Calcular shift(t, z) para todas as posições válidas na referência fria.
    t_cold = int(np.nanargmin(ee))

    # Mesma regra de validade da Tarefa 1: constante ou saturada no instante frio.
    vec = np.asarray(tp[:, t_cold, :], dtype=np.float32)
    is_const = vec.std(axis=0) == 0
    is_sat = (vec >= vec.max()).mean(axis=0) > 0.99
    valid = ~(is_const | is_sat)

    ranges = _ranges(valid)
    saved = (
        np.concatenate([np.arange(a, b + 1) for a, b in ranges])
        if ranges
        else np.array([], dtype=int)
    )
    # Guardar a máscara da boa zona na cache para poder ser filtrada mais tarde.
    good = (saved >= GOOD[0]) & (saved <= GOOD[1])
    print(f"  valid positions: {valid.sum()} of {valid.size} | good: {good.sum()}")
    _compute(tp, tt, ee, cache, ranges, block, good=good)
