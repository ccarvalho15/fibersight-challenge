from pathlib import Path

PATH = Path("data/challenge_main.hdf5")  # cubo de entrada: (frequência, tempo, posição)
CACHE = Path("results/shift.npz")  # shift em cache, r_peak e indicador de fronteira
FULL_CACHE = Path("results/shift_full.npz")  # shift em cache para todas as posições válidas

POS_START = 380  # primeira posição no nome do dataset
ZONES = {
    "380-419": (0, 39),  # campo próximo
    "420-521": (40, 141),  # inválido / saturado a frio
    "522-1024": (142, 644),  # boa zona
    "1025-2263": (645, 1883),  # campo afastado, baixa confiança
}
GOOD = ZONES["522-1024"]  # intervalo de índices da boa zona

MAX_SHIFT = 75  # procurar lags em [-75, +75] bins
DISPLAY_SHIFT = 200  # janela de visualização do heatmap da Tarefa 1
R_MIN = 0.3  # correlação mínima no pico para uma estimativa utilizável
MIN_USABLE_PER_TIME = 50  # número mínimo de posições utilizáveis por instante
MIN_USABLE_SCREEN = 50  # número mínimo de instantes utilizáveis para um ajuste por posição
LAG_WINDOW = 120  # lag máximo do sensor procurado, em amostras

SMOOTH_POS = 9  # posições usadas para suavizar o mapa para visualização
BLOCK = 25  # posições lidas por bloco do HDF5

# Bandas do rastreio da fibra completa: nome da zona e intervalo de posições em metros.
SCREEN_BANDS_M = [
    ("380-419", 380, 419),
    ("522-1024", 522, 1024),
    ("1025-1099", 1025, 1099),
    ("1100-1199", 1100, 1199),
    ("1200-2263", 1200, 2263),
]
