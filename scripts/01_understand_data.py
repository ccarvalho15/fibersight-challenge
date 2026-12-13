import h5py  # abrir ficheiros HDF5
import numpy as np  # operações numéricas sobre arrays
import pandas as pd

from axis.time import axis_time
from axis.position import axis_position
from axis.frequency import axis_frequency
from config import PATH
from common import title


def show_information(name, obj):
    if not isinstance(obj, h5py.Dataset):  # se o objeto não for um dataset
        return  # ignorar e continuar

    print(f"\nDataset: {name}")  # imprimir o caminho do dataset
    print(f"  shape:       {obj.shape}")  # dimensões do array
    print(f"  dtype:       {obj.dtype}")  # tipo de dados
    print(
        f"  chunks:      {obj.chunks}"
    )  # como os dados são divididos internamente em blocos
    print(f"  compression: {obj.compression}")  # algoritmo de compressão, se existir
    print(f"  attributes:  {dict(obj.attrs)}")  # atributos

    limit = 5  # número máximo de valores a ler por dimensão
    slices = []  # uma slice por dimensão
    for size in obj.shape:
        slices.append(
            slice(0, min(limit, size))
        )  # ler desde o início até 5 (ou o tamanho, se for menor)
    corner = tuple(slices)  # converter a lista num tuplo, como o h5py espera

    try:  # tentar executar o bloco seguinte
        sample = obj[corner]  # ler apenas o "canto" do dataset
        if name.endswith("Timestamps"):
            dates = pd.to_datetime(np.ravel(sample), unit="s", utc=True).tz_convert(
                "Europe/Lisbon"
            )  # segundos epoch para datetime (hora de Lisboa)
            print(
                f"  corner (Europe/Lisbon): {dates.strftime('%Y-%m-%d %H:%M:%S').tolist()}"
            )
        else:
            print(f"  corner: {sample}")
    except Exception as e:
        print(f"  [ERROR] Failed to read corner for '{name}': {e}")


def main():
    with h5py.File(PATH, "r") as f:
        title("STRUCTURE")
        # Percorrer todos os datasets e imprimir os metadados e uma pequena pré-visualização do canto.
        f.visititems(show_information)

        # Carregar os eixos do cubo e o sensor uma só vez; as verificações dos eixos reutilizam-nos.
        tp = f["Trace/POINTS_380:2264"]  # considerando (eixo 0, eixo 1, eixo 2)
        tt = f["Trace/Timestamps"][0, :]
        et = f["Electrical/Timestamps"][0, :]
        ee = f["Electrical/Electrical"][0, :]

        t_cold, t_warm = int(np.nanargmin(ee)), int(np.nanargmax(ee))
        title("COLD / WARM INSTANTS")
        print(
            f"cold: {pd.to_datetime(tt[t_cold], unit='s', utc=True).tz_convert('Europe/Lisbon').strftime('%Y-%m-%d %H:%M')}  {ee[t_cold]:.2f} units of temperature"
        )
        print(
            f"warm: {pd.to_datetime(tt[t_warm], unit='s', utc=True).tz_convert('Europe/Lisbon').strftime('%Y-%m-%d %H:%M')}  {ee[t_warm]:.2f} units of temperature"
        )
        print(
            f"delta T: {ee[t_warm] - ee[t_cold]:.2f} units of temperature | separation: {(tt[t_warm] - tt[t_cold]) / 3600:.1f} h"
        )

        title("AXIS 1 :: TIME")
        axis_time(tp, tt, et)

        title("AXIS 2 :: POSITION")
        is_valid = axis_position(tp, ee, tt)

        title("AXIS 0 :: FREQUENCY")
        axis_frequency(tp, ee, is_valid)


if __name__ == "__main__":
    main()
