"""
datos_diplomado.py — todos los datasets públicos del Diplomado en una sola clase
================================================================================

Diplomado de Análisis de Datos y Machine Learning en Python · FCEN · Universidad de Antioquia

Uso desde un notebook o desde otro script (basta con copiar este archivo en tu proyecto, p. ej. en `src/`):

    from datos_diplomado import DatosDiplomado

    D = DatosDiplomado()
    D.listar()                                   # catálogo: nombre, sesiones, tarea, variable objetivo, fuente
    df = D.cargar("titanic")                     # DataFrame completo
    X, y = D.cargar("california_housing", como="Xy")
    df = D.cars()                                # atajo: cualquier nombre del catálogo funciona como método
    D.guardar("wine_quality", "datalake/raw")    # copia el dataset a tu datalake (CSV)

Desde la terminal:

    python datos_diplomado.py                    # muestra el catálogo
    python datos_diplomado.py --probar           # descarga y carga todos (comprueba tu conexión)
    python datos_diplomado.py --guardar datalake/raw titanic cars

Dependencias: pandas, numpy, scikit-learn, seaborn, statsmodels (las del curso). `pyarrow` solo para "imdb";
`tensorflow` solo para "cifar10". La primera carga necesita internet; después cada librería usa su caché.
"""
from __future__ import annotations

import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

_MLU = "https://github.com/omarcastano/MLutilities/raw/main/mlutilities/datasets/data/"
_UCI_VINO = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-{}.csv"


def _reintentar(funcion, intentos: int = 4, espera: float = 3.0, errores=(OSError,)):
    """Repite una descarga/lectura ante fallos transitorios de red o archivos bloqueados."""
    for i in range(intentos):
        try:
            return funcion()
        except errores as e:          # URLError, timeouts y PermissionError (archivo bloqueado) heredan de OSError
            if i == intentos - 1:
                raise RuntimeError(f"No se pudo cargar tras {intentos} intentos: {e}") from e
            time.sleep(espera)


class DatosDiplomado:
    """Catálogo y cargador de los datasets públicos usados en el diplomado.

    Parámetros
    ----------
    cache : carpeta donde se guardan las descargas directas (CSV/parquet). Por defecto `~/.cache/datos_diplomado`.
    semilla : semilla de los datasets sintéticos (moons, circles, blobs, classification).
    """

    #: nombre → metadatos. `objetivo` es la columna a predecir (None si no aplica).
    CATALOGO: dict[str, dict] = {
        # ---------------------------------------------------------- tabulares de clasificación
        "titanic": dict(sesiones="1–10", tarea="clasificación", objetivo="survived", fuente="seaborn",
                        descripcion="891 pasajeros del Titanic: clase, sexo, edad, tarifa… ¿sobrevivió?"),
        "iris": dict(sesiones="8–13", tarea="clasificación", objetivo="species", fuente="scikit-learn",
                     descripcion="150 flores, 4 medidas, 3 especies"),
        "wine_quality": dict(sesiones="8–10", tarea="clasificación / regresión", objetivo="quality", fuente="UCI",
                             descripcion="1 599 vinos tintos portugueses: 11 medidas químicas y calidad 0–10 "
                                         "(color='white' para 4 898 vinos blancos)"),
        "mushroom": dict(sesiones="8–10", tarea="clasificación", objetivo="class", fuente="OpenML",
                         descripcion="8 124 hongos descritos con 22 variables categóricas: ¿comestible o venenoso?"),
        "breast_cancer": dict(sesiones="11–12", tarea="clasificación", objetivo="target", fuente="scikit-learn",
                              descripcion="569 tumores, 30 medidas de imagen: maligno (0) o benigno (1)"),
        "adult": dict(sesiones="7 (MLutilities)", tarea="clasificación", objetivo="class", fuente="OpenML",
                      descripcion="48 842 personas del censo de EE. UU.: ¿ingresos > 50 000 USD al año?"),
        "penguins": dict(sesiones="7 (MLutilities)", tarea="clasificación", objetivo="species", fuente="seaborn",
                         descripcion="344 pingüinos de Palmer: medidas del pico, aleta y peso; 3 especies"),
        # ---------------------------------------------------------- tabulares de regresión
        "california_housing": dict(sesiones="8–10", tarea="regresión", objetivo="MedHouseVal", fuente="scikit-learn",
                                   descripcion="20 640 distritos de California: ingreso, edad de la vivienda… valor medio"),
        "cars": dict(sesiones="11", tarea="regresión", objetivo="co2_emissions", fuente="MLutilities (GitHub)",
                     descripcion="7 384 vehículos: marca, motor, cilindros, consumo… emisiones de CO₂ (g/km)"),
        "cars_noisy": dict(sesiones="11", tarea="regresión (con datos faltantes)", objetivo="co2_emissions",
                           fuente="MLutilities (GitHub)", descripcion="El mismo dataset de carros con nulos y ruido, para practicar limpieza"),
        "diamonds": dict(sesiones="7", tarea="regresión", objetivo="price", fuente="seaborn",
                         descripcion="53 940 diamantes: quilates, corte, color, claridad… precio"),
        "taxis": dict(sesiones="7 (MLutilities)", tarea="regresión", objetivo="fare", fuente="seaborn",
                      descripcion="6 433 viajes de taxi en Nueva York: distancia, pasajeros, zonas… tarifa"),
        # ---------------------------------------------------------- texto, imágenes y series
        "imdb": dict(sesiones="7 (MLutilities)", tarea="NLP · clasificación de sentimiento", objetivo=None,
                     fuente="MLutilities (GitHub)", descripcion="Reseñas de películas de IMDB con su sentimiento"),
        "digits": dict(sesiones="13, 17", tarea="imágenes · clasificación", objetivo="target", fuente="scikit-learn",
                       descripcion="1 797 dígitos escritos a mano de 8×8 píxeles (64 columnas)"),
        "mnist": dict(sesiones="12", tarea="imágenes · clasificación", objetivo="class", fuente="OpenML",
                      descripcion="70 000 dígitos de 28×28 píxeles (784 columnas). Descarga ≈ 15 MB"),
        "cifar10": dict(sesiones="15 (apoyo)", tarea="imágenes · clasificación", objetivo="label", fuente="Keras",
                        descripcion="60 000 imágenes a color 32×32 de 10 clases. Requiere TensorFlow; devuelve un dict de arrays"),
        "co2": dict(sesiones="14 (apoyo)", tarea="series de tiempo", objetivo="co2", fuente="statsmodels",
                    descripcion="CO₂ atmosférico semanal en Mauna Loa (1958–2001)"),
        # ---------------------------------------------------------- sintéticos (reproducibles con semilla)
        "moons": dict(sesiones="13", tarea="sintético · clasificación", objetivo="target", fuente="scikit-learn",
                      descripcion="Dos medias lunas entrelazadas (no lineal). Parámetros: n_samples, noise"),
        "circles": dict(sesiones="13", tarea="sintético · clasificación", objetivo="target", fuente="scikit-learn",
                        descripcion="Dos círculos concéntricos (no lineal). Parámetros: n_samples, noise, factor"),
        "blobs": dict(sesiones="12", tarea="sintético · clustering", objetivo="target", fuente="scikit-learn",
                      descripcion="Grupos gaussianos para K-means. Parámetros: n_samples, centers, cluster_std"),
        "classification": dict(sesiones="13", tarea="sintético · clasificación", objetivo="target", fuente="scikit-learn",
                               descripcion="Problema de clasificación configurable. Parámetros: n_samples, n_features, n_classes…"),
    }

    def __init__(self, cache: str | Path | None = None, semilla: int = 42):
        self.cache = Path(cache) if cache else Path.home() / ".cache" / "datos_diplomado"
        self.semilla = semilla

    # ------------------------------------------------------------------ API pública
    def listar(self, tarea: str | None = None) -> pd.DataFrame:
        """Catálogo como DataFrame. `tarea` filtra por texto (p. ej. 'regresión', 'imágenes')."""
        cat = pd.DataFrame(self.CATALOGO).T.rename_axis("nombre")
        cat = cat[["sesiones", "tarea", "objetivo", "fuente", "descripcion"]]
        if tarea:
            cat = cat[cat["tarea"].str.contains(tarea, case=False)]
        return cat

    def info(self, nombre: str) -> str:
        m = self._meta(nombre)
        return (f"{nombre} · {m['tarea']} · objetivo: {m['objetivo']} · fuente: {m['fuente']} · sesiones {m['sesiones']}\n"
                f"{m['descripcion']}")

    def cargar(self, nombre: str, como: str = "dataframe", **parametros):
        """Carga un dataset del catálogo.

        como = "dataframe" → un DataFrame con todas las columnas (incluida la objetivo).
        como = "Xy"        → (X, y): variables explicativas y variable objetivo por separado.
        `parametros` se pasan a los sintéticos (n_samples, noise…) y a 'wine_quality' (color='white').
        """
        self._meta(nombre)
        if como not in ("dataframe", "Xy"):
            raise ValueError("`como` debe ser 'dataframe' o 'Xy'")
        datos = getattr(self, f"_cargar_{nombre}")(**parametros)
        if como == "dataframe" or isinstance(datos, dict):
            return datos
        objetivo = self.CATALOGO[nombre]["objetivo"]
        if objetivo is None or objetivo not in datos.columns:
            raise ValueError(f"'{nombre}' no tiene una variable objetivo única: usa como='dataframe'")
        return datos.drop(columns=objetivo), datos[objetivo]

    def guardar(self, nombre: str, carpeta: str | Path = "datalake/raw", **parametros) -> Path:
        """Guarda el dataset como CSV en `carpeta` (por ejemplo, la zona raw de tu datalake)."""
        df = self.cargar(nombre, **parametros)
        if isinstance(df, dict):
            raise ValueError(f"'{nombre}' son arreglos de imágenes: guárdalos con np.savez")
        carpeta = Path(carpeta)
        carpeta.mkdir(parents=True, exist_ok=True)
        ruta = carpeta / f"{nombre}.csv"
        df.to_csv(ruta, index=False)
        return ruta

    def __getattr__(self, nombre: str):
        """Atajo: D.titanic(), D.cars(como='Xy')…"""
        if nombre in DatosDiplomado.CATALOGO:
            return lambda **kw: self.cargar(nombre, **kw)
        raise AttributeError(nombre)

    def __dir__(self):
        return list(super().__dir__()) + list(self.CATALOGO)

    def __repr__(self):
        return f"DatosDiplomado({len(self.CATALOGO)} datasets · usa .listar() para verlos)"

    # ------------------------------------------------------------------ utilidades internas
    def _meta(self, nombre: str) -> dict:
        if nombre not in self.CATALOGO:
            raise KeyError(f"'{nombre}' no está en el catálogo. Opciones: {', '.join(self.CATALOGO)}")
        return self.CATALOGO[nombre]

    def _descargar(self, url: str, archivo: str) -> Path:
        """Descarga una sola vez a la caché y devuelve la ruta local."""
        ruta = self.cache / archivo
        if not ruta.exists():
            self.cache.mkdir(parents=True, exist_ok=True)

            def bajar():
                with urllib.request.urlopen(url, timeout=60) as r:
                    contenido = r.read()
                ruta.write_bytes(contenido)

            _reintentar(bajar)
        return ruta

    @staticmethod
    def _sklearn(cargador, objetivo: str, **kw) -> pd.DataFrame:
        b = cargador(as_frame=True, **kw)
        df = b.frame.copy()
        if objetivo not in df.columns and "target" in df.columns:
            df = df.rename(columns={"target": objetivo})
        return df

    @staticmethod
    def _seaborn(nombre: str) -> pd.DataFrame:
        import seaborn as sns
        return _reintentar(lambda: sns.load_dataset(nombre))

    @staticmethod
    def _openml(nombre: str, version: int = 1) -> pd.DataFrame:
        from sklearn.datasets import fetch_openml
        return _reintentar(lambda: fetch_openml(nombre, version=version, as_frame=True, parser="auto").frame)

    def _sintetico(self, generador, **kw) -> pd.DataFrame:
        kw.setdefault("random_state", self.semilla)
        X, y = generador(**kw)
        cols = [f"x{i + 1}" for i in range(X.shape[1])]
        df = pd.DataFrame(X, columns=cols)
        df["target"] = y
        return df

    # ------------------------------------------------------------------ un cargador por dataset
    def _cargar_titanic(self):
        return self._seaborn("titanic")

    def _cargar_iris(self):
        from sklearn.datasets import load_iris
        b = load_iris(as_frame=True)
        df = b.frame.rename(columns={"target": "species"})
        df["species"] = pd.Categorical.from_codes(df["species"], b.target_names)
        return df

    def _cargar_wine_quality(self, color: str = "red"):
        if color not in ("red", "white"):
            raise ValueError("color debe ser 'red' o 'white'")
        ruta = self._descargar(_UCI_VINO.format(color), f"winequality-{color}.csv")
        return _reintentar(lambda: pd.read_csv(ruta, sep=";"))

    def _cargar_mushroom(self):
        return self._openml("mushroom")

    def _cargar_breast_cancer(self):
        from sklearn.datasets import load_breast_cancer
        return self._sklearn(load_breast_cancer, "target")

    def _cargar_adult(self):
        return self._openml("adult", version=2)

    def _cargar_penguins(self):
        return self._seaborn("penguins")

    def _cargar_california_housing(self):
        from sklearn.datasets import fetch_california_housing
        return _reintentar(lambda: self._sklearn(fetch_california_housing, "MedHouseVal"))

    def _cargar_cars(self):
        ruta = self._descargar(_MLU + "cars.csv", "cars.csv")
        return _reintentar(lambda: pd.read_csv(ruta))

    def _cargar_cars_noisy(self):
        ruta = self._descargar(_MLU + "cars_noisy.csv", "cars_noisy.csv")
        return _reintentar(lambda: pd.read_csv(ruta))

    def _cargar_diamonds(self):
        return self._seaborn("diamonds")

    def _cargar_taxis(self):
        return self._seaborn("taxis")

    def _cargar_imdb(self):
        try:
            import pyarrow  # noqa: F401  # pyright: ignore[reportUnusedImport]
        except ImportError as e:
            raise ImportError("imdb viene en formato parquet: instala pyarrow (en un notebook: %pip install pyarrow)") from e
        ruta = self._descargar(_MLU + "imdb.parquet", "imdb.parquet")
        return _reintentar(lambda: pd.read_parquet(ruta))

    def _cargar_digits(self):
        from sklearn.datasets import load_digits
        return self._sklearn(load_digits, "target")

    def _cargar_mnist(self):
        return self._openml("mnist_784")

    def _cargar_cifar10(self):
        try:
            from tensorflow.keras.datasets import cifar10
        except ImportError as e:
            raise ImportError("cifar10 necesita TensorFlow: descomenta la línea de tensorflow en requirements.txt e instálalo") from e
        # ≈ 170 MB; Keras reporta los cortes de red como Exception genérica
        (x_tr, y_tr), (x_te, y_te) = _reintentar(cifar10.load_data, intentos=3, errores=(Exception,))
        clases = ["avión", "automóvil", "pájaro", "gato", "venado", "perro", "rana", "caballo", "barco", "camión"]
        return dict(x_train=x_tr, y_train=y_tr.ravel(), x_test=x_te, y_test=y_te.ravel(), clases=clases)

    def _cargar_co2(self):
        import statsmodels.api as sm
        df = sm.datasets.co2.load_pandas().data
        return df.rename_axis("fecha").reset_index()

    def _cargar_moons(self, n_samples: int = 600, noise: float = 0.2, **kw):
        from sklearn.datasets import make_moons
        return self._sintetico(make_moons, n_samples=n_samples, noise=noise, **kw)

    def _cargar_circles(self, n_samples: int = 600, noise: float = 0.15, factor: float = 0.5, **kw):
        from sklearn.datasets import make_circles
        return self._sintetico(make_circles, n_samples=n_samples, noise=noise, factor=factor, **kw)

    def _cargar_blobs(self, n_samples: int = 500, centers: int = 4, cluster_std: float = 1.0, **kw):
        from sklearn.datasets import make_blobs
        return self._sintetico(make_blobs, n_samples=n_samples, centers=centers, cluster_std=cluster_std, **kw)

    def _cargar_classification(self, n_samples: int = 1000, n_features: int = 10, n_informative: int = 5,
                               n_classes: int = 2, **kw):
        from sklearn.datasets import make_classification
        return self._sintetico(make_classification, n_samples=n_samples, n_features=n_features,
                               n_informative=n_informative, n_classes=n_classes, **kw)


# ---------------------------------------------------------------------- línea de comandos
if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    D = DatosDiplomado()
    args = sys.argv[1:]
    pd.set_option("display.width", 200, "display.max_colwidth", 70)
    if not args:
        print(D.listar().drop(columns="descripcion").to_string())
        print("\nUso: --probar | --guardar <carpeta> [nombres…]")
    elif args[0] == "--probar":
        for nombre in D.CATALOGO:
            t = time.time()
            try:
                d = D.cargar(nombre)
                forma = {k: v.shape for k, v in d.items() if hasattr(v, "shape")} if isinstance(d, dict) else d.shape
                print(f"✓ {nombre:<20} {str(forma):<60} {time.time() - t:5.1f} s")
            except Exception as e:                                     # noqa: BLE001 — informe, no detenerse
                print(f"✗ {nombre:<20} {type(e).__name__}: {str(e)[:90]}")
    elif args[0] == "--guardar" and len(args) >= 2:
        nombres = args[2:] or [n for n in D.CATALOGO if n != "cifar10"]
        for nombre in nombres:
            print("guardado", D.guardar(nombre, args[1]))
    else:
        print(__doc__)
