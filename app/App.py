"""TráficoIA · prototipo integrado en Streamlit.

Carga los modelos guardados en models/ y reúne los cuatro módulos:
señales (CNN), tráfico por hora (supervisado), tipos de día (no supervisado)
y simulación del cruce (Q-learning).

Ejecutar desde la raíz del repositorio:  streamlit run app/app.py
"""
try:
    import torch  # noqa: F401  (se importa primero para evitar un conflicto de DLL en Windows)
except Exception:
    pass

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src import config, no_supervisado, supervisado  # noqa: E402
from src.cruce import Cruce  # noqa: E402
from src.refuerzo import evaluar  # noqa: E402

CAFE, SALVIA, AMBAR, TERRACOTA = "#8B5E3C", "#6B8F71", "#D9A441", "#B5523B"
COLOR_NIVEL = {"bajo": SALVIA, "medio": AMBAR, "alto": TERRACOTA}

st.set_page_config(page_title="TráficoIA", layout="wide")
st.title("TráficoIA")
st.caption("Predicción de tráfico, reconocimiento de señales y control de semáforos · "
           "Fundamentos de IA · Equipo 3 · prototipo académico")


# ------------------------------------------------------------------ carga de modelos
@st.cache_resource
def cargar_supervisado():
    return supervisado.cargar_modelo()


@st.cache_resource
def cargar_kmeans():
    return no_supervisado.cargar_kmeans()


@st.cache_resource
def cargar_q():
    return np.load(config.MODELOS / "q_semaforo.npy")


@st.cache_resource
def cargar_cnn():
    import torch
    from src.cnn import Clasificador
    paquete = torch.load(config.MODELOS / "cnn_senales.pt", map_location="cpu", weights_only=True)
    red = Clasificador(len(paquete["clases"]))
    red.load_state_dict(paquete["pesos"])
    red.eval()
    return red, paquete["nombres"]


@st.cache_data
def perfiles_diarios():
    df = no_supervisado.cargar_datos_limpios()
    return no_supervisado.matriz_perfiles(df), no_supervisado.metadatos_dias(df)


@st.cache_data
def ejemplos_gtsrb():
    """Imágenes de prueba de GTSRB (solo si se descargaron con src/descargar_datos.py)."""
    if not config.DIR_GTSRB.exists():
        return None
    carpeta = next(config.DIR_GTSRB.rglob("Final_Test/Images"), None)
    etiquetas = next(config.DIR_GTSRB.rglob("GT-final_test.csv"), None)
    if carpeta is None or etiquetas is None:
        return None
    df = pd.read_csv(etiquetas, sep=";", encoding="utf-8-sig")
    return carpeta, df[df["ClassId"].isin(config.SUBSET_CLASES)]


def clasificar_senal(imagen):
    import torch
    from src.cnn import normalizar, preparar_imagen
    red, nombres = cargar_cnn()
    x = normalizar(preparar_imagen(imagen).unsqueeze(0))
    with torch.inference_mode():
        probs = torch.softmax(red(x), dim=1)[0].numpy()
    return pd.Series(probs, index=nombres).sort_values(ascending=False)


# ------------------------------------------------------------------ pestañas
tab_senales, tab_trafico, tab_dias, tab_cruce = st.tabs(
    ["Señales de tránsito", "Tráfico por hora", "Tipos de día", "Simulación del cruce"])

# ---- 1. CNN
with tab_senales:
    st.subheader("Clasificador de señales (CNN)")
    st.write("Sube la imagen de una señal o elige un ejemplo del conjunto de prueba. "
             "El modelo distingue 12 clases de GTSRB y trabaja con imágenes de 32 × 32 píxeles.")
    ejemplos = ejemplos_gtsrb()
    opciones = ["Subir archivo"] + (["Ejemplo del conjunto de prueba"] if ejemplos else [])
    origen = st.radio("Origen de la imagen", opciones, horizontal=True)
    imagen, real = None, None
    if origen == "Subir archivo":
        archivo = st.file_uploader("Imagen de la señal", type=["png", "jpg", "jpeg", "ppm"])
        if archivo is not None:
            imagen = Image.open(archivo)
    else:
        carpeta, tabla = ejemplos
        clase = st.selectbox("Clase real", config.SUBSET_CLASES,
                             format_func=lambda c: config.NOMBRES_CLASES[c])
        filas = tabla[tabla["ClassId"] == clase].reset_index(drop=True)
        if filas.empty:
            st.info("Esa clase no tiene ejemplos en el conjunto de prueba descargado.")
        else:
            n = st.number_input("Ejemplo", min_value=0, max_value=len(filas) - 1, value=0, step=1)
            imagen = Image.open(carpeta / filas.loc[int(n), "Filename"])
            real = config.NOMBRES_CLASES[clase]
    if imagen is not None:
        try:
            resultado = clasificar_senal(imagen)
        except ImportError:
            st.error("Falta PyTorch en este entorno. Activa proyecto_ia (conda activate proyecto_ia).")
        except FileNotFoundError:
            st.error("No se encontró models/cnn_senales.pt.")
        else:
            izq, der = st.columns([1, 2])
            izq.image(imagen.convert("RGB"), caption="Imagen cargada", width=220)
            der.metric("Clase predicha", resultado.index[0], f"confianza {resultado.iloc[0]:.1%}",
                       delta_color="off")
            if real:
                der.write(f"Clase real: **{real}** · "
                          + ("acierto" if real == resultado.index[0] else "error"))
            der.bar_chart(resultado.head(5).rename("probabilidad"), horizontal=True, color=CAFE)
            st.caption("Error conocido: el límite de 80 km/h se confunde con el de 50 km/h "
                       "(143 de 630 imágenes de prueba).")

# ---- 2. Supervisado
with tab_trafico:
    st.subheader("Tráfico previsto por hora")
    st.write("Random Forest entrenado con hora, día de la semana, temperatura, lluvia y festivo.")
    c1, c2, c3, c4 = st.columns(4)
    dia = c1.selectbox("Día de la semana", range(7), format_func=lambda i: no_supervisado.DIAS[i])
    festivo = c2.checkbox("Día festivo")
    temp = c3.slider("Temperatura (°C)", -30, 40, 10)
    lluvia = c4.slider("Lluvia (mm/h)", 0.0, 10.0, 0.0, 0.5)
    try:
        paquete = cargar_supervisado()
    except FileNotFoundError as e:
        st.error(str(e))
    else:
        @st.cache_data
        def curva_dia(dia, festivo, temp, lluvia):
            filas = [supervisado.predecir_nivel(paquete, h, dia, temp, lluvia, festivo)
                     for h in range(24)]
            return (pd.DataFrame([f["probabilidades"] for f in filas]),
                    [f["nivel"] for f in filas])

        probs, niveles = curva_dia(dia, festivo, float(temp), float(lluvia))
        fig, ax = plt.subplots(figsize=(10, 3.4))
        base = np.zeros(24)
        for nivel in config.NIVELES:
            ax.bar(range(24), probs[nivel], bottom=base, color=COLOR_NIVEL[nivel], label=nivel)
            base += probs[nivel].to_numpy()
        ax.set(xlabel="Hora del día", ylabel="Probabilidad", xticks=range(0, 24, 2),
               title=f"Nivel de tráfico previsto · {no_supervisado.DIAS[dia]}"
                     + (" (festivo)" if festivo else ""))
        ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.25), frameon=False)
        fig.tight_layout()
        st.pyplot(fig)
        hora = st.slider("Hora a consultar", 0, 23, 8)
        st.metric(f"Nivel previsto a las {hora:02d}:00", niveles[hora].upper(),
                  f"probabilidad {probs.loc[hora, niveles[hora]]:.0%}", delta_color="off")

# ---- 3. No supervisado
with tab_dias:
    st.subheader("Tipos de día y ciclos propuestos")
    st.write("K-Means (k = 3) agrupa los días por su perfil horario de 24 valores.")
    clusters = pd.read_csv(config.RAIZ / "reports" / "tabla_clusters.csv")
    st.dataframe(clusters[["tipo_de_dia", "n_dias", "pct_fin_de_semana", "pct_festivo",
                           "volumen_medio", "hora_pico_manana", "hora_pico_tarde"]]
                 .rename(columns={"tipo_de_dia": "Tipo de día", "n_dias": "Días",
                                  "pct_fin_de_semana": "% fin de semana", "pct_festivo": "% festivo",
                                  "volumen_medio": "Volumen medio (veh/h)",
                                  "hora_pico_manana": "Pico mañana", "hora_pico_tarde": "Pico tarde"}),
                 hide_index=True)
    propuesta = pd.read_csv(config.RAIZ / "reports" / "propuesta_semaforo.csv")
    tipo = st.selectbox("Tipo de día", propuesta["tipo_de_dia"].unique())
    sel = propuesta[propuesta["tipo_de_dia"] == tipo]
    izq, der = st.columns([1, 1])
    izq.dataframe(sel.drop(columns="tipo_de_dia").rename(columns={
        "franja": "Franja", "nivel": "Nivel", "volumen_medio": "Volumen medio",
        "ciclo_sugerido_s": "Ciclo (s)"}), hide_index=True)
    ciclo_h, color_h = np.zeros(24), [""] * 24
    for _, f in sel.iterrows():
        ini, fin = int(f["franja"][:2]), int(f["franja"].split(" a ")[1][:2])
        ciclo_h[ini:fin + 1] = f["ciclo_sugerido_s"]
        color_h[ini:fin + 1] = [COLOR_NIVEL[f["nivel"]]] * (fin - ini + 1)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(range(24), ciclo_h, color=color_h, width=0.9)
    ax.set(xlabel="Hora del día", ylabel="Ciclo sugerido (s)", xticks=range(0, 24, 3),
           title="Ciclo por franja horaria")
    fig.tight_layout()
    der.pyplot(fig)

    st.markdown("**Clasificar un día del conjunto de datos**")
    try:
        perfiles, meta = perfiles_diarios()
        fechas = pd.to_datetime(perfiles.index)
        f = st.date_input("Fecha", value=fechas[0].date(), min_value=fechas.min().date(),
                          max_value=fechas.max().date())
        f = pd.Timestamp(f)
        if f in fechas:
            perfil = perfiles.loc[perfiles.index[list(fechas).index(f)]]
            res = no_supervisado.clasificar_dia(cargar_kmeans(), perfil.to_numpy())
            fila = meta.loc[meta.index[pd.to_datetime(meta.index) == f][0]]
            st.metric("Tipo de día asignado por K-Means", res["tipo_de_dia"])
            st.caption(f"Calendario: {no_supervisado.DIAS[int(fila['dia_semana'])]}"
                       + (" · festivo" if bool(fila["festivo"]) else ""))
            st.line_chart(pd.DataFrame({"veh/h": perfil.to_numpy()}, index=range(24)), color=CAFE)
        else:
            st.warning("Esa fecha no tiene un perfil completo de 24 horas. Prueba con otra.")
    except FileNotFoundError:
        st.info("Descarga los datos (python src/descargar_datos.py --tabular) para clasificar días.")

# ---- 4. Refuerzo
with tab_cruce:
    st.subheader("Cruce simulado: semáforo fijo frente a Q-learning")
    st.write("Ambas políticas reciben las mismas llegadas de autos. Llegan autos al eje norte-sur con "
             "probabilidad 0.45 y al este-oeste con 0.30; pasa un auto por paso en la vía con verde.")
    c1, c2, c3 = st.columns(3)
    semilla = c1.number_input("Semilla del episodio", min_value=0, value=5000, step=1)
    pasos = c2.slider("Pasos del episodio", 40, 400, 160, 10)
    cada = c3.slider("El ciclo fijo cambia cada (pasos)", 3, 15, 5)

    def simular(q, semilla, pasos, cada):
        env = Cruce(horizonte=pasos)
        estado, _ = env.reset(seed=int(semilla))
        colas, espera, llegadas, retorno = [], 0, 0, 0
        while True:
            if q is None:
                accion = int(env.paso > 0 and env.paso % cada == 0)
            else:
                accion = int(q[tuple(estado)].argmax())
            estado, premio, _, fin, info = env.step(accion)
            espera += info["auto_pasos"]
            llegadas += info["llegadas"]
            retorno += premio
            colas.append(sum(env.colas))
            if fin:
                return colas, retorno, espera / max(llegadas, 1)

    try:
        q = cargar_q()
    except FileNotFoundError:
        st.error("No se encontró models/q_semaforo.npy.")
    else:
        col_f, ret_f, esp_f = simular(None, semilla, pasos, cada)
        col_q, ret_q, esp_q = simular(q, semilla, pasos, cada)
        m1, m2, m3 = st.columns(3)
        m1.metric("Espera media · ciclo fijo", f"{esp_f:.2f} pasos/auto")
        m2.metric("Espera media · Q-learning", f"{esp_q:.2f} pasos/auto")
        m3.metric("Reducción de la espera", f"{(1 - esp_q / esp_f):.1%}")
        st.line_chart(pd.DataFrame({"Ciclo fijo": col_f, "Q-learning": col_q},
                                   index=pd.RangeIndex(1, len(col_f) + 1, name="Paso")),
                      color=[TERRACOTA, SALVIA], y_label="Autos en espera")
        st.caption(f"Recompensa del episodio: ciclo fijo {ret_f:.0f} · Q-learning {ret_q:.0f}.")
        if st.button("Reproducir la evaluación del informe (100 episodios)"):
            filas = []
            for nombre, politica in [("Ciclo fijo (5 pasos por fase)", None), ("Q-learning", q)]:
                retorno, espera = evaluar(politica, range(5000, 5100))
                filas.append({"Política": nombre, "Recompensa media": round(retorno, 2),
                              "Espera media (pasos/auto)": round(espera, 2)})
            st.dataframe(pd.DataFrame(filas), hide_index=True)
