import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import plotly.colors as pc
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.stats import f_oneway, pearsonr, spearmanr

# ---------------------------------------------------------
# 1. CONFIGURACIÓN E INTERFAZ
# ---------------------------------------------------------
st.set_page_config(page_title="DURAPAV", layout="wide")

st.sidebar.markdown("### Laboratorio de Caminos - UPV")
st.sidebar.markdown("**Proyecto DURAPAV**")
st.sidebar.markdown("---")

st.title("Nuevo ensayo a fisuración SMCI")

st.markdown(
    "El dashboard permite explorar gráficamente los resultados obtenidos mediante el ensayo de tracción indirecta (IT). "
)

col_desc1, col_desc2 = st.columns(2)
with col_desc1:
    st.info("""
    **Estructura**
- **Pestaña 1 (Justificación):** únicamente mezclas base **AC16**, **AC22**, **BBTM11B** y **SMA16**.
- **Pestaña 2 (Validación):** todas las mezclas disponibles para validar si el índice es coherente con los cambios de betún, la introducción de material reciclado y aditivos.
- **Pestaña 3 (Durabilidad):** únicamente mezclas con estados **Control y E2** disponibles.
- **Pestaña 4 (Análisis de Pista):** estudio paramétrico (**RD, PRD, WTS, Φ**) y evaluación de indicadores de rodera (**I₁** e **I₂**).
- **Pestaña 5 (Diagrama BMD):** diagrama de trayectorias (**I₁ vs. SMCI**) con zonas de diseño PG-3 para clima medio y escala de durabilidad en flechas.
    """)
with col_desc2:
    st.info("""
    **Parámetros principales del análisis**
- **Gf_prepico / Gf_postpico:** contribución energética antes y después de la carga máxima (J/m²).
- **abs_m75:** valor absoluto de la pendiente postpico, asociada a la fragilidad y propagación de fisura.
- **l75:** ductilidad, asociada a la capacidad de deformación.
- **Tension_Rotura:** resistencia asociada al inicio de la formación de la fisura.
- **Centroide_Prepico:** momento estático real integrado de la curva pre-pico.
    """)

# Lista unificada de parámetros para 1.1, 1.2, ANOVA y PCA
PARAMS_ANALISIS = [
    'Gf_prepico', 'Gf_postpico', 'abs_m75',
    'l75', 'Tension_Rotura', 'Centroide_Prepico'
]

# Paleta fija por familia de mezcla (coherente en todas las pestañas)
COLOR_MAP_TIPO = {
    'AC16': '#e41a1c',  # Rojo
    'AC22': '#377eb8',  # Azul
    'AUTL': '#ff7f00',  # Naranja
    'BBTM': '#4daf4a',  # Verde
    'SMA':  '#984ea3',  # Morado
    'Otras': '#999999'
}


def obtener_tipo_mezcla(nombre):
    s = str(nombre).upper().strip()
    if 'AC16' in s:
        return 'AC16'
    if 'AC22' in s:
        return 'AC22'
    if 'AUTL' in s:
        return 'AUTL'
    if 'BBTM' in s:
        return 'BBTM'
    if 'SMA' in s:
        return 'SMA'
    return 'Otras'


# ---------------------------------------------------------
# 2. FUNCIONES DE CARGA Y PROCESADO
# ---------------------------------------------------------
@st.cache_data
def cargar_datos():
    if not os.path.exists('parametros_mezclas.xlsx'):
        st.error("No se encontró el archivo 'parametros_mezclas.xlsx'. Asegúrate de que esté en el mismo directorio.")
        st.stop()

    try:
        df = pd.read_excel('parametros_mezclas.xlsx', engine='openpyxl')
        df.columns = df.columns.astype(str).str.strip()
        df = df.replace('-', np.nan)

        for col in df.columns:
            if df[col].dtype == 'object':
                df[col] = [val.strip() if isinstance(val, str) else val for val in df[col]]

        cols_numericas = [
            'Carga_pico', 'CT_Index', 'Gf', 'Gf_prepico', 'Gf_postpico',
            'm75', 'l75', 'Espesor', 'Diametro', 'Probeta'
        ]
        for col in cols_numericas:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')

        if 'Espesor' in df.columns and 'Diametro' in df.columns:
            df['Tension_Rotura'] = (df['Carga_pico'] * 1000) / (df['Espesor'] * df['Diametro'])

        if 'Mezcla' in df.columns:
            df['Tipo_Mezcla'] = df['Mezcla'].apply(obtener_tipo_mezcla)

        if {'Mezcla', 'RAP', 'Envejecimiento'}.issubset(df.columns):
            df['Todas'] = (
                df['Mezcla'] + " | RAP: " + df['RAP'].astype(str) +
                " | Env: " + df['Envejecimiento'].astype(str)
            )
        elif 'Mezcla' in df.columns:
            df['Todas'] = df['Mezcla']
        else:
            df['Todas'] = df.iloc[:, 0]

        if 'Envejecimiento' in df.columns:
            df = df[df['Envejecimiento'].isin(['Control', 'E1', 'E2'])]

        return df.reset_index(drop=True)

    except Exception as e:
        st.error(f"Hubo un error cargando el archivo de datos: {e}")
        st.stop()


@st.cache_data
def cargar_datos_pista():
    archivo_pista = None
    for candidato in ['pista.xlsx', 'pista_2.xlsx']:
        if os.path.exists(candidato):
            archivo_pista = candidato
            break

    if archivo_pista is None:
        return None

    try:
        df_p = pd.read_excel(archivo_pista, engine='openpyxl')
        df_p.columns = df_p.columns.astype(str).str.strip()
        df_p = df_p.replace('-', np.nan)

        # Compatibilidad entre nombres antiguos y nuevos de columnas
        rename_map = {
            'PRD%': 'PRD',
            'WTSreg': 'WTS',
            'Factor de forma': 'Factor_forma'
        }
        df_p = df_p.rename(columns={k: v for k, v in rename_map.items() if k in df_p.columns})

        for col in df_p.columns:
            if df_p[col].dtype == 'object':
                df_p[col] = [val.strip() if isinstance(val, str) else val for val in df_p[col]]

        for col in ['RD', 'PRD', 'WTS', 'Factor_forma']:
            if col in df_p.columns:
                df_p[col] = pd.to_numeric(df_p[col], errors='coerce')

        # Indicadores de resistencia a deformaciones plásticas (I1 e I2)
        if {'PRD', 'WTS'}.issubset(df_p.columns):
            denom_pw = (df_p['PRD'] * df_p['WTS']).replace(0, np.nan)
            df_p['I1'] = 1.0 / denom_pw
            if 'Factor_forma' in df_p.columns:
                df_p['I2'] = df_p['Factor_forma'] / denom_pw
                df_p['RDI'] = df_p['I2']

        if 'Mezcla' in df_p.columns:
            df_p['Tipo_Mezcla'] = df_p['Mezcla'].apply(obtener_tipo_mezcla)

        if {'Mezcla', 'RAP', 'Envejecimiento'}.issubset(df_p.columns):
            df_p['Todas'] = (
                df_p['Mezcla'] + " | RAP: " + df_p['RAP'].astype(str) +
                " | Env: " + df_p['Envejecimiento'].astype(str)
            )
            df_p['Mezcla_RAP'] = df_p['Mezcla'] + " (" + df_p['RAP'].astype(str) + ")"
            df_p['Etiqueta_Corta'] = (
                df_p['Mezcla'] + " " +
                df_p['RAP'].astype(str).str.replace('Sin_RAP', '0%RA', regex=False).str.replace('Con_RAP', 'RA', regex=False) +
                " " + df_p['Envejecimiento'].astype(str)
            )

        return df_p.reset_index(drop=True)
    except Exception as e:
        st.warning(f"Error cargando '{archivo_pista}': {e}")
        return None


@st.cache_data
def agregar_centroide_prepico(df_main):
    if not os.path.exists('datos_brutos.xlsx'):
        return df_main

    try:
        df_b = pd.read_excel('datos_brutos.xlsx', sheet_name=0, header=None)
        resultados = []

        for i in range(0, df_b.shape[1], 2):
            mezcla_orig = str(df_b.iloc[0, i]).strip()
            if mezcla_orig.lower() == 'nan':
                continue

            rap_orig = str(df_b.iloc[1, i]).strip()
            env_orig = str(df_b.iloc[2, i]).strip()
            probeta_orig = pd.to_numeric(df_b.iloc[3, i], errors='coerce')

            start_row = 4
            for row_idx in range(4, 10):
                try:
                    float(df_b.iloc[row_idx, i])
                    start_row = row_idx
                    break
                except Exception:
                    pass

            df_xy = df_b.iloc[start_row:, [i, i + 1]].copy()
            df_xy.columns = ['x', 'y']
            df_xy['x'] = pd.to_numeric(df_xy['x'], errors='coerce')
            df_xy['y'] = pd.to_numeric(df_xy['y'], errors='coerce')
            df_xy = df_xy.dropna(subset=['x', 'y'])

            x = df_xy['x'].values
            y = df_xy['y'].values
            if len(x) == 0:
                continue

            idx_peak = np.argmax(y)
            if idx_peak == 0:
                continue

            x_pre = x[:idx_peak + 1]
            y_pre = y[:idx_peak + 1]

            # Integración geométrica exacta por trapecios
            area_real = 0.0
            Qx_real = 0.0
            for k in range(1, len(x_pre)):
                dx = x_pre[k] - x_pre[k - 1]
                area_real += ((y_pre[k] + y_pre[k - 1]) / 2.0) * dx
                Qx_real += (dx / 6.0) * (y_pre[k]**2 + (y_pre[k] * y_pre[k - 1]) + y_pre[k - 1]**2)

            centroide_y = Qx_real / area_real if area_real > 0 else np.nan

            resultados.append({
                'Mezcla': mezcla_orig,
                'RAP': rap_orig,
                'Envejecimiento': env_orig,
                'Probeta': probeta_orig,
                'Centroide_Prepico': centroide_y
            })

        df_calc = pd.DataFrame(resultados)
        if df_calc.empty:
            return df_main

        return pd.merge(
            df_main, df_calc,
            on=['Mezcla', 'RAP', 'Envejecimiento', 'Probeta'],
            how='left'
        )
    except Exception as e:
        st.warning(f"Error procesando centroides: {e}")
        return df_main


@st.cache_data
def obtener_curvas_ejemplo():
    if not os.path.exists('datos_brutos.xlsx'):
        return None

    try:
        df_b = pd.read_excel('datos_brutos.xlsx', sheet_name=0, header=None)
        curvas = {'AC16': None, 'AC22': None, 'SMA16m': None, 'BBTM11B': None}

        for i in range(0, df_b.shape[1], 2):
            mezcla_orig = str(df_b.iloc[0, i]).strip()
            rap = str(df_b.iloc[1, i]).upper().strip()
            env = str(df_b.iloc[2, i]).strip()

            if mezcla_orig not in curvas or env.lower() != 'control' or 'SIN' not in rap:
                continue

            if curvas[mezcla_orig] is None:
                start_row = 4
                for r in range(4, 10):
                    try:
                        float(df_b.iloc[r, i])
                        start_row = r
                        break
                    except Exception:
                        pass

                df_xy = df_b.iloc[start_row:, [i, i + 1]].copy()
                df_xy.columns = ['x', 'y']
                df_xy['x'] = pd.to_numeric(df_xy['x'], errors='coerce')
                df_xy['y'] = pd.to_numeric(df_xy['y'], errors='coerce')
                df_xy = df_xy.dropna(subset=['x', 'y'])

                if len(df_xy) > 20:
                    curvas[mezcla_orig] = (df_xy['x'].values, df_xy['y'].values, f"{mezcla_orig} ({env})")
        return curvas
    except Exception:
        return None


# --- CARGA Y CÁLCULO DE PARÁMETROS DERIVADOS (DATASET COMPLETO) ---
df = cargar_datos()
df = agregar_centroide_prepico(df)
df_pista = cargar_datos_pista()

if 'm75' in df.columns:
    df['abs_m75'] = df['m75'].abs()

if {'Gf_prepico', 'Centroide_Prepico', 'abs_m75'}.issubset(df.columns):
    df['Num_Fisuracion_Centroide'] = 2 * df['Gf_prepico'] * (df['Centroide_Prepico'] * 1000)
    df['Indice_Fisuracion_Centroide'] = df['Num_Fisuracion_Centroide'] / df['abs_m75'].replace(0, np.nan)

if {'Centroide_Prepico', 'Carga_pico'}.issubset(df.columns):
    df['Cociente_Forma'] = df['Centroide_Prepico'] / df['Carga_pico']

# --- SUBCONJUNTO EXCLUSIVO PARA TAB 1 (JUSTIFICACIÓN DEL ÍNDICE) ---
mask_tab1 = (
    (df['Mezcla'].isin(['AC16', 'AC22']) & df['RAP'].astype(str).str.lower().isin(['sin_rap', '0'])) |
    (df['Mezcla'].isin(['BBTM11B', 'SMA16m']))
)
df_just = df[mask_tab1].copy().reset_index(drop=True)
params_disponibles = [c for c in PARAMS_ANALISIS if c in df_just.columns]

COL_IDX = 'Indice_Fisuracion_Centroide'
LBL_IDX = 'Índice de Fisuración - IF (N)'

st.markdown("---")

# ---------------------------------------------------------
# 3. PESTAÑAS DE NAVEGACIÓN
# ---------------------------------------------------------
tab_justificacion, tab_validacion, tab_durabilidad, tab_pista, tab_bmd = st.tabs([
    "Justificación del Índice",
    "Validación del Índice",
    "Análisis de Durabilidad",
    "Análisis de Pista (RDI)",
    "Diagrama BMD (I₁ vs. SMCI)"
])

# --- PESTAÑA 1: JUSTIFICACIÓN DEL ÍNDICE ---
with tab_justificacion:
    st.header("1. Justificación del Índice (Análisis Paramétrico)")
    st.caption(f"Subconjunto activo: AC16 (Sin_RAP), AC22 (Sin_RAP), BBTM11B y SMA16m — Total: {len(df_just)} probetas.")

    # 1.0 Curvas Fuerza-Desplazamiento
    st.subheader("1.0. Morfología de las Curvas Fuerza-Desplazamiento")
    st.markdown("Visualización de una curva representativa real en estado de **Control (Sin RAP)** para cada mezcla base extraída de los datos brutos.")

    curvas_dict = obtener_curvas_ejemplo()
    if curvas_dict:
        fig_curvas = go.Figure()

        for nombre_mix, data in curvas_dict.items():
            if data is not None:
                x_val, y_val, label = data
                color_linea = COLOR_MAP_TIPO.get(obtener_tipo_mezcla(nombre_mix), '#333333')
                fig_curvas.add_trace(go.Scatter(
                    x=x_val, y=y_val, mode='lines', name=label,
                    line=dict(color=color_linea, width=2.5)
                ))

        fig_curvas.update_layout(height=450, xaxis_title="Desplazamiento (mm)", yaxis_title="Fuerza (kN)", margin=dict(t=30))
        st.plotly_chart(fig_curvas, use_container_width=True)
    else:
        st.info("No se pudieron cargar las curvas representativas desde 'datos_brutos.xlsx'.")

    st.markdown("---")

    # 1.1 Comparativa Directa por Parámetro (Medias)
    st.subheader("1.1. Comparativa Directa por Parámetro (Medias)")
    param_bar = st.selectbox("Parámetro (Eje Y):", params_disponibles, key="bar_y")

    df_barras = df_just.groupby(['Todas', 'Tipo_Mezcla'])[param_bar].mean().reset_index()

    fig_bar = px.bar(
        df_barras, x='Todas', y=param_bar, color='Tipo_Mezcla',
        barmode='relative', text_auto='.2f',
        color_discrete_map=COLOR_MAP_TIPO,
        labels={'Tipo_Mezcla': 'Mezcla'}
    )

    for m in df_just['Mezcla'].dropna().unique():
        for r in df_just['RAP'].dropna().unique():
            df_ctrl = df_just[(df_just['Mezcla'] == m) & (df_just['RAP'] == r) & (df_just['Envejecimiento'] == 'Control')]
            df_e2 = df_just[(df_just['Mezcla'] == m) & (df_just['RAP'] == r) & (df_just['Envejecimiento'] == 'E2')]

            if not df_ctrl.empty and not df_e2.empty:
                x_ctrl = df_ctrl['Todas'].iloc[0]
                x_e2 = df_e2['Todas'].iloc[0]

                if x_ctrl != x_e2:
                    fig_bar.add_trace(go.Scatter(
                        x=[x_ctrl, x_e2],
                        y=[df_ctrl[param_bar].mean(), df_e2[param_bar].mean()],
                        mode='lines+markers',
                        line=dict(width=2.5, dash='dot', color='rgba(50,50,50,0.8)'),
                        marker=dict(size=7, color='black', symbol='circle'),
                        showlegend=False,
                        hoverinfo='skip'
                    ))

    fig_bar.update_layout(height=450, xaxis_tickangle=-45)
    st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("---")

    # 1.2 Análisis de Dispersión y Variabilidad
    st.subheader("1.2. Análisis de Dispersión y Variabilidad")
    st.markdown("Las cajas muestran la dispersión real de los datos, la mediana central y los posibles valores atípicos (*outliers*).")

    param_box = st.selectbox("Parámetro (Eje Y):", params_disponibles, key="box_y")

    df_cajas = df_just.sort_values('Todas').copy()

    fig_box = px.box(
        df_cajas, x='Todas', y=param_box, color='Tipo_Mezcla',
        points="all",
        color_discrete_map=COLOR_MAP_TIPO,
        labels={'Tipo_Mezcla': 'Mezcla'}
    )

    fig_box.update_layout(height=500, xaxis_tickangle=-45)
    st.plotly_chart(fig_box, use_container_width=True)

    st.markdown("---")

    # 1.3 Balance Energético de Fractura
    st.subheader("1.3. Balance Energético de Fractura")
    if {'Gf_prepico', 'Gf_postpico'}.issubset(df_just.columns):
        mezclas_just = df_just['Mezcla'].dropna().unique().tolist()
        col3A, col3B, col3C = st.columns(3)
        with col3A:
            filtro_mezcla_t5 = st.selectbox("Elegir Mezcla:", ["Todas"] + mezclas_just, key="t5_mezcla_ener")
        with col3B:
            eje_x_energia = st.selectbox("Agrupar gráficas por (Eje X):", ["Todas", "Envejecimiento", "RAP"], key="t5_var_ener")
        with col3C:
            tipo_vista = st.radio("Modo de representación:", ["Valores Absolutos (J/m²)", "Porcentaje Relativo (100%)"], horizontal=False, key="energia_modo")

        df_energia = df_just[df_just['Mezcla'] == filtro_mezcla_t5].copy() if filtro_mezcla_t5 != "Todas" else df_just.copy()

        if not df_energia.empty:
            df_g_mean = df_energia.groupby(eje_x_energia)[['Gf_prepico', 'Gf_postpico']].mean().reset_index()
            if tipo_vista == "Porcentaje Relativo (100%)":
                total_gf = df_g_mean['Gf_prepico'] + df_g_mean['Gf_postpico']
                df_g_mean['Gf_prepico'] = (df_g_mean['Gf_prepico'] / total_gf) * 100
                df_g_mean['Gf_postpico'] = (df_g_mean['Gf_postpico'] / total_gf) * 100
                eje_y_titulo = "Porcentaje de Energía (%)"
            else:
                eje_y_titulo = "Energía (J/m²)"

            df_melted = pd.melt(
                df_g_mean, id_vars=[eje_x_energia],
                value_vars=['Gf_prepico', 'Gf_postpico'],
                var_name='Fase_Energia', value_name='Valor'
            )
            fig_stack = px.bar(
                df_melted, x=eje_x_energia, y='Valor', color='Fase_Energia',
                barmode='stack', text_auto='.1f',
                color_discrete_map={'Gf_prepico': '#3498db', 'Gf_postpico': '#e67e22'}
            )
            fig_stack.update_layout(height=400, xaxis_tickangle=-45, yaxis_title=eje_y_titulo)
            st.plotly_chart(fig_stack, use_container_width=True)
        else:
            st.warning("No hay datos disponibles con los filtros actuales.")

    st.markdown("---")

    # 1.4 ANOVA 1 Vía
    st.subheader("1.4. Análisis de Poder Discriminatorio (ANOVA - 1 Vía)")
    st.markdown("Calcula el Valor F aislando un solo factor. **A mayor F, mayor poder separador tiene la variable.**")

    target_col = st.radio(
        "Selecciona la variable objetivo a clasificar:",
        ["Mezcla", "Envejecimiento"],
        horizontal=True,
        key="anova_target"
    )

    df_ml = df_just.dropna(subset=params_disponibles + [target_col]).copy()

    if len(df_ml[target_col].unique()) > 1 and len(df_ml) >= 5:
        f_data = []
        for col in params_disponibles:
            groups = [group[col].values for _, group in df_ml.groupby(target_col) if len(group) > 0]
            if len(groups) > 1:
                f_stat, p_val = f_oneway(*groups)
                f_data.append({'Parámetro': col, 'F-Value': f_stat, 'p-value': p_val})

        if f_data:
            df_f = pd.DataFrame(f_data).sort_values('F-Value', ascending=False)
            df_f['p-value_fmt'] = df_f['p-value'].apply(lambda x: f"{x:.2e}" if x < 0.001 else f"{x:.3f}")

            fig_anova = px.bar(
                df_f, x='F-Value', y='Parámetro', orientation='h', text_auto='.1f',
                color='F-Value', color_continuous_scale='Blues',
                hover_data={'p-value_fmt': True, 'F-Value': ':.2f', 'p-value': False},
                labels={'p-value_fmt': 'p-value'}
            )
            fig_anova.update_layout(yaxis={'categoryorder': 'total ascending'}, height=400, coloraxis_showscale=False)
            st.plotly_chart(fig_anova, use_container_width=True)
        else:
            st.warning("No se pudo calcular el ANOVA para estos grupos.")
    else:
        st.warning("No hay suficientes datos válidos para calcular el ANOVA.")

    st.markdown("---")

    # 1.5 ANOVA Factorial
    st.subheader("1.5. Resumen Global: ANOVA Factorial (Mezcla y Envejecimiento)")
    st.markdown("Tabla resumen con los Valores F y p-values de los parámetros seleccionados. Evalúa el efecto aislado de la Mezcla, el Envejecimiento y la Interacción simultánea entre ambos.")

    resultados_factorial = []
    for param in params_disponibles:
        df_temp = df_just[[param, 'Mezcla', 'Envejecimiento']].dropna()
        if len(df_temp['Mezcla'].unique()) > 1 and len(df_temp['Envejecimiento'].unique()) > 1:
            df_temp = df_temp.rename(columns={param: 'Y', 'Mezcla': 'F1', 'Envejecimiento': 'F2'})
            df_temp['F1'] = df_temp['F1'].astype(str)
            df_temp['F2'] = df_temp['F2'].astype(str)
            try:
                modelo_fact = smf.ols('Y ~ C(F1) + C(F2) + C(F1):C(F2)', data=df_temp).fit()
                anova_res = sm.stats.anova_lm(modelo_fact, typ=2)

                resultados_factorial.append({
                    'Parámetro': param,
                    'F (Mezcla)': anova_res.loc['C(F1)', 'F'],
                    'p-value (Mezcla)': anova_res.loc['C(F1)', 'PR(>F)'],
                    'F (Env.)': anova_res.loc['C(F2)', 'F'],
                    'p-value (Env.)': anova_res.loc['C(F2)', 'PR(>F)'],
                    'F (Inter.)': anova_res.loc['C(F1):C(F2)', 'F'],
                    'p-value (Inter.)': anova_res.loc['C(F1):C(F2)', 'PR(>F)']
                })
            except Exception:
                pass

    if resultados_factorial:
        df_res_fact = pd.DataFrame(resultados_factorial)

        def highlight_p_val(val):
            if pd.isna(val):
                return ''
            color = 'rgba(46, 204, 113, 0.2)' if val < 0.05 else 'rgba(231, 76, 60, 0.1)'
            return f'background-color: {color}'

        st.dataframe(
            df_res_fact.style
            .map(highlight_p_val, subset=['p-value (Mezcla)', 'p-value (Env.)', 'p-value (Inter.)'])
            .format({
                'F (Mezcla)': '{:.2f}', 'p-value (Mezcla)': '{:.4e}',
                'F (Env.)': '{:.2f}', 'p-value (Env.)': '{:.4e}',
                'F (Inter.)': '{:.2f}', 'p-value (Inter.)': '{:.4e}'
            }),
            use_container_width=True, height=400
        )
    else:
        st.warning("No se pudo calcular el ANOVA factorial para los datos actuales.")

    st.markdown("---")

    # 1.6 Cociente de Forma Pre-pico
    st.subheader("1.6. Análisis del Cociente de Forma Pre-pico (Centroide / Carga Pico)")
    st.info(
        "Si ese cociente es prácticamente constante, significa que la forma normalizada de la curva pre-pico es relativamente estable, "
        "y el centroide exacto aporta poca información adicional respecto a una aproximación basada en la carga máxima.\n\n"
        "Si hay diferencias entre mezclas y/o envejecimientos, entonces el centroide nos aporta información extra."
    )

    df_forma = df_just.dropna(subset=['Cociente_Forma', 'Mezcla', 'Envejecimiento'])
    if not df_forma.empty:
        fig_forma = px.box(
            df_forma, x='Mezcla', y='Cociente_Forma', color='Envejecimiento',
            points='all', hover_data=['RAP', 'Probeta'],
            labels={'Cociente_Forma': 'Cociente (Centroide / Carga Pico)'},
            color_discrete_sequence=px.colors.qualitative.Set1
        )
        fig_forma.update_layout(height=450)
        st.plotly_chart(fig_forma, use_container_width=True)

    st.markdown("---")

    # 1.7 PCA
    st.subheader("1.7. Análisis de Componentes Principales (PCA)")
    st.markdown("Visualización de las cargas (*loadings*) de los componentes principales basados en las variables del ANOVA.")

    if len(params_disponibles) > 1:
        df_pca = df_just[params_disponibles].dropna()
        if len(df_pca) > 5:
            X_scaled = StandardScaler().fit_transform(df_pca)
            pca = PCA(n_components=2).fit(X_scaled)
            loadings = pca.components_.T

            fig_pca, ax_pca = plt.subplots(figsize=(10, 8))
            ax_pca.set_xlim(-1, 1)
            ax_pca.set_ylim(-1, 1)
            ax_pca.axhline(0, color='grey', linestyle='--', alpha=0.5)
            ax_pca.axvline(0, color='grey', linestyle='--', alpha=0.5)
            ax_pca.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% Varianza)")
            ax_pca.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% Varianza)")

            texts_positions = []
            for i, feature in enumerate(params_disponibles):
                x, y = loadings[i, 0], loadings[i, 1]
                ax_pca.arrow(0, 0, x, y, head_width=0.03, head_length=0.03, fc='crimson', ec='crimson', alpha=0.8)

                tx, ty = x * 1.15, y * 1.15
                colision = True
                intentos = 0
                while colision and intentos < 10:
                    colision = False
                    for pos_x, pos_y in texts_positions:
                        if abs(tx - pos_x) < 0.25 and abs(ty - pos_y) < 0.07:
                            ty += 0.04 if ty >= pos_y else -0.04
                            colision = True
                    intentos += 1

                texts_positions.append((tx, ty))
                ax_pca.text(
                    tx, ty, feature, color='black', ha='center', va='center', fontsize=10,
                    bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', boxstyle='round,pad=0.2')
                )

            ax_pca.grid(True, linestyle=':', alpha=0.6)
            _, col_pcaB, _ = st.columns([1, 2, 1])
            with col_pcaB:
                st.pyplot(fig_pca)
        else:
            st.warning("No hay suficientes datos válidos para realizar el PCA.")
    else:
        st.warning("Faltan variables necesarias para realizar el PCA.")

# --- PESTAÑA 2: VALIDACIÓN DEL ÍNDICE (TODAS LAS MEZCLAS) ---
with tab_validacion:
    st.header("2. Validación del Índice: Tolerancia a la Fisuración")

    if COL_IDX not in df.columns:
        st.warning(f"No se pudo calcular el {LBL_IDX}. Faltan datos necesarios para su formulación.")
    else:
        st.subheader("2.1. Comparativa del Índice por Mezcla")

        df_barras_val = df.dropna(subset=[COL_IDX]).groupby(['Todas', 'Tipo_Mezcla'])[COL_IDX].mean().reset_index()

        fig_bar_val = px.bar(
            df_barras_val, x='Todas', y=COL_IDX, color='Tipo_Mezcla',
            barmode='relative', text_auto='.2f',
            color_discrete_map=COLOR_MAP_TIPO,
            labels={'Tipo_Mezcla': 'Familia de Mezcla'}
        )

        for m in df['Mezcla'].dropna().unique():
            for r in df['RAP'].dropna().unique():
                df_ctrl = df[(df['Mezcla'] == m) & (df['RAP'] == r) & (df['Envejecimiento'] == 'Control')]
                df_e2 = df[(df['Mezcla'] == m) & (df['RAP'] == r) & (df['Envejecimiento'] == 'E2')]

                if not df_ctrl.empty and not df_e2.empty:
                    x_ctrl = df_ctrl['Todas'].iloc[0]
                    x_e2 = df_e2['Todas'].iloc[0]

                    if x_ctrl != x_e2:
                        fig_bar_val.add_trace(go.Scatter(
                            x=[x_ctrl, x_e2],
                            y=[df_ctrl[COL_IDX].mean(), df_e2[COL_IDX].mean()],
                            mode='lines+markers',
                            line=dict(width=2.5, dash='dot', color='rgba(50,50,50,0.8)'),
                            marker=dict(size=7, color='black', symbol='circle'),
                            showlegend=False,
                            hoverinfo='skip'
                        ))

        fig_bar_val.update_layout(height=500, xaxis_tickangle=-45, yaxis_title=LBL_IDX)
        st.plotly_chart(fig_bar_val, use_container_width=True)

# --- PESTAÑA 3: ANÁLISIS DE DURABILIDAD (SOLO MEZCLAS CON CONTROL Y E2) ---
with tab_durabilidad:
    st.header("3. Análisis de Durabilidad: Retención de Fisuración")
    st.markdown("Espacio de diseño y tabla de diagnóstico evaluando únicamente las mezclas que disponen de estados **Control** y **E2**.")

    if COL_IDX not in df.columns:
        st.warning(f"No se pudo calcular el {LBL_IDX}. Faltan datos necesarios para su formulación.")
    else:
        df_dur = df.groupby(['Mezcla', 'Tipo_Mezcla', 'RAP', 'Envejecimiento'])[COL_IDX].mean().reset_index()
        try:
            df_pivot = df_dur.pivot(index=['Mezcla', 'Tipo_Mezcla', 'RAP'], columns='Envejecimiento', values=COL_IDX).reset_index()
            if {'Control', 'E2'}.issubset(df_pivot.columns):
                # Excluimos cualquier combinación que no tenga ambos estados (Control y E2)
                df_pivot_val = df_pivot.dropna(subset=['Control', 'E2']).copy().reset_index(drop=True)
                df_pivot_val['Indice_Durabilidad_E2 (%)'] = (df_pivot_val['E2'] / df_pivot_val['Control']) * 100

                if df_pivot_val.empty:
                    st.warning("No hay mezclas con ambos estados (Control y E2) para calcular la durabilidad.")
                else:
                    col_durA, col_durB = st.columns([1.5, 1])

                    with col_durA:
                        tab_limpio, tab_div = st.tabs(["Gráfico Limpio", "Gráfico con Divisiones"])

                        fig_limpio = px.scatter(
                            df_pivot_val, x='Control', y='Indice_Durabilidad_E2 (%)',
                            color='Tipo_Mezcla', symbol='RAP', hover_data=['Mezcla', 'RAP', 'E2'],
                            labels={
                                'Control': f'{LBL_IDX} (Control)',
                                'Indice_Durabilidad_E2 (%)': 'Índice de Durabilidad E2 (%)',
                                'Tipo_Mezcla': 'Familia de Mezcla'
                            },
                            color_discrete_map=COLOR_MAP_TIPO
                        )
                        fig_limpio.update_traces(marker=dict(size=14, line=dict(width=1, color='DarkSlateGrey')))

                        threshold_x = df_pivot_val['Control'].median()
                        if pd.isna(threshold_x) or threshold_x == 0:
                            threshold_x = df_pivot_val['Control'].max() / 2

                        max_x_dur = max(df_pivot_val['Control'].max() * 1.15, threshold_x * 1.5)
                        max_y_dur = max(df_pivot_val['Indice_Durabilidad_E2 (%)'].max() * 1.15, 120)

                        fig_limpio.update_layout(
                            height=550,
                            title=f"Espacio de Diseño de Durabilidad - {LBL_IDX}",
                            xaxis=dict(range=[0, max_x_dur], rangemode='tozero'),
                            yaxis=dict(range=[0, max_y_dur], rangemode='tozero')
                        )

                        fig_div = go.Figure(fig_limpio)
                        fig_div.add_shape(type="line", x0=threshold_x, y0=0, x1=threshold_x, y1=max_y_dur, line=dict(color="black", dash="dash", width=2), layer="below")
                        fig_div.add_shape(type="line", x0=0, y0=80, x1=max_x_dur, y1=80, line=dict(color="red", dash="dash", width=2), layer="below")
                        fig_div.add_shape(type="line", x0=threshold_x, y0=30, x1=max_x_dur, y1=30, line=dict(color="red", dash="dash", width=2), layer="below")

                        arrow_style = dict(showarrow=False, font=dict(size=40, color="rgba(200, 50, 50, 0.15)"))
                        arrow_style_green = dict(showarrow=False, font=dict(size=40, color="rgba(50, 200, 50, 0.15)"))

                        mid_x_left = threshold_x / 2
                        mid_x_right = threshold_x + (max_x_dur - threshold_x) / 2

                        fig_div.add_annotation(x=mid_x_left, y=80 + (max_y_dur - 80) / 2, text="⬆⬆", **arrow_style_green)
                        fig_div.add_annotation(x=mid_x_left, y=40, text="⬇⬇", **arrow_style)
                        fig_div.add_annotation(x=mid_x_right, y=80 + (max_y_dur - 80) / 2, text="⬆⬆", **arrow_style_green)
                        fig_div.add_annotation(x=mid_x_right, y=30 + (80 - 30) / 2, text="⬆", **arrow_style_green)
                        fig_div.add_annotation(x=mid_x_right, y=15, text="⬇⬇", **arrow_style)

                        with tab_limpio:
                            st.plotly_chart(fig_limpio, use_container_width=True)
                        with tab_div:
                            st.plotly_chart(fig_div, use_container_width=True)

                    with col_durB:
                        st.markdown("**Tabla de Diagnóstico**")
                        cols_show = [c for c in ['Mezcla', 'RAP', 'Control', 'E1', 'E2', 'Indice_Durabilidad_E2 (%)'] if c in df_pivot_val.columns]
                        st.dataframe(
                            df_pivot_val[cols_show].style.format(
                                {'Control': '{:.2f}', 'E1': '{:.2f}', 'E2': '{:.2f}', 'Indice_Durabilidad_E2 (%)': '{:.1f}%'},
                                na_rep="-"
                            ),
                            use_container_width=True
                        )
            else:
                st.warning("Faltan columnas de estado 'Control' o 'E2' para calcular la durabilidad.")
        except Exception as e:
            st.warning(f"No se pudo generar el espacio de durabilidad: {e}")

# --- PESTAÑA 4: ANÁLISIS DE PISTA (UNE-EN 12697-22) ---
with tab_pista:
    st.header("4. Evaluación del Ensayo de Pista (UNE-EN 12697-22)")

    if df_pista is None or df_pista.empty:
        st.warning("No se encontró el archivo 'pista.xlsx' (ni 'pista_2.xlsx') o está vacío. Asegúrate de que esté en el mismo directorio.")
    else:
        st.caption(f"Base de datos de pista activa: **{len(df_pista)} registros** ({df_pista['Mezcla'].nunique()} mezclas distintas).")

        with st.expander("Criterios técnicos del ensayo de pista y formulación de indicadores", expanded=False):
            st.markdown(
                """
- **Tramo de análisis (5.000–10.000 ciclos):** la pendiente de deformación (`WTS`) en la segunda mitad aísla la fluencia viscoplástica estacionaria del reacomodo inicial (0–5.000 ciclos), que queda ya integrado en la rodera acumulada (`PRD`).
- **Indicadores evaluados:**
  - $I_1 = \\frac{1}{\\text{PRD} \\cdot \\text{WTS}}$ — indicador simplificado basado en parámetros normativos (recomendado para BMD).
  - $I_2 = \\frac{\\Phi}{\\text{PRD} \\cdot \\text{WTS}}$ — índice RDI completo con factor de forma ($\\Phi$).
- **Diagnóstico del factor de forma ($\\Phi$):** $\\Phi > 0,75$ indica estabilización inicial rápida; $\\Phi \\approx 0,50$ crecimiento lineal continuo; $\\Phi < 0,60$ alerta de posible entrada en fase terciaria.
                """
            )

        etiquetas_params_pista = {
            'PRD': 'PRD (%) — Profundidad proporcional de rodera',
            'WTS': 'WTS (mm/10³ ciclos) — Velocidad de deformación',
            'RD': 'RD (mm) — Profundidad de rodera',
            'Factor_forma': 'Factor de forma (Φ)'
        }
        etiquetas_ind_pista = {
            'I1': 'I₁ = 1 / (PRD · WTS) — Simplificado',
            'I2': 'I₂ = Φ / (PRD · WTS) — RDI con Φ'
        }
        params_pista_disp = [k for k in etiquetas_params_pista.keys() if k in df_pista.columns]
        ind_pista_disp = [k for k in etiquetas_ind_pista.keys() if k in df_pista.columns]

        # ---------------------------------------------------------
        # 4.1 ANÁLISIS DE PARÁMETROS: GRÁFICO DE BARRAS POR MEZCLA (RA)
        # ---------------------------------------------------------
        st.subheader("4.1. Análisis de Parámetros de Pista")

        if params_pista_disp:
            param_bar_pista = st.selectbox(
                "Selecciona el parámetro de pista (Eje Y):",
                params_pista_disp,
                format_func=lambda k: etiquetas_params_pista[k],
                key="pista_bar_param_41"
            )

            df_pista_41 = df_pista.sort_values(['Mezcla', 'RAP', 'Envejecimiento']).copy()
            fmt_41 = '.4f' if param_bar_pista == 'WTS' else ('.2f' if param_bar_pista == 'PRD' else '.3f')

            fig_pista_41 = px.bar(
                df_pista_41, x='Todas', y=param_bar_pista, color='Mezcla_RAP',
                barmode='relative', text_auto=fmt_41,
                hover_data=['RAP', 'Envejecimiento'],
                labels={
                    'Todas': 'Mezcla y Estado',
                    param_bar_pista: etiquetas_params_pista[param_bar_pista],
                    'Mezcla_RAP': 'Mezcla (RA)'
                },
                color_discrete_sequence=['#1b365d', '#2e86c1', '#e67e22', '#27ae60', '#8e44ad', '#c0392b']
            )

            # Líneas de evolución Control -> E2
            for m in df_pista_41['Mezcla'].dropna().unique():
                for r in df_pista_41['RAP'].dropna().unique():
                    df_c = df_pista_41[(df_pista_41['Mezcla'] == m) & (df_pista_41['RAP'] == r) & (df_pista_41['Envejecimiento'] == 'Control')]
                    df_e = df_pista_41[(df_pista_41['Mezcla'] == m) & (df_pista_41['RAP'] == r) & (df_pista_41['Envejecimiento'] == 'E2')]
                    if not df_c.empty and not df_e.empty:
                        fig_pista_41.add_trace(go.Scatter(
                            x=[df_c['Todas'].iloc[0], df_e['Todas'].iloc[0]],
                            y=[df_c[param_bar_pista].mean(), df_e[param_bar_pista].mean()],
                            mode='lines+markers',
                            line=dict(width=2.5, dash='dot', color='rgba(50,50,50,0.85)'),
                            marker=dict(size=7, color='black'),
                            showlegend=False,
                            hoverinfo='skip'
                        ))

            fig_pista_41.update_layout(height=450, xaxis_tickangle=-25, yaxis=dict(rangemode='tozero'))
            st.plotly_chart(fig_pista_41, use_container_width=True)

        st.markdown("---")

        # ---------------------------------------------------------
        # 4.2 MATRIZ DE CORRELACIÓN ENTRE PARÁMETROS
        # ---------------------------------------------------------
        st.subheader("4.2. Matriz de Correlación entre Parámetros de Pista")

        col_cor_p1, col_cor_p2 = st.columns([1.1, 1.1])

        with col_cor_p1:
            if len(params_pista_disp) >= 2:
                corr_params = df_pista[params_pista_disp].corr(method='pearson')
                fig_heat_params = px.imshow(
                    corr_params, text_auto='.3f', color_continuous_scale='RdBu_r',
                    zmin=-1, zmax=1, aspect='auto',
                    title="Matriz de Correlación de Pearson (Parámetros)"
                )
                fig_heat_params.update_layout(height=380)
                st.plotly_chart(fig_heat_params, use_container_width=True)

        with col_cor_p2:
            st.markdown("**Detalle de Correlaciones por Pares (Pearson y Spearman)**")
            pares_params = [
                ('PRD', 'WTS', 'PRD vs. WTS'),
                ('WTS', 'Factor_forma', 'WTS vs. Φ'),
                ('PRD', 'Factor_forma', 'PRD vs. Φ'),
                ('RD', 'PRD', 'RD vs. PRD'),
                ('RD', 'WTS', 'RD vs. WTS'),
                ('RD', 'Factor_forma', 'RD vs. Φ')
            ]
            filas_cor_p = []
            for c1, c2, lbl in pares_params:
                if {c1, c2}.issubset(df_pista.columns):
                    sub_c = df_pista[[c1, c2]].dropna()
                    if len(sub_c) >= 3:
                        r_v, p_v = pearsonr(sub_c[c1], sub_c[c2])
                        rho_v, _ = spearmanr(sub_c[c1], sub_c[c2])
                        filas_cor_p.append({
                            'Par de parámetros': lbl,
                            'Pearson (r)': r_v,
                            'p-value': p_v,
                            'Spearman (ρ)': rho_v
                        })

            if filas_cor_p:
                df_cor_p_tbl = pd.DataFrame(filas_cor_p)

                def highlight_p_cor(val):
                    if pd.isna(val):
                        return ''
                    return 'background-color: rgba(46, 204, 113, 0.2)' if val < 0.05 else ''

                st.dataframe(
                    df_cor_p_tbl.style
                    .map(highlight_p_cor, subset=['p-value'])
                    .format({'Pearson (r)': '{:+.3f}', 'p-value': '{:.4f}', 'Spearman (ρ)': '{:+.3f}'}),
                    use_container_width=True, height=280
                )

        st.markdown("---")

        # ---------------------------------------------------------
        # 4.3 PRESENTACIÓN DE LOS DOS ÍNDICES (I1 e I2)
        # ---------------------------------------------------------
        st.subheader("4.3. Presentación de Indicadores de Resistencia a Roderas (I₁ e I₂)")

        col_idx1, col_idx2 = st.columns([1.25, 1.15])

        with col_idx1:
            if ind_pista_disp:
                ind_bar_sel = st.selectbox(
                    "Indicador a visualizar:",
                    ind_pista_disp,
                    format_func=lambda k: etiquetas_ind_pista[k],
                    key="pista_ind_bar"
                )

                df_pista_43 = df_pista.sort_values(['Mezcla', 'RAP', 'Envejecimiento']).copy()

                fig_ind_bar = px.bar(
                    df_pista_43, x='Todas', y=ind_bar_sel, color='Mezcla_RAP',
                    barmode='relative', text_auto='.3f',
                    color_discrete_sequence=['#1b365d', '#2e86c1', '#e67e22', '#27ae60', '#8e44ad', '#c0392b'],
                    labels={
                        'Todas': 'Mezcla y Estado',
                        ind_bar_sel: etiquetas_ind_pista[ind_bar_sel],
                        'Mezcla_RAP': 'Mezcla (RA)'
                    }
                )

                # Líneas de evolución Control -> E2
                for m in df_pista_43['Mezcla'].dropna().unique():
                    for r in df_pista_43['RAP'].dropna().unique():
                        df_c = df_pista_43[(df_pista_43['Mezcla'] == m) & (df_pista_43['RAP'] == r) & (df_pista_43['Envejecimiento'] == 'Control')]
                        df_e = df_pista_43[(df_pista_43['Mezcla'] == m) & (df_pista_43['RAP'] == r) & (df_pista_43['Envejecimiento'] == 'E2')]
                        if not df_c.empty and not df_e.empty:
                            fig_ind_bar.add_trace(go.Scatter(
                                x=[df_c['Todas'].iloc[0], df_e['Todas'].iloc[0]],
                                y=[df_c[ind_bar_sel].mean(), df_e[ind_bar_sel].mean()],
                                mode='lines+markers',
                                line=dict(width=2.5, dash='dot', color='rgba(50,50,50,0.85)'),
                                marker=dict(size=7, color='black'),
                                showlegend=False,
                                hoverinfo='skip'
                            ))

                fig_ind_bar.update_layout(height=430, xaxis_tickangle=-25)
                st.plotly_chart(fig_ind_bar, use_container_width=True)

        with col_idx2:
            st.markdown("**Tabla Maestra de Parámetros e Indicadores (I₁ e I₂)**")
            cols_pista_show = [
                c for c in ['Mezcla', 'RAP', 'Envejecimiento', 'RD', 'PRD', 'WTS', 'Factor_forma', 'I1', 'I2']
                if c in df_pista.columns
            ]

            def highlight_phi(val):
                if pd.isna(val):
                    return ''
                if val < 0.60:
                    return 'background-color: rgba(231, 76, 60, 0.25); font-weight: bold'
                return ''

            fmt_pista = {
                'RD': '{:.3f}',
                'PRD': '{:.2f}',
                'WTS': '{:.4f}',
                'Factor_forma': '{:.3f}',
                'I1': '{:.3f}',
                'I2': '{:.3f}'
            }
            styler_pista = df_pista[cols_pista_show].style.format(
                {k: v for k, v in fmt_pista.items() if k in cols_pista_show},
                na_rep="-"
            )
            if 'Factor_forma' in cols_pista_show:
                styler_pista = styler_pista.map(highlight_phi, subset=['Factor_forma'])

            st.dataframe(styler_pista, use_container_width=True, height=340)
            st.caption("Se resalta en rojo cualquier mezcla con Factor de forma (Φ) < 0,60 por posible entrada en fase terciaria.")

        st.markdown("---")

        # ---------------------------------------------------------
        # 4.4 RESOLUCIÓN DE EMPATES
        # ---------------------------------------------------------
        st.subheader("4.4. Poder Discriminatorio y Resolución de Empates")
        st.markdown(
            "Comparativa entre un parámetro clásico de rodera y los indicadores compuestos (**I₁** o **I₂**) "
            "para comprobar cómo se separan las mezclas con similar profundidad final pero distinta velocidad de fluencia (`WTS`)."
        )

        col_ctrl_emp1, col_ctrl_emp2, col_ctrl_emp3 = st.columns([1, 1, 1.4])
        with col_ctrl_emp1:
            param_clasico = st.selectbox(
                "Parámetro clásico (Izquierda):",
                [c for c in ['PRD', 'RD'] if c in df_pista.columns],
                key="emp_clasico"
            )
        with col_ctrl_emp2:
            ind_comp = st.selectbox(
                "Indicador compuesto (Derecha):",
                ind_pista_disp,
                format_func=lambda k: etiquetas_ind_pista[k],
                key="emp_compuesto"
            )
        with col_ctrl_emp3:
            vmin_c = float(df_pista[param_clasico].min())
            vmax_c = float(df_pista[param_clasico].max())
            default_low = 4.8 if param_clasico == 'PRD' else round(vmin_c + (vmax_c - vmin_c) * 0.3, 2)
            default_high = 5.4 if param_clasico == 'PRD' else round(vmin_c + (vmax_c - vmin_c) * 0.7, 2)
            rango_empate = st.slider(
                f"Rango de empate a destacar en {param_clasico}:",
                min_value=round(max(0.0, vmin_c - 0.5), 2),
                max_value=round(vmax_c + 0.5, 2),
                value=(
                    max(round(max(0.0, vmin_c - 0.5), 2), default_low),
                    min(round(vmax_c + 0.5, 2), default_high)
                ),
                step=0.1,
                key="emp_rango"
            )

        df_emp = df_pista.copy()
        df_emp['Grupo_Empate'] = np.where(
            (df_emp[param_clasico] >= rango_empate[0]) & (df_emp[param_clasico] <= rango_empate[1]),
            f"Empate en {param_clasico} ({rango_empate[0]:.1f}–{rango_empate[1]:.1f})",
            "Resto de mezclas"
        )
        color_empate = {
            f"Empate en {param_clasico} ({rango_empate[0]:.1f}–{rango_empate[1]:.1f})": "#e67e22",
            "Resto de mezclas": "#1b365d"
        }

        col_emp_l, col_emp_r = st.columns(2)
        with col_emp_l:
            fig_emp_l = px.bar(
                df_emp, x='Etiqueta_Corta', y=param_clasico, color='Grupo_Empate',
                barmode='relative', text_auto='.2f', color_discrete_map=color_empate,
                title=f"Parámetro clásico: {param_clasico} (menor es mejor)",
                labels={'Etiqueta_Corta': '', param_clasico: f"{param_clasico} ({'%' if param_clasico == 'PRD' else 'mm'})", 'Grupo_Empate': ''}
            )
            media_emp = df_emp[df_emp['Grupo_Empate'].str.startswith('Empate')][param_clasico].mean()
            if not pd.isna(media_emp):
                fig_emp_l.add_hline(y=media_emp, line_dash="dot", line_color="#e67e22", line_width=2)
            fig_emp_l.update_layout(height=400, xaxis_tickangle=-25, legend=dict(orientation="h", y=-0.28, x=0.5, xanchor="center"))
            st.plotly_chart(fig_emp_l, use_container_width=True)

        with col_emp_r:
            fig_emp_r = px.bar(
                df_emp, x='Etiqueta_Corta', y=ind_comp, color='Grupo_Empate',
                barmode='relative', text_auto='.2f', color_discrete_map=color_empate,
                title=f"Indicador {ind_comp} (mayor es mejor)",
                labels={'Etiqueta_Corta': '', ind_comp: ind_comp, 'Grupo_Empate': ''}
            )
            fig_emp_r.update_layout(height=400, xaxis_tickangle=-25, legend=dict(orientation="h", y=-0.28, x=0.5, xanchor="center"))
            st.plotly_chart(fig_emp_r, use_container_width=True)

        df_solo_emp = df_emp[df_emp['Grupo_Empate'].str.startswith('Empate')].copy()
        if len(df_solo_emp) >= 2 and {'I1', 'I2'}.issubset(df_solo_emp.columns):
            st.markdown(f"**Detalle de separación en las {len(df_solo_emp)} mezclas empatadas (ratio respecto al mínimo del grupo):**")
            df_ratio = df_solo_emp[['Mezcla', 'RAP', 'Envejecimiento', 'PRD', 'WTS', 'Factor_forma', 'I1', 'I2']].copy()
            for col_i in ['I1', 'I2']:
                min_i = df_ratio[col_i].min()
                df_ratio[f'{col_i} (ratio)'] = df_ratio[col_i].apply(lambda v: f"{v:.3f} ({v/min_i:.2f}x)" if min_i > 0 else f"{v:.3f}")
            st.dataframe(
                df_ratio[['Mezcla', 'RAP', 'Envejecimiento', 'PRD', 'WTS', 'Factor_forma', 'I1 (ratio)', 'I2 (ratio)']]
                .style.format({'PRD': '{:.2f}', 'WTS': '{:.4f}', 'Factor_forma': '{:.3f}'}),
                use_container_width=True
            )

        st.markdown("---")

        # ---------------------------------------------------------
        # 4.5 PESO REAL DE CADA PARÁMETRO EN EL ÍNDICE (ESCALA LOG)
        # ---------------------------------------------------------
        st.subheader("4.5. Peso Real de cada Parámetro en el Índice (Escala Logarítmica)")
        st.markdown(
            r"En un índice multiplicativo $\ln(\text{RDI}) = \ln(\Phi) - \ln(\text{PRD}) - \ln(\text{WTS})$, "
            r"el peso efectivo de cada variable viene dado por su desviación estándar logarítmica $\sigma(\ln X)$."
        )

        params_peso = [c for c in ['WTS', 'PRD', 'Factor_forma'] if c in df_pista.columns]
        params_tabla = [c for c in ['WTS', 'PRD', 'Factor_forma', 'RD'] if c in df_pista.columns]

        filas_peso = []
        for col in params_tabla:
            vals = df_pista[col].dropna()
            vals_pos = vals[vals > 0]
            if len(vals_pos) >= 2:
                vmin, vmax = vals_pos.min(), vals_pos.max()
                ratio_mm = vmax / vmin
                cv_pct = (vals_pos.std(ddof=1) / vals_pos.mean()) * 100.0
                sigma_ln = float(np.log(vals_pos).std(ddof=1))
                filas_peso.append({
                    'Parámetro': col,
                    'Mínimo': vmin,
                    'Máximo': vmax,
                    'Máx/Mín': ratio_mm,
                    'CV (%)': cv_pct,
                    'σ(ln X)': sigma_ln
                })

        if filas_peso:
            df_peso_all = pd.DataFrame(filas_peso)
            df_peso_idx = df_peso_all[df_peso_all['Parámetro'].isin(params_peso)].sort_values('σ(ln X)', ascending=True).copy()

            col_w1, col_w2 = st.columns([1.15, 1.15])
            with col_w1:
                color_peso = {
                    'WTS': '#1b365d',
                    'PRD': '#5499c7',
                    'Factor_forma': '#e67e22'
                }
                df_peso_idx['Texto'] = df_peso_idx.apply(lambda r: f"σ(ln) = {r['σ(ln X)']:.3f} (CV = {r['CV (%)']:.1f}%)", axis=1)
                fig_peso = px.bar(
                    df_peso_idx, x='σ(ln X)', y='Parámetro', orientation='h',
                    text='Texto', color='Parámetro', color_discrete_map=color_peso,
                    title="Contribución efectiva al índice: σ(ln X)"
                )
                fig_peso.update_traces(textposition='outside', cliponaxis=False)
                fig_peso.update_layout(
                    height=340, showlegend=False,
                    xaxis=dict(range=[0, df_peso_idx['σ(ln X)'].max() * 1.55], title="Desviación estándar logarítmica σ(ln X)"),
                    yaxis_title=""
                )
                st.plotly_chart(fig_peso, use_container_width=True)

            with col_w2:
                st.markdown("**Resumen Estadístico de Dispersión (incluye RD como referencia)**")
                st.dataframe(
                    df_peso_all.style.format({
                        'Mínimo': '{:.4f}',
                        'Máximo': '{:.4f}',
                        'Máx/Mín': '{:.2f}x',
                        'CV (%)': '{:.1f}%',
                        'σ(ln X)': '{:.3f}'
                    }),
                    use_container_width=True, height=230
                )

        st.markdown("---")

        # ---------------------------------------------------------
        # 4.6 CORRELACIÓN ENTRE INDICADORES (I1 vs. I2)
        # ---------------------------------------------------------
        st.subheader("4.6. Correlación entre Indicadores (I₁ vs. I₂)")

        if {'I1', 'I2'}.issubset(df_pista.columns):
            df_i12 = df_pista.dropna(subset=['I1', 'I2']).copy()
            if len(df_i12) >= 3:
                r_12, p_12 = pearsonr(df_i12['I1'], df_i12['I2'])
                rho_12, _ = spearmanr(df_i12['I1'], df_i12['I2'])

                slope, intercept = np.polyfit(df_i12['I1'], df_i12['I2'], 1)
                x_line = np.linspace(0, df_i12['I1'].max() * 1.08, 50)
                y_line = slope * x_line + intercept

                col_i12_l, col_i12_r = st.columns([1.6, 1])

                with col_i12_l:
                    fig_i12 = go.Figure()
                    fig_i12.add_trace(go.Scatter(
                        x=x_line, y=y_line, mode='lines',
                        line=dict(color='#e67e22', dash='dash', width=2),
                        name='Regresión lineal', hoverinfo='skip'
                    ))
                    fig_i12.add_trace(go.Scatter(
                        x=df_i12['I1'], y=df_i12['I2'],
                        mode='markers+text',
                        text=df_i12['Etiqueta_Corta'],
                        textposition='top center',
                        marker=dict(size=12, color='#1b365d', line=dict(width=1.2, color='white')),
                        name='Mezclas',
                        hovertemplate="<b>%{text}</b><br>I₁: %{x:.3f}<br>I₂ (RDI): %{y:.3f}<extra></extra>"
                    ))
                    fig_i12.add_annotation(
                        x=0.05, y=0.95, xref='paper', yref='paper',
                        text=f"<b>Pearson r = {r_12:.3f}</b> (p = {p_12:.4f})<br><b>Spearman ρ = {rho_12:.3f}</b>",
                        showarrow=False, align='left',
                        bgcolor='rgba(255,255,255,0.9)', bordercolor='#cccccc', borderwidth=1
                    )
                    fig_i12.update_layout(
                        title="Correlación entre Indicador Simplificado (I₁) y RDI con Φ (I₂)",
                        xaxis_title="I₁ = 1 / (PRD · WTS)",
                        yaxis_title="I₂ = Φ / (PRD · WTS) (RDI)",
                        xaxis=dict(rangemode='tozero'),
                        yaxis=dict(rangemode='tozero'),
                        height=450, showlegend=False
                    )
                    st.plotly_chart(fig_i12, use_container_width=True)

                with col_i12_r:
                    st.markdown("**Resumen de Equivalencia (I₁ vs. I₂)**")
                    m1, m2 = st.columns(2)
                    m1.metric("Pearson (r)", f"{r_12:.4f}")
                    m2.metric("Spearman (ρ)", f"{rho_12:.3f}")
                    st.metric("p-value (Pearson)", f"{p_12:.2e}" if p_12 < 0.001 else f"{p_12:.4f}")
                    st.info(
                        f"Con **n = {len(df_i12)}** mezclas, el ajuste lineal es "
                        f"$I_2 = {slope:.3f} \\cdot I_1 {intercept:+.3f}$. "
                        "Un valor de Spearman ρ = 1,000 confirma que ambos indicadores ordenan las mezclas de forma idéntica."
                    )
            else:
                st.warning("Se necesitan al menos 3 mezclas para calcular la correlación entre I₁ e I₂.")

# --- PESTAÑA 5: DIAGRAMA BMD CON ZONAS PG-3 (CLIMA MEDIO) Y ESCALA DE DURABILIDAD ---
with tab_bmd:
    st.header("5. Diagrama de Interacción BMD (I₁ vs. SMCI) — Zonas PG-3 (Clima Medio)")
    st.markdown(
        r"Trayectoria de envejecimiento (`Control → E2`) empleando el indicador simplificado "
        r"$I_1 = \frac{1}{\text{PRD} \cdot \text{WTS}}$, los umbrales de categoría de tráfico del **PG-3 (Zona Térmica Estival Media)** "
        r"y el color de cada flecha según la **Durabilidad BMD** (escala **50 % rojo** a **100 % verde**)."
    )

    # Escala continua con mayor contraste en la zona media
    DUR_COLORSCALE = [
        [0.00, '#c0392b'],  # 50% - Rojo intenso (Nada durable)
        [0.25, '#e67e22'],  # 62.5% - Naranja
        [0.50, '#f1c40f'],  # 75% - Amarillo intenso (Moderada)
        [0.75, '#52be80'],  # 87.5% - Verde medio
        [1.00, '#1e8449']   # 100% - Verde oscuro (Muy durable)
    ]

    if df_pista is None or df_pista.empty or 'I1' not in df_pista.columns:
        st.warning("No se encontró el archivo de pista o faltan columnas necesarias (`PRD`, `WTS`) para calcular I₁.")
    elif COL_IDX not in df.columns:
        st.warning(f"No se pudo calcular el {LBL_IDX} (verifica que 'datos_brutos.xlsx' esté disponible para calcular el centroide pre-pico).")
    else:
        df_smci_grp = (
            df.dropna(subset=[COL_IDX])
            .groupby(['Mezcla', 'RAP', 'Envejecimiento'], as_index=False)[COL_IDX]
            .mean()
            .rename(columns={COL_IDX: 'SMCI'})
        )

        df_bmd = pd.merge(df_pista, df_smci_grp, on=['Mezcla', 'RAP', 'Envejecimiento'], how='inner')

        # Informar si hay mezclas de pista sin datos aún en parametros_mezclas.xlsx
        claves_pista = set(zip(df_pista['Mezcla'], df_pista['RAP'], df_pista['Envejecimiento']))
        claves_bmd = set(zip(df_bmd['Mezcla'], df_bmd['RAP'], df_bmd['Envejecimiento']))
        sin_smci = sorted(claves_pista - claves_bmd)
        if sin_smci:
            txt_pend = ", ".join([f"{m} ({r}, {e})" for m, r, e in sin_smci])
            st.info(f"Mezclas presentes en pista aún sin datos de tracción indirecta (SMCI): **{txt_pend}**.")

        if df_bmd.empty:
            st.warning("No hay coincidencias entre las mezclas de pista y 'parametros_mezclas.xlsx'.")
        else:
            piv_i1 = df_bmd.pivot(index=['Mezcla', 'Tipo_Mezcla', 'RAP', 'Mezcla_RAP'], columns='Envejecimiento', values='I1').reset_index()
            piv_smci = df_bmd.pivot(index=['Mezcla', 'Tipo_Mezcla', 'RAP', 'Mezcla_RAP'], columns='Envejecimiento', values='SMCI').reset_index()

            if {'Control', 'E2'}.issubset(piv_i1.columns) and {'Control', 'E2'}.issubset(piv_smci.columns):
                df_vec = pd.merge(
                    piv_i1.rename(columns={'Control': 'I1_Control', 'E2': 'I1_E2'}),
                    piv_smci.rename(columns={'Control': 'SMCI_Control', 'E2': 'SMCI_E2'}),
                    on=['Mezcla', 'Tipo_Mezcla', 'RAP', 'Mezcla_RAP']
                ).dropna(subset=['I1_Control', 'I1_E2', 'SMCI_Control', 'SMCI_E2']).reset_index(drop=True)

                df_vec['Retencion_I1 (%)'] = (df_vec['I1_E2'] / df_vec['I1_Control']) * 100
                df_vec['Retencion_SMCI (%)'] = (df_vec['SMCI_E2'] / df_vec['SMCI_Control']) * 100

                # Cálculo de durabilidad BMD basada en la longitud relativa normalizada de la flecha Control -> E2
                delta_i1_rel = (df_vec['I1_E2'] - df_vec['I1_Control']).abs() / df_vec['I1_Control'].replace(0, np.nan)
                delta_smci_rel = (df_vec['SMCI_E2'] - df_vec['SMCI_Control']).abs() / df_vec['SMCI_Control'].replace(0, np.nan)
                df_vec['Longitud_Rel (%)'] = np.sqrt((delta_i1_rel**2 + delta_smci_rel**2) / 2.0) * 100.0
                df_vec['Durabilidad_BMD (%)'] = np.clip(100.0 - df_vec['Longitud_Rel (%)'], 0.0, 100.0)

                # Controles superiores: Tipo de capa PG-3 (Clima Medio) + umbral SMCI
                col_pg1, col_pg2 = st.columns([1.6, 1])
                with col_pg1:
                    capa_pg3 = st.radio(
                        "Tipo de capa según PG-3 (Zona Térmica Estival Media):",
                        [
                            "Rodadura e Intermedia (Tabla 542.13.a)",
                            "Capa de Base (Tabla 542.13.b)"
                        ],
                        horizontal=True,
                        key="pg3_capa_bmd"
                    )
                with col_pg2:
                    default_smci_thr = round(float(df_vec[['SMCI_Control', 'SMCI_E2']].min(axis=1).median()), 2)
                    thr_smci = st.number_input(
                        "Umbral mínimo SMCI (Eje Y - Fisuración):",
                        min_value=0.0, value=default_smci_thr, step=0.1, key="thr_smci_bmd_pg3"
                    )

                # Definición de zonas PG-3 para Clima Medio usando I1 = 1 / (PRD * WTS) con PRD = 5%
                if capa_pg3 == "Rodadura e Intermedia (Tabla 542.13.a)":
                    lim_t2 = 1.0 / (5.0 * 0.15)   # 1.333
                    lim_t1 = 1.0 / (5.0 * 0.10)   # 2.000
                    lim_t0 = 1.0 / (5.0 * 0.07)   # 2.857
                    max_x_bmd = max(df_bmd['I1'].max() * 1.25, lim_t0 * 1.35)

                    zonas_pg3 = [
                        (0.0,    lim_t2, "T3–T4 / Bajo tráfico", "rgba(231, 76, 60, 0.06)",  "#922b21", "I₁ < 1,333"),
                        (lim_t2, lim_t1, "Zona T2",              "rgba(243, 156, 18, 0.09)", "#b9770e", "1,333 ≤ I₁ < 2,000"),
                        (lim_t1, lim_t0, "Zona T1",              "rgba(52, 152, 219, 0.09)", "#1f618d", "2,000 ≤ I₁ < 2,857"),
                        (lim_t0, max_x_bmd, "Zona T00 y T0",     "rgba(46, 204, 113, 0.10)", "#1e8449", "I₁ ≥ 2,857")
                    ]
                    cortes_x = [
                        (lim_t2, "T2 (I₁ = 1,333)"),
                        (lim_t1, "T1 (I₁ = 2,000)"),
                        (lim_t0, "T00–T0 (I₁ = 2,857)")
                    ]

                    def clasificar_pg3(val):
                        if val >= lim_t0:
                            return "T00 y T0"
                        if val >= lim_t1:
                            return "T1"
                        if val >= lim_t2:
                            return "T2"
                        return "T3–T4 (< T2)"
                else:
                    lim_t1 = 1.0 / (5.0 * 0.15)   # 1.333
                    lim_t0 = 1.0 / (5.0 * 0.10)   # 2.000
                    max_x_bmd = max(df_bmd['I1'].max() * 1.25, lim_t0 * 1.45)

                    zonas_pg3 = [
                        (0.0,    lim_t1, "T2–T4 (sin límite pista)", "rgba(231, 76, 60, 0.06)",  "#922b21", "I₁ < 1,333"),
                        (lim_t1, lim_t0, "Zona T1",                  "rgba(52, 152, 219, 0.09)", "#1f618d", "1,333 ≤ I₁ < 2,000"),
                        (lim_t0, max_x_bmd, "Zona T00 y T0",         "rgba(46, 204, 113, 0.10)", "#1e8449", "I₁ ≥ 2,000")
                    ]
                    cortes_x = [
                        (lim_t1, "T1 (I₁ = 1,333)"),
                        (lim_t0, "T00–T0 (I₁ = 2,000)")
                    ]

                    def clasificar_pg3(val):
                        if val >= lim_t0:
                            return "T00 y T0"
                        if val >= lim_t1:
                            return "T1"
                        return "T2–T4 (< T1)"

                max_y_bmd = max(df_bmd['SMCI'].max() * 1.25, thr_smci * 1.4, 1.0)

                fig_flechas = go.Figure()

                # Traza dummy para barra de escala continua 50% (rojo) -> 100% (verde)
                fig_flechas.add_trace(go.Scatter(
                    x=[None], y=[None],
                    mode='markers',
                    showlegend=False,
                    hoverinfo='skip',
                    marker=dict(
                        colorscale=DUR_COLORSCALE,
                        cmin=50,
                        cmax=100,
                        color=[50, 100],
                        showscale=True,
                        colorbar=dict(
                            title=dict(text="<b>Durabilidad BMD</b><br>(cambio relativo)", side="top"),
                            tickvals=[50, 60, 75, 90, 100],
                            ticktext=[
                                "≤ 50% — Nada durable",
                                "60%",
                                "75% — Moderada",
                                "90%",
                                "100% — Muy durable"
                            ],
                            len=0.82,
                            thickness=18,
                            x=1.02
                        )
                    )
                ))

                # Zona inferior de déficit a fisuración (SMCI < thr_smci)
                if thr_smci > 0:
                    fig_flechas.add_shape(
                        type="rect", x0=0, y0=0, x1=max_x_bmd, y1=thr_smci,
                        fillcolor="rgba(180, 180, 180, 0.12)", line=dict(width=0), layer="below"
                    )
                    fig_flechas.add_annotation(
                        x=max_x_bmd * 0.5, y=thr_smci * 0.18,
                        text="DÉFICIT A FISURACIÓN (SMCI < umbral)",
                        showarrow=False,
                        font=dict(size=10, color="rgba(120, 120, 120, 0.85)")
                    )

                # Zonas verticales de diseño por categoría PG-3 (por encima de thr_smci)
                for x0, x1, nombre_z, fill_z, text_col, rango_txt in zonas_pg3:
                    fig_flechas.add_shape(
                        type="rect", x0=x0, y0=thr_smci, x1=x1, y1=max_y_bmd,
                        fillcolor=fill_z, line=dict(width=0), layer="below"
                    )
                    fig_flechas.add_annotation(
                        x=(x0 + x1) / 2.0,
                        y=max_y_bmd * 0.95,
                        text=f"<b>{nombre_z}</b><br><span style='font-size:10px'>{rango_txt}</span>",
                        showarrow=False,
                        font=dict(size=11, color=text_col)
                    )

                # Líneas verticales divisorias de categorías PG-3
                for cx, lbl_c in cortes_x:
                    fig_flechas.add_shape(
                        type="line", x0=cx, y0=0, x1=cx, y1=max_y_bmd,
                        line=dict(color="rgba(40, 40, 40, 0.70)", dash="dash", width=1.5),
                        layer="below"
                    )

                # Línea horizontal de umbral mínimo SMCI
                fig_flechas.add_shape(
                    type="line", x0=0, y0=thr_smci, x1=max_x_bmd, y1=thr_smci,
                    line=dict(color="#c0392b", dash="dash", width=2.0),
                    layer="below"
                )

                # Puntos y flechas Control -> E2 con contorno limpio (punta rellena arrowhead=2)
                for idx, row in df_vec.iterrows():
                    etiqueta_mix = row['Mezcla_RAP']
                    dur_val = float(row['Durabilidad_BMD (%)'])
                    dur_norm = float(np.clip((dur_val - 50.0) / 50.0, 0.0, 1.0))
                    color_flecha = pc.sample_colorscale(DUR_COLORSCALE, [dur_norm])[0]

                    # Punto Control (círculo)
                    fig_flechas.add_trace(go.Scatter(
                        x=[row['I1_Control']], y=[row['SMCI_Control']],
                        mode='markers+text',
                        name=f"{etiqueta_mix} — Control",
                        text=[f"{etiqueta_mix} (Control)"],
                        textposition="top center",
                        marker=dict(size=13, color='#1b365d', symbol='circle', line=dict(width=1.8, color='white')),
                        hovertemplate=(
                            f"<b>{etiqueta_mix} (Control)</b><br>"
                            "I₁: %{x:.3f}<br>"
                            "SMCI: %{y:.2f}<br>"
                            f"PG-3: {clasificar_pg3(row['I1_Control'])}<extra></extra>"
                        )
                    ))

                    # Punto E2 (rombo coloreado según durabilidad)
                    fig_flechas.add_trace(go.Scatter(
                        x=[row['I1_E2']], y=[row['SMCI_E2']],
                        mode='markers+text',
                        name=f"{etiqueta_mix} — E2",
                        text=[f"{etiqueta_mix} (E2)"],
                        textposition="bottom center",
                        marker=dict(size=13, color=color_flecha, symbol='diamond', line=dict(width=1.6, color='black')),
                        hovertemplate=(
                            f"<b>{etiqueta_mix} (E2)</b><br>"
                            "I₁: %{x:.3f}<br>"
                            "SMCI: %{y:.2f}<br>"
                            f"PG-3: {clasificar_pg3(row['I1_E2'])}<br>"
                            f"<b>Durabilidad BMD: {dur_val:.1f}%</b><extra></extra>"
                        )
                    ))

                    # Tooltip en el punto medio de la flecha
                    mid_x = (row['I1_Control'] + row['I1_E2']) / 2.0
                    mid_y = (row['SMCI_Control'] + row['SMCI_E2']) / 2.0
                    fig_flechas.add_trace(go.Scatter(
                        x=[mid_x], y=[mid_y],
                        mode='markers',
                        showlegend=False,
                        marker=dict(size=16, color='rgba(0,0,0,0)'),
                        hovertemplate=(
                            f"<b>{etiqueta_mix} (Control → E2)</b><br>"
                            f"Durabilidad BMD: <b>{dur_val:.1f}%</b><br>"
                            f"Desplazamiento relativo: {row['Longitud_Rel (%)']:.1f}%<br>"
                            f"Retención I₁: {row['Retencion_I1 (%)']:.1f}%<br>"
                            f"Retención SMCI: {row['Retencion_SMCI (%)']:.1f}%<extra></extra>"
                        )
                    ))

                    # 1) Flecha de contorno oscuro (punta rellena proporcionada)
                    fig_flechas.add_annotation(
                        x=row['I1_E2'], y=row['SMCI_E2'],
                        ax=row['I1_Control'], ay=row['SMCI_Control'],
                        xref='x', yref='y', axref='x', ayref='y',
                        showarrow=True,
                        arrowhead=2, arrowsize=1.0, arrowwidth=5.5,
                        arrowcolor='#222222',
                        standoff=10, startstandoff=8
                    )

                    # 2) Flecha interior coloreada según la escala de durabilidad
                    fig_flechas.add_annotation(
                        x=row['I1_E2'], y=row['SMCI_E2'],
                        ax=row['I1_Control'], ay=row['SMCI_Control'],
                        xref='x', yref='y', axref='x', ayref='y',
                        showarrow=True,
                        arrowhead=2, arrowsize=1.3, arrowwidth=3.2,
                        arrowcolor=color_flecha,
                        standoff=11, startstandoff=9
                    )

                fig_flechas.update_layout(
                    title=f"Trayectoria de Envejecimiento BMD (Control → E2) — {capa_pg3}",
                    xaxis_title="I₁ = 1 / (PRD · WTS) — Resistencia a Deformaciones Plásticas",
                    yaxis_title=f"{LBL_IDX}",
                    xaxis=dict(range=[0, max_x_bmd], rangemode='tozero'),
                    yaxis=dict(range=[0, max_y_bmd], rangemode='tozero'),
                    height=600,
                    margin=dict(r=160),
                    legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.45)
                )
                st.plotly_chart(fig_flechas, use_container_width=True)

                # Tabla Resumen BMD con clasificación PG-3 y Durabilidad BMD
                df_vec['PG3_Control'] = df_vec['I1_Control'].apply(clasificar_pg3)
                df_vec['PG3_E2'] = df_vec['I1_E2'].apply(clasificar_pg3)

                st.markdown("**Tabla Resumen BMD (I₁ vs. SMCI), Categoría PG-3 y Durabilidad de Trayectoria**")
                cols_res_bmd = [
                    'Mezcla', 'RAP',
                    'I1_Control', 'PG3_Control', 'I1_E2', 'PG3_E2', 'Retencion_I1 (%)',
                    'SMCI_Control', 'SMCI_E2', 'Retencion_SMCI (%)',
                    'Longitud_Rel (%)', 'Durabilidad_BMD (%)'
                ]

                def color_durabilidad_celda(val):
                    if pd.isna(val):
                        return ''
                    norm = float(np.clip((val - 50.0) / 50.0, 0.0, 1.0))
                    rgb = pc.sample_colorscale(DUR_COLORSCALE, [norm])[0]
                    rgba = rgb.replace('rgb(', 'rgba(').replace(')', ', 0.35)')
                    return f'background-color: {rgba}; font-weight: bold'

                st.dataframe(
                    df_vec[cols_res_bmd].style
                    .map(color_durabilidad_celda, subset=['Durabilidad_BMD (%)'])
                    .format({
                        'I1_Control': '{:.3f}',
                        'I1_E2': '{:.3f}',
                        'Retencion_I1 (%)': '{:.1f}%',
                        'SMCI_Control': '{:.2f}',
                        'SMCI_E2': '{:.2f}',
                        'Retencion_SMCI (%)': '{:.1f}%',
                        'Longitud_Rel (%)': '{:.1f}%',
                        'Durabilidad_BMD (%)': '{:.1f}%'
                    }),
                    use_container_width=True
                )
            else:
                st.warning("Se necesitan los estados 'Control' y 'E2' en ambos índices para construir el diagrama BMD.")
