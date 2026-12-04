import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.stats import f_oneway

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
tab_justificacion, tab_validacion, tab_durabilidad = st.tabs([
    "Justificación del Índice",
    "Validación del Índice",
    "Análisis de Durabilidad"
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