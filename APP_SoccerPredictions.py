import streamlit as st
import requests
import pandas as pd
import numpy as np
from scipy.stats import poisson
import plotly.graph_objects as go

# --- CONFIGURACIÓN DE LA APP ---
st.set_page_config(page_title="Predicciones Pro ML", page_icon="⚽", layout="wide")

# Token proporcionado
API_KEY = "4effc5de2dde436197e16b077272b1cc"
BASE_URL = "https://api.football-data.org/v4/"
HEADERS = {'X-Auth-Token': API_KEY}

# --- FUNCIONES DE DATOS ---
@st.cache_data(ttl=600) # Caché de 10 min para optimizar peticiones
def fetch_data(endpoint):
    try:
        response = requests.get(f"{BASE_URL}{endpoint}", headers=HEADERS)
        if response.status_code == 200:
            return response.json()
        elif response.status_code == 429:
            st.error("⚠️ Límite de peticiones de API alcanzado. Espera un minuto.")
            return None
        else:
            st.error(f"❌ Error API: {response.status_code}")
            return None
    except Exception as e:
        st.error(f"Error de conexión: {e}")
        return None

def obtener_metricas_reales(team_id):
    """Obtiene goles de los últimos 8 partidos para calcular xG"""
    data = fetch_data(f"teams/{team_id}/matches?status=FINISHED&limit=8")
    if not data or 'matches' not in data:
        return 1.2, 1.2 # Valores base si falla la carga
    
    goles_anotados = []
    goles_recibidos = []
    
    for match in data['matches']:
        if match['homeTeam']['id'] == team_id:
            goles_anotados.append(match['score']['fullTime']['home'])
            goles_recibidos.append(match['score']['fullTime']['away'])
        else:
            goles_anotados.append(match['score']['fullTime']['away'])
            goles_recibidos.append(match['score']['fullTime']['home'])
            
    return np.mean(goles_anotados), np.mean(goles_recibidos)

# --- INTERFAZ DE USUARIO ---
st.title("⚽ Football Prediction Engine ML")
st.markdown("Sistema de análisis estadístico basado en **Distribución de Poisson** y datos en tiempo real.")

menu = st.sidebar.selectbox("Seleccione Modo:", ["Jornada de Hoy", "Análisis Manual por Liga"])

if menu == "Jornada de Hoy":
    st.subheader("📅 Partidos para analizar hoy")
    data_hoy = fetch_data("matches")
    
    if data_hoy and 'matches' in data_hoy:
        matches = data_hoy['matches']
        if not matches:
            st.info("No hay partidos programados para hoy en tus ligas permitidas.")
        else:
            # Crear tabla de selección
            df_matches = pd.DataFrame([{
                'ID': i,
                'Competición': m['competition']['name'],
                'Local': m['homeTeam']['name'],
                'Visitante': m['awayTeam']['name'],
                'ID_L': m['homeTeam']['id'],
                'ID_V': m['awayTeam']['id']
            } for i, m in enumerate(matches)])
            
            seleccion = st.selectbox("Elija un partido de la lista:", df_matches.index, 
                                    format_func=lambda x: f"{df_matches.iloc[x]['Local']} vs {df_matches.iloc[x]['Visitante']}")
            
            if st.button("🔥 Ejecutar Análisis"):
                p = df_matches.iloc[seleccion]
                
                with st.spinner('Extrayendo historial de goles y calculando probabilidades...'):
                    # 1. Obtener datos reales
                    atq_l, def_l = obtener_metricas_reales(p['ID_L'])
                    atq_v, def_v = obtener_metricas_reales(p['ID_V'])
                    
                    # 2. Modelo Matemático
                    # Ajuste por ventaja de localía (10%)
                    exp_l = (atq_l * 1.10 + def_v) / 2
                    exp_v = (atq_v + def_l) / 2
                    
                    # Matriz de Poisson
                    matrix = np.outer(poisson.pmf(range(6), exp_l), poisson.pmf(range(6), exp_v))
                    
                    prob_l = np.sum(np.tril(matrix, -1))
                    prob_e = np.sum(np.diag(matrix))
                    prob_v = np.sum(np.triu(matrix, 1))
                    prob_ambos = np.sum(matrix[1:, 1:])
                    prob_over25 = 1 - np.sum(matrix[0,0]+matrix[0,1]+matrix[0,2]+matrix[1,0]+matrix[1,1]+matrix[2,0])

                    # 3. Visualización de Resultados
                    st.markdown(f"### {p['Local']} vs {p['Visitante']}")
                    
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Gana Local", f"{prob_l:.1%}")
                    c2.metric("Empate", f"{prob_e:.1%}")
                    c3.metric("Gana Visita", f"{prob_v:.1%}")
                    
                    # Gráfico Comparativo
                    fig = go.Figure(data=[
                        go.Bar(name=p['Local'], x=['Ataque (Goles)', 'Defensa (Goles C)'], y=[atq_l, def_l], marker_color='#1f77b4'),
                        go.Bar(name=p['Visitante'], x=['Ataque (Goles)', 'Defensa (Goles C)'], y=[atq_v, def_v], marker_color='#ff7f0e')
                    ])
                    fig.update_layout(barmode='group', title="Comparativa de Rendimiento Real (Últimos 8 partidos)")
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Mercados Secundarios
                    st.write("#### 🎯 Probabilidades de Mercado")
                    col_a, col_b = st.columns(2)
                    col_a.progress(float(prob_ambos), text=f"Ambos Marcan: {prob_ambos:.1%}")
                    col_b.progress(float(prob_over25), text=f"Más de 2.5 Goles: {prob_over25:.1%}")

                    # Sugerencia Final
                    st.info("💡 **Sugerencia de Apuesta:** " + 
                            ("Doble Oportunidad Local" if prob_l+prob_e > 0.75 else 
                             "Ambos Marcan" if prob_ambos > 0.65 else "Análisis Reservado"))
    else:
        st.warning("No se pudo cargar la jornada. Verifica tu conexión.")

elif menu == "Análisis Manual por Liga":
    st.subheader("📁 Análisis Manual desde Base de Datos Local")
    
    # 1. Buscar archivos de equipos generados en la carpeta
    import os
    archivos_csv = [f for f in os.listdir(".") if f.startswith("equipos_") and f.endswith(".csv")]
    
    if not archivos_csv:
        st.warning("No se encontraron bases de datos de equipos. Por favor, ejecuta primero la extracción de una liga.")
    else:
        # 2. Selección de Liga (Archivo CSV)
        archivo_sel = st.selectbox("Seleccione la base de datos de la liga:", archivos_csv)
        df_equipos = pd.read_csv(archivo_sel)
        
        col_l, col_v = st.columns(2)
        
        with col_l:
            nombre_local = st.selectbox("Equipo Local:", df_equipos['name'])
            id_local = df_equipos[df_equipos['name'] == nombre_local]['id'].values[0]
            
        with col_v:
            # Filtramos para que no sea el mismo equipo
            nombre_visita = st.selectbox("Equipo Visitante:", df_equipos[df_equipos['name'] != nombre_local]['name'])
            id_visita = df_equipos[df_equipos['name'] == nombre_visita]['id'].values[0]

        if st.button("🚀 Analizar Duelo Manual"):
            with st.spinner('Consultando estadísticas de equipos...'):
                atq_l, def_l = obtener_metricas_reales(id_local)
                atq_v, def_v = obtener_metricas_reales(id_visita)
                
                # Modelo Poisson
                exp_l = (atq_l * 1.10 + def_v) / 2
                exp_v = (atq_v + def_l) / 2
                
                m = np.outer(poisson.pmf(range(6), exp_l), poisson.pmf(range(6), exp_v))
                
                # Probabilidades
                pl, pe, pv = np.sum(np.tril(m, -1)), np.sum(np.diag(m)), np.sum(np.triu(m, 1))
                p_ambos = np.sum(m[1:, 1:])
                p_over25 = 1 - np.sum(m[0,0]+m[0,1]+m[0,2]+m[1,0]+m[1,1]+m[2,0])

                # Resultados Visuales
                st.markdown(f"### Análisis: {nombre_local} vs {nombre_visita}")
                
                c1, c2, c3 = st.columns(3)
                c1.metric("Gana Local", f"{pl:.1%}")
                c2.metric("Empate", f"{pe:.1%}")
                c3.metric("Gana Visita", f"{pv:.1%}")
                
                # Gráfico
                fig = go.Figure(data=[
                    go.Bar(name=nombre_local, x=['Ataque', 'Defensa'], y=[atq_l, def_l], marker_color='#1f77b4'),
                    go.Bar(name=nombre_visita, x=['Ataque', 'Defensa'], y=[atq_v, def_v], marker_color='#ff7f0e')
                ])
                st.plotly_chart(fig, use_container_width=True)
                
                st.write(f"**Probabilidad Ambos Marcan:** {p_ambos:.1%}")
                st.write(f"**Probabilidad Más de 2.5 Goles:** {p_over25:.1%}")
