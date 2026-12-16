import cv2
import joblib
import numpy as np
import pandas as pd
import gradio as gr
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import os

RUTA_BASE = "/content/drive/MyDrive/funda" if os.path.exists("/content/drive/MyDrive/funda") else "."
art_virtual = joblib.load(f"{RUTA_BASE}/modelo_aireai_sensor_virtual.pkl")
art_nowcast = joblib.load(f"{RUTA_BASE}/modelo_aireai_hibrido_nowcasting.pkl")

modelo_virtual = art_virtual["modelo"]
features_virtual = art_virtual["features"]
modelo_nowcast = art_nowcast["modelo"]
features_nowcast = art_nowcast["features"]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLIP_ID = "openai/clip-vit-base-patch32"
clip_model = CLIPModel.from_pretrained(CLIP_ID).to(DEVICE)
clip_processor = CLIPProcessor.from_pretrained(CLIP_ID)

# Prompts enriquecidos con categoria explicita para riego / agua pulverizada / cultivos
PROMPTS_POR_CLASE = {
    "limpio": [
        "a clear clean sunny landscape or clean city street with blue sky and high visibility",
        "fresh green mountains and clear valley with crisp air and no smoke"
    ],
    "humo": [
        "wildfire smoke plume, forest fire burning trees with thick grey or black smoke",
        "burning garbage, agricultural field burning fire and rising dark smoke"
    ],
    "neblina": [
        "natural morning fog, white mist, or low clouds covering mountains and valleys",
        "dense humid fog rolling over hills with low visibility"
    ],
    "agua_riego": [
        "agricultural sprinkler irrigation spraying water mist over green crops and soil",
        "water spray, garden hose watering plants, waterfall splash or river water mist"
    ],
    "lluvia": [
        "dark heavy rain clouds, stormy overcast sky about to rain",
        "rainy weather with wet streets and dark storm clouds"
    ],
    "trafico": [
        "heavy urban road traffic congestion with cars, buses and black vehicle exhaust smoke",
        "busy highway with diesel trucks emitting black exhaust fumes"
    ]
}

TEXTOS_PLANOS = []
MAPA_INDICES = []
for clase, lista_txt in PROMPTS_POR_CLASE.items():
    for t in lista_txt:
        TEXTOS_PLANOS.append(t)
        MAPA_INDICES.append(clase)

ESTANDARES_GLOBALES = {
    "🌍 OMS (Guía Global 2021 - 15 µg/m³)": {"pm25": 15.0, "no2": 25.0, "co": 4.0},
    "🇺🇸 EPA EE. UU. (NAAQS - 35 µg/m³)": {"pm25": 35.0, "no2": 100.0, "co": 10.0},
    "🇪🇺 Unión Europea (EEA - 25 µg/m³)": {"pm25": 25.0, "no2": 50.0, "co": 10.0},
    "🇵🇪 Estándar Nacional / MINAM (50 µg/m³)": {"pm25": 50.0, "no2": 200.0, "co": 10.0},
}

def evaluar_riesgo_global(pm25, limite_norma, nombre_norma):
    ratio = pm25 / limite_norma
    if pm25 <= 15.0 and ratio <= 1.0:
        return "🟢 CALIDAD ÓPTIMA (Cumple Guía OMS ≤ 15 µg/m³)", "#16a34a", "Aire limpio y seguro para actividades al aire libre."
    elif ratio <= 0.75:
        return f"🟡 MODERADA (Dentro del límite {nombre_norma.split('(')[0].strip()})", "#ca8a04", "Aire aceptable. Grupos sensibles deben moderar esfuerzos prolongados."
    elif ratio <= 1.0:
        return f"🟠 ALERTA PREVENTIVA (Cercano al límite {limite_norma:.0f} µg/m³)", "#ea580c", "Acumulación de partículas por tráfico o baja ventilación. Reducir exposición."
    else:
        return f"🔴 PELIGROSA (Supera límite {limite_norma:.0f} µg/m³)", "#dc2626", "Episodio crítico de contaminación atmosférica. Uso recomendado de mascarilla."

def analizar_escena_con_ia(imagen_rgb, humedad, precip, temp, vel_viento, hora, horas_secas):
    if imagen_rgb is None:
        es_hora_punta = (7 <= hora <= 9) or (12 <= hora <= 14) or (18 <= hora <= 21)
        factor_trafico = 1.25 if es_hora_punta else 1.0
        no2_est = (14.0 * factor_trafico) / (vel_viento + 0.6)
        co_est = (0.45 * factor_trafico) / (vel_viento + 0.6)
        return None, "Sin cámara activa", 1.0, 0.0, no2_est, co_est, "Operando mediante inferencia meteorológica."

    # 1. Inferencia Visual Semántica con CLIP (Prompt Ensembling)
    pil_img = Image.fromarray(imagen_rgb)
    inputs = clip_processor(text=TEXTOS_PLANOS, images=pil_img, return_tensors="pt", padding=True).to(DEVICE)
    with torch.no_grad():
        outputs = clip_model(**inputs)
        probs_raw = outputs.logits_per_image.softmax(dim=1).cpu().numpy()[0]

    # Sumar probabilidades por categoría
    clases = {k: 0.0 for k in PROMPTS_POR_CLASE.keys()}
    for idx, prob in enumerate(probs_raw):
        clases[MAPA_INDICES[idx]] += float(prob)

    # 2. Ajuste meteorológico suave (solo refuerza lluvia/neblina si los sensores confirman agua, sin inventar humo)
    if precip > 0.3:
        clases["lluvia"] += 0.30
    if humedad >= 86 and clases["humo"] < 0.55:
        clases["neblina"] += 0.20

    total_p = sum(clases.values())
    for k in clases:
        clases[k] /= total_p

    h, w, _ = imagen_rgb.shape
    corte = int(h * 0.62)
    dark_full = np.min(imagen_rgb, axis=2)
    densidad_optica = float(np.percentile(dark_full[:corte, :], 80) / 255.0)

    dominante = max(clases, key=clases.get)
    confianza = clases[dominante] * 100.0

    factor_optico = 1.0
    humo_aditivo = 0.0
    carga_vehicular = clases["trafico"] * 2.5

    if dominante == "humo" and clases["humo"] >= 0.40:
        fenomeno_str = f"🔥 Humo / Combustión Detectada (IA Visual: {confianza:.1f}%)"
        factor_optico = 1.35 + (clases["humo"] * 1.1)
        humo_aditivo = 25.0 + (clases["humo"] * 50.0) + (densidad_optica * 15.0)
    elif dominante == "agua_riego":
        fenomeno_str = f"💦 Riego / Aspersión de Agua Detectada (IA Visual: {confianza:.1f}%)"
        factor_optico = 0.92  # El agua en suspensión limpia el polvo local
        humo_aditivo = 0.0
    elif dominante == "neblina":
        fenomeno_str = f"🌫️ Neblina Húmeda Natural (IA Visual: {confianza:.1f}%)"
        factor_optico = 1.02
        humo_aditivo = 0.0
    elif dominante == "lluvia":
        fenomeno_str = f"🌧️ Nubosidad / Lluvia Inminente (IA Visual: {confianza:.1f}%)"
        factor_optico = 0.80
        humo_aditivo = 0.0
    elif dominante == "trafico":
        fenomeno_str = f"🚗💨 Tráfico Denso / Humo Vehicular (IA Visual: {confianza:.1f}%)"
        factor_optico = 1.20
        humo_aditivo = 15.0 + (clases["trafico"] * 30.0)
    else:
        fenomeno_str = f"☀️ Atmósfera Limpia y Despejada (IA Visual: {confianza:.1f}%)"
        factor_optico = 1.0
        humo_aditivo = 0.0

    no2_est = (8.0 + carga_vehicular * 32.0 + clases["humo"] * 15.0) / (vel_viento + 0.65)
    co_est = (0.28 + carga_vehicular * 1.25 + clases["humo"] * 0.75) / (vel_viento + 0.65)

    detalle = (
        f"IA Visual → Limpio: {clases['limpio']*100:.0f}% | Humo: {clases['humo']*100:.0f}% | "
        f"Neblina: {clases['neblina']*100:.0f}% | Riego/Agua: {clases['agua_riego']*100:.0f}% | "
        f"Lluvia: {clases['lluvia']*100:.0f}% | Tráfico: {clases['trafico']*100:.0f}%"
    )

    mapa_calor = cv2.applyColorMap(dark_full, cv2.COLORMAP_INFERNO)
    cv2.line(mapa_calor, (0, corte), (w, corte), (0, 255, 255), 2)
    mapa_rgb = cv2.cvtColor(mapa_calor, cv2.COLOR_BGR2RGB)

    return mapa_rgb, fenomeno_str, factor_optico, humo_aditivo, no2_est, co_est, detalle

def ejecutar_aireai(
    ubicacion, hemisferio, norma_sel, modo, imagen, temp, humedad, precip, vel_viento, dir_viento,
    hora, mes, amplitud_24h, horas_secas, pm25_actual, pm25_3h_antes
):
    rad = np.deg2rad(dir_viento)
    mes_efectivo = mes if "Sur" in hemisferio else ((mes + 5) % 12) + 1
    dia_anio = (mes_efectivo - 1) * 30.5 + 15
    punto_rocio = temp - ((100.0 - humedad) / 5.0)

    datos = {
        "temp": temp, "precip": precip, "humedad": humedad, "vel_viento": vel_viento,
        "viento_u": -vel_viento * np.sin(rad),
        "viento_v": -vel_viento * np.cos(rad),
        "hora_sin": np.sin(2 * np.pi * hora / 24.0),
        "hora_cos": np.cos(2 * np.pi * hora / 24.0),
        "anio_sin": np.sin(2 * np.pi * dia_anio / 365.25),
        "anio_cos": np.cos(2 * np.pi * dia_anio / 365.25),
        "es_fin_semana": 0,
        "punto_rocio": punto_rocio,
        "indice_estancamiento": humedad / (vel_viento + 0.5),
        "amplitud_termica_24h": amplitud_24h,
        "humedad_min_24h": max(8.0, humedad - (amplitud_24h * 2.2)),
        "horas_secas_consecutivas": horas_secas,
        "flujo_convectivo": vel_viento * max(temp - 10.0, 0.0),
        "precip_acum_6h": precip * 2.0,
        "precip_acum_24h": precip * 4.0 if horas_secas == 0 else 0.0,
        "temp_diff_3h": 1.2 if 7 <= hora <= 15 else -1.5,
        "viento_prom_6h": vel_viento
    }

    for lag in [1, 3, 6, 12, 24]:
        datos[f"temp_lag_{lag}h"] = temp - (1.5 if lag in [6, 12] else 0.3)
        datos[f"vel_viento_lag_{lag}h"] = vel_viento
        datos[f"humedad_lag_{lag}h"] = min(100.0, humedad + (5.0 if lag in [6, 12] else 1.0))

    if "Híbrido Nowcasting" in modo:
        for lag in [1, 2, 3, 6, 12, 24]:
            datos[f"pm25_lag_{lag}h"] = pm25_actual if lag <= 2 else pm25_3h_antes
        datos["pm25_roll_mean_6h"] = (pm25_actual + pm25_3h_antes) / 2.0
        X_in = pd.DataFrame([{f: datos.get(f, 0.0) for f in features_nowcast}])
        pm25_base = float(np.clip(modelo_nowcast.predict(X_in)[0], 0, None))
        detalle_modelo = "LightGBM Híbrido Nowcasting (Prueba 2026: MAE 1.11 | R² 0.84)"
    else:
        X_in = pd.DataFrame([{f: datos.get(f, 0.0) for f in features_virtual}])
        pm25_base = float(np.clip(modelo_virtual.predict(X_in)[0], 0, None))
        detalle_modelo = "LightGBM Sensor Virtual (Prueba 2026: MAE 4.27 | R² 0.18)"

    mapa_bruma, fenomeno, factor, humo_aditivo, no2_est, co_est, detalle_optico = analizar_escena_con_ia(
        imagen, humedad, precip, temp, vel_viento, hora, horas_secas
    )

    pm25_final = max(0.0, (pm25_base * factor) + humo_aditivo)
    limites = ESTANDARES_GLOBALES[norma_sel]
    estado, color, recomendacion = evaluar_riesgo_global(pm25_final, limites["pm25"], norma_sel)
    porcentaje_norma = min(100.0, (pm25_final / limites["pm25"]) * 100.0)
    titulo_estacion = ubicacion.strip().upper() if ubicacion.strip() else "ESTACIÓN AMBIENTAL GLOBAL"

    tarjeta_html = f"""
    <style>.aire span:not([style*="color"]), .aire b, .aire div:not([style*="color"]) {{color:#e2e8f0 !important;}}</style><div class="aire" style="border-radius: 14px; padding: 22px; background: #0f172a; color: #f8fafc; border-left: 8px solid {color}; font-family: system-ui, sans-serif;">
        <div style="display: flex; justify-content: space-between; font-size: 12px; color: #94a3b8;">
            <span>📍 {titulo_estacion} ({hemisferio.upper()})</span>
            <span>NORMA: {norma_sel.split('(')[0].strip()}</span>
        </div>
        <div style="display: flex; align-items: baseline; gap: 14px; margin: 10px 0;">
            <span style="font-size: 46px; font-weight: 800; color: {color};">{pm25_final:.2f}</span>
            <span style="font-size: 18px; color: #cbd5e1;">µg/m³ PM₂.₅ total</span>
        </div>
        <div style="font-size: 17px; font-weight: 700; margin-bottom: 6px;">{estado}</div>
        <p style="font-size: 14px; color: #cbd5e1; margin: 0 0 12px 0;">{recomendacion}</p>

        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px; background: #1e293b; padding: 12px; border-radius: 10px; margin-bottom: 12px;">
            <div>
                <div style="font-size: 11px; color: #94a3b8;">NO₂ ESTIMADO (Tráfico / Combustión)</div>
                <div style="font-size: 18px; font-weight: 700; color: #38bdf8;">{no2_est:.1f} µg/m³ <span style="font-size:11px; color:#94a3b8;">(Límite: {limites['no2']:.0f})</span></div>
            </div>
            <div>
                <div style="font-size: 11px; color: #94a3b8;">CO ESTIMADO (Monóxido Carbono)</div>
                <div style="font-size: 18px; font-weight: 700; color: #a78bfa;">{co_est:.2f} mg/m³ <span style="font-size:11px; color:#94a3b8;">(Límite: {limites['co']:.0f})</span></div>
            </div>
        </div>

        <div style="background: #1e293b; border-radius: 8px; height: 10px; width: 100%; overflow: hidden; margin-bottom: 8px;">
            <div style="background: {color}; height: 100%; width: {porcentaje_norma:.1f}%;"></div>
        </div>
        <div style="margin-top:10px; padding-top:10px; border-top:1px solid #334155; font-size:13px; color:#e2e8f0;">
            <b>Diagnóstico Multimodal:</b> {fenomeno}<br>
            <span style="color:#94a3b8; font-size:12px;">{detalle_optico}</span>
        </div>
        <div style="display: flex; justify-content: space-between; font-size: 11px; color: #64748b; margin-top:8px;">
            <span>Uso límite normativo ({limites['pm25']:.0f} µg/m³): <b>{porcentaje_norma:.1f}%</b></span>
            <span>{detalle_modelo} + CLIP Vision AI</span>
        </div>
    </div>
    """
    return tarjeta_html, mapa_bruma

with gr.Blocks(title="AIREAI Global - Monitor Ambiental Inteligente") as demo:
    gr.Markdown("""
    # 🌍 AIREAI Global — Monitor Integral de Calidad del Aire, Emisiones y Clima
    Arquitectura Multimodal: **LightGBM Meteorológico** + **Visión Semántica CLIP (Prompt Ensembling)** para distinguir humo, neblina, riego/agua, lluvia y tráfico.
    """)
    with gr.Row():
        with gr.Column(scale=1):
            with gr.Group():
                gr.Markdown("### 🌐 Configuración Regional y Normativa")
                ubicacion = gr.Textbox(value="Estación Urbana / Nodo Ambiental", label="Nombre de Ciudad o Estación")
                with gr.Row():
                    hemisferio = gr.Dropdown(["Hemisferio Sur", "Hemisferio Norte"], value="Hemisferio Sur", label="Hemisferio")
                    norma_sel = gr.Dropdown(list(ESTANDARES_GLOBALES.keys()), value="🌍 OMS (Guía Global 2021 - 15 µg/m³)", label="Estándar de Calidad del Aire")

            modo = gr.Radio(
                ["Sensor Virtual + Cámara (Clima + Visión)", "Híbrido Nowcasting t+1h (Clima + Sensor IoT + Visión)"],
                value="Sensor Virtual + Cámara (Clima + Visión)",
                label="Modo de Operación"
            )
            cam_input = gr.Image(sources=["webcam", "upload"], label="📷 Cámara Web o Foto (Calle + Horizonte)")
            with gr.Group():
                gr.Markdown("### 🌦️ Variables Meteorológicas")
                temp = gr.Slider(-15.0, 45.0, value=18.0, step=0.1, label="Temperatura (°C)")
                humedad = gr.Slider(5.0, 100.0, value=55.0, step=1.0, label="Humedad Relativa (%)")
                precip = gr.Slider(0.0, 50.0, value=0.0, step=0.1, label="Precipitación Horaria (mm/h)")
                vel_viento = gr.Slider(0.0, 25.0, value=1.2, step=0.1, label="Velocidad del Viento (m/s)")
                dir_viento = gr.Slider(0, 360, value=210, step=5, label="Dirección del Viento (°)")
            with gr.Group():
                gr.Markdown("### ⏱️ Estacionalidad e Inercia Atmosférica")
                with gr.Row():
                    hora = gr.Slider(0, 23, value=13, step=1, label="Hora del día (0-23h)")
                    mes = gr.Slider(1, 12, value=8, step=1, label="Mes del año (1-12)")
                amplitud_24h = gr.Slider(1.0, 28.0, value=14.5, step=0.5, label="Amplitud Térmica 24h (°C)")
                horas_secas = gr.Slider(0, 500, value=120, step=6, label="Horas Consecutivas sin Lluvia")
            with gr.Group():
                gr.Markdown("### 📡 Sensor IoT Local (Solo Modo Híbrido)")
                pm25_actual = gr.Slider(0.0, 300.0, value=12.0, step=0.5, label="PM₂.₅ Hora Actual (µg/m³)")
                pm25_3h_antes = gr.Slider(0.0, 300.0, value=10.5, step=0.5, label="PM₂.₅ hace 3 horas (µg/m³)")
            btn = gr.Button("Ejecutar Diagnóstico Integral", variant="primary")

        with gr.Column(scale=1):
            salida_html = gr.HTML()
            salida_mapa = gr.Image(label="Mapa Óptico Dual (Línea Amarilla: División Horizonte / Suelo)")

    inputs_all = [ubicacion, hemisferio, norma_sel, modo, cam_input, temp, humedad, precip, vel_viento, dir_viento, hora, mes, amplitud_24h, horas_secas, pm25_actual, pm25_3h_antes]
    btn.click(ejecutar_aireai, inputs_all, [salida_html, salida_mapa])
    demo.load(ejecutar_aireai, inputs_all, [salida_html, salida_mapa])

if __name__ == "__main__":
    demo.launch(share=True, theme=gr.themes.Soft())
