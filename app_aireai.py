import os
import io
import json
import base64
import urllib.request
import joblib
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware

# 1. Cargar modelos reales entrenados en Abancay (~45 MB RAM)
RUTA_BASE = "/content/drive/MyDrive/funda" if os.path.exists("/content/drive/MyDrive/funda") else "."
art_virtual = joblib.load(f"{RUTA_BASE}/modelo_aireai_sensor_virtual.pkl")
art_nowcast = joblib.load(f"{RUTA_BASE}/modelo_aireai_hibrido_nowcasting.pkl")

modelo_virtual = art_virtual["modelo"]
features_virtual = art_virtual["features"]
modelo_nowcast = art_nowcast["modelo"]
features_nowcast = art_nowcast["features"]

HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
CLIP_URL = "https://router.huggingface.co/hf-inference/models/openai/clip-vit-base-patch32"

PROMPTS_POR_CLASE = {
    "limpio": [
        "a clear clean sunny landscape or clean city street with blue sky and high visibility",
        "fresh green mountains and clear valley with crisp air and no smoke"
    ],
    "humo": [
        "wildfire smoke plume, forest fire burning hills with thick smoke cloud",
        "burning grass, wildfire flames and rising grey or white smoke plume"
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
MAPA_CLASE = {}
for clase, lista_txt in PROMPTS_POR_CLASE.items():
    for t in lista_txt:
        TEXTOS_PLANOS.append(t)
        MAPA_CLASE[t] = clase

ESTANDARES_GLOBALES = {
    "OMS": {"nombre": "OMS (Guía Global 2021 - 15 µg/m³)", "pm25": 15.0, "no2": 25.0, "co": 4.0},
    "EPA": {"nombre": "EPA EE. UU. (NAAQS - 35 µg/m³)", "pm25": 35.0, "no2": 100.0, "co": 10.0},
    "UE": {"nombre": "Unión Europea (EEA - 25 µg/m³)", "pm25": 25.0, "no2": 50.0, "co": 10.0},
    "MINAM": {"nombre": "Estándar Nacional / MINAM (50 µg/m³)", "pm25": 50.0, "no2": 200.0, "co": 10.0},
}

def generar_mapa_calor_b64(dark_full, corte):
    norm = dark_full.astype(np.float32) / 255.0
    r = np.clip(norm * 2.2, 0, 1) * 255
    g = np.clip((norm - 0.35) * 1.8, 0, 1) * 255
    b = np.clip(np.sin(norm * np.pi) * 180, 0, 255)
    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    rgb[max(0, corte-1):min(rgb.shape[0], corte+2), :] = [255, 255, 0]
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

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

def clasificar_clip_http(imagen_rgb):
    if not HF_TOKEN:
        raise RuntimeError("Falta HF_TOKEN en Render")
    pil = Image.fromarray(imagen_rgb)
    pil.thumbnail((336, 336))
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=85)
    img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    payload = json.dumps({
        "inputs": img_b64,
        "parameters": {"candidate_labels": TEXTOS_PLANOS}
    }).encode("utf-8")

    req = urllib.request.Request(
        CLIP_URL,
        data=payload,
        headers={
            "Authorization": f"Bearer {HF_TOKEN}",
            "Content-Type": "application/json"
        },
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=12) as resp:
        res = json.loads(resp.read().decode("utf-8"))

    clases = {k: 0.0 for k in PROMPTS_POR_CLASE.keys()}
    for item in res:
        lbl = item.get("label", "")
        sc = float(item.get("score", 0.0))
        if lbl in MAPA_CLASE:
            clases[MAPA_CLASE[lbl]] += sc
    return clases

def clasificar_fisica_espectral_local(imagen_rgb, humedad, precip):
    """
    Analizador físico de alta sensibilidad para plumas de humo, incendios, neblina y cielo limpio:
    1. Dark Channel Prior (DCP) en zona superior (cielo/horizonte).
    2. Detección de pluma difusa brillante (humo denso iluminado) con baja nitidez (gradiente espacial).
    3. Detección de tonos cálidos de combustión/fuego (R > G > B con alta luminancia) vs azul atmosférico (B > R).
    """
    h, w, _ = imagen_rgb.shape
    corte = int(h * 0.62)
    cielo = imagen_rgb[:corte, :, :].astype(np.float32) / 255.0

    R, G, B = cielo[:, :, 0], cielo[:, :, 1], cielo[:, :, 2]
    dark = np.min(cielo, axis=2)
    bright = np.max(cielo, axis=2)
    sat = np.where(bright > 1e-4, (bright - dark) / bright, 0.0)

    # Gradiente espacial (nitidez): el humo/neblina borra los bordes del horizonte
    gx = np.abs(np.diff(bright, axis=1)).mean()
    gy = np.abs(np.diff(bright, axis=0)).mean()
    nitidez = gx + gy

    # Índices físicos clave
    frac_bruma_densa = float(np.mean((dark > 0.45) & (sat < 0.35)))
    frac_cielo_azul = float(np.mean((B > R + 0.06) & (B > 0.35)))
    frac_fuego_calido = float(np.mean((R > B + 0.12) & (R > 0.55) & (G > 0.25)))
    oscurecimiento_negro = float(np.mean(bright < 0.22))

    clases = {"limpio": 0.05, "humo": 0.05, "neblina": 0.05, "agua_riego": 0.03, "lluvia": 0.03, "trafico": 0.04}

    if precip > 0.3 or (oscurecimiento_negro > 0.45 and frac_fuego_calido < 0.05):
        clases["lluvia"] = 0.78
    elif frac_fuego_calido > 0.04 or (frac_bruma_densa > 0.32 and nitidez < 0.055 and humedad < 84):
        # Columna de humo / incendio forestal / quema
        intensidad_humo = min(0.92, 0.55 + frac_bruma_densa * 0.45 + frac_fuego_calido * 1.2)
        clases["humo"] = intensidad_humo
        clases["limpio"] = max(0.03, 1.0 - intensidad_humo - 0.10)
    elif frac_bruma_densa > 0.40 and humedad >= 84:
        clases["neblina"] = 0.80
    elif frac_cielo_azul > 0.25 and frac_bruma_densa < 0.25:
        clases["limpio"] = 0.86
    else:
        # Escena mixta con dispersión de aerosoles
        if frac_bruma_densa > 0.22 and B.mean() <= R.mean() + 0.02:
            clases["humo"] = 0.64
        else:
            clases["limpio"] = 0.74

    return clases

def analizar_escena_con_ia(imagen_rgb, humedad, precip, temp, vel_viento, hora):
    clases_vacias = {"limpio": 0.85, "humo": 0.03, "neblina": 0.05, "agua_riego": 0.02, "lluvia": 0.02, "trafico": 0.03}
    if imagen_rgb is None:
        es_hora_punta = (7 <= hora <= 9) or (12 <= hora <= 14) or (18 <= hora <= 21)
        factor_trafico = 1.25 if es_hora_punta else 1.0
        no2_est = (14.0 * factor_trafico) / (vel_viento + 0.6)
        co_est = (0.45 * factor_trafico) / (vel_viento + 0.6)
        return None, "Sin cámara activa", 1.0, 0.0, no2_est, co_est, "Operando mediante inferencia meteorológica.", clases_vacias, 90.0

    h, w, _ = imagen_rgb.shape
    corte = int(h * 0.62)
    dark_full = np.min(imagen_rgb, axis=2)
    densidad_optica = float(np.percentile(dark_full[:corte, :], 80) / 255.0)

    motor_usado = "CLIP ViT-B/32"
    try:
        clases = clasificar_clip_http(imagen_rgb)
    except Exception as e:
        aviso = "Sin HF_TOKEN" if "HF_TOKEN" in str(e) else "Modo Offline"
        motor_usado = f"Física DCP-Espectral ({aviso})"
        clases = clasificar_fisica_espectral_local(imagen_rgb, humedad, precip)

    if precip > 0.3:
        clases["lluvia"] += 0.30
    if humedad >= 86 and clases["humo"] < 0.55:
        clases["neblina"] += 0.20

    total_p = sum(clases.values())
    for k in clases:
        clases[k] /= total_p

    dominante = max(clases, key=clases.get)
    confianza = clases[dominante] * 100.0

    factor_optico = 1.0
    humo_aditivo = 0.0
    carga_vehicular = clases["trafico"] * 2.5

    if dominante == "humo" and clases["humo"] >= 0.35:
        fenomeno_str = f"🔥 Humo / Incendio Detectado ({motor_usado}: {confianza:.1f}%)"
        factor_optico = 1.65 + (clases["humo"] * 1.4)
        humo_aditivo = 45.0 + (clases["humo"] * 75.0) + (densidad_optica * 25.0)
    elif dominante == "agua_riego":
        fenomeno_str = f"💦 Riego / Aspersión de Agua Detectada ({motor_usado}: {confianza:.1f}%)"
        factor_optico = 0.92
        humo_aditivo = 0.0
    elif dominante == "neblina":
        fenomeno_str = f"🌫️ Neblina Húmeda Natural ({motor_usado}: {confianza:.1f}%)"
        factor_optico = 1.02
        humo_aditivo = 0.0
    elif dominante == "lluvia":
        fenomeno_str = f"🌧️ Nubosidad / Lluvia Inminente ({motor_usado}: {confianza:.1f}%)"
        factor_optico = 0.80
        humo_aditivo = 0.0
    elif dominante == "trafico":
        fenomeno_str = f"🚗💨 Tráfico Denso / Humo Vehicular ({motor_usado}: {confianza:.1f}%)"
        factor_optico = 1.25
        humo_aditivo = 18.0 + (clases["trafico"] * 35.0)
    else:
        fenomeno_str = f"☀️ Atmósfera Limpia y Despejada ({motor_usado}: {confianza:.1f}%)"
        factor_optico = 1.0
        humo_aditivo = 0.0

    no2_est = (8.0 + carga_vehicular * 32.0 + clases["humo"] * 24.0) / (vel_viento + 0.65)
    co_est = (0.28 + carga_vehicular * 1.25 + clases["humo"] * 1.45) / (vel_viento + 0.65)

    detalle = (
        f"IA Visual → Limpio: {clases['limpio']*100:.0f}% | Humo: {clases['humo']*100:.0f}% | "
        f"Neblina: {clases['neblina']*100:.0f}% | Riego/Agua: {clases['agua_riego']*100:.0f}% | "
        f"Lluvia: {clases['lluvia']*100:.0f}% | Tráfico: {clases['trafico']*100:.0f}%"
    )

    mapa_b64 = generar_mapa_calor_b64(dark_full, corte)
    return mapa_b64, fenomeno_str, factor_optico, humo_aditivo, no2_est, co_est, detalle, clases, confianza

def calcular_core(
    ubicacion, hemisferio, norma_clave, modo, imagen_rgb, temp, humedad, precip, vel_viento, dir_viento,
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

    if "Híbrido" in modo or modo == "hibrido":
        for lag in [1, 2, 3, 6, 12, 24]:
            datos[f"pm25_lag_{lag}h"] = pm25_actual if lag <= 2 else pm25_3h_antes
        datos["pm25_roll_mean_6h"] = (pm25_actual + pm25_3h_antes) / 2.0
        X_in = np.array([[datos.get(f, 0.0) for f in features_nowcast]], dtype=np.float32)
        pm25_base = float(np.clip(modelo_nowcast.predict(X_in)[0], 0, None))
        detalle_modelo = "LightGBM Híbrido Nowcasting (MAE 1.11 | R² 0.84)"
    else:
        X_in = np.array([[datos.get(f, 0.0) for f in features_virtual]], dtype=np.float32)
        pm25_base = float(np.clip(modelo_virtual.predict(X_in)[0], 0, None))
        detalle_modelo = "LightGBM Sensor Virtual (MAE 4.27 | R² 0.18)"

    mapa_b64, fenomeno, factor, humo_aditivo, no2_est, co_est, detalle_optico, clases, confianza = analizar_escena_con_ia(
        imagen_rgb, humedad, precip, temp, vel_viento, hora
    )

    pm25_final = max(0.0, (pm25_base * factor) + humo_aditivo)
    norma = ESTANDARES_GLOBALES.get(norma_clave, ESTANDARES_GLOBALES["OMS"])
    estado, color, recomendacion = evaluar_riesgo_global(pm25_final, norma["pm25"], norma["nombre"])

    return {
        "pm25": round(pm25_final, 2),
        "estado": estado,
        "color": color,
        "recomendacion": recomendacion,
        "limite_pm25": norma["pm25"],
        "limite_no2": norma["no2"],
        "limite_co": norma["co"],
        "norma_nombre": norma["nombre"],
        "mapa_b64": mapa_b64,
        "escena": fenomeno,
        "exactitud": round(confianza, 1),
        "no2": round(no2_est, 1),
        "co": round(co_est, 2),
        "detalle_optico": detalle_optico,
        "detalle_modelo": detalle_modelo,
        "punto_rocio": round(punto_rocio, 1),
        "probabilidades": {
            "limpio": round(clases["limpio"] * 100),
            "humo": round(clases["humo"] * 100),
            "neblina": round(clases["neblina"] * 100),
            "agua_riego": round(clases["agua_riego"] * 100),
            "lluvia": round(clases["lluvia"] * 100),
            "trafico": round(clases["trafico"] * 100)
        }
    }

app = FastAPI(title="AIREAI Cerebro Real API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health():
    return {"status": "ok", "hf_token_configurado": bool(HF_TOKEN)}

@app.post("/analizar_tiempo_real")
async def analizar_tiempo_real(
    ubicacion: str = Form("Abancay, Apurímac"),
    hemisferio: str = Form("Hemisferio Sur"),
    norma: str = Form("OMS"),
    modo: str = Form("virtual"),
    temp: float = Form(18.0),
    humedad: float = Form(55.0),
    precip: float = Form(0.0),
    viento: float = Form(1.2),
    dir_viento: float = Form(210.0),
    hora: int = Form(13),
    mes: int = Form(8),
    amplitud_24h: float = Form(14.5),
    horas_secas: int = Form(120),
    pm25_reciente: float = Form(12.0),
    pm25_3h_antes: float = Form(10.5),
    imagen: UploadFile = File(None)
):
    img_rgb = None
    if imagen is not None:
        contenido = await imagen.read()
        if len(contenido) > 0:
            pil = Image.open(io.BytesIO(contenido)).convert("RGB")
            img_rgb = np.array(pil)

    return calcular_core(
        ubicacion, hemisferio, norma, modo, img_rgb,
        temp, humedad, precip, viento, dir_viento,
        hora, mes, amplitud_24h, horas_secas, pm25_reciente, pm25_3h_antes
    )

@app.get("/", response_class=HTMLResponse)
def web_gradio_style():
    return """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AIREAI Global — Monitor Ambiental Inteligente</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; background: #f1f5f9; color: #0f172a; margin: 0; padding: 16px; }
  .wrap { max-width: 1180px; margin: auto; }
  .header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 14px; }
  .badge-live { background: #dcfce7; color: #166534; padding: 6px 12px; border-radius: 20px; font-weight: 700; font-size: 12px; }
  .grid { display: grid; grid-template-columns: 1.05fr 0.95fr; gap: 18px; }
  @media(max-width:880px){ .grid { grid-template-columns: 1fr; } }
  .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 16px; margin-bottom: 14px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }
  label { display: block; font-size: 12px; font-weight: 700; color: #475569; margin: 8px 0 4px; }
  input, select { width: 100%; padding: 9px; border: 1px solid #cbd5e1; border-radius: 8px; box-sizing: border-box; font-size: 14px; }
  .row2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .row3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; margin-top: 8px; }
  .btn { width: 100%; border: none; padding: 12px; font-weight: 800; border-radius: 10px; cursor: pointer; font-size: 13px; }
  .btn-orange { background: #f97316; color: #fff; font-size: 15px; }
  .btn-blue { background: #0284c7; color: #fff; }
  .btn-green { background: #16a34a; color: #fff; }
  .btn-red { background: #dc2626; color: #fff; }
  .cam-box { background: #0f172a; border-radius: 12px; overflow: hidden; position: relative; min-height: 220px; display: flex; align-items: center; justify-content: center; margin-top: 8px; }
  video, #preview { width: 100%; max-height: 280px; object-fit: cover; display: none; }
  .cam-placeholder { color: #94a3b8; font-size: 13px; text-align: center; padding: 20px; }
  .res-dark { border-radius: 14px; padding: 20px; background: #0f172a; color: #f8fafc; border-left: 8px solid #16a34a; }
  .bar-row { margin-top: 7px; }
  .bar-lbl { display: flex; justify-content: space-between; font-size: 12px; color: #cbd5e1; margin-bottom: 2px; }
  .bar-bg { background: #1e293b; height: 8px; border-radius: 6px; overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 6px; transition: width 0.3s; }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <h2 style="margin:0;">🌍 AIREAI Global — Monitor Ambiental Inteligente</h2>
    <span class="badge-live">● CLIP ViT-B/32 + LightGBM Abancay</span>
  </div>

  <div class="grid">
    <div>
      <div class="card">
        <div style="font-weight:800;font-size:14px;color:#0f172a;margin-bottom:4px;">📷 Cámara en Tiempo Real o Subida de Evidencia</div>
        <div class="cam-box">
          <div id="cam-placeholder" class="cam-placeholder">Activa la cámara en vivo o selecciona una imagen de tu dispositivo</div>
          <video id="video" autoplay playsinline></video>
          <img id="preview" alt="Captura">
          <canvas id="canvas" style="display:none;"></canvas>
        </div>

        <div class="row3">
          <button type="button" class="btn btn-blue" onclick="iniciarCamara()">🎥 Cámara</button>
          <button type="button" class="btn btn-green" onclick="capturarFoto()">📸 Foto</button>
          <button type="button" id="btn-live" class="btn btn-red" onclick="toggleTiempoReal()">🔴 En Vivo: OFF</button>
        </div>

        <label>O subir archivo / tomar foto desde galería:</label>
        <input type="file" id="imagen" accept="image/*" onchange="cargarArchivo(event)">
      </div>

      <div class="card">
        <div class="row2">
          <div><label>Ciudad / Estación</label><input id="ubicacion" value="Abancay, Apurímac"></div>
          <div><label>Norma Internacional</label><select id="norma"><option value="OMS">OMS (15 µg/m³)</option><option value="UE">Unión Europea (25 µg/m³)</option><option value="EPA">EPA EE.UU. (35 µg/m³)</option><option value="MINAM">MINAM Perú (50 µg/m³)</option></select></div>
        </div>
        <div class="row2">
          <div><label>Modo del Modelo</label><select id="modo"><option value="virtual">Sensor Virtual + Visión</option><option value="hibrido">Híbrido Nowcasting</option></select></div>
          <div><label>Temperatura (°C)</label><input type="number" id="temp" value="18.0" step="0.1"></div>
        </div>
        <div class="row3">
          <div><label>Humedad (%)</label><input type="number" id="humedad" value="55"></div>
          <div><label>Lluvia (mm/h)</label><input type="number" id="precip" value="0.0" step="0.1"></div>
          <div><label>Viento (m/s)</label><input type="number" id="viento" value="1.2" step="0.1"></div>
        </div>
        <br>
        <button type="button" class="btn btn-orange" onclick="analizar()">⚡ Ejecutar Diagnóstico Integral</button>
      </div>
    </div>

    <div>
      <div id="salida" class="res-dark">
        <div style="font-size:15px;color:#94a3b8;">Activa la cámara, toma una foto o sube una imagen para evaluar PM2.5, NO₂, CO y clasificación visual.</div>
      </div>

      <div class="card" style="margin-top:14px;">
        <div style="font-weight:800;font-size:13px;color:#334155;margin-bottom:8px;">🔬 Mapa Térmico / Densidad Óptica de Partículas (DCP)</div>
        <div style="text-align:center;min-height:140px;display:flex;align-items:center;justify-content:center;background:#f8fafc;border-radius:8px;">
          <span id="mapa-txt" style="color:#94a3b8;font-size:12px;">El mapa espectral aparecerá al procesar una imagen</span>
          <img id="mapa" style="max-width:100%;max-height:260px;border-radius:8px;display:none;">
        </div>
      </div>
    </div>
  </div>
</div>

<script>
let stream = null;
let blobActual = null;
let intervaloLive = null;
let ocupado = false;

async function iniciarCamara(){
  try {
    if(stream) stream.getTracks().forEach(t => t.stop());
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" }, audio: false });
    const v = document.getElementById("video");
    v.srcObject = stream;
    v.style.display = "block";
    document.getElementById("preview").style.display = "none";
    document.getElementById("cam-placeholder").style.display = "none";
  } catch (e) {
    alert("No se pudo abrir la cámara en vivo (" + e.message + "). Usa 'Seleccionar archivo'.");
  }
}

function capturarBlobDeVideo(){
  return new Promise((resolve) => {
    const v = document.getElementById("video");
    if(!stream || v.videoWidth === 0) return resolve(null);
    const c = document.getElementById("canvas");
    c.width = v.videoWidth;
    c.height = v.videoHeight;
    c.getContext("2d").drawImage(v, 0, 0);
    c.toBlob((blob) => resolve(blob), "image/jpeg", 0.85);
  });
}

async function capturarFoto(){
  if(!stream){
    await iniciarCamara();
    setTimeout(capturarFoto, 600);
    return;
  }
  const blob = await capturarBlobDeVideo();
  if(!blob) return;
  blobActual = blob;
  const prev = document.getElementById("preview");
  prev.src = URL.createObjectURL(blob);
  prev.style.display = "block";
  document.getElementById("video").style.display = "none";
  if(intervaloLive) toggleTiempoReal();
  analizar();
}

function cargarArchivo(e){
  const f = e.target.files[0];
  if(!f) return;
  blobActual = f;
  const prev = document.getElementById("preview");
  prev.src = URL.createObjectURL(f);
  prev.style.display = "block";
  document.getElementById("video").style.display = "none";
  document.getElementById("cam-placeholder").style.display = "none";
  analizar();
}

async function toggleTiempoReal(){
  const btn = document.getElementById("btn-live");
  if(intervaloLive){
    clearInterval(intervaloLive);
    intervaloLive = null;
    btn.innerText = "🔴 En Vivo: OFF";
    btn.style.background = "#dc2626";
  } else {
    if(!stream) await iniciarCamara();
    btn.innerText = "🟢 En Vivo: ON";
    btn.style.background = "#15803d";
    intervaloLive = setInterval(async () => {
      if(ocupado) return;
      const b = await capturarBlobDeVideo();
      if(b){
        blobActual = b;
        analizar(true);
      }
    }, 2500);
  }
}

function barra(nombre, valor, color){
  return `<div class="bar-row">
    <div class="bar-lbl"><span>${nombre}</span><span>${valor}%</span></div>
    <div class="bar-bg"><div class="bar-fill" style="width:${valor}%;background:${color};"></div></div>
  </div>`;
}

async function analizar(silencioso = false){
  if(ocupado) return;
  ocupado = true;
  try {
    const fd = new FormData();
    fd.append("ubicacion", document.getElementById("ubicacion").value);
    fd.append("norma", document.getElementById("norma").value);
    fd.append("modo", document.getElementById("modo").value);
    fd.append("temp", document.getElementById("temp").value);
    fd.append("humedad", document.getElementById("humedad").value);
    fd.append("precip", document.getElementById("precip").value);
    fd.append("viento", document.getElementById("viento").value);
    if(blobActual) fd.append("imagen", blobActual, "captura.jpg");

    if(!silencioso){
      document.getElementById("salida").innerHTML = "<div style='color:#38bdf8;font-weight:700;'>⏳ Analizando escena con CLIP ViT-B/32 + LightGBM Abancay...</div>";
    }

    const r = await fetch("/analizar_tiempo_real", {method:"POST", body:fd});
    const d = await r.json();
    const p = d.probabilidades || {};

    document.getElementById("salida").style.borderLeftColor = d.color;
    document.getElementById("salida").innerHTML = `
      <div style="font-size:44px;font-weight:800;color:${d.color};line-height:1;">${d.pm25} <span style="font-size:16px;color:#cbd5e1;">µg/m³ PM2.5</span></div>
      <div style="font-size:16px;font-weight:700;margin:8px 0;">${d.estado}</div>
      <p style="color:#cbd5e1;font-size:13px;margin:6px 0 12px;">${d.recomendacion}</p>
      <div style="background:#1e293b;padding:10px 12px;border-radius:8px;margin-bottom:12px;font-size:13px;">
        <b>NO₂:</b> ${d.no2} µg/m³ &nbsp;|&nbsp; <b>CO:</b> ${d.co} mg/m³ &nbsp;|&nbsp; <b>Confianza Visual:</b> ${d.exactitud}%
      </div>
      <div style="font-size:14px;margin-bottom:10px;"><b>Diagnóstico:</b> ${d.escena}</div>
      ${barra("🔥 Humo / Incendio", p.humo || 0, "#ef4444")}
      ${barra("🚗💨 Tráfico Vehicular", p.trafico || 0, "#f97316")}
      ${barra("🌫️ Neblina Húmeda", p.neblina || 0, "#94a3b8")}
      ${barra("💦 Agua / Riego", p.agua_riego || 0, "#06b6d4")}
      ${barra("🌧️ Lluvia / Nubes", p.lluvia || 0, "#3b82f6")}
      ${barra("☀️ Atmósfera Limpia", p.limpio || 0, "#22c55e")}
      <div style="font-size:11px;color:#64748b;margin-top:10px;">Motor: ${d.detalle_modelo}</div>
    `;

    if(d.mapa_b64){
      const img = document.getElementById("mapa");
      img.src = "data:image/jpeg;base64," + d.mapa_b64;
      img.style.display = "block";
      document.getElementById("mapa-txt").style.display = "none";
    }
  } catch (err) {
    if(!silencioso) document.getElementById("salida").innerHTML = "Error: " + err.message;
  } finally {
    ocupado = false;
  }
}
</script>
</body></html>"""

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 10000))
    uvicorn.run(app, host="0.0.0.0", port=port)
