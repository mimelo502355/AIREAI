import os
import io
import base64
import joblib
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import InferenceClient

# 1. Cargar modelos reales entrenados en Abancay (~45 MB RAM)
RUTA_BASE = "/content/drive/MyDrive/funda" if os.path.exists("/content/drive/MyDrive/funda") else "."
art_virtual = joblib.load(f"{RUTA_BASE}/modelo_aireai_sensor_virtual.pkl")
art_nowcast = joblib.load(f"{RUTA_BASE}/modelo_aireai_hibrido_nowcasting.pkl")

modelo_virtual = art_virtual["modelo"]
features_virtual = art_virtual["features"]
modelo_nowcast = art_nowcast["modelo"]
features_nowcast = art_nowcast["features"]

# 2. Cliente CLIP en GPU remota (0 MB RAM en Render)
HF_TOKEN = os.environ.get("HF_TOKEN", None)
hf_client = InferenceClient(token=HF_TOKEN)
CLIP_ID = "openai/clip-vit-base-patch32"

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

def clasificar_clip_remoto(imagen_rgb):
    # Comprimir a 336px JPEG para envío ultra rápido (< 0.2s)
    pil = Image.fromarray(imagen_rgb)
    pil.thumbnail((336, 336))
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=85)
    img_bytes = buf.getvalue()

    res = hf_client.zero_shot_image_classification(
        image=img_bytes,
        candidate_labels=TEXTOS_PLANOS,
        model=CLIP_ID
    )
    clases = {k: 0.0 for k in PROMPTS_POR_CLASE.keys()}
    for item in res:
        lbl = item["label"] if isinstance(item, dict) else item.label
        sc = item["score"] if isinstance(item, dict) else item.score
        if lbl in MAPA_CLASE:
            clases[MAPA_CLASE[lbl]] += float(sc)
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
        clases = clasificar_clip_remoto(imagen_rgb)
    except Exception as e:
        # Respaldo óptico-espectral si no hay HF_TOKEN o red saturada
        motor_usado = "DCP + Espectro Local"
        rgb_norm = imagen_rgb.astype(np.float32) / 255.0
        sat = np.mean(np.max(rgb_norm, axis=2) - np.min(rgb_norm, axis=2))
        clases = {k: 0.03 for k in PROMPTS_POR_CLASE.keys()}
        if sat < 0.22 and densidad_optica > 0.28:
            clases["humo"] = 0.72
        elif humedad >= 85:
            clases["neblina"] = 0.74
        else:
            clases["limpio"] = 0.80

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
        fenomeno_str = f"🔥 Humo / Combustión Detectada ({motor_usado}: {confianza:.1f}%)"
        factor_optico = 1.35 + (clases["humo"] * 1.1)
        humo_aditivo = 25.0 + (clases["humo"] * 50.0) + (densidad_optica * 15.0)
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
        factor_optico = 1.20
        humo_aditivo = 15.0 + (clases["trafico"] * 30.0)
    else:
        fenomeno_str = f"☀️ Atmósfera Limpia y Despejada ({motor_usado}: {confianza:.1f}%)"
        factor_optico = 1.0
        humo_aditivo = 0.0

    no2_est = (8.0 + carga_vehicular * 32.0 + clases["humo"] * 15.0) / (vel_viento + 0.65)
    co_est = (0.28 + carga_vehicular * 1.25 + clases["humo"] * 0.75) / (vel_viento + 0.65)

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
    return {"status": "ok", "cerebro": "CLIP-ViT-B32 + LightGBM Abancay"}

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
  body { font-family: system-ui, sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 20px; }
  .wrap { max-width: 1120px; margin: auto; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
  @media(max-width:850px){ .grid { grid-template-columns: 1fr; } }
  .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 18px; margin-bottom: 14px; }
  label { display: block; font-size: 12px; font-weight: 700; color: #475569; margin: 8px 0 4px; }
  input, select { width: 100%; padding: 8px; border: 1px solid #cbd5e1; border-radius: 8px; box-sizing: border-box; }
  .row2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  button { width: 100%; background: #f97316; color: #fff; border: none; padding: 13px; font-weight: 800; border-radius: 10px; cursor: pointer; font-size: 15px; }
  .res-dark { border-radius: 14px; padding: 22px; background: #0f172a; color: #f8fafc; border-left: 8px solid #16a34a; }
</style>
</head>
<body>
<div class="wrap">
  <h2>🌍 AIREAI Global — Monitor Integral de Calidad del Aire (CLIP + LightGBM)</h2>
  <div class="grid">
    <div>
      <div class="card">
        <label>Ciudad / Estación</label><input id="ubicacion" value="Abancay, Apurímac">
        <div class="row2">
          <div><label>Norma</label><select id="norma"><option value="OMS">OMS (15 µg/m³)</option><option value="UE">Unión Europea (25 µg/m³)</option><option value="EPA">EPA EE.UU. (35 µg/m³)</option><option value="MINAM">MINAM Perú (50 µg/m³)</option></select></div>
          <div><label>Modo</label><select id="modo"><option value="virtual">Sensor Virtual + Visión</option><option value="hibrido">Híbrido Nowcasting</option></select></div>
        </div>
        <label>📷 Subir Imagen o Captura (Cielo / Humo / Calle)</label><input type="file" id="imagen" accept="image/*">
        <div class="row2">
          <div><label>Temperatura (°C)</label><input type="number" id="temp" value="18.0" step="0.1"></div>
          <div><label>Humedad (%)</label><input type="number" id="humedad" value="55"></div>
          <div><label>Lluvia (mm/h)</label><input type="number" id="precip" value="0.0" step="0.1"></div>
          <div><label>Viento (m/s)</label><input type="number" id="viento" value="1.2" step="0.1"></div>
        </div>
        <br><button onclick="analizar()">Ejecutar Diagnóstico Integral</button>
      </div>
    </div>
    <div>
      <div id="salida" class="res-dark">Listo. Sube una imagen o pulsa Ejecutar Diagnóstico Integral.</div>
      <div class="card" style="margin-top:14px;text-align:center;"><img id="mapa" style="max-width:100%;border-radius:8px;display:none;"></div>
    </div>
  </div>
</div>
<script>
async function analizar(){
  const fd = new FormData();
  fd.append("ubicacion", document.getElementById("ubicacion").value);
  fd.append("norma", document.getElementById("norma").value);
  fd.append("modo", document.getElementById("modo").value);
  fd.append("temp", document.getElementById("temp").value);
  fd.append("humedad", document.getElementById("humedad").value);
  fd.append("precip", document.getElementById("precip").value);
  fd.append("viento", document.getElementById("viento").value);
  const f = document.getElementById("imagen").files[0];
  if(f) fd.append("imagen", f);
  document.getElementById("salida").innerHTML = "Analizando con CLIP + LightGBM...";
  const r = await fetch("/analizar_tiempo_real", {method:"POST", body:fd});
  const d = await r.json();
  document.getElementById("salida").style.borderLeftColor = d.color;
  document.getElementById("salida").innerHTML = `
    <div style="font-size:42px;font-weight:800;color:${d.color}">${d.pm25} <span style="font-size:16px;color:#cbd5e1">µg/m³ PM2.5</span></div>
    <div style="font-size:16px;font-weight:700;margin:6px 0">${d.estado}</div>
    <p style="color:#cbd5e1">${d.recomendacion}</p>
    <div style="background:#1e293b;padding:10px;border-radius:8px;margin:10px 0">
      <b>NO₂:</b> ${d.no2} µg/m³ &nbsp;|&nbsp; <b>CO:</b> ${d.co} mg/m³ &nbsp;|&nbsp; <b>Exactitud Visual:</b> ${d.exactitud}%
    </div>
    <div><b>Diagnóstico:</b> ${d.escena}<br><small style="color:#94a3b8">${d.detalle_optico}</small></div>`;
  if(d.mapa_b64){
    const img = document.getElementById("mapa");
    img.src = "data:image/jpeg;base64," + d.mapa_b64;
    img.style.display = "block";
  }
}
</script>
</body></html>"""

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 10000))
    uvicorn.run(app, host="0.0.0.0", port=port)
