import os
import io
import json
import base64
import traceback
import urllib.request
import joblib
import numpy as np
from PIL import Image, ImageOps
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

# ==============================================================================
# 1. CARGA DE MODELOS ENTRENADOS EN ABANCAY (LightGBM)
# ==============================================================================
RUTA_BASE = "/content/drive/MyDrive/funda" if os.path.exists("/content/drive/MyDrive/funda") else "."
art_virtual = joblib.load(f"{RUTA_BASE}/modelo_aireai_sensor_virtual.pkl")
art_nowcast = joblib.load(f"{RUTA_BASE}/modelo_aireai_hibrido_nowcasting.pkl")

modelo_virtual = art_virtual["modelo"]
features_virtual = art_virtual["features"]
modelo_nowcast = art_nowcast["modelo"]
features_nowcast = art_nowcast["features"]

HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
CLIP_URL = "https://router.huggingface.co/hf-inference/models/openai/clip-vit-base-patch32"

# Prompts visuales puros y altamente discriminativos (sin ambigüedad)
ETIQUETAS_CLIP = {
    "wildfire smoke plume, forest fire burning, thick grey or white smoke rising from fire": "humo",
    "white morning fog, natural mountain mist or low clouds on green hills without fire": "neblina",
    "busy street traffic with cars, buses and vehicle exhaust smoke": "trafico",
    "water sprinkler irrigation spraying water mist on green plants": "agua_riego",
    "dark heavy rain storm clouds and rainy overcast sky": "lluvia",
    "clear sunny landscape with blue sky or clean indoor room with no smoke": "limpio",
}
LISTA_LABELS = list(ETIQUETAS_CLIP.keys())

ESTANDARES_GLOBALES = {
    "OMS": {"nombre": "OMS (Guía Global 2021 - 15 µg/m³)", "pm25": 15.0, "no2": 25.0, "co": 4.0},
    "EPA": {"nombre": "EPA EE. UU. (NAAQS - 35 µg/m³)", "pm25": 35.0, "no2": 100.0, "co": 10.0},
    "UE": {"nombre": "Unión Europea (EEA - 25 µg/m³)", "pm25": 25.0, "no2": 50.0, "co": 10.0},
    "MINAM": {"nombre": "Estándar Nacional / MINAM (50 µg/m³)", "pm25": 50.0, "no2": 200.0, "co": 10.0},
}

# ==============================================================================
# 2. MOTOR DE VISIÓN ARTIFICIAL AUTÓNOMO (INDEPENDIENTE DE LOS SLIDERS)
# ==============================================================================
def generar_mapa_calor_b64(dark_full, corte):
    norm = dark_full.astype(np.float32) / 255.0
    r = np.clip(norm * 2.2, 0, 1) * 255
    g = np.clip((norm - 0.35) * 1.8, 0, 1) * 255
    b = np.clip(np.sin(norm * np.pi) * 180, 0, 255)
    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    rgb[max(0, corte-1):min(rgb.shape[0], corte+2), :] = [255, 255, 0]
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=78)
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

def inferencia_clip_remota(imagen_rgb):
    if not HF_TOKEN:
        return None
    pil = Image.fromarray(imagen_rgb)
    pil.thumbnail((336, 336))
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=88)
    img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    payload = json.dumps({
        "inputs": img_b64,
        "parameters": {"candidate_labels": LISTA_LABELS}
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
    with urllib.request.urlopen(req, timeout=14) as resp:
        res = json.loads(resp.read().decode("utf-8"))

    if isinstance(res, dict) and "error" in res:
        return None

    clases = {"limpio": 0.0, "humo": 0.0, "neblina": 0.0, "agua_riego": 0.0, "lluvia": 0.0, "trafico": 0.0}
    for item in res:
        lbl = item.get("label", "")
        sc = float(item.get("score", 0.0))
        if lbl in ETIQUETAS_CLIP:
            clases[ETIQUETAS_CLIP[lbl]] += sc
    return clases

def inferencia_fisica_pura_imagen(imagen_rgb):
    """
    Analizador 100% basado en la física óptica de la imagen (sin depender de los sliders):
    - Separa humo turbulento (columnas, volutas de humo, bordes irregulares, subtono cálido/carbón o llamas)
    - Separa neblina laminar (velo blanco-frío homogéneo que cubre el horizonte de lado a lado)
    - Separa cielo azul limpio / interiores estables
    - Separa tormenta oscura y tráfico urbano
    """
    h, w, _ = imagen_rgb.shape
    corte = int(h * 0.62)
    sup = imagen_rgb[:corte, :, :].astype(np.float32) / 255.0
    inf = imagen_rgb[corte:, :, :].astype(np.float32) / 255.0
    full = imagen_rgb.astype(np.float32) / 255.0

    R, G, B = sup[:, :, 0], sup[:, :, 1], sup[:, :, 2]
    dark = np.min(sup, axis=2)
    bright = np.max(sup, axis=2)
    sat = np.where(bright > 1e-4, (bright - dark) / bright, 0.0)

    # 1. Textura de volutas (desviación estándar local en bloques 8x8)
    bh, bw = max(1, sup.shape[0] // 8), max(1, sup.shape[1] // 8)
    bloques = bright[:bh*8, :bw*8].reshape(bh, 8, bw, 8).std(axis=(1, 3))
    turbulencia_local = float(np.mean(bloques))
    std_global = float(np.std(bright))

    # 2. Concentración de pluma (diferencia entre zonas de humo denso y cielo despejado)
    p90_dark = float(np.percentile(dark, 90))
    p20_dark = float(np.percentile(dark, 20))
    rango_pluma = p90_dark - p20_dark

    # 3. Espectro de color
    velo = (dark > 0.36) & (sat < 0.26)
    frac_velo = float(np.mean(velo))
    frac_velo_frio = float(np.mean(velo & (B >= R - 0.008)))
    frac_velo_calido = float(np.mean(velo & (R > B + 0.02)))
    frac_humo_gris_denso = float(np.mean((bright > 0.20) & (bright < 0.58) & (sat < 0.16) & (R >= B - 0.01)))
    frac_llama = float(np.mean((full[:, :, 0] > 0.78) & (full[:, :, 1] > 0.32) & (full[:, :, 2] < 0.32)))
    frac_azul = float(np.mean((B > R + 0.06) & (B > 0.32)))
    oscuro_tormenta = float(np.mean(bright < 0.23))
    asfalto_inf = float(np.mean((np.max(inf, axis=2) < 0.32) & ((np.max(inf, axis=2) - np.min(inf, axis=2)) < 0.15)))

    # Cálculo continuo de probabilidades
    s_humo = 0.04
    if frac_llama > 0.004:
        s_humo += min(0.75, frac_llama * 22.0)
    # El humo tiene rango_pluma alto (nube concentrada en parte del cielo) + turbulencia de volutas
    if (frac_velo > 0.18 or frac_humo_gris_denso > 0.22) and (rango_pluma > 0.24 or turbulencia_local > 0.028 or frac_velo_calido > 0.10):
        s_humo += (frac_velo * 0.75) + (rango_pluma * 0.85) + (frac_velo_calido * 0.65) + (frac_humo_gris_denso * 0.45)

    # La neblina cubre de forma homogénea (rango_pluma bajo, turbulencia baja, tono frío B >= R)
    s_neblina = 0.04
    if frac_velo > 0.28 and frac_llama < 0.003:
        homogeneidad = max(0.0, 1.0 - (rango_pluma * 2.2))
        ratio_frio = frac_velo_frio / (frac_velo + 1e-5)
        if homogeneidad > 0.35 and ratio_frio > 0.48 and turbulencia_local < 0.032:
            s_neblina += (frac_velo * 0.95) + (homogeneidad * 0.55)

    s_lluvia = 0.04 + (0.75 if (oscuro_tormenta > 0.46 and frac_llama < 0.003) else 0.0)
    s_trafico = 0.04 + (asfalto_inf * 0.55 if (frac_velo > 0.10 and frac_azul < 0.25) else 0.0)
    s_agua = 0.03
    s_limpio = 0.10 + (frac_azul * 1.15) + (0.55 if (frac_velo < 0.18 and frac_llama < 0.003 and oscuro_tormenta < 0.35) else 0.0)

    raw = {
        "limpio": s_limpio,
        "humo": s_humo,
        "neblina": s_neblina,
        "agua_riego": s_agua,
        "lluvia": s_lluvia,
        "trafico": s_trafico
    }
    tot = sum(raw.values())
    return {k: v / tot for k, v in raw.items()}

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

    probs_fisica = inferencia_fisica_pura_imagen(imagen_rgb)
    probs_clip = inferencia_clip_remota(imagen_rgb)

    if probs_clip is not None:
        motor_usado = "CLIP ViT-B/32 + Espectro DCP"
        # 82% red neuronal CLIP pura sobre la imagen + 18% física óptica (sin distorsión de sliders)
        clases = {k: 0.82 * probs_clip[k] + 0.18 * probs_fisica[k] for k in probs_fisica}
    else:
        motor_usado = "Visión Física DCP Multi-Canal"
        clases = probs_fisica

    # Solo sumar lluvia si el usuario reportó precipitación activa real (> 0.5 mm/h)
    if precip > 0.5:
        clases["lluvia"] += 0.25

    total_p = sum(clases.values())
    for k in clases:
        clases[k] /= total_p

    dominante = max(clases, key=clases.get)
    confianza = clases[dominante] * 100.0

    factor_optico = 1.0
    humo_aditivo = 0.0
    carga_vehicular = clases["trafico"] * 2.5

    if dominante == "humo" and clases["humo"] >= 0.30:
        fenomeno_str = f"🔥 Humo / Incendio Detectado ({motor_usado}: {confianza:.1f}%)"
        factor_optico = 1.85 + (clases["humo"] * 1.6)
        humo_aditivo = 52.0 + (clases["humo"] * 90.0) + (densidad_optica * 20.0)
    elif dominante == "agua_riego":
        fenomeno_str = f"💦 Riego / Aspersión de Agua Detectada ({motor_usado}: {confianza:.1f}%)"
        factor_optico = 0.92
    elif dominante == "neblina":
        fenomeno_str = f"🌫️ Neblina Húmeda Natural ({motor_usado}: {confianza:.1f}%)"
        factor_optico = 1.02
    elif dominante == "lluvia":
        fenomeno_str = f"🌧️ Nubosidad / Lluvia Inminente ({motor_usado}: {confianza:.1f}%)"
        factor_optico = 0.80
    elif dominante == "trafico":
        fenomeno_str = f"🚗💨 Tráfico Denso / Humo Vehicular ({motor_usado}: {confianza:.1f}%)"
        factor_optico = 1.30
        humo_aditivo = 22.0 + (clases["trafico"] * 40.0)
    else:
        fenomeno_str = f"☀️ Atmósfera Limpia / Sin Humo ({motor_usado}: {confianza:.1f}%)"
        factor_optico = 1.0

    no2_est = (8.0 + carga_vehicular * 32.0 + clases["humo"] * 28.0) / (vel_viento + 0.65)
    co_est = (0.28 + carga_vehicular * 1.25 + clases["humo"] * 1.65) / (vel_viento + 0.65)

    detalle = (
        f"IA Visual → Limpio: {clases['limpio']*100:.0f}% | Humo: {clases['humo']*100:.0f}% | "
        f"Neblina: {clases['neblina']*100:.0f}% | Riego/Agua: {clases['agua_riego']*100:.0f}% | "
        f"Lluvia: {clases['lluvia']*100:.0f}% | Tráfico: {clases['trafico']*100:.0f}%"
    )

    mapa_b64 = generar_mapa_calor_b64(dark_full, corte)
    return mapa_b64, fenomeno_str, factor_optico, humo_aditivo, no2_est, co_est, detalle, clases, confianza

# ==============================================================================
# 3. MOTOR DE INFERENCIA METEOROLÓGICA + NOWCASTING (ABANCAY)
# ==============================================================================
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

# ==============================================================================
# 4. API REST + INTERFAZ WEB COMPLETA (CLIMA EN VIVO + VISIÓN AUTÓNOMA)
# ==============================================================================
app = FastAPI(title="AIREAI Cerebro Real API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health():
    return {"status": "ok", "clip_activo": bool(HF_TOKEN)}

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
    try:
        img_rgb = None
        if imagen is not None:
            contenido = await imagen.read()
            if contenido and len(contenido) > 0:
                pil = Image.open(io.BytesIO(contenido))
                pil = ImageOps.exif_transpose(pil).convert("RGB")
                pil.thumbnail((640, 640), Image.Resampling.LANCZOS)
                img_rgb = np.array(pil)

        res = calcular_core(
            ubicacion, hemisferio, norma, modo, img_rgb,
            temp, humedad, precip, viento, dir_viento,
            hora, mes, amplitud_24h, horas_secas, pm25_reciente, pm25_3h_antes
        )
        return JSONResponse(content=res)
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": f"Error interno del servidor: {str(e)}"})

@app.get("/", response_class=HTMLResponse)
def web_gradio_style():
    token_badge = "● CLIP ViT-B/32 + Física DCP + LightGBM" if HF_TOKEN else "● Visión Física DCP + LightGBM (Agrega HF_TOKEN para CLIP)"
    badge_bg = "#dcfce7" if HF_TOKEN else "#e0f2fe"
    badge_fg = "#166534" if HF_TOKEN else "#0369a1"

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AIREAI Global — Monitor Ambiental Inteligente</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #f1f5f9; color: #0f172a; margin: 0; padding: 16px; }}
  .wrap {{ max-width: 1180px; margin: auto; }}
  .header {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 14px; }}
  .badge-live {{ background: {badge_bg}; color: {badge_fg}; padding: 6px 12px; border-radius: 20px; font-weight: 700; font-size: 12px; }}
  .grid {{ display: grid; grid-template-columns: 1.05fr 0.95fr; gap: 18px; }}
  @media(max-width:880px){{ .grid {{ grid-template-columns: 1fr; }} }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 16px; margin-bottom: 14px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }}
  label {{ display: block; font-size: 12px; font-weight: 700; color: #475569; margin: 8px 0 4px; }}
  input, select {{ width: 100%; padding: 9px; border: 1px solid #cbd5e1; border-radius: 8px; box-sizing: border-box; font-size: 14px; }}
  .row2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
  .row3 {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; margin-top: 8px; }}
  .btn {{ width: 100%; border: none; padding: 11px 8px; font-weight: 800; border-radius: 10px; cursor: pointer; font-size: 12px; }}
  .btn-orange {{ background: #f97316; color: #fff; font-size: 15px; padding: 13px; }}
  .btn-blue {{ background: #0284c7; color: #fff; }}
  .btn-green {{ background: #16a34a; color: #fff; }}
  .btn-red {{ background: #dc2626; color: #fff; }}
  .btn-sat {{ background: #0f172a; color: #38bdf8; border: 1px solid #38bdf8; margin-top: 6px; }}
  .cam-box {{ background: #0f172a; border-radius: 12px; overflow: hidden; position: relative; min-height: 220px; display: flex; align-items: center; justify-content: center; margin-top: 8px; }}
  video, #preview {{ width: 100%; max-height: 280px; object-fit: cover; display: none; }}
  .cam-placeholder {{ color: #94a3b8; font-size: 13px; text-align: center; padding: 20px; }}
  .res-dark {{ border-radius: 14px; padding: 20px; background: #0f172a; color: #f8fafc; border-left: 8px solid #16a34a; }}
  .bar-row {{ margin-top: 7px; }}
  .bar-lbl {{ display: flex; justify-content: space-between; font-size: 12px; color: #cbd5e1; margin-bottom: 2px; }}
  .bar-bg {{ background: #1e293b; height: 8px; border-radius: 6px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 6px; transition: width 0.3s; }}
  details summary {{ cursor: pointer; font-size: 12px; font-weight: 700; color: #0284c7; margin-top: 8px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <h2 style="margin:0;">🌍 AIREAI Global — Monitor Ambiental Inteligente</h2>
    <span class="badge-live">{token_badge}</span>
  </div>

  <div class="grid">
    <div>
      <div class="card">
        <div style="font-weight:800;font-size:14px;color:#0f172a;margin-bottom:4px;">📷 Visión Artificial en Tiempo Real o Fotografía</div>
        <div style="font-size:11px;color:#64748b;margin-bottom:6px;">La IA evalúa la foto directamente sin que tengas que ajustar números manualmente.</div>
        <div class="cam-box">
          <div id="cam-placeholder" class="cam-placeholder">Activa la cámara en vivo o sube una foto de incendio, neblina, tráfico o cielo</div>
          <video id="video" autoplay playsinline></video>
          <img id="preview" alt="Captura">
          <canvas id="canvas" style="display:none;"></canvas>
        </div>

        <div class="row3">
          <button type="button" class="btn btn-blue" onclick="iniciarCamara()">🎥 Cámara</button>
          <button type="button" class="btn btn-green" onclick="capturarFoto()">📸 Tomar Foto</button>
          <button type="button" id="btn-live" class="btn btn-red" onclick="toggleTiempoReal()">🔴 En Vivo: OFF</button>
        </div>

        <label>Subir foto desde galería o archivo:</label>
        <input type="file" id="imagen" accept="image/*" onchange="cargarArchivo(event)">
      </div>

      <div class="card">
        <div class="row2">
          <div><label>Ciudad / Estación</label><input id="ubicacion" value="Abancay, Apurímac"></div>
          <div><label>Norma Internacional</label><select id="norma"><option value="OMS">OMS (15 µg/m³)</option><option value="UE">Unión Europea (25 µg/m³)</option><option value="EPA">EPA EE.UU. (35 µg/m³)</option><option value="MINAM">MINAM Perú (50 µg/m³)</option></select></div>
        </div>
        <button type="button" class="btn btn-sat" id="btn-clima" onclick="sincronizarClimaReal()">🛰️ Sincronizar Clima Real Automático (GPS / Abancay)</button>
        <div id="clima-info" style="font-size:11px;color:#16a34a;margin-top:5px;font-weight:600;"></div>

        <details>
          <summary>⚙️ Parámetros Meteorológicos y Modelo (Automáticos / Editables)</summary>
          <div class="row2">
            <div><label>Modo del Modelo</label><select id="modo"><option value="virtual">Sensor Virtual + Visión</option><option value="hibrido">Híbrido Nowcasting</option></select></div>
            <div><label>Temperatura (°C)</label><input type="number" id="temp" value="18.0" step="0.1"></div>
          </div>
          <div class="row3">
            <div><label>Humedad (%)</label><input type="number" id="humedad" value="55"></div>
            <div><label>Lluvia (mm/h)</label><input type="number" id="precip" value="0.0" step="0.1"></div>
            <div><label>Viento (m/s)</label><input type="number" id="viento" value="1.2" step="0.1"></div>
          </div>
        </details>
        <br>
        <button type="button" class="btn btn-orange" onclick="analizar()">⚡ Ejecutar Diagnóstico Integral</button>
      </div>
    </div>

    <div>
      <div id="salida" class="res-dark">
        <div style="font-size:15px;color:#94a3b8;">Sube una foto o activa la cámara en vivo para diagnosticar calidad del aire, PM2.5, NO₂, CO y fenómenos visuales.</div>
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

async function sincronizarClimaReal(lat = -13.6339, lon = -72.8814, nombre = "Abancay, Apurímac") {{
  const info = document.getElementById("clima-info");
  info.innerText = "🛰️ Obteniendo telemetría meteorológica en vivo...";
  try {{
    const url = `https://api.open-meteo.com/v1/forecast?latitude=${{lat}}&longitude=${{lon}}&current=temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m&wind_speed_unit=ms`;
    const r = await fetch(url);
    const d = await r.json();
    if(d.current){{
      document.getElementById("temp").value = d.current.temperature_2m;
      document.getElementBy
