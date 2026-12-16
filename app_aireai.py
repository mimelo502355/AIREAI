import os
import io
import json
import base64
import traceback
import urllib.request
import urllib.error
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
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()

SIGLIP_URL = "https://router.huggingface.co/hf-inference/models/google/siglip-so400m-patch14-384"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

# Modelos multimodales activos en Groq (en orden de prioridad)
GROQ_VISION_MODELS = [
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "meta-llama/llama-4-maverick-17b-128e-instruct"
]

ETIQUETAS_VISION = {
    "a wildfire, forest fire, burning grass or thick smoke plume rising from fire": "humo",
    "exhaust smoke or fumes coming out of a car, bus or truck tailpipe on a road": "trafico",
    "natural white morning fog, damp mist or low clouds covering green mountains with zero fire": "neblina",
    "water sprinkler, hose or fountain spraying clean water mist on plants": "agua_riego",
    "dark heavy rain clouds and stormy rainy weather": "lluvia",
    "a clear sunny outdoor scene with blue sky or a clean indoor room with fresh air": "limpio",
}
LISTA_LABELS = list(ETIQUETAS_VISION.keys())

ESTANDARES_GLOBALES = {
    "OMS": {"nombre": "OMS (Guía Global 2021 - 15 µg/m³)", "pm25": 15.0, "no2": 25.0, "co": 4.0},
    "EPA": {"nombre": "EPA EE. UU. (NAAQS - 35 µg/m³)", "pm25": 35.0, "no2": 100.0, "co": 10.0},
    "UE": {"nombre": "Unión Europea (EEA - 25 µg/m³)", "pm25": 25.0, "no2": 50.0, "co": 10.0},
    "MINAM": {"nombre": "Estándar Nacional / MINAM (50 µg/m³)", "pm25": 50.0, "no2": 200.0, "co": 10.0},
}

# ==============================================================================
# 2. MOTORES DE VISIÓN ARTIFICIAL DE ALTA PRECISIÓN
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

def imagen_a_b64(pil_img, max_size=512):
    copia = pil_img.copy()
    copia.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    copia.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def inferencia_vlm_groq(pil_img):
    """
    Motor 1: Llama-4 Scout Vision Multimodal en Groq.
    Diferencia con precisión humo de incendio, humo de tubo de escape de auto,
    neblina húmeda, riego de agua, lluvia y aire limpio.
    """
    if not GROQ_API_KEY:
        raise RuntimeError("Falta GROQ_API_KEY")

    img_b64 = imagen_a_b64(pil_img, 512)
    prompt = (
        "Eres un sensor óptico experto en calidad del aire. Observa toda la imagen (incluyendo autos, tubos de escape, cerros, cielo y suelo) "
        "y clasifica la escena en estas 6 categorias exactas:\n"
        "- humo: humo de incendio forestal, quema de basura/pastizales, fogata o humo industrial.\n"
        "- trafico: humo o gases saliendo del tubo de escape de un auto, bus o camion, o congestion vehicular.\n"
        "- neblina: neblina natural humeda, bruma de cerro o nubes bajas limpias sin fuego ni escape.\n"
        "- agua_riego: aspersor, manguera, fuente o vapor de agua limpia.\n"
        "- lluvia: nubes oscuras de tormenta o lluvia.\n"
        "- limpio: cielo despejado, paisaje limpio o interior sin humo ni emisiones.\n\n"
        "Devuelve SOLO un objeto JSON valido sin markdown, donde los valores sumen 1.0:\n"
        '{"humo":0.0,"trafico":0.0,"neblina":0.0,"agua_riego":0.0,"lluvia":0.0,"limpio":0.0,"observacion":"descripcion corta en espanol"}'
    )

    ultimo_error = ""
    for modelo_id in GROQ_VISION_MODELS:
        try:
            body = json.dumps({
                "model": modelo_id,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}}
                    ]
                }],
                "temperature": 0.1,
                "max_tokens": 220
            }).encode("utf-8")

            req = urllib.request.Request(
                GROQ_URL,
                data=body,
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json",
                    "User-Agent": "AIREAI-Monitor/2.0"
                },
                method="POST"
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            txt = data["choices"][0]["message"]["content"].strip()
            ini, fin = txt.find("{"), txt.rfind("}") + 1
            if ini == -1 or fin <= ini:
                raise RuntimeError(f"JSON no encontrado en respuesta: {txt[:80]}")
            parsed = json.loads(txt[ini:fin])

            clases = {
                "humo": float(parsed.get("humo", 0.0)),
                "trafico": float(parsed.get("trafico", 0.0)),
                "neblina": float(parsed.get("neblina", 0.0)),
                "agua_riego": float(parsed.get("agua_riego", 0.0)),
                "lluvia": float(parsed.get("lluvia", 0.0)),
                "limpio": float(parsed.get("limpio", 0.0)),
            }
            obs = str(parsed.get("observacion", ""))
            return clases, obs
        except urllib.error.HTTPError as he:
            detalle_err = he.read().decode("utf-8", errors="ignore")
            ultimo_error = f"HTTP {he.code}: {detalle_err[:90]}"
        except Exception as ex:
            ultimo_error = str(ex)[:90]

    raise RuntimeError(ultimo_error)

def llamar_siglip_crop(pil_crop):
    img_b64 = imagen_a_b64(pil_crop, 384)
    payload = json.dumps({
        "inputs": img_b64,
        "parameters": {"candidate_labels": LISTA_LABELS}
    }).encode("utf-8")
    req = urllib.request.Request(
        SIGLIP_URL,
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
        raise RuntimeError(res["error"])
    scores = {k: 0.0 for k in ["limpio", "humo", "neblina", "agua_riego", "lluvia", "trafico"]}
    for item in res:
        lbl = item.get("label", "")
        if lbl in ETIQUETAS_VISION:
            scores[ETIQUETAS_VISION[lbl]] += float(item.get("score", 0.0))
    return scores

def inferencia_siglip_multizona(pil_img):
    if not HF_TOKEN:
        raise RuntimeError("Falta HF_TOKEN")
    w, h = pil_img.size
    global_sc = llamar_siglip_crop(pil_img)
    crop_inf = pil_img.crop((0, int(h * 0.30), w, h))
    inf_sc = llamar_siglip_crop(crop_inf)

    combinado = {}
    for k in global_sc:
        if k in ("trafico", "humo", "agua_riego"):
            combinado[k] = max(global_sc[k], 0.50 * global_sc[k] + 0.50 * inf_sc[k])
        else:
            combinado[k] = 0.75 * global_sc[k] + 0.25 * inf_sc[k]
    return combinado

def inferencia_fisica_emergencia(imagen_rgb):
    h, w, _ = imagen_rgb.shape
    corte = int(h * 0.62)
    sup = imagen_rgb[:corte, :, :].astype(np.float32) / 255.0
    full = imagen_rgb.astype(np.float32) / 255.0
    R, G, B = sup[:, :, 0], sup[:, :, 1], sup[:, :, 2]
    dark = np.min(sup, axis=2)
    bright = np.max(sup, axis=2)
    sat = np.where(bright > 1e-4, (bright - dark) / bright, 0.0)

    rango_pluma = float(np.percentile(dark, 90) - np.percentile(dark, 20))
    velo = (dark > 0.36) & (sat < 0.26)
    frac_velo = float(np.mean(velo))
    frac_velo_frio = float(np.mean(velo & (B >= R - 0.008)))
    frac_llama = float(np.mean((full[:, :, 0] > 0.78) & (full[:, :, 1] > 0.32) & (full[:, :, 2] < 0.32)))
    frac_azul = float(np.mean((B > R + 0.06) & (B > 0.32)))

    clases = {"limpio": 0.45, "humo": 0.08, "neblina": 0.12, "agua_riego": 0.05, "lluvia": 0.10, "trafico": 0.20}
    if frac_llama > 0.004 or (frac_velo > 0.20 and rango_pluma > 0.26):
        clases["humo"] = 0.72
        clases["limpio"] = 0.10
    elif frac_velo > 0.30 and frac_velo_frio > frac_velo * 0.55 and rango_pluma <= 0.26:
        clases["neblina"] = 0.72
        clases["limpio"] = 0.12
    elif frac_azul > 0.25:
        clases["limpio"] = 0.85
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
    densidad_optica = float(np.percentile(dark_full, 80) / 255.0)
    pil_img = Image.fromarray(imagen_rgb)

    observacion_ia = ""
    clases = None
    motor_usado = ""
    err_groq = ""

    # 1. Groq Llama-4 Scout Vision Multimodal
    try:
        clases, observacion_ia = inferencia_vlm_groq(pil_img)
        motor_usado = "Llama-4 Vision Multimodal"
    except Exception as e:
        err_groq = str(e)
        clases = None

    # 2. SigLIP-SO400M Multi-Zona (Hugging Face)
    if clases is None:
        try:
            clases = inferencia_siglip_multizona(pil_img)
            motor_usado = "SigLIP-SO400M Multi-Zona"
        except Exception:
            clases = None

    # 3. Respaldo físico mostrando motivo real si Groq falló
    if clases is None:
        motivo = err_groq if err_groq else "Sin API Key"
        motor_usado = f"Respaldo DCP ({motivo})"
        clases = inferencia_fisica_emergencia(imagen_rgb)

    total_p = sum(clases.values()) or 1.0
    for k in clases:
        clases[k] = max(0.0, clases[k] / total_p)

    dominante = max(clases, key=clases.get)
    confianza = clases[dominante] * 100.0

    factor_optico = 1.0
    humo_aditivo = 0.0
    carga_vehicular = clases["trafico"] * 2.5

    if dominante == "humo" and clases["humo"] >= 0.30:
        fenomeno_str = f"🔥 Humo / Incendio Detectado ({motor_usado}: {confianza:.1f}%)"
        factor_optico = 1.85 + (clases["humo"] * 1.6)
        humo_aditivo = 55.0 + (clases["humo"] * 95.0) + (densidad_optica * 20.0)
    elif dominante == "trafico" and clases["trafico"] >= 0.28:
        fenomeno_str = f"🚗💨 Humo Vehicular / Escape Detectado ({motor_usado}: {confianza:.1f}%)"
        factor_optico = 1.45 + (clases["trafico"] * 0.8)
        humo_aditivo = 32.0 + (clases["trafico"] * 55.0)
    elif dominante == "agua_riego":
        fenomeno_str = f"💦 Riego / Aspersión de Agua Detectada ({motor_usado}: {confianza:.1f}%)"
        factor_optico = 0.92
    elif dominante == "neblina":
        fenomeno_str = f"🌫️ Neblina Húmeda Natural ({motor_usado}: {confianza:.1f}%)"
        factor_optico = 1.02
    elif dominante == "lluvia":
        fenomeno_str = f"🌧️ Nubosidad / Lluvia Inminente ({motor_usado}: {confianza:.1f}%)"
        factor_optico = 0.80
    else:
        fenomeno_str = f"☀️ Atmósfera Limpia / Sin Humo ({motor_usado}: {confianza:.1f}%)"
        factor_optico = 1.0

    if observacion_ia:
        fenomeno_str += f" — {observacion_ia}"

    no2_est = (8.0 + carga_vehicular * 38.0 + clases["humo"] * 28.0) / (vel_viento + 0.65)
    co_est = (0.28 + carga_vehicular * 1.50 + clases["humo"] * 1.65) / (vel_viento + 0.65)

    detalle = (
        f"IA Visual → Limpio: {clases['limpio']*100:.0f}% | Humo: {clases['humo']*100:.0f}% | "
        f"Humo Carro: {clases['trafico']*100:.0f}% | Neblina: {clases['neblina']*100:.0f}%"
    )

    mapa_b64 = generar_mapa_calor_b64(dark_full, corte)
    return mapa_b64, fenomeno_str, factor_optico, humo_aditivo, no2_est, co_est, detalle, clases, confianza
