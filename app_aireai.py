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
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()

SIGLIP_URL = "https://router.huggingface.co/hf-inference/models/google/siglip-so400m-patch14-384"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

ETIQUETAS_VISION = {
    "a wildfire, forest fire, industrial smokestack, dense smog or thick smoke plume": "humo",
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
# 2. MOTORES DE VISIÓN ARTIFICIAL MULTIMODAL (AUTODETECCIÓN DE MODELOS ACTIVOS)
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

def obtener_modelos_groq_activos():
    """Filtra UNICAMENTE modelos multimodales (que aceptan imagenes) en Groq."""
    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/models",
        headers={
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "User-Agent": "AIREAI-Monitor/2.0"
        },
        method="GET"
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    ids = [m["id"] for m in data.get("data", []) if "id" in m]
    multimodales = [
        m for m in ids
        if any(k in m.lower() for k in ["vision", "llama-4", "scout", "maverick", "vl", "pixtral", "gemma-3"])
        and "guard" not in m.lower()
    ]
    return multimodales

def inferencia_gemini_vision(pil_img, prompt):
    """Consulta el catalogo vivo de Gemini y usa el modelo multimodal vigente."""
    if not GEMINI_API_KEY:
        raise RuntimeError("Falta GEMINI_API_KEY")

    list_url = f"https://generativelanguage.googleapis.com/v1beta/models?key={GEMINI_API_KEY}"
    req_list = urllib.request.Request(list_url, method="GET")
    with urllib.request.urlopen(req_list, timeout=10) as resp:
        modelos_data = json.loads(resp.read().decode("utf-8"))

    candidatos = []
    for m in modelos_data.get("models", []):
        nombre = m.get("name", "")
        metodos = m.get("supportedGenerationMethods", [])
        if "generateContent" in metodos and "gemini" in nombre.lower():
            if not any(x in nombre.lower() for x in ["embedding", "aqa", "imagen", "image", "veo", "tts", "robotics", "computer-use"]):
                candidatos.append(nombre)

    candidatos.sort(key=lambda n: (0 if "flash" in n else 1, n))
    if not candidatos:
        raise RuntimeError("Sin modelos Gemini activos en la clave")

    img_b64 = imagen_a_b64(pil_img, 512)
    body = json.dumps({
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}}
            ]
        }],
        "generationConfig": {"temperature": 0.1, "maxOutputTokens": 260}
    }).encode("utf-8")

    ultimo_err = "Sin respuesta de Gemini"
    for modelo_full in candidatos[:5]:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/{modelo_full}:generateContent?key={GEMINI_API_KEY}"
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            txt = data["candidates"][0]["content"]["parts"][0]["text"].strip()
            ini, fin = txt.find("{"), txt.rfind("}") + 1
            if ini == -1 or fin <= ini:
                raise RuntimeError(f"JSON invalido: {txt[:60]}")
            parsed = json.loads(txt[ini:fin])
            clases = {
                "humo": float(parsed.get("humo", 0.0)),
                "trafico": float(parsed.get("trafico", 0.0)),
                "neblina": float(parsed.get("neblina", 0.0)),
                "agua_riego": float(parsed.get("agua_riego", 0.0)),
                "lluvia": float(parsed.get("lluvia", 0.0)),
                "limpio": float(parsed.get("limpio", 0.0)),
            }
            tag = modelo_full.replace("models/", "")
            obs = f"[{tag}] " + str(parsed.get("observacion", ""))
            return clases, obs
        except urllib.error.HTTPError as he:
            detalle = he.read().decode("utf-8", errors="ignore")
            ultimo_err = f"{modelo_full} -> HTTP {he.code}: {detalle[:70]}"
        except Exception as ex:
            ultimo_err = f"{modelo_full} -> {str(ex)[:70]}"

    raise RuntimeError(ultimo_err)

def inferencia_vlm_principal(pil_img):
    prompt = (
        "Eres un sensor optico experto en calidad del aire. Observa toda la imagen (incluyendo chimeneas industriales, "
        "smog urbano, incendios, autos, tubos de escape, cerros, cielo y suelo) y clasifica en estas 6 categorias:\n"
        "- humo: humo de incendio forestal, quema, smog industrial denso o chimeneas emitiendo humo.\n"
        "- trafico: humo o gases saliendo del tubo de escape de un auto, bus o camion, o congestion vehicular.\n"
        "- neblina: neblina natural humeda limpia sobre vegetacion o montanas sin fabricas ni fuego.\n"
        "- agua_riego: aspersor, manguera, fuente o vapor de agua limpia.\n"
        "- lluvia: nubes oscuras de tormenta o lluvia.\n"
        "- limpio: cielo azul despejado, paisaje limpio o interior sin humo ni smog.\n\n"
        "Devuelve SOLO un objeto JSON valido sin markdown, donde los valores sumen 1.0:\n"
        '{"humo":0.0,"trafico":0.0,"neblina":0.0,"agua_riego":0.0,"lluvia":0.0,"limpio":0.0,"observacion":"descripcion corta en espanol"}'
    )

    ultimo_error = "Sin API Key multimodal"

    # 1. Priorizar Gemini Multimodal (gratuito y activo)
    if GEMINI_API_KEY:
        try:
            return inferencia_gemini_vision(pil_img, prompt)
        except Exception as e:
            ultimo_error = str(e)

    # 2. Intentar Groq Multimodal si tiene modelos vision activos
    if GROQ_API_KEY:
        img_b64 = imagen_a_b64(pil_img, 512)
        try:
            modelos_disponibles = obtener_modelos_groq_activos()
        except Exception as e:
            modelos_disponibles = []
            ultimo_error = f"Error catalogo Groq: {str(e)[:60]}"

        for modelo_id in modelos_disponibles:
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
                parsed = json.loads(txt[ini:fin])
                clases = {
                    "humo": float(parsed.get("humo", 0.0)),
                    "trafico": float(parsed.get("trafico", 0.0)),
                    "neblina": float(parsed.get("neblina", 0.0)),
                    "agua_riego": float(parsed.get("agua_riego", 0.0)),
                    "lluvia": float(parsed.get("lluvia", 0.0)),
                    "limpio": float(parsed.get("limpio", 0.0)),
                }
                obs = f"[{modelo_id.split('/')[-1]}] " + str(parsed.get("observacion", ""))
                return clases, obs
            except urllib.error.HTTPError as he:
                detalle_err = he.read().decode("utf-8", errors="ignore")
                ultimo_error = f"{modelo_id} -> HTTP {he.code}: {detalle_err[:70]}"
            except Exception as ex:
                ultimo_error = f"{modelo_id} -> {str(ex)[:70]}"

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
    """Analizador espectral DCP de respaldo."""
    h, w, _ = imagen_rgb.shape
    corte = int(h * 0.62)
    sup = imagen_rgb[:corte, :, :].astype(np.float32) / 255.0
    full = imagen_rgb.astype(np.float32) / 255.0
    R, G, B = sup[:, :, 0], sup[:, :, 1], sup[:, :, 2]
    dark = np.min(sup, axis=2)
    bright = np.max(sup, axis=2)
    sat = np.where(bright > 1e-4, (bright - dark) / bright, 0.0)

    rango_pluma = float(np.percentile(dark, 90) - np.percentile(dark, 20))
    velo_gris = (dark > 0.25) & (bright < 0.78) & (sat < 0.18)
    frac_velo = float(np.mean(velo_gris))
    frac_velo_calido = float(np.mean(velo_gris & (R >= B - 0.005)))
    frac_velo_frio = float(np.mean(velo_gris & (B > R + 0.015)))
    frac_llama = float(np.mean((full[:, :, 0] > 0.78) & (full[:, :, 1] > 0.32) & (full[:, :, 2] < 0.32)))
    frac_azul = float(np.mean((B > R + 0.06) & (B > 0.32)))

    clases = {"limpio": 0.15, "humo": 0.10, "neblina": 0.10, "agua_riego": 0.05, "lluvia": 0.10, "trafico": 0.10}
    if frac_llama > 0.004 or (frac_velo > 0.28 and (rango_pluma > 0.22 or frac_velo_calido > 0.22)):
        clases["humo"] = 0.74
        clases["trafico"] = 0.12
        clases["limpio"] = 0.04
    elif frac_velo > 0.32 and frac_velo_frio > frac_velo * 0.55:
        clases["neblina"] = 0.70
        clases["limpio"] = 0.12
    elif frac_azul > 0.22:
        clases["limpio"] = 0.85
    else:
        clases["limpio"] = 0.65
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
    err_vlm = ""

    try:
        clases, observacion_ia = inferencia_vlm_principal(pil_img)
        motor_usado = "Visión Multimodal IA"
    except Exception as e:
        err_vlm = str(e)
        clases = None

    if clases is None:
        try:
            clases = inferencia_siglip_multizona(pil_img)
            motor_usado = "SigLIP-SO400M Multi-Zona"
        except Exception:
            clases = None

    if clases is None:
        motivo = err_vlm if err_vlm else "Sin API Key"
        motor_usado = f"Espectro DCP ({motivo})"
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
        fenomeno_str = f"🔥 Humo / Smog / Incendio Detectado ({motor_usado}: {confianza:.1f}%)"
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
# 4. API REST + INTERFAZ WEB COMPLETA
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
    return {
        "status": "ok",
        "gemini_vision_activo": bool(GEMINI_API_KEY),
        "groq_vision_activo": bool(GROQ_API_KEY),
        "siglip_hf_activo": bool(HF_TOKEN)
    }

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

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AIREAI Global — Monitor Ambiental Inteligente</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; background: #f1f5f9; color: #0f172a; margin: 0; padding: 16px; }
  .wrap { max-width: 1180px; margin: auto; }
  .header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 14px; }
  .badge-live { background: __BADGE_BG__; color: __BADGE_FG__; padding: 6px 12px; border-radius: 20px; font-weight: 700; font-size: 12px; }
  .grid { display: grid; grid-template-columns: 1.05fr 0.95fr; gap: 18px; }
  @media(max-width:880px){ .grid { grid-template-columns: 1fr; } }
  .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 16px; margin-bottom: 14px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }
  label { display: block; font-size: 12px; font-weight: 700; color: #475569; margin: 8px 0 4px; }
  input, select { width: 100%; padding: 9px; border: 1px solid #cbd5e1; border-radius: 8px; box-sizing: border-box; font-size: 14px; }
  .row2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .row3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; margin-top: 8px; }
  .btn { width: 100%; border: none; padding: 11px 8px; font-weight: 800; border-radius: 10px; cursor: pointer; font-size: 12px; }
  .btn-orange { background: #f97316; color: #fff; font-size: 15px; padding: 13px; }
  .btn-blue { background: #0284c7; color: #fff; }
  .btn-green { background: #16a34a; color: #fff; }
  .btn-red { background: #dc2626; color: #fff; }
  .btn-sat { background: #0f172a; color: #38bdf8; border: 1px solid #38bdf8; margin-top: 6px; }
  .cam-box { background: #0f172a; border-radius: 12px; overflow: hidden; position: relative; min-height: 220px; display: flex; align-items: center; justify-content: center; margin-top: 8px; }
  video, #preview { width: 100%; max-height: 280px; object-fit: cover; display: none; }
  .cam-placeholder { color: #94a3b8; font-size: 13px; text-align: center; padding: 20px; }
  .res-dark { border-radius: 14px; padding: 20px; background: #0f172a; color: #f8fafc; border-left: 8px solid #16a34a; }
  .bar-row { margin-top: 7px; }
  .bar-lbl { display: flex; justify-content: space-between; font-size: 12px; color: #cbd5e1; margin-bottom: 2px; }
  .bar-bg { background: #1e293b; height: 8px; border-radius: 6px; overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 6px; transition: width 0.3s; }
  details summary { cursor: pointer; font-size: 12px; font-weight: 700; color: #0284c7; margin-top: 8px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <h2 style="margin:0;">🌍 AIREAI Global — Monitor Ambiental Inteligente</h2>
    <span class="badge-live">__TOKEN_BADGE__</span>
  </div>

  <div class="grid">
    <div>
      <div class="card">
        <div style="font-weight:800;font-size:14px;color:#0f172a;margin-bottom:4px;">📷 Visión Multimodal en Tiempo Real o Fotografía</div>
        <div class="cam-box">
          <div id="cam-placeholder" class="cam-placeholder">Activa la cámara en vivo o sube una foto de incendio, smog, humo de carro, neblina o cielo</div>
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
        <button type="button" class="btn btn-sat" id="btn-clima" onclick="sincronizarClimaReal()">🛰️ Sincronizar Clima Real Automático (Abancay)</button>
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

async function sincronizarClimaReal(lat = -13.6339, lon = -72.8814, nombre = "Abancay, Apurímac") {
  const info = document.getElementById("clima-info");
  info.innerText = "🛰️ Obteniendo telemetría meteorológica en vivo...";
  try {
    const url = `https://api.open-meteo.com/v1/forecast?latitude=${lat}&longitude=${lon}&current=temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m&wind_speed_unit=ms`;
    const r = await fetch(url);
    const d = await r.json();
    if(d.current){
      document.getElementById("temp").value = d.current.temperature_2m;
      document.getElementById("humedad").value = d.current.relative_humidity_2m;
      document.getElementById("precip").value = d.current.precipitation;
      document.getElementById("viento").value = d.current.wind_speed_10m;
      document.getElementById("ubicacion").value = nombre;
      info.innerText = `✅ Clima real (${nombre}): ${d.current.temperature_2m}°C | Hum: ${d.current.relative_humidity_2m}% | Viento: ${d.current.wind_speed_10m} m/s`;
    }
  } catch(e) {
    info.innerText = "⚠️ Usando valores base locales.";
  }
}

window.addEventListener("load", () => {
  sincronizarClimaReal();
});

function comprimirImagen(fileOrBlob, maxDim = 640) {
  return new Promise((resolve) => {
    const img = new Image();
    const url = URL.createObjectURL(fileOrBlob);
    img.onload = () => {
      URL.revokeObjectURL(url);
      let w = img.width, h = img.height;
      if (w > maxDim || h > maxDim) {
        if (w > h) { h = Math.round(h * maxDim / w); w = maxDim; }
        else { w = Math.round(w * maxDim / h); h = maxDim; }
      }
      const c = document.createElement("canvas");
      c.width = w; c.height = h;
      c.getContext("2d").drawImage(img, 0, 0, w, h);
      c.toBlob((b) => resolve(b || fileOrBlob), "image/jpeg", 0.85);
    };
    img.onerror = () => resolve(fileOrBlob);
    img.src = url;
  });
}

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
    alert("No se pudo abrir la cámara en vivo (" + e.message + "). Usa 'Subir foto'.");
  }
}

function capturarBlobDeVideo(){
  return new Promise((resolve) => {
    const v = document.getElementById("video");
    if(!stream || v.videoWidth === 0) return resolve(null);
    let w = v.videoWidth, h = v.videoHeight;
    if (w > 640) { h = Math.round(h * 640 / w); w = 640; }
    const c = document.createElement("canvas");
    c.width = w; c.height = h;
    c.getContext("2d").drawImage(v, 0, 0, w, h);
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

async function cargarArchivo(e){
  const f = e.target.files[0];
  if(!f) return;
  const comprimida = await comprimirImagen(f, 640);
  blobActual = comprimida;
  const prev = document.getElementById("preview");
  prev.src = URL.createObjectURL(comprimida);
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
    const ahora = new Date();
    const fd = new FormData();
    fd.append("ubicacion", document.getElementById("ubicacion").value);
    fd.append("norma", document.getElementById("norma").value);
    fd.append("modo", document.getElementById("modo").value);
    fd.append("temp", document.getElementById("temp").value);
    fd.append("humedad", document.getElementById("humedad").value);
    fd.append("precip", document.getElementById("precip").value);
    fd.append("viento", document.getElementById("viento").value);
    fd.append("hora", ahora.getHours());
    fd.append("mes", ahora.getMonth() + 1);
    if(blobActual) fd.append("imagen", blobActual, "captura.jpg");

    if(!silencioso){
      document.getElementById("salida").innerHTML = "<div style='color:#38bdf8;font-weight:700;'>⏳ Analizando imagen con IA Multimodal...</div>";
    }

    const r = await fetch("/analizar_tiempo_real", {method:"POST", body:fd});
    const texto = await r.text();
    if(!texto) throw new Error("El servidor se está reiniciando. Intenta en 5 segundos.");
    let d;
    try { d = JSON.parse(texto); } catch(_) { throw new Error("Respuesta no válida: " + texto.slice(0, 120)); }
    if(!r.ok || d.error) throw new Error(d.error || ("HTTP " + r.status));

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
      ${barra("🔥 Humo / Smog / Incendio", p.humo || 0, "#ef4444")}
      ${barra("🚗💨 Humo Vehicular / Tráfico", p.trafico || 0, "#f97316")}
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
    if(!silencioso) document.getElementById("salida").innerHTML = "<div style='color:#f87171;font-weight:700;'>⚠️ " + err.message + "</div>";
  } finally {
    ocupado = false;
  }
}
</script>
</body></html>"""

@app.get("/", response_class=HTMLResponse)
def web_gradio_style():
    if GEMINI_API_KEY:
        token_badge = "● Gemini Vision Multimodal + LightGBM"
        badge_bg, badge_fg = "#dcfce7", "#166534"
    elif GROQ_API_KEY:
        token_badge = "● Groq Vision Multimodal + LightGBM"
        badge_bg, badge_fg = "#dcfce7", "#166534"
    elif HF_TOKEN:
        token_badge = "● SigLIP-SO400M Multi-Zona + LightGBM"
        badge_bg, badge_fg = "#dcfce7", "#166534"
    else:
        token_badge = "● Espectro DCP + LightGBM"
        badge_bg, badge_fg = "#fef3c7", "#92400e"

    return (
        HTML_TEMPLATE
        .replace("__TOKEN_BADGE__", token_badge)
        .replace("__BADGE_BG__", badge_bg)
        .replace("__BADGE_FG__", badge_fg)
    )

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 10000))
    uvicorn.run(app, host="0.0.0.0", port=port)
