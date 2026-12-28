import json
import os
import random
import socket
import sqlite3
import time
from contextlib import asynccontextmanager
from datetime import datetime
from urllib.parse import quote

import requests
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# --- RUTAS Y CONSTANTES ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_DB_FILE = os.path.join(BASE_DIR, "culturizat.db")
INDEX_FILE = os.path.join(BASE_DIR, "index.html")

MODELO_DEFECTO = "gemini-flash-lite-latest"
WIKI_HEADERS = {
    "User-Agent": "CulturizaTApp/2.7 (https://culturizat.local; contacto@culturizat.local)"
}


# --- CAPA DE BASE DE DATOS (TURSO HTTP / SQLITE LOCAL) ---
class Database:
    def __init__(self):
        turso_url = os.getenv("TURSO_DATABASE_URL", "").strip().strip('"').strip("'")
        turso_token = os.getenv("TURSO_AUTH_TOKEN", "").strip().strip('"').strip("'")

        if turso_url and turso_token:
            base_url = turso_url.rstrip("/")
            if base_url.startswith("libsql://"):
                base_url = "https://" + base_url[len("libsql://"):]
            self.http_url = f"{base_url}/v2/pipeline"
            self.auth_token = turso_token
            self.modo = "turso"
        else:
            self.http_url = None
            self.auth_token = None
            self.modo = "sqlite"

    @staticmethod
    def _encode_arg(val) -> dict:
        if val is None:
            return {"type": "null"}
        if isinstance(val, bool):
            return {"type": "integer", "value": "1" if val else "0"}
        if isinstance(val, int):
            return {"type": "integer", "value": str(val)}
        if isinstance(val, float):
            return {"type": "float", "value": val}
        return {"type": "text", "value": str(val)}

    @staticmethod
    def _decode_cell(cell: dict):
        t = cell.get("type")
        if t == "null":
            return None
        v = cell.get("value")
        if t == "integer":
            return int(v)
        if t == "float":
            return float(v)
        return v

    def execute(self, sql: str, params: list | tuple = ()) -> list[dict]:
        if self.modo == "turso":
            payload = {
                "requests": [
                    {
                        "type": "execute",
                        "stmt": {
                            "sql": sql,
                            "args": [self._encode_arg(p) for p in params],
                        },
                    },
                    {"type": "close"},
                ]
            }
            resp = requests.post(
                self.http_url,
                headers={
                    "Authorization": f"Bearer {self.auth_token}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=12,
            )
            resp.raise_for_status()
            data = resp.json()
            first = data["results"][0]
            if first.get("type") == "error":
                raise RuntimeError(first.get("error", {}).get("message", "Error en Turso"))
            result = first["response"]["result"]
            cols = [c["name"] for c in result.get("cols", [])]
            return [
                {cols[i]: self._decode_cell(row[i]) for i in range(len(cols))}
                for row in result.get("rows", [])
            ]

        conn = sqlite3.connect(LOCAL_DB_FILE)
        conn.row_factory = sqlite3.Row
        try:
            cur = conn.execute(sql, params)
            rows = [dict(r) for r in cur.fetchall()] if cur.description else []
            conn.commit()
            return rows
        finally:
            conn.close()

    def init(self):
        self.execute(
            """
            CREATE TABLE IF NOT EXISTS biblioteca (
                id TEXT PRIMARY KEY,
                fecha TEXT NOT NULL,
                categoria TEXT NOT NULL,
                dificultad TEXT NOT NULL,
                pregunta TEXT NOT NULL,
                opciones_json TEXT NOT NULL,
                indice_correcto INTEGER NOT NULL,
                indice_usuario INTEGER NOT NULL,
                acertada INTEGER NOT NULL,
                explicacion TEXT NOT NULL,
                dato_curioso TEXT NOT NULL,
                termino_wikipedia TEXT NOT NULL,
                imagen_url TEXT,
                imagen_titulo TEXT
            )
            """
        )
        self.execute(
            """
            CREATE TABLE IF NOT EXISTS config (
                clave TEXT PRIMARY KEY,
                valor TEXT NOT NULL
            )
            """
        )
        self.execute(
            """
            CREATE TABLE IF NOT EXISTS records (
                id TEXT PRIMARY KEY,
                fecha TEXT NOT NULL,
                tipo_evento TEXT NOT NULL,
                detalles TEXT NOT NULL,
                valor INTEGER NOT NULL
            )
            """
        )


db = Database()


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init()
    yield


app = FastAPI(title="CulturizaT Boss Edition", lifespan=lifespan)


# --- MODELOS PYDANTIC ---
class PreguntaCultura(BaseModel):
    categoria: str = Field(description="Categoría concreta de la pregunta")
    pregunta: str = Field(description="Enunciado claro y directo de cultura general")
    opciones: list[str] = Field(
        description="Exactamente 4 opciones cortas y claras (máximo 1 a 5 palabras cada una, nunca párrafos)"
    )
    indice_correcto: int = Field(description="Índice de la opción correcta (0, 1, 2 o 3)")
    explicacion: str = Field(
        description="Explicación clara y memorable de 2 a 4 líneas para que el dato se quede grabado"
    )
    dato_curioso: str = Field(
        description="Un dato curioso muy breve y fácil de recordar relacionado con la respuesta"
    )
    termino_wikipedia: str = Field(
        description="Título exacto de un artículo de Wikipedia en español cuya imagen principal ilustre bien la respuesta"
    )


class SolicitudPregunta(BaseModel):
    categoria: str = "Todas (Mix)"
    dificultad: str = "Fácil"
    es_boss: bool = False
    boss_nombre: str = "Einstein Diabólico"


class EntradaBiblioteca(BaseModel):
    categoria: str
    dificultad: str
    pregunta: str
    opciones: list[str]
    indice_correcto: int
    indice_usuario: int
    acertada: bool
    explicacion: str
    dato_curioso: str
    termino_wikipedia: str
    imagen_url: str | None = None
    imagen_titulo: str | None = None
    es_boss: bool = False
    boss_nombre: str = ""
    partida_ganada: bool = False


class ConfigPayload(BaseModel):
    api_key: str | None = None
    limpiar_api_key: bool = False
    modelo: str = MODELO_DEFECTO
    sin_spoilers: bool = True


# --- UTILIDADES ---
def limpiar_valor(v: str | None) -> str:
    return (v or "").strip().strip('"').strip("'")


def obtener_env_api_key() -> tuple[str, str | None]:
    for nombre in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_KEY", "API_KEY"):
        val = limpiar_valor(os.getenv(nombre))
        if val:
            return val, nombre
    return "", None


def enmascarar_clave(clave: str) -> str:
    if not clave:
        return ""
    if len(clave) <= 10:
        return "••••••••"
    return f"{clave[:4]}••••••{clave[-4:]}"


def obtener_config() -> dict:
    filas = db.execute("SELECT clave, valor FROM config")
    datos = {f["clave"]: f["valor"] for f in filas}
    mejor_record = int(datos.get("mejor_record", "0") or 0)
    bosses_derrotados = int(datos.get("bosses_derrotados", "0") or 0)
    return {
        "api_key": limpiar_valor(datos.get("api_key", "")),
        "modelo": datos.get("modelo") or MODELO_DEFECTO,
        "sin_spoilers": datos.get("sin_spoilers", "1") == "1",
        "mejor_record": mejor_record,
        "bosses_derrotados": bosses_derrotados,
    }


def guardar_clave_config(clave: str, valor: str):
    db.execute(
        """
        INSERT INTO config (clave, valor) VALUES (?, ?)
        ON CONFLICT(clave) DO UPDATE SET valor = excluded.valor
        """,
        (clave, valor),
    )


def resolver_api_key(cfg: dict) -> tuple[str, str]:
    env_key, _ = obtener_env_api_key()
    db_key = limpiar_valor(cfg.get("api_key"))
    if db_key:
        return db_key, "db"
    if env_key:
        return env_key, "env"
    return "", "none"


def fila_a_item(row: dict) -> dict:
    try:
        opciones = json.loads(row["opciones_json"])
    except (TypeError, json.JSONDecodeError):
        opciones = []
    return {
        "id": row["id"],
        "fecha": row["fecha"],
        "categoria": row["categoria"],
        "dificultad": row["dificultad"],
        "pregunta": row["pregunta"],
        "opciones": opciones,
        "indice_correcto": int(row["indice_correcto"]),
        "indice_usuario": int(row["indice_usuario"]),
        "acertada": bool(row["acertada"]),
        "explicacion": row["explicacion"],
        "dato_curioso": row["dato_curioso"],
        "termino_wikipedia": row["termino_wikipedia"],
        "imagen_archivo": None,
        "imagen_url": row.get("imagen_url"),
        "imagen_titulo": row.get("imagen_titulo"),
    }


def obtener_stats() -> dict:
    res = db.execute(
        "SELECT COUNT(*) AS total, COALESCE(SUM(acertada), 0) AS aciertos FROM biblioteca"
    )
    fila = res[0] if res else {"total": 0, "aciertos": 0}
    cfg = obtener_config()
    return {
        "total": int(fila["total"] or 0),
        "aciertos": int(fila["aciertos"] or 0),
        "mejor_record": cfg["mejor_record"],
        "bosses_derrotados": cfg["bosses_derrotados"],
    }


def buscar_boss_imagen() -> str | None:
    nombres = [
        "boss_einstein.jpg",
        "boss_einstein.png",
        "boss_einstein.webp",
        "boss_einstein.jpeg",
        "einstein.jpg",
        "einstein.png",
    ]
    for n in nombres:
        p = os.path.join(BASE_DIR, n)
        if os.path.exists(p):
            return p
    return None


def buscar_logo() -> str | None:
    prioritarios = ["logo.png", "logo.jpg", "logo.jpeg", "logo.webp", "culturizat.png"]
    for nombre in prioritarios:
        ruta = os.path.join(BASE_DIR, nombre)
        if os.path.exists(ruta):
            return ruta
    return None


def obtener_ip_local() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"


def obtener_imagen_wikipedia(termino: str) -> tuple[str | None, str | None]:
    def obtener_summary(titulo: str) -> dict | None:
        url = f"https://es.wikipedia.org/api/rest_v1/page/summary/{quote(titulo.replace(' ', '_'))}"
        try:
            r = requests.get(url, headers=WIKI_HEADERS, timeout=8)
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            return None
        return None

    data = obtener_summary(termino)

    if not data or ("thumbnail" not in data and "originalimage" not in data):
        try:
            r = requests.get(
                "https://es.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": termino,
                    "format": "json",
                    "srlimit": 2,
                },
                headers=WIKI_HEADERS,
                timeout=8,
            )
            for item in r.json().get("query", {}).get("search", []):
                candidato = obtener_summary(item["title"])
                if candidato and ("thumbnail" in candidato or "originalimage" in candidato):
                    data = candidato
                    break
        except requests.RequestException:
            pass

    if not data:
        return None, None

    img_info = data.get("thumbnail") or data.get("originalimage")
    if not img_info or "source" not in img_info:
        return None, None

    return img_info["source"], data.get("title", termino)


# --- RUTAS DE IMÁGENES Y PWA ---
@app.get("/health")
def health():
    cfg = obtener_config()
    key, origen = resolver_api_key(cfg)
    _, env_nombre = obtener_env_api_key()
    return {
        "status": "ok",
        "db": db.modo,
        "api_key_configurada": bool(key),
        "api_key_origen": origen,
        "env_var_detectada": env_nombre,
    }


@app.get("/")
def servir_index():
    return FileResponse(INDEX_FILE)


@app.get("/manifest.json")
def servir_manifest():
    manifest = {
        "name": "CulturizaT: Einstein Diabólico",
        "short_name": "CulturizaT",
        "description": "Videojuego de trivia contra jefes de cultura general",
        "start_url": "/",
        "display": "standalone",
        "orientation": "portrait",
        "background_color": "#FAF6EE",
        "theme_color": "#FAF6EE",
        "icons": [
            {"src": "/api/logo", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"}
        ],
    }
    return JSONResponse(content=manifest)


@app.get("/api/logo")
def servir_logo():
    ruta = buscar_logo()
    if not ruta:
        raise HTTPException(status_code=404, detail="Logo no encontrado")
    return FileResponse(ruta)


@app.get("/api/boss/einstein")
def servir_boss_einstein():
    ruta = buscar_boss_imagen()
    if not ruta:
        raise HTTPException(status_code=404, detail="Imagen de Einstein no encontrada")
    return FileResponse(ruta)


# --- API DE CONFIGURACIÓN ---
@app.get("/api/config")
def get_config():
    cfg = obtener_config()
    key, origen = resolver_api_key(cfg)
    env_key, env_nombre = obtener_env_api_key()
    logo_ruta = buscar_logo()
    boss_ruta = buscar_boss_imagen()
    return {
        "has_api_key": bool(key),
        "api_key_origen": origen,
        "api_key_masked": enmascarar_clave(key),
        "env_api_key": bool(env_key),
        "env_var_nombre": env_nombre,
        "modelo": cfg["modelo"],
        "sin_spoilers": cfg["sin_spoilers"],
        "mejor_record": cfg["mejor_record"],
        "bosses_derrotados": cfg["bosses_derrotados"],
        "logo_encontrado": os.path.basename(logo_ruta) if logo_ruta else None,
        "boss_encontrado": os.path.basename(boss_ruta) if boss_ruta else None,
        "db_modo": db.modo,
        "carpeta_base": BASE_DIR,
    }


@app.post("/api/config")
def save_config(payload: ConfigPayload):
    if payload.limpiar_api_key:
        guardar_clave_config("api_key", "")
    elif payload.api_key is not None and limpiar_valor(payload.api_key) != "":
        guardar_clave_config("api_key", limpiar_valor(payload.api_key))

    modelo = payload.modelo.strip() or MODELO_DEFECTO
    guardar_clave_config("modelo", modelo)
    guardar_clave_config("sin_spoilers", "1" if payload.sin_spoilers else "0")
    return {"ok": True, "modelo": modelo, "sin_spoilers": payload.sin_spoilers}


# --- GENERACIÓN DE PREGUNTAS ---
@app.post("/api/pregunta")
def generar_pregunta(req: SolicitudPregunta):
    cfg = obtener_config()
    api_key, _ = resolver_api_key(cfg)
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail="Configura tu API Key de Gemini en Ajustes o en Render (Environment) para jugar.",
        )

    recientes_rows = db.execute(
        "SELECT termino_wikipedia FROM biblioteca ORDER BY CAST(id AS INTEGER) DESC LIMIT 20"
    )
    recientes = [r["termino_wikipedia"] for r in recientes_rows if r.get("termino_wikipedia")]
    evitar = ", ".join(recientes) if recientes else "ninguno todavía"

    dificultad_real = "JEFE FINAL" if req.es_boss else req.dificultad

    filtro_cat = (
        "elige una categoría variada entre Historia, Ciencia, Arte, Geografía, Literatura, Cine/Música o Cultura cotidiana"
        if req.categoria == "Todas (Mix)"
        else f"la categoría debe ser obligatoriamente '{req.categoria}'"
    )

    if req.es_boss:
        guia_dificultad = f"""
        ¡COMBATE DE JEFE FINAL CONTRA {req.boss_nombre.upper()}!
        El jugador solo tiene 10 segundos para leer y contestar.
        Nivel: Cultura general media-alta (desafiante pero justa, que se pueda responder en 10 segundos).
        Prioriza ciencia, física, inventos, historia o curiosidades famosas muy memorables.
        """
    elif req.dificultad == "Fácil":
        guia_dificultad = """
        Nivel FÁCIL (de verdad): cultura general básica y muy conocida que casi cualquier adulto con interés cultural puede deducir o recordar.
        Cero tecnicismos oscuros, cero fechas exactas raras y cero nombres ultra específicos.
        """
    elif req.dificultad == "Media":
        guia_dificultad = """
        Nivel MEDIA: cultura general accesible pero con un pequeño giro o dato menos obvio.
        Que haga pensar un segundo y te deje con ganas de aprender la explicación.
        """
    else:
        guia_dificultad = """
        Nivel DIFÍCIL: cultura general exigente pero SIEMPRE interesante y memorable (nunca un dato absurdo o de enciclopedia oscura).
        """

    formatos_camino = [
        "pregunta directa y clara sobre un dato famoso e interesante",
        "intruso/excepción (cuál de estas 4 cosas NO encaja en el grupo)",
        "adivinanza breve con 2 pistas fáciles sobre un personaje, planeta, obra o invento",
        "causa o invento cotidiano (qué invento o descubrimiento cambió nuestra vida diaria)",
        "mito o creencia popular (cuál de estas afirmaciones famosas es la verdadera/falsa)",
        "comparación sencilla (cuál es más grande, más antiguo o más rápido)",
    ]
    formatos_boss = [
        "curiosidad rápida de ciencia o espacio relacionada con grandes genios",
        "trampa de cultura general muy famosa en la que mucha gente cae",
        "pregunta relámpago de historia o descubrimientos que cambiaron el mundo",
        "concepto famoso de física, biología o astronomía preguntado de forma sencilla",
    ]

    formato_elegido = random.choice(formatos_boss if req.es_boss else formatos_camino)
    semilla_enfoque = random.choice([
        "cuerpo humano y salud",
        "planetas, estrellas y espacio",
        "inventos que usamos cada día",
        "historia moderna y curiosidades",
        "geografía curiosa y récords del mundo",
        "música, cine y literatura famosa",
        "animales y naturaleza sorprendente",
        "origen de palabras y costumbres",
    ])

    prompt = f"""
    Eres el motor del videojuego educativo 'CulturizaT'. Tu objetivo es que el jugador SE DIVIERTA y APRENDA cosas útiles y memorables que se le queden en la cabeza.
    {guia_dificultad}
    Requisitos obligatorios:
    - {filtro_cat}.
    - Formato de esta pregunta: {formato_elegido}.
    - Enfoque temático sugerido: {semilla_enfoque}.
    - OPCIONES CORTAS: cada una de las 4 opciones debe tener entre 1 y 5 palabras máximo (nada de frases largas ni explicaciones dentro de las opciones).
    - PROHIBIDO usar plantillas repetitivas tipo "¿Qué civilización construyó...?", "¿Quién pintó...?" o "¿En qué país está...?".
    - Exactamente 4 opciones plausibles y solo 1 correcta.
    - No repitas ni te parezcas a estos temas ya vistos: {evitar}.
    - En 'explicacion', escribe 2 a 4 líneas claras y con un enfoque "ahora ya no se me olvida".
    - En 'dato_curioso', añade un dato breve que dé ganas de contárselo a un amigo.
    - En 'termino_wikipedia', pon el título exacto de un artículo de Wikipedia en español que ilustre la respuesta.
    """

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=cfg["modelo"],
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=PreguntaCultura,
                temperature=0.95,
            ),
        )
        pregunta = PreguntaCultura.model_validate_json(response.text)
        pregunta.indice_correcto = max(0, min(3, pregunta.indice_correcto))
    except Exception as ex:
        raise HTTPException(status_code=500, detail=f"Error con Gemini: {ex}")

    img_url, img_titulo = obtener_imagen_wikipedia(pregunta.termino_wikipedia)

    return {
        "categoria": pregunta.categoria,
        "dificultad": dificultad_real,
        "pregunta": pregunta.pregunta,
        "opciones": pregunta.opciones[:4],
        "indice_correcto": pregunta.indice_correcto,
        "explicacion": pregunta.explicacion,
        "dato_curioso": pregunta.dato_curioso,
        "termino_wikipedia": pregunta.termino_wikipedia,
        "imagen_url": img_url,
        "imagen_titulo": img_titulo,
    }


# --- BIBLIOTECA Y RÉCORDS ---
@app.get("/api/biblioteca")
def listar_biblioteca():
    filas = db.execute("SELECT * FROM biblioteca ORDER BY CAST(id AS INTEGER) DESC")
    records_filas = db.execute(
        "SELECT id, fecha, tipo_evento, detalles, valor FROM records ORDER BY valor DESC, id DESC LIMIT 10"
    )
    return {
        "items": [fila_a_item(f) for f in filas],
        "stats": obtener_stats(),
        "records_bosses": [dict(r) for r in records_filas],
    }


@app.post("/api/biblioteca")
def guardar_en_biblioteca(entrada: EntradaBiblioteca):
    item_id = str(int(time.time() * 1000))
    fecha = datetime.now().strftime("%d/%m/%Y %H:%M")

    db.execute(
        """
        INSERT INTO biblioteca (
            id, fecha, categoria, dificultad, pregunta, opciones_json,
            indice_correcto, indice_usuario, acertada, explicacion,
            dato_curioso, termino_wikipedia, imagen_url, imagen_titulo
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            item_id,
            fecha,
            entrada.categoria,
            entrada.dificultad,
            entrada.pregunta,
            json.dumps(entrada.opciones[:4], ensure_ascii=False),
            entrada.indice_correcto,
            entrada.indice_usuario,
            1 if entrada.acertada else 0,
            entrada.explicacion,
            entrada.dato_curioso,
            entrada.termino_wikipedia,
            entrada.imagen_url,
            entrada.imagen_titulo,
        ),
    )

    cfg = obtener_config()

    if entrada.partida_ganada and entrada.es_boss:
        nuevos_bosses = cfg["bosses_derrotados"] + 1
        guardar_clave_config("bosses_derrotados", str(nuevos_bosses))
        db.execute(
            """
            INSERT INTO records (id, fecha, tipo_evento, detalles, valor)
            VALUES (?, ?, 'boss_derrotado', ?, ?)
            """,
            (item_id, fecha, f"Derrotó a {entrada.boss_nombre}", nuevos_bosses),
        )

    item_resp = entrada.model_dump()
    item_resp["id"] = item_id
    item_resp["fecha"] = fecha

    return {
        "item": item_resp,
        "stats": obtener_stats(),
    }


@app.post("/api/record")
def registrar_record(record_val: int, detalles: str):
    item_id = str(int(time.time() * 1000))
    fecha = datetime.now().strftime("%d/%m/%Y %H:%M")
    cfg = obtener_config()

    if record_val > cfg["mejor_record"]:
        guardar_clave_config("mejor_record", str(record_val))

    db.execute(
        """
        INSERT INTO records (id, fecha, tipo_evento, detalles, valor)
        VALUES (?, ?, 'record_camino', ?, ?)
        """,
        (item_id, fecha, detalles, record_val),
    )
    return {"ok": True, "stats": obtener_stats()}


@app.delete("/api/biblioteca/{item_id}")
def eliminar_de_biblioteca(item_id: str):
    existe = db.execute("SELECT id FROM biblioteca WHERE id = ?", (item_id,))
    if not existe:
        raise HTTPException(status_code=404, detail="Ficha no encontrada")

    db.execute("DELETE FROM biblioteca WHERE id = ?", (item_id,))
    return {
        "ok": True,
        "stats": obtener_stats(),
    }


if __name__ == "__main__":
    puerto = int(os.getenv("PORT", 8000))
    ip_local = obtener_ip_local()
    print("\n==========================================")
    print("  CulturizaT: Einstein Diabólico Boss Edition")
    print(f"  En este PC:   http://localhost:{puerto}")
    print(f"  En tu móvil:  http://{ip_local}:{puerto}")
    print("==========================================\n")
    uvicorn.run(app, host="0.0.0.0", port=puerto)
