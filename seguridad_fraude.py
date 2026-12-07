"""
Seguridad digital en un proyecto de Ciencia de Datos: detección de fraude.

Autor: Paúl Andrés Guerra Vicuña
Asignatura: Cultura Digital y Sociedad, Unidad 3, Tema 2

El script trabaja con transacciones bancarias sintéticas (no hay datos reales)
y muestra tres controles de seguridad sobre el pipeline de detección de fraude:

1. Cifrado de datos sensibles (número de tarjeta y correo) con Fernet,
   que usa AES-128 en modo CBC con autenticación HMAC-SHA256.
2. Seudonimización de la cédula con HMAC-SHA256 y enmascaramiento de la tarjeta,
   para que el equipo de modelado nunca vea identificadores directos.
3. Control de acceso basado en roles (RBAC) con contraseñas derivadas por
   PBKDF2 y un segundo factor TOTP (RFC 6238) implementado con la biblioteca estándar.

Además, verifica la integridad del conjunto de entrenamiento con SHA-256
para detectar un intento de envenenamiento de datos antes de entrenar el modelo.
"""

import base64
import hashlib
import hmac
import os
import random
import struct
import time
from datetime import datetime, timedelta

import pandas as pd
from cryptography.fernet import Fernet, InvalidToken

SEMILLA = 7
random.seed(SEMILLA)

# ---------------------------------------------------------------------------
# 0. Gestión de secretos: nunca se escriben claves dentro del código
# ---------------------------------------------------------------------------

def cargar_secreto(nombre, generar):
    """Lee un secreto desde una variable de entorno o desde el archivo .env.

    Si no existe, lo genera una sola vez y lo guarda en .env, archivo que
    está excluido del repositorio en .gitignore. Así el notebook o el script
    pueden compartirse sin exponer credenciales.
    """
    valor = os.environ.get(nombre)
    if valor:
        return valor
    ruta_env = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.exists(ruta_env):
        with open(ruta_env, encoding="utf-8") as f:
            for linea in f:
                if linea.startswith(nombre + "="):
                    return linea.strip().split("=", 1)[1]
    valor = generar()
    with open(ruta_env, "a", encoding="utf-8") as f:
        f.write(f"{nombre}={valor}\n")
    return valor


CLAVE_CIFRADO = cargar_secreto("CLAVE_CIFRADO", lambda: Fernet.generate_key().decode())
PIMIENTA_SEUDONIMO = cargar_secreto("PIMIENTA_SEUDONIMO", lambda: os.urandom(32).hex())


# ---------------------------------------------------------------------------
# 1. Datos sintéticos de transacciones con tarjeta
# ---------------------------------------------------------------------------

NOMBRES = ["Ana Torres", "Luis Paredes", "María Cando", "Jorge Yépez", "Carla Viteri",
           "Diego Andrade", "Sofía Naranjo", "Pablo Guamán", "Elena Ríos", "Iván Lema"]
COMERCIOS = ["Supermercado", "Farmacia", "Gasolinera", "Tienda en línea",
             "Restaurante", "Electrónica", "Casa de apuestas"]
CIUDADES = ["Riobamba", "Quito", "Guayaquil", "Cuenca", "Ambato", "Extranjero"]


def generar_cedula():
    return "06" + "".join(str(random.randint(0, 9)) for _ in range(8))


def generar_tarjeta():
    return "4" + "".join(str(random.randint(0, 9)) for _ in range(15))


def generar_transacciones(n=300):
    clientes = []
    for nombre in NOMBRES:
        usuario = nombre.lower().replace(" ", ".").replace("í", "i").replace("é", "e").replace("á", "a")
        clientes.append({"cedula": generar_cedula(), "nombre": nombre,
                         "correo": f"{usuario}@correo.ec", "tarjeta": generar_tarjeta()})
    inicio = datetime(2026, 11, 1)
    filas = []
    for i in range(n):
        c = random.choice(clientes)
        fecha = inicio + timedelta(minutes=random.randint(0, 60 * 24 * 30))
        comercio = random.choice(COMERCIOS)
        ciudad = random.choices(CIUDADES, weights=[30, 25, 20, 15, 8, 2])[0]
        monto = round(random.lognormvariate(3.2, 0.9), 2)
        riesgo = (ciudad == "Extranjero") + (fecha.hour < 5) + (monto > 150) + (comercio == "Casa de apuestas")
        fraude = int(random.random() < 0.03 + 0.22 * riesgo)
        filas.append({"id_transaccion": f"T{i + 1:04d}", **c, "fecha": fecha,
                      "comercio": comercio, "ciudad": ciudad, "monto_usd": monto,
                      "es_fraude": fraude})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# 2. Cifrado de datos sensibles
# ---------------------------------------------------------------------------

fernet = Fernet(CLAVE_CIFRADO.encode())


def cifrar(texto):
    return fernet.encrypt(texto.encode()).decode()


def descifrar(token):
    return fernet.decrypt(token.encode()).decode()


def cifrar_columnas(df, columnas):
    protegido = df.copy()
    for col in columnas:
        protegido[col + "_cifrado"] = protegido[col].map(cifrar)
    return protegido.drop(columns=columnas)


# ---------------------------------------------------------------------------
# 3. Seudonimización y anonimización de atributos
# ---------------------------------------------------------------------------

def seudonimizar(cedula):
    """HMAC-SHA256 con una pimienta secreta: el mismo cliente recibe siempre
    el mismo seudónimo, pero sin la pimienta no se puede revertir ni probar
    por fuerza bruta las cédulas posibles."""
    digest = hmac.new(PIMIENTA_SEUDONIMO.encode(), cedula.encode(), hashlib.sha256).hexdigest()
    return "CLI-" + digest[:12]


def enmascarar_tarjeta(numero):
    return "**** **** **** " + numero[-4:]


def franja_horaria(fecha):
    h = fecha.hour
    if h < 6:
        return "madrugada"
    if h < 12:
        return "mañana"
    if h < 19:
        return "tarde"
    return "noche"


DIAS = {0: "lunes", 1: "martes", 2: "miércoles", 3: "jueves", 4: "viernes", 5: "sábado", 6: "domingo"}


def preparar_para_modelado(df_cifrado):
    """Vista que recibe el científico de datos: sin nombre, sin cédula,
    sin correo ni tarjeta legibles, con la hora generalizada."""
    vista = df_cifrado.copy()
    vista["id_cliente"] = vista["cedula"].map(seudonimizar)
    vista["franja"] = vista["fecha"].map(franja_horaria)
    vista["dia_semana"] = vista["fecha"].dt.dayofweek.map(DIAS)
    columnas = ["id_transaccion", "id_cliente", "franja", "dia_semana", "comercio",
                "ciudad", "monto_usd", "es_fraude"]
    return vista[columnas]


# ---------------------------------------------------------------------------
# 4. Control de acceso (RBAC) y autenticación con dos factores
# ---------------------------------------------------------------------------

PERMISOS = {
    "cientifico_datos": {"ver_dataset_modelado"},
    "analista_fraude": {"ver_dataset_modelado", "ver_tarjeta_enmascarada"},
    "oficial_cumplimiento": {"ver_dataset_modelado", "ver_tarjeta_enmascarada",
                             "descifrar_datos_sensibles"},
}


def derivar_contrasena(contrasena, sal=None, iteraciones=310_000):
    sal = sal or os.urandom(16)
    hash_ = hashlib.pbkdf2_hmac("sha256", contrasena.encode(), sal, iteraciones)
    return sal, hash_


def totp(secreto_b32, instante=None, paso=30, digitos=6):
    """Código de un solo uso basado en tiempo (RFC 6238), como el de una app autenticadora."""
    clave = base64.b32decode(secreto_b32)
    contador = int((instante or time.time()) // paso)
    mac = hmac.new(clave, struct.pack(">Q", contador), hashlib.sha1).digest()
    desplazamiento = mac[-1] & 0x0F
    codigo = (struct.unpack(">I", mac[desplazamiento:desplazamiento + 4])[0] & 0x7FFFFFFF) % 10 ** digitos
    return str(codigo).zfill(digitos)


class ServicioAcceso:
    def __init__(self):
        self.usuarios = {}
        self.bitacora = []

    def registrar(self, usuario, contrasena, rol):
        sal, hash_ = derivar_contrasena(contrasena)
        secreto_mfa = base64.b32encode(os.urandom(10)).decode()
        self.usuarios[usuario] = {"sal": sal, "hash": hash_, "rol": rol,
                                  "mfa": secreto_mfa, "intentos": 0}
        return secreto_mfa

    def autenticar(self, usuario, contrasena, codigo_mfa):
        datos = self.usuarios.get(usuario)
        if datos is None:
            return self._registrar_evento(usuario, "login", False, "usuario inexistente")
        if datos["intentos"] >= 3:
            return self._registrar_evento(usuario, "login", False, "cuenta bloqueada")
        _, hash_ = derivar_contrasena(contrasena, datos["sal"])
        if not hmac.compare_digest(hash_, datos["hash"]):
            datos["intentos"] += 1
            return self._registrar_evento(usuario, "login", False, "contraseña incorrecta")
        if not hmac.compare_digest(codigo_mfa, totp(datos["mfa"])):
            datos["intentos"] += 1
            return self._registrar_evento(usuario, "login", False, "segundo factor inválido")
        datos["intentos"] = 0
        return self._registrar_evento(usuario, "login", True, "acceso concedido")

    def autorizar(self, usuario, permiso):
        rol = self.usuarios[usuario]["rol"]
        permitido = permiso in PERMISOS[rol]
        self._registrar_evento(usuario, permiso, permitido, f"rol {rol}")
        return permitido

    def _registrar_evento(self, usuario, accion, ok, detalle):
        self.bitacora.append({"hora": datetime.now().strftime("%H:%M:%S"), "usuario": usuario,
                              "accion": accion, "resultado": "OK" if ok else "DENEGADO",
                              "detalle": detalle})
        return ok


# ---------------------------------------------------------------------------
# 5. Integridad del conjunto de entrenamiento frente a envenenamiento
# ---------------------------------------------------------------------------

def huella_sha256(df):
    contenido = df.to_csv(index=False).encode()
    return hashlib.sha256(contenido).hexdigest()


def envenenar(df, n=15):
    """Simula a un atacante que reetiqueta fraudes como legítimos para que
    el modelo aprenda a dejarlos pasar."""
    alterado = df.copy()
    indices = alterado.index[alterado["es_fraude"] == 1][:n]
    alterado.loc[indices, "es_fraude"] = 0
    return alterado


# ---------------------------------------------------------------------------
# Demostración
# ---------------------------------------------------------------------------

def titulo(texto):
    print("\n" + "=" * 78)
    print(texto)
    print("=" * 78)


def main():
    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", 10)

    titulo("1. DATOS ORIGINALES (sintéticos) CON IDENTIFICADORES SENSIBLES")
    datos = generar_transacciones()
    print(datos[["id_transaccion", "cedula", "nombre", "tarjeta", "monto_usd", "es_fraude"]].head(4).to_string(index=False))
    print(f"\nTransacciones: {len(datos)} | fraudes etiquetados: {datos['es_fraude'].sum()}")

    titulo("2. CIFRADO DE DATOS SENSIBLES (Fernet: AES-128-CBC + HMAC-SHA256)")
    cifrado = cifrar_columnas(datos, ["tarjeta", "correo"])
    ejemplo = cifrado.iloc[0]
    print("Tarjeta cifrada :", ejemplo["tarjeta_cifrado"][:60] + "...")
    print("Correo cifrado  :", ejemplo["correo_cifrado"][:60] + "...")
    print("Descifrado con la clave correcta:", descifrar(ejemplo["tarjeta_cifrado"]))
    try:
        Fernet(Fernet.generate_key()).decrypt(ejemplo["tarjeta_cifrado"].encode())
    except InvalidToken:
        print("Descifrado con una clave robada o equivocada: InvalidToken (no se revela nada)")

    titulo("3. SEUDONIMIZACIÓN Y ANONIMIZACIÓN PARA EL EQUIPO DE MODELADO")
    modelado = preparar_para_modelado(cifrado)
    print(modelado.head(5).to_string(index=False))
    print("\nColumnas eliminadas: cedula, nombre, correo, tarjeta y fecha exacta")
    print("Mismo cliente, mismo seudónimo:", seudonimizar(datos.loc[0, "cedula"]) == modelado.loc[0, "id_cliente"])
    print("Tarjeta enmascarada para el analista:", enmascarar_tarjeta(datos.loc[0, "tarjeta"]))
    print("\nTasa de fraude por franja horaria (el dato sigue siendo útil):")
    print(modelado.groupby("franja")["es_fraude"].mean().round(3).to_string())

    titulo("4. CONTROL DE ACCESO (RBAC) CON CONTRASEÑA PBKDF2 Y SEGUNDO FACTOR TOTP")
    acceso = ServicioAcceso()
    mfa_ana = acceso.registrar("ana.cd", "Riobamba#2026!", "cientifico_datos")
    mfa_luis = acceso.registrar("luis.cumplimiento", "Chimborazo$6310", "oficial_cumplimiento")
    print("Hash almacenado de ana.cd:", acceso.usuarios["ana.cd"]["hash"].hex()[:40] + "...")

    acceso.autenticar("ana.cd", "123456", totp(mfa_ana))             # contraseña robada falsa
    acceso.autenticar("ana.cd", "Riobamba#2026!", "000000")          # phishing sin el segundo factor
    acceso.autenticar("ana.cd", "Riobamba#2026!", totp(mfa_ana))     # acceso legítimo
    acceso.autorizar("ana.cd", "ver_dataset_modelado")
    acceso.autorizar("ana.cd", "descifrar_datos_sensibles")          # mínimo privilegio
    acceso.autenticar("luis.cumplimiento", "Chimborazo$6310", totp(mfa_luis))
    if acceso.autorizar("luis.cumplimiento", "descifrar_datos_sensibles"):
        tarjeta = descifrar(cifrado.loc[0, "tarjeta_cifrado"])
        print("El oficial de cumplimiento descifra la tarjeta de T0001 para investigar:", enmascarar_tarjeta(tarjeta))
    print("\nBitácora de auditoría:")
    print(pd.DataFrame(acceso.bitacora).to_string(index=False))

    titulo("5. INTEGRIDAD DEL DATASET DE ENTRENAMIENTO (defensa ante envenenamiento)")
    huella_aprobada = huella_sha256(modelado)
    print("Huella SHA-256 aprobada:", huella_aprobada[:32] + "...")
    alterado = envenenar(modelado)
    huella_actual = huella_sha256(alterado)
    print("Fraudes antes:", modelado["es_fraude"].sum(), "| fraudes después del ataque:", alterado["es_fraude"].sum())
    if huella_actual != huella_aprobada:
        print("ALERTA: la huella no coincide, el entrenamiento se detiene hasta revisar el origen de los datos")
    else:
        print("Huella válida, se puede entrenar")

    carpeta = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datos")
    os.makedirs(carpeta, exist_ok=True)
    modelado.to_csv(os.path.join(carpeta, "transacciones_seudonimizadas.csv"), index=False)
    print("\nArchivo seguro para el equipo de modelado: datos/transacciones_seudonimizadas.csv")


if __name__ == "__main__":
    main()
