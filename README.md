# Seguridad digital en un proyecto de detección de fraude

Actividad Autónoma 6 de Cultura Digital y Sociedad (Unidad 3, Tema 2: Seguridad digital para Ciencia de Datos).

El script `seguridad_fraude.py` simula transacciones bancarias sintéticas y aplica tres controles sobre el pipeline de detección de fraude:

1. **Cifrado de datos sensibles**: el número de tarjeta y el correo se cifran con Fernet (AES-128-CBC con autenticación HMAC-SHA256).
2. **Seudonimización y anonimización**: la cédula se reemplaza por un seudónimo HMAC-SHA256 con una pimienta secreta, se eliminan nombre y fecha exacta, la hora se generaliza a franjas y la tarjeta se enmascara.
3. **Control de acceso**: roles (RBAC) con mínimo privilegio, contraseñas derivadas con PBKDF2-SHA256, segundo factor TOTP (RFC 6238), bloqueo tras tres intentos y bitácora de auditoría.

También calcula una huella SHA-256 del conjunto de entrenamiento para detectar un intento de envenenamiento de datos antes de entrenar.

## Ejecución

```bash
pip install -r requirements.txt
python seguridad_fraude.py
```

Las claves no están en el código: se leen de variables de entorno o de un archivo `.env` local que se genera en la primera ejecución y que `.gitignore` excluye del repositorio. Todos los datos son sintéticos.
