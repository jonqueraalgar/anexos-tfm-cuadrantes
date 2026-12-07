from pathlib import Path
import base64
import hashlib
import json
import lzma

def json_bytes(objeto):
    return json.dumps(objeto, ensure_ascii=False, indent=2).encode('utf-8')

def configuracion_comparable(protocolo):
    from modelo import JORNADA_CUATRO_SEMANAS
    datos = dict(protocolo)
    # Estos módulos contienen las reglas y las tres soluciones que generan los cuadrantes.
    datos["codigo_sha256"] = {
        nombre: protocolo["codigo_sha256"][nombre]
        for nombre in ("modelo.py", "heuristicas.py", "cp_directo.py")
    }
    if datos.get("jornada_cuatro_semanas") != JORNADA_CUATRO_SEMANAS:
        raise ValueError("Los límites de jornada o las deducciones pertenecen a otro experimento.")
    # Colab puede registrar la misma capacidad de memoria en KiB o en GiB.
    if 'memoria_total' in datos:
        etiqueta, numero, unidad = datos.pop('memoria_total').split()
        if etiqueta != 'MemTotal:' or unidad != 'kB':
            raise ValueError('Unidad de memoria desconocida.')
        gib = round(int(numero) / 1048576, 1)
        if 'memoria_gib' in datos and gib != datos['memoria_gib']:
            raise ValueError('Los dos valores de memoria del protocolo se contradicen.')
        datos['memoria_gib'] = gib
    if datos.get('memoria_gib') != 12.7:
        raise ValueError('El entorno no tiene la memoria prevista para este lote.')
    return datos

def leer_cuadernos(cuadernos):
    protocolos, registros = {}, {}
    for cuaderno in cuadernos:
        for celda in cuaderno['cells']:
            for salida in celda.get('outputs', []):
                datos = salida.get('data', {}).get('application/json', {})
                if 'protocolo_xz_base64' in datos:
                    protocolo = json.loads(lzma.decompress(base64.b64decode(datos['protocolo_xz_base64'])))
                    huella = hashlib.sha256(json_bytes(protocolo)).hexdigest()
                    protocolos[huella] = protocolo
                if 'registro_xz_base64' in datos:
                    registro = json.loads(lzma.decompress(base64.b64decode(datos['registro_xz_base64'])))
                    intento = registro['ejecucion']
                    mes, nivel = map(int, registro['caso']['name'].split('_'))
                    clave = (mes, nivel, intento['semilla'], intento['metodo'])
                    if clave in registros:
                        raise ValueError(f'Intento repetido: {clave}')
                    registros[clave] = registro
    return protocolos, registros


def comprobar_protocolo(protocolo, plan):
    from experimento import data_hash
    from modelo import make_case
    datos = configuracion_comparable(protocolo)
    orden = [tuple(k) for k in datos.pop('orden')]
    permitidos = set(orden)
    if not orden or len(permitidos) != len(orden) or [k for k in plan if k in permitidos] != orden:
        raise ValueError('El orden de los intentos guardados difiere del plan.')
    escenarios = sorted({(m, n) for m, n, _, _ in orden})
    semillas = sorted({v for _, _, v, _ in orden})
    if sorted(map(tuple, datos.pop('escenarios'))) != escenarios or datos.pop('semillas') != semillas:
        raise ValueError('Los escenarios o las semillas no coinciden con el plan guardado.')
    casos = {f'{m:02d}_{n}': data_hash(make_case(m, n).to_dict()) for m, n in escenarios}
    if datos.pop('casos_sha256') != casos:
        raise ValueError('Los datos de un escenario difieren de los que utiliza el experimento.')
    return datos, permitidos

def recuperar_cuaderno(cuaderno, raiz, metodo):
    from experimento import data_hash, digest_sources, jobs
    protocolos, registros = leer_cuadernos([cuaderno])
    # En la misma sesión puede quedar un registro en disco que Colab aún no ha guardado en la página.
    directorio = Path(raiz)
    for carpeta in sorted(directorio.glob('resultados_4s1a_banda_' + metodo + '*')):
        ruta = carpeta / 'protocolo.json'
        if not ruta.is_file():
            continue
        p = json.loads(ruta.read_bytes())
        h = hashlib.sha256(json_bytes(p)).hexdigest()
        protocolos[h] = p
        for fichero in (carpeta / 'resultados').glob('*.json'):
            v = json.loads(fichero.read_bytes())
            r = v['ejecucion']
            m, n = map(int, v['caso']['name'].split('_'))
            k = (m, n, r['semilla'], r['metodo'])
            if k in registros and registros[k] != v:
                raise ValueError(f'La copia en disco y la del cuaderno difieren: {k}')
            registros[k] = v
    plan = jobs()
    codigos = digest_sources(directorio)
    partes = {}
    condiciones = None
    for h, protocolo in protocolos.items():
        comparables, partes[h] = comprobar_protocolo(protocolo, plan)
        for nombre, huella in comparables['codigo_sha256'].items():
            if codigos[nombre] != huella:
                raise ValueError(f'El módulo {nombre} difiere del utilizado en el experimento.')
        if (protocolo['personas_por_turno_completo'] != {'servicios': 4, 'administracion': 1} or
            protocolo['plantilla'] != {'servicios': 24, 'administracion': 7, 'mixto': 9} or
            (condiciones is not None and condiciones != comparables)):
            raise ValueError('Los registros pertenecen a otro diseño o a otro entorno.')
        condiciones = comparables
    for k, v in registros.items():
        h = v['ejecucion']['protocolo_sha256']
        if k[3] != metodo or k not in partes.get(h,set()) or data_hash(v['caso']) != protocolos[h]['casos_sha256'].get(v['caso']['name']):
            raise ValueError(f'El caso, la solución o el protocolo no coincide en {k}.')
        if v['ejecucion']['parada'] == 'error':
            raise RuntimeError(v['ejecucion'].get('error', f'Error de cálculo en {k}.'))
    return protocolos, registros

from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED

def archivo_analisis(carpeta):
    # Los 270 registros completos se guardan en los tres cuadernos por método.
    # Este archivo reúne las tablas, las figuras y las fichas que se obtienen de ellos.
    carpeta = Path(carpeta)
    datos = BytesIO()
    with ZipFile(datos, 'w', compression=ZIP_DEFLATED) as archivo:
        for nombre in ('auditoria.json', 'comprobacion', 'figuras'):
            ruta = carpeta / nombre
            archivos = [ruta] if ruta.is_file() else sorted(ruta.rglob('*'))
            for fichero in archivos:
                if fichero.is_file():
                    archivo.write(fichero, fichero.relative_to(carpeta).as_posix())
        for protocolo in sorted((carpeta / 'origenes').glob('*/protocolo.json')):
            archivo.write(protocolo, protocolo.relative_to(carpeta).as_posix())
    contenido = datos.getvalue()
    return {'analisis_zip_base64': base64.b64encode(contenido).decode('ascii'),
            'sha256': hashlib.sha256(contenido).hexdigest()}
