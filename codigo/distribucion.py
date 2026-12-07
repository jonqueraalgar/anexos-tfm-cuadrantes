"""Reproduce las dos tablas de distribución a partir de los registros del experimento."""
import csv
import json
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile

from modelo import DAY, FULL, HOUR, Duty, make_case

METODOS = ("CP-SAT", "Tabu", "NSGA-II")
BASE = Path(__file__).resolve().parents[1]
ARCHIVO = BASE / "resultados" / "270_ejecuciones.zip"


@lru_cache(maxsize=9)
def escenario(nombre):
    mes, nivel = map(int, nombre.split("_"))
    return make_case(mes, nivel)


def horas_sabado_domingo(servicio):
    unidades = 0
    for dia in range(servicio.start // DAY, (servicio.end - 1) // DAY + 1):
        if dia % 7 >= 5:
            unidades += min(servicio.end, (dia + 1) * DAY) - max(servicio.start, dia * DAY)
    return unidades


@lru_cache(maxsize=9)
def disponibilidad_fin_de_semana(nombre):
    caso = escenario(nombre)
    pesos = []
    for persona in caso.people:
        funcion = 0 if persona.group == 0 else 1
        turnos = (Duty(persona.id, turno, funcion, FULL) for turno in range(caso.slots))
        unidades = sum(horas_sabado_domingo(s) for s in turnos if caso.available(s))
        pesos.append(round(unidades * persona.contract))
    return pesos


def mayor_racha(fechas):
    # Dos noches son consecutivas si sus fechas de inicio se diferencian en un día.
    grupos = groupby(enumerate(sorted(fechas)), key=lambda par: par[1] - par[0])
    return max((sum(1 for _ in grupo) for _, grupo in grupos), default=0)


def leer_intento(registro):
    nombre = registro["caso"]["name"]
    caso = escenario(nombre)
    n = len(caso.people)
    cargas = [0] * n
    noches = [set() for _ in caso.people]
    for asignacion in registro["asignaciones"]:
        servicio = Duty(**asignacion)
        cargas[servicio.person] += horas_sabado_domingo(servicio)
        if servicio.slot % 3 == 2:
            noches[servicio.person].add(servicio.slot // 3)
    pesos = disponibilidad_fin_de_semana(nombre)
    total, suma_pesos = sum(cargas), sum(pesos)
    fin_semana = sum(abs(c - total * p / suma_pesos) for c, p in zip(cargas, pesos)) / HOUR
    parejas = [0] * caso.slots
    administracion = [0] * caso.slots
    for puesto in registro["puestos"]:
        if puesto["duracion"] == FULL:
            cuenta = parejas if puesto["funcion"] == "servicios" else administracion
            cuenta[puesto["turno"]] += 1
    vacantes = sum(p < 2 or a < 1 for p, a in zip(parejas, administracion))
    ejecucion = registro["ejecucion"]
    metricas = registro["metricas"]
    validacion = registro["validacion"]["valido"] and ejecucion["valido_en_plazo"]
    comparables = [p.id for p in caso.people if p.group == 0 and p.contract == 1
                   and not p.mornings_only and not caso.leave[p.id]]
    recuentos = [len(noches[i]) for i in comparables]
    return dict(caso=nombre, semilla=ejecucion["semilla"], metodo=ejecucion["metodo"],
                completo=validacion, vacantes=vacantes, noches=metricas["desigualdad_noches_h"] / n if validacion else None,
                sab_dom=fin_semana / n, fin_fest=metricas["desigualdad_fines_festivos_h"] / n if validacion else None,
                racha=max(map(mayor_racha, noches)), parejas=parejas,
                comparables=len(comparables), distancia=max(recuentos) - min(recuentos),
                prefs=metricas["preferencias_incumplidas"] if validacion else None)


def resumir(registros):
    intentos = [leer_intento(registro) for registro in registros]
    grupos = defaultdict(dict)
    for fila in intentos:
        grupos[(fila["caso"], fila["semilla"])][fila["metodo"]] = fila
    comunes = [g for g in grupos.values() if all(g[m]["completo"] for m in METODOS)]
    calidad, dotaciones = [], []
    for nivel, personas in enumerate((0, 6, 13)):
        es_nivel = lambda v: int(v["caso"].split("_")[1]) == nivel
        trios = [g for g in comunes if es_nivel(g["CP-SAT"])]
        for metodo in METODOS:
            iguales = [g[metodo] for g in trios]
            validos = sum(i["completo"] for i in intentos if es_nivel(i) and i["metodo"] == metodo)
            calidad.append([personas, metodo, validos, len(iguales),
                            *(median(i[k] for i in iguales) for k in ("noches", "sab_dom", "fin_fest", "racha"))])
            semanas = [("cuatro semanas", range(28))]
            if personas == 13:
                semanas.append(("semana de vacaciones", range(7, 14)))
            for periodo, dias in semanas:
                valores = [mean(i["parejas"][dia * 3 + t] for i in iguales for dia in dias) for t in range(3)]
                dotaciones.append([personas, periodo, metodo, *valores])
    return intentos, comunes, calidad, dotaciones


def guardar_csv(archivo, cabecera, filas):
    with archivo.open("w", encoding="utf-8", newline="") as salida:
        writer = csv.writer(salida)
        writer.writerow(cabecera)
        writer.writerows(filas)


def main():
    with ZipFile(ARCHIVO) as z:
        datos = (json.loads(z.read(n)) for n in sorted(z.namelist()) if n.endswith(".json"))
        intentos, _, calidad, dotaciones = resumir(datos)
    destino = BASE / "resultados"
    guardar_csv(destino / "distribucion_por_vacaciones.csv",
                ["vacaciones", "metodo", "completos_de_30", "trios", "noches_h_por_persona",
                 "sab_dom_h_por_persona", "fin_fest_h_por_persona", "mayor_racha_mediana"], calidad)
    guardar_csv(destino / "dotaciones_por_turno.csv",
                ["vacaciones", "periodo", "metodo", "manana", "tarde", "noche"], dotaciones)
    columnas = ["caso", "semilla", "metodo", "completo", "vacantes", "racha", "noches", "sab_dom", "fin_fest"]
    guardar_csv(destino / "distribucion_por_intento.csv", columnas, [[f[c] for c in columnas] for f in intentos])


if __name__ == "__main__":
    main()

