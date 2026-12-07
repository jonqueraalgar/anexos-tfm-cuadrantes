"""Estadísticos calculados exclusivamente a partir de registros comprobados."""

from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from experimento import METHODS, audit_batch, save_json
from modelo import HOUR, Duty, make_case, metrics, occupied_posts, quality_key, validate


QUALITY = (
    "desigualdad_noches_h",
    "desigualdad_fines_festivos_h",
    "preferencias_incumplidas",
    "desajuste_semanal_h",
    "horas_nocturnas",
    "horas_fines_festivos",
)


def describe(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return {
            "n": 0,
            "mediana": None,
            "q1": None,
            "q3": None,
            "minimo": None,
            "maximo": None,
        }
    q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
    return {
        "n": len(values),
        "mediana": float(median),
        "q1": float(q1),
        "q3": float(q3),
        "minimo": min(values),
        "maximo": max(values),
    }


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def initialization_summary(rows, method):
    initial_valid = 0
    missing = 0
    newly_valid = 0
    improved = 0
    for result in rows:
        run = result["ejecucion"]
        history = run.get("historia", [])
        initial_key = history[0]["clave"] if history else None
        valid = (
            run.get("inicial_valido")
            if method == "CP-SAT"
            else initial_key[0] == 0 if initial_key is not None else None
        )
        missing += valid is None
        initial_valid += valid is True
        newly_valid += valid is False and run["valido_en_plazo"]
        if initial_key is not None and valid and run["valido_en_plazo"]:
            improved += quality_key(result["metricas"]) < tuple(initial_key[1:])
    return {
        "con_valido_al_finalizar_arranque": initial_valid,
        "sin_dato_arranque": missing,
        "validos_obtenidos_despues": newly_valid,
        "validos_iniciales_mejorados": improved if method != "CP-SAT" else None,
        "alcance": (
            "Población inicial completa" if method == "NSGA-II" else "Constructor común"
        ),
    }


def check_fixed_schedules(records):
    """Comprueba un cuadrante por escenario sin volver a buscar sus asignaciones."""
    from ortools.sat.python import cp_model

    from cp_directo import add_schedule_hint, build_model
    from heuristicas import Schedule

    checks = []
    order = {"NSGA-II": 0, "Tabu": 1, "CP-SAT": 2}
    for scenario in sorted({row["caso"]["name"] for row in records}):
        valid = [
            row
            for row in records
            if row["caso"]["name"] == scenario and row["ejecucion"]["valido_en_plazo"]
        ]
        if not valid:
            checks.append({"escenario": scenario, "estado": "SIN_CUADRANTE_VALIDO"})
            continue
        result = min(
            valid,
            key=lambda row: (
                order[row["ejecucion"]["metodo"]],
                row["ejecucion"]["semilla"],
            ),
        )
        case = make_case(*map(int, scenario.split("_")))
        state = Schedule(
            np.zeros((len(case.people), case.slots), dtype=np.int16),
            np.zeros((len(case.people), case.slots), dtype=np.int8),
            {int(i): days for i, days in result["descansos_festivos"].items()},
        )
        for item in result["asignaciones"]:
            duty = Duty(**item)
            state.lengths[duty.person, duty.slot] = duty.duration
            state.roles[duty.person, duty.slot] = duty.role
        model, _, objectives = build_model(case)
        model.add(objectives[0] == 0)
        add_schedule_hint(model, case, state)
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        solver.parameters.fix_variables_to_their_hinted_value = True
        solver.parameters.max_time_in_seconds = 20
        status = solver.solve(model)
        values = result["metricas"]
        expected = [
            0,
            *values["numeradores_reparto"],
            values["preferencias_incumplidas"],
            round(values["desajuste_semanal_h"] * HOUR),
        ]
        actual = (
            [solver.value(obj) for obj in objectives]
            if status in (cp_model.FEASIBLE, cp_model.OPTIMAL)
            else None
        )
        checks.append(
            {
                "escenario": scenario,
                "semilla": result["ejecucion"]["semilla"],
                "solucion": result["ejecucion"]["metodo"],
                "estado": solver.status_name(status),
                "valores_esperados": expected,
                "valores_comprobados": actual,
                "coinciden": actual == expected,
            }
        )
    return checks


def analyze(root, auditoria=None):
    root = Path(root)
    audit = audit_batch(root) if auditoria is None else auditoria
    output = root / "comprobacion"
    output.mkdir(exist_ok=True)
    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((root / "resultados").glob("*.json"))
    ]
    grouped = defaultdict(list)
    triples = defaultdict(dict)
    flat = []
    for result in records:
        run = result["ejecucion"]
        method = run["metodo"]
        scenario = result["caso"]["name"]
        if "asignaciones" in result:
            month, level = map(int, scenario.split("_"))
            case = make_case(month, level)
            duties = [Duty(**item) for item in result["asignaciones"]]
            rests = {int(i): days for i, days in result["descansos_festivos"].items()}
            recalculated = json.loads(json.dumps(validate(case, duties, rests)))
            if result["validacion"] != recalculated:
                raise ValueError(
                    f"Validación o continuidad exportada distinta: {scenario}, {method}."
                )
            if result["puestos"] != occupied_posts(duties):
                raise ValueError(
                    f"Los puestos exportados no coinciden: {scenario}, {method}."
                )
        grouped[method].append(result)
        triples[scenario, run["semilla"]][method] = result
        flat.append(
            {
                "escenario": scenario,
                "semilla": run["semilla"],
                "solucion": method,
                "valido": run["valido_en_plazo"],
                "segundos": run["segundos_totales"],
                "primera_factible_s": run.get("primera_factible_s"),
                "parada": run["parada"],
                **{
                    key: (result["metricas"][key] if result["metricas"] else None)
                    for key in QUALITY
                },
            }
        )
    write_csv(output / "ejecuciones.csv", flat)

    summary = {
        "auditoria": audit,
        "fechas_utc": {
            "inicio": min(r["ejecucion"]["inicio_utc"] for r in records),
            "fin": max(r["ejecucion"]["fin_utc"] for r in records),
        },
        "por_solucion": {},
        "por_escenario": [],
        "comparaciones_pareadas": [],
        "archivos_nsga": [],
    }
    for method, rows in grouped.items():
        valid = [row for row in rows if row["ejecucion"]["valido_en_plazo"]]
        summary["por_solucion"][method] = {
            "intentos": len(rows),
            "validos": len(valid),
            "tasa_pct": len(valid) / len(rows) * 100,
            "tiempo_todos": describe(
                row["ejecucion"]["segundos_totales"] for row in rows
            ),
            "tiempo_validos": describe(
                row["ejecucion"]["segundos_totales"] for row in valid
            ),
            "primera_factible": describe(
                row["ejecucion"].get("primera_factible_s") for row in valid
            ),
            "calidad": {
                key: describe(row["metricas"][key] for row in valid) for key in QUALITY
            },
            "paradas": dict(Counter(row["ejecucion"]["parada"] for row in rows)),
            "arranque": initialization_summary(rows, method),
            "sin_mejora_desde_primer_valido": sum(
                row["ejecucion"].get("disponible_s")
                == row["ejecucion"].get("primera_factible_s")
                for row in valid
            ),
            "infracciones_fallos": dict(
                Counter(
                    error["regla"]
                    for row in rows
                    if not row["ejecucion"]["valido_en_plazo"]
                    for error in row["validacion"].get("errores", [])
                )
            ),
            "intentos_fallidos_por_regla": dict(
                Counter(
                    rule
                    for row in rows
                    if not row["ejecucion"]["valido_en_plazo"]
                    for rule in {
                        error["regla"] for error in row["validacion"].get("errores", [])
                    }
                )
            ),
        }
        for scenario in sorted({row["caso"]["name"] for row in rows}):
            selected = [row for row in rows if row["caso"]["name"] == scenario]
            accepted = [row for row in selected if row["ejecucion"]["valido_en_plazo"]]
            summary["por_escenario"].append(
                {
                    "escenario": scenario,
                    "solucion": method,
                    "intentos": len(selected),
                    "validos": len(accepted),
                    "tasa_pct": len(accepted) / len(selected) * 100,
                    "tiempo_mediano_s": describe(
                        row["ejecucion"]["segundos_totales"] for row in selected
                    )["mediana"],
                }
            )
    write_csv(output / "exito_por_escenario.csv", summary["por_escenario"])

    common = {
        key: value
        for key, value in triples.items()
        if set(value) == set(METHODS)
        and all(row["ejecucion"]["valido_en_plazo"] for row in value.values())
    }
    summary["trios_comparables"] = [list(key) for key in sorted(common)]
    summary["trios_por_escenario"] = {
        scenario: sum(key[0] == scenario for key in common)
        for scenario in sorted({key[0] for key in triples})
    }
    summary["calidad_trios_por_solucion"] = {
        method: {
            key: describe(rows[method]["metricas"][key] for rows in common.values())
            for key in QUALITY
        }
        for method in METHODS
    }
    for first, second in combinations(METHODS, 2):
        preferences = Counter()
        for rows in common.values():
            a, b = quality_key(rows[first]["metricas"]), quality_key(
                rows[second]["metricas"]
            )
            preferences[first if a < b else second if b < a else "empate"] += 1
        summary["comparaciones_pareadas"].append(
            {
                "primera": first,
                "segunda": second,
                "n": len(common),
                "preferencia": dict(preferences),
                "diferencias": {
                    key: describe(
                        rows[first]["metricas"][key] - rows[second]["metricas"][key]
                        for rows in common.values()
                    )
                    for key in QUALITY
                },
                "diferencia_tiempo_s": describe(
                    rows[first]["ejecucion"]["segundos_totales"]
                    - rows[second]["ejecucion"]["segundos_totales"]
                    for rows in common.values()
                ),
                "sentido_diferencias": {
                    key: dict(
                        Counter(
                            (
                                "primera_menor"
                                if rows[first]["metricas"][key]
                                < rows[second]["metricas"][key]
                                else (
                                    "primera_mayor"
                                    if rows[first]["metricas"][key]
                                    > rows[second]["metricas"][key]
                                    else "igual"
                                )
                            )
                            for rows in common.values()
                        )
                    )
                    for key in QUALITY
                },
            }
        )

    phases = defaultdict(Counter)
    optimal = []
    for row in grouped["CP-SAT"]:
        run = row["ejecucion"]
        quality_phases = []
        for phase in run.get("fases", []):
            criterion = phase["criterio"]
            name = "factibilidad" if criterion == "factibilidad" else "NWPH"[criterion]
            phases[name][phase["estado"]] += 1
            if criterion != "factibilidad":
                quality_phases.append(phase)
        if run["valido_en_plazo"] and len(quality_phases) == 4:
            actual = row["metricas"]
            values = [
                *actual["numeradores_reparto"],
                actual["preferencias_incumplidas"],
                round(actual["desajuste_semanal_h"] * HOUR),
            ]
            if all(
                p["estado"] == "OPTIMAL" and p["valor"] == value
                for p, value in zip(quality_phases, values)
            ):
                optimal.append([row["caso"]["name"], run["semilla"]])
    summary["cp_sat"] = {
        "arranques_validos": sum(
            r["ejecucion"].get("inicial_valido", False) for r in grouped["CP-SAT"]
        ),
        "validos_desde_arranque_incompleto": sum(
            r["ejecucion"]["valido_en_plazo"]
            and r["ejecucion"].get("inicial_valido") is False
            for r in grouped["CP-SAT"]
        ),
        "sin_dato_arranque": sum(
            "inicial_valido" not in r["ejecucion"] for r in grouped["CP-SAT"]
        ),
        "estados_por_fase": {name: dict(counts) for name, counts in phases.items()},
        "optimos_lexicograficos_declarados": optimal,
    }

    for result in grouped["NSGA-II"]:
        if not result["ejecucion"]["valido_en_plazo"]:
            continue
        month, level = map(int, result["caso"]["name"].split("_"))
        case = make_case(month, level)
        values = []
        for alternative in result["ejecucion"].get("alternativas", []):
            duties = [Duty(**a) for a in alternative["asignaciones"]]
            rests = {
                int(i): days for i, days in alternative["descansos_festivos"].items()
            }
            if not validate(case, duties, rests)["valido"]:
                raise RuntimeError(
                    "El archivo de NSGA-II contiene una alternativa inválida."
                )
            values.append(metrics(case, duties, rests))
        summary["archivos_nsga"].append(
            {
                "escenario": case.name,
                "semilla": result["ejecucion"]["semilla"],
                "alternativas": len(values),
                "rangos": (
                    {
                        key: max(row[key] for row in values)
                        - min(row[key] for row in values)
                        for key in QUALITY
                    }
                    if values
                    else {}
                ),
            }
        )
    summary["resumen_archivos_nsga"] = {
        "total_alternativas": sum(r["alternativas"] for r in summary["archivos_nsga"]),
        "tamano_archivo": describe(r["alternativas"] for r in summary["archivos_nsga"]),
        "rangos": {
            key: describe(r["rangos"].get(key) for r in summary["archivos_nsga"])
            for key in QUALITY
        },
    }
    fixed = check_fixed_schedules(records)
    save_json(output / "asignaciones_fijas.json", fixed)
    if any(row.get("coinciden") is False for row in fixed):
        raise ValueError(
            "Revisar comprobacion/asignaciones_fijas.json: discrepancia o comprobación sin concluir."
        )
    summary["comprobacion_modelo_asignaciones_fijas"] = fixed
    save_json(output / "datos_memoria.json", summary)
    return summary


def plot_results(root, summary):
    import matplotlib.pyplot as plt

    root = Path(root)
    output = root / "figuras"
    output.mkdir(exist_ok=True)
    methods = list(METHODS)
    counts = [summary["por_solucion"][method]["validos"] for method in methods]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(
        [m.replace("Tabu", "Tabú") for m in methods],
        counts,
        color=["#326b8c", "#65854a", "#ac7352"],
    )
    ax.set_ylim(0, 100)
    ax.set_ylabel("Cuadrantes válidos de 90 intentos")
    ax.bar_label(bars, padding=3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output / "cuadrantes_validos.png", dpi=180)
    fig.savefig(output / "cuadrantes_validos.svg")
    plt.close(fig)
