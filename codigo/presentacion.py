"""Tablas, figuras y cuadrantes para consultar los resultados del experimento."""

from collections import defaultdict
from datetime import datetime, timedelta
from html import escape
import json
from pathlib import Path
import random

import numpy as np

from experimento import METHODS, save_json
from modelo import DAY, HOUR, GROUPS, Duty, make_case, occupied_posts


def read_results(root):
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((Path(root) / "resultados").glob("*.json"))
    ]


def show_table(headers, rows):
    from IPython.display import HTML, display

    head = "".join(f"<th>{escape(str(value))}</th>" for value in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>"
        for row in rows
    )
    display(HTML(f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"))


def formatted(value):
    return "Sin datos" if value is None else f"{value:.2f}"


def scenario_label(name):
    month, level = map(int, name.split("_"))
    months = {2: "Febrero", 5: "Mayo", 11: "Noviembre"}
    return f"{months[month]}: {(0, 6, 13)[level]} personas de vacaciones"


def show_summary(summary):
    from IPython.display import Markdown, display

    rows = []
    for method in METHODS:
        values = summary["por_solucion"][method]
        rows.append(
            [
                method.replace("Tabu", "Tabú"),
                f"{values['validos']}/{values['intentos']}",
                formatted(values["tasa_pct"]),
                formatted(values["tiempo_todos"]["mediana"]),
                formatted(values["primera_factible"]["mediana"]),
            ]
        )
    show_table(
        [
            "Solución",
            "Válidos",
            "Éxito (%)",
            "Tiempo total mediano (s)",
            "Primera salida válida, mediana (s)",
        ],
        rows,
    )
    display(
        Markdown(
            "El tiempo total incluye todos los intentos. El tiempo hasta la primera "
            "salida válida solo se calcula cuando se consiguió guardar una dentro del plazo."
        )
    )
    scenarios = summary["trios_por_escenario"]
    counts = {
        (row["escenario"], row["solucion"]): row for row in summary["por_escenario"]
    }
    show_table(
        [
            "Escenario",
            *[method.replace("Tabu", "Tabú") for method in METHODS],
            "Tríos con tres salidas válidas",
        ],
        [
            [
                f"{scenario_label(scenario)} ({scenario})",
                *[
                    f"{counts[scenario, method]['validos']}/{counts[scenario, method]['intentos']}"
                    for method in METHODS
                ],
                scenarios[scenario],
            ]
            for scenario in scenarios
        ],
    )
    display(
        Markdown(
            f"Hay **{len(summary['trios_comparables'])} tríos comparables**: "
            "el mismo escenario y la misma semilla produjeron una salida válida con "
            "las tres soluciones. Las diferencias siguientes se calculan sobre esos tríos."
        )
    )
    labels = [
        "desigualdad_noches_h",
        "desigualdad_fines_festivos_h",
        "preferencias_incumplidas",
        "desajuste_semanal_h",
    ]
    show_table(
        [
            "Solución",
            "N (h)",
            "W (h)",
            "P (peticiones)",
            "H (h)",
            "Horas nocturnas",
            "Horas de fines y festivos",
        ],
        [
            [
                method.replace("Tabu", "Tabú"),
                *[
                    formatted(
                        summary["calidad_trios_por_solucion"][method][key]["mediana"]
                    )
                    for key in labels + ["horas_nocturnas", "horas_fines_festivos"]
                ],
            ]
            for method in METHODS
        ],
    )
    display(
        Markdown(
            "Estas medianas utilizan los mismos tríos para las tres soluciones. "
            "Las horas totales permiten interpretar las desviaciones de reparto "
            "cuando cambia la cantidad de refuerzos en esas franjas."
        )
    )
    show_table(
        ["Primera menos segunda", "n", "N (h)", "W (h)", "P (peticiones)", "H (h)"],
        [
            [
                f"{r['primera']} − {r['segunda']}".replace("Tabu", "Tabú"),
                r["n"],
                *[formatted(r["diferencias"][key]["mediana"]) for key in labels],
            ]
            for r in summary["comparaciones_pareadas"]
        ],
    )
    display(
        Markdown(
            "Un valor negativo indica menor desajuste o menos peticiones incumplidas "
            "en la primera solución. Cada cifra es la mediana de las diferencias "
            "calculadas pareja a pareja."
        )
    )
    show_table(
        [
            "Escenario",
            "Cuadrante comprobado",
            "Semilla",
            "Admitido por el modelo",
            "Coincidencia de las medidas",
        ],
        [
            [
                f"{scenario_label(row['escenario'])} ({row['escenario']})",
                row.get("solucion", "Sin salida válida").replace("Tabu", "Tabú"),
                row.get("semilla", "Sin datos"),
                "Sí" if row.get("valores_comprobados") is not None else "No comprobado",
                "Sí" if row.get("coinciden") else "No comprobado",
            ]
            for row in summary["comprobacion_modelo_asignaciones_fijas"]
        ],
    )


def additional_figures(root, summary):
    import matplotlib.pyplot as plt

    root = Path(root)
    output = root / "figuras"
    output.mkdir(exist_ok=True)
    records = read_results(root)
    scenarios = sorted({r["caso"]["name"] for r in records})
    counts = {
        (r["escenario"], r["solucion"]): r["validos"] for r in summary["por_escenario"]
    }
    matrix = np.array([[counts[s, m] for m in METHODS] for s in scenarios])
    fig, ax = plt.subplots(figsize=(7.2, 5))
    ax.imshow(matrix, vmin=0, vmax=10, cmap="Blues", aspect="auto")
    ax.set_xticks(range(3), [m.replace("Tabu", "Tabú") for m in METHODS])
    ax.set_yticks(range(len(scenarios)), [scenario_label(s) for s in scenarios])
    ax.set_ylabel("Escenario")
    ax.set_title("Cuadrantes válidos de diez intentos")
    for row in range(len(scenarios)):
        for col in range(3):
            ax.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                color="white" if matrix[row, col] >= 8 else "black",
            )
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(output / f"validez_escenarios.{suffix}", dpi=180)
    plt.close(fig)

    common = {tuple(item) for item in summary["trios_comparables"]}
    if not common:
        return
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.2))
    measures = (
        ("desigualdad_noches_h", "Desigualdad de noches (h)"),
        ("desigualdad_fines_festivos_h", "Desigualdad de fines y festivos (h)"),
        ("preferencias_incumplidas", "Peticiones incumplidas"),
        ("desajuste_semanal_h", "Desajuste entre semanas (h)"),
    )
    for ax, (key, label) in zip(axes.flat, measures):
        data = [
            [
                r["metricas"][key]
                for r in records
                if r["ejecucion"]["metodo"] == method
                and (r["caso"]["name"], r["ejecucion"]["semilla"]) in common
            ]
            for method in METHODS
        ]
        ax.boxplot(
            data,
            tick_labels=[m.replace("Tabu", "Tabú") for m in METHODS],
            showmeans=False,
        )
        ax.set_ylabel(label)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Calidad en los {len(common)} tríos con tres salidas válidas")
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(output / f"calidad_trios.{suffix}", dpi=180)
    plt.close(fig)


def instant(case, units):
    start = datetime.combine(case.start, datetime.min.time())
    return start + timedelta(seconds=units * 3600 / HOUR)


def person_label(person):
    return f"P{person + 1:02d}"


def write_roster(path, result, label):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    month, level = map(int, result["caso"]["name"].split("_"))
    case = make_case(month, level)
    duties = [Duty(**item) for item in result["asignaciones"]]
    rests = {int(i): days for i, days in result["descansos_festivos"].items()}
    posts = {
        (p, item["turno"]): item["puesto"]
        for item in result["puestos"]
        for p in item["personas"]
    }
    by_person_day = defaultdict(list)
    incoming = [a for a in case.history if a.end > 0]
    incoming_posts = occupied_posts(incoming)
    for duty in duties:
        by_person_day[duty.person, duty.slot // 3].append(duty)
    book = Workbook()
    calendar = book.active
    calendar.title = "Cuadrante"
    dates = [
        (case.start + timedelta(days=d)).strftime("%d/%m") for d in range(case.days)
    ]
    calendar.append(
        [
            "Persona",
            "Grupo",
            "Perfil",
            *[
                datetime.combine(case.start + timedelta(days=d), datetime.min.time())
                for d in range(case.days)
            ],
        ]
    )
    hours = book.create_sheet("Jornada")
    hours.append(
        [
            "Persona",
            "Jornada (%)",
            "Referencia (h)",
            "Mínimo (h)",
            "Máximo (h)",
            "Asignadas (h)",
            "Diferencia con la referencia (h)",
            "Solicitudes de días libres",
        ]
    )
    for person in case.people:
        profile = (
            "75 %"
            if person.contract < 1
            else "L–V mañana" if person.mornings_only else "General"
        )
        cells = []
        for day in range(case.days):
            intervals = []
            if day == 0:
                for duty in incoming:
                    if duty.person == person.id:
                        intervals.append(
                            f"N de entrada hasta {instant(case, duty.end):%H:%M:%S}"
                        )
            for duty in sorted(by_person_day[person.id, day], key=lambda d: d.start):
                begin, end = instant(case, duty.start), instant(case, duty.end)
                extra_day = " (+1)" if end.date() > begin.date() else ""
                intervals.append(
                    f"{posts[person.id, duty.slot]} {begin:%H:%M:%S}–{end:%H:%M:%S}{extra_day}"
                )
            text = "\n".join(intervals)
            if not text:
                text = (
                    "VAC"
                    if day in case.leave[person.id]
                    else "DD" if day in rests[person.id] else "Sin inicio"
                )
            cells.append(text)
        calendar.append(
            [person_label(person.id), GROUPS[person.group], profile, *cells]
        )
        target = case.target(person.id, rests[person.id]) / HOUR
        assigned = sum(a.duration for a in duties if a.person == person.id) / HOUR
        lower, upper = case.hours_bounds(person.id, rests[person.id])
        if not lower <= assigned * HOUR <= upper:
            raise ValueError(
                f"La jornada de {person_label(person.id)} queda fuera de sus límites."
            )
        requests = ", ".join(dates[d] for d in sorted(case.preferences[person.id]))
        hours.append(
            [
                person_label(person.id),
                100 * person.contract,
                target,
                lower / HOUR,
                upper / HOUR,
                assigned,
                assigned - target,
                requests,
            ]
        )
    assignments = book.create_sheet("Puestos")
    assignments.append(
        [
            "Origen",
            "Turno",
            "Puesto",
            "Función",
            "Personas",
            "Inicio",
            "Fin",
            "Duración (h)",
        ]
    )
    for item in incoming_posts + result["puestos"]:
        duty = Duty(item["personas"][0], item["turno"], 0, item["duracion"])
        assignments.append(
            [
                "Entrada" if item["turno"] < 0 else "Período",
                "MTN"[item["turno"] % 3],
                item["puesto"],
                item["funcion"],
                " + ".join(person_label(i) for i in item["personas"]),
                instant(case, duty.start),
                instant(case, duty.end),
                duty.duration / HOUR,
            ]
        )
    continuity = book.create_sheet("Continuidad")
    continuity.append(
        [
            "Persona",
            "Compensación tras el último servicio (h)",
            "Inicio mínimo tras el último servicio",
            "Fin del descanso semanal pendiente",
            "Descansos semanales (dos días)",
            "Descansos deducibles",
            "Saldo de días adicionales",
            "Máximo próximo período",
        ]
    )
    for person in case.people:
        state = result["validacion"]["estado_salida"][str(person.id)]
        # Estos datos se calculan desde el último servicio. Su descanso puede
        # haber terminado antes del final del período mostrado.
        weekly_end = state.get("descanso_semanal_hasta")
        continuity.append(
            [
                person_label(person.id),
                state["compensacion_pendiente"] / HOUR,
                instant(case, state["proximo_inicio_minimo"]),
                instant(case, weekly_end) if weekly_end is not None else None,
                "\n".join(
                    f"{instant(case, d * DAY):%d/%m}–{instant(case, (d + 1) * DAY):%d/%m}"
                    for d in state["descansos_semanales"]
                ),
                ", ".join(
                    instant(case, d * DAY).strftime("%d/%m") for d in rests[person.id]
                ),
                state["descansos_adicionales"]["saldo_dias"],
                state["descansos_adicionales"]["maximo_mes_siguiente"],
            ]
        )
    for sheet in book:
        sheet.freeze_panes = "D2" if sheet is calendar else "A2"
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="35566F")
            cell.alignment = Alignment(wrap_text=True, vertical="center")
            if isinstance(cell.value, datetime):
                cell.number_format = "dd/mm/yyyy"
        sheet.row_dimensions[1].height = 34
        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="center")
                if isinstance(cell.value, datetime):
                    cell.number_format = "dd/mm/yyyy hh:mm:ss"
            lines = max(
                sum(
                    max(1, (len(part) + 22) // 23)
                    for part in str(cell.value or "").splitlines()
                )
                for cell in row
            )
            sheet.row_dimensions[row[0].row].height = max(20, 15 * lines + 5)
        for col in range(1, sheet.max_column + 1):
            sheet.column_dimensions[get_column_letter(col)].width = (
                23 if col > 1 else 12
            )
        sheet.sheet_view.zoomScale = 75 if sheet is calendar else 90
    widths = {
        "Jornada": [12, 14, 17, 15, 15, 17, 26, 28],
        "Puestos": [12, 8, 10, 18, 18, 24, 24, 14],
        "Continuidad": [12, 20, 26, 26, 22, 22, 22, 18],
    }
    for name, sizes in widths.items():
        for col, size in enumerate(sizes, 1):
            book[name].column_dimensions[get_column_letter(col)].width = size
    for col, size in enumerate([12, 18, 16], 1):
        calendar.column_dimensions[get_column_letter(col)].width = size
    book.properties.title = f"Cuadrante {label}"
    book.save(path)


def external_review(root, summary, material):
    root = Path(root)
    output = root / "comprobacion" / "revision_externa"
    output.mkdir(exist_ok=True)
    common = [tuple(item) for item in summary["trios_comparables"]]
    preferred = sorted(item for item in common if item[0] == "05_0")
    candidates = preferred or sorted(common)
    if not candidates:
        save_json(
            output / "estado.json",
            {"estado": "sin_trio_valido", "valoracion": "pendiente"},
        )
        return None
    scenario, seed = candidates[0]
    selected = {
        r["ejecucion"]["metodo"]: r
        for r in read_results(root)
        if r["caso"]["name"] == scenario and r["ejecucion"]["semilla"] == seed
    }
    order = list(METHODS)
    random.Random(831).shuffle(order)
    key = {}
    for label, method in zip("ABC", order):
        write_roster(output / f"Cuadrante_{label}.xlsx", selected[method], label)
        key[label] = method
    save_json(
        output / "clave_autor.json",
        {
            "escenario": scenario,
            "semilla": seed,
            "correspondencia": key,
            "seleccion": "Primera semilla con trío válido en 05_0; si no existe, primer caso y semilla con trío válido.",
            "valoracion": "pendiente",
        },
    )
    for name, text in material.items():
        if name == "guia_lectura.md":
            case = selected[order[0]]["caso"]
            start = datetime.fromisoformat(case["start"])
            end = start + timedelta(days=27)
            context = (
                f"\n\n| Dato | Valor |\n|---|---|\n| Escenario | {scenario} |\n"
                f"| Semilla | {seed} |\n| Período | {start:%d/%m/%Y}–{end:%d/%m/%Y} |\n"
                f"| Personas de vacaciones | {sum(bool(days) for days in case['leave'].values())} |\n"
            )
            title, body = text.split("\n", 1)
            text = title + context + "\n" + body
        (output / name).write_text(text, encoding="utf-8")
    return {"escenario": scenario, "semilla": seed, "valoracion": "pendiente"}
