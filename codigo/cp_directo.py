"""Modelo CP-SAT de asignaciones persona–turno, sin patrones de cuadrantes."""

import time
import random

import numpy as np
from ortools.sat.python import cp_model

from modelo import (
    MINIMO_POR_FUNCION,
    DAY,
    FULL,
    HOUR,
    STARTS,
    Duty,
    fair_weights,
    burden,
    pair_services,
    personal_errors,
    overlap,
    validate,
)
from heuristicas import construct


def build_model(case):
    model = cp_model.CpModel()
    n, slots = len(case.people), case.slots
    active, lengths, service, admin, full_service, full_admin = {}, {}, {}, {}, {}, {}
    for p in case.people:
        for s in range(slots):
            key = p.id, s
            active[key] = model.new_bool_var(f"x_{p.id}_{s}")
            lengths[key] = model.new_int_var(0, FULL, f"l_{p.id}_{s}")
            service[key] = model.new_bool_var(f"s_{p.id}_{s}")
            admin[key] = model.new_bool_var(f"a_{p.id}_{s}")
            model.add(service[key] + admin[key] == active[key])
            minimum = (6 if s % 3 == 1 else 5) * HOUR
            model.add(lengths[key] >= minimum * active[key])
            model.add(lengths[key] <= FULL * active[key])
            for role, variables in ((0, service), (1, admin)):
                if not case.available(Duty(p.id, s, role, FULL)):
                    model.add(variables[key] == 0)
            full = model.new_bool_var(f"full_{p.id}_{s}")
            model.add(lengths[key] == FULL).only_enforce_if(full)
            model.add(lengths[key] < FULL).only_enforce_if(full.Not())
            for role_vars, destination, name in (
                (service, full_service, "fs"),
                (admin, full_admin, "fa"),
            ):
                flag = model.new_bool_var(f"{name}_{p.id}_{s}")
                model.add(flag <= full)
                model.add(flag <= role_vars[key])
                model.add(flag >= full + role_vars[key] - 1)
                destination[key] = flag

    # Cada persona de servicios tiene exactamente un compañero en ese servicio.
    # Cualquier persona apta puede serlo; las dos duraciones deben coincidir.
    for s in range(slots):
        members = [p.id for p in case.people if case.available(Duty(p.id, s, 0, FULL))]
        links = {i: [] for i in members}
        for i in members:
            for j in members:
                if i >= j:
                    continue
                pair = model.new_bool_var(f"pair_{i}_{j}_{s}")
                links[i].append(pair)
                links[j].append(pair)
                model.add(lengths[i, s] == lengths[j, s]).only_enforce_if(pair)
        for i, links_i in links.items():
            model.add(sum(links_i) == service[i, s])
        model.add(sum(full_service[i, s] for i in range(n)) >= MINIMO_POR_FUNCION[0])
        model.add(sum(full_admin[i, s] for i in range(n)) >= MINIMO_POR_FUNCION[1])

    rest_choices, weekly_choices, hour_gaps = {}, {}, []
    for p in case.people:
        i = p.id
        rest_choices[i] = []
        holiday_flags = {}
        for holiday, options in case.deductible_rest_options(i).items():
            choices = {
                d: model.new_bool_var(f"holiday_{i}_{holiday}_{d}") for d in options
            }
            model.add_exactly_one(choices.values())
            rest_choices[i].append(choices)
            for d, flag in choices.items():
                holiday_flags.setdefault(d, []).append(flag)
                for s in range(max(0, 3 * d - 1), min(slots, 3 * d + 3)):
                    model.add(active[i, s] + flag <= 1)
        for flags in holiday_flags.values():
            model.add(sum(flags) <= 1)
        lower, upper = case.hours_bounds(i, [])
        # Las vacaciones ya se han descontado. Los descansos elegidos reducen los dos límites.
        rest_units = round(7.5 * p.contract * HOUR) * sum(
            flag for choices in rest_choices[i] for day, flag in choices.items()
            if 0 <= day < case.days
        )
        assigned = sum(lengths[i, s] for s in range(slots))
        gap = model.new_int_var(0, slots * FULL, f"hours_gap_{i}")
        model.add_max_equality(gap, [0, lower - rest_units - assigned, assigned - upper + rest_units])
        hour_gaps.append(gap)

        # Con inicios separados ocho horas solo las parejas a 8/16 h y los triples a 16/16 h
        # pueden infringir el descanso diario. Separaciones de 24 h dejan al menos 16 h libres.
        pres = {s: active[i, s] for s in range(slots)}
        lens = {s: lengths[i, s] for s in range(slots)}
        for a in case.history:
            if a.person == i:
                pres[a.slot], lens[a.slot] = 1, a.duration
        for s in sorted(pres):
            if s + 1 in pres:
                model.add(pres[s] + pres[s + 1] <= 1)
            if s + 2 in pres and s % 3 == 2:
                model.add(pres[s] + pres[s + 2] <= 1)
            if all(t in pres for t in (s + 2, s + 4)):
                model.add(
                    lens[s]
                    <= 5 * HOUR + FULL * (3 - pres[s] - pres[s + 2] - pres[s + 4])
                )

        weekly_choices[i] = []
        for w in range(case.weeks):
            choices = {
                d: model.new_bool_var(f"weekly_{i}_{d}")
                for d in range(w * 7, w * 7 + 7)
            }
            model.add_exactly_one(choices.values())
            weekly_choices[i].append(choices)
            for d, flag in choices.items():
                if d * DAY < case.previous_weekly_rest_until.get(i, 0):
                    model.add(flag == 0)
                begin, end = d * DAY - 8 * HOUR, (d + 2) * DAY
                for s in range(slots):
                    start = s // 3 * DAY + STARTS[s % 3]
                    if start < end and start + FULL > begin:
                        model.add(
                            lengths[i, s] <= max(0, begin - start)
                        ).only_enforce_if(flag)
                if any(
                    a.person == i and a.start < end and a.end > begin
                    for a in case.history
                ):
                    model.add(flag == 0)
                for day in (d, d + 1):
                    for holiday_flag in holiday_flags.get(day, []):
                        model.add(flag + holiday_flag <= 1)
            if w:
                model.add(weekly_choices[i][w - 1][w * 7 - 1] + choices[w * 7] <= 1)
        weekends = list(case.previous_weekends[i]) + [
            c[w * 7 + 5] for w, c in enumerate(weekly_choices[i])
        ]
        for w in range(2, len(weekends)):
            model.add(sum(weekends[w - 2 : w + 1]) >= 1)

    weights = fair_weights(case)
    loads = [[None] * n for _ in range(2)]
    for i in range(n):
        nights, weekends = [], []
        for s in range(slots):
            d, shift = divmod(s, 3)
            current = d % 7 >= 5 or d in case.holidays
            following = (d + 1) % 7 >= 5 or d + 1 in case.holidays
            if shift == 2:
                nights.append(lengths[i, s])
                if current and following:
                    weekends.append(lengths[i, s])
                elif current:
                    weekends.append(2 * HOUR * active[i, s])
                elif following:
                    weekends.append(lengths[i, s] - 2 * HOUR * active[i, s])
            elif current:
                weekends.append(lengths[i, s])
        for k, terms in enumerate((nights, weekends)):
            load = model.new_int_var(0, slots * FULL, f"load_{i}_{k}")
            model.add(load == sum(terms))
            loads[k][i] = load
    objectives = []
    for k in range(2):
        weight_total = int(weights[:, k].sum())
        total = sum(loads[k])
        deviations = []
        for i in range(n):
            dev = model.new_int_var(0, weight_total * slots * FULL * n, f"dev_{i}_{k}")
            model.add_abs_equality(
                dev, weight_total * loads[k][i] - int(weights[i, k]) * total
            )
            deviations.append(dev)
        objectives.append(sum(deviations))
    requests, balance = [], []
    for p in case.people:
        i = p.id
        for d in case.preferences[i]:
            missed = model.new_bool_var(f"request_{i}_{d}")
            model.add_max_equality(
                missed,
                [active[i, s] for s in range(max(0, 3 * d - 1), min(slots, 3 * d + 3))],
            )
            requests.append(missed)
        for w in range(case.weeks):
            ded = sum(w * 7 <= d < (w + 1) * 7 and d % 7 < 5 for d in case.leave[i])
            rest = sum(
                flag
                for choices in rest_choices[i]
                for d, flag in choices.items()
                if w * 7 <= d < (w + 1) * 7
            )
            target = (
                round((37.5 - 7.5 * ded) * p.contract * HOUR)
                - round(7.5 * p.contract * HOUR) * rest
            )
            dev = model.new_int_var(0, 21 * FULL, f"weekly_dev_{i}_{w}")
            model.add_abs_equality(
                dev, sum(lengths[i, s] for s in range(w * 21, (w + 1) * 21)) - target
            )
            balance.append(dev)
    objectives.extend((sum(requests), sum(balance)))
    return model, (lengths, service, rest_choices), [sum(hour_gaps), *objectives]


def read_solution(reader, variables):
    lengths, service, rest_choices = variables
    duties = [
        Duty(i, s, 0 if reader.value(service[i, s]) else 1, reader.value(length))
        for (i, s), length in lengths.items()
        if reader.value(length)
    ]
    rests = {
        i: [
            next(d for d, flag in choices.items() if reader.value(flag))
            for choices in options
        ]
        for i, options in rest_choices.items()
    }
    return duties, rests


class FirstSolution(cp_model.CpSolverSolutionCallback):
    def __init__(self, started, case, variables, completing_hours=False, on_valid=None):
        super().__init__()
        self.started = started
        self.first = None
        self.completing_hours = completing_hours
        self.case, self.variables, self.on_valid = case, variables, on_valid

    def on_solution_callback(self):
        if self.completing_hours and self.objective_value != 0:
            return
        duties, rests = read_solution(self, self.variables)
        if not validate(self.case, duties, rests)["valido"]:
            raise RuntimeError(
                "CP-SAT y el validador discrepan sobre una solución completa."
            )
        if self.first is None:
            self.first = time.perf_counter() - self.started
        if self.on_valid:
            self.on_valid(duties, rests)
        if self.completing_hours:
            self.stop_search()


def add_schedule_hint(model, case, state):
    """Da un punto de partida completo. Las pistas no fijan ninguna variable."""
    n = len(case.people)
    duties = state.duties()
    loads = np.zeros((n, 2), dtype=np.int64)
    selected = {}
    for a in duties:
        loads[a.person] += burden(case, a)
    for p in case.people:
        _, outgoing = personal_errors(
            case,
            p.id,
            [a for a in duties if a.person == p.id],
            state.rests[p.id],
            False,
        )
        selected[p.id] = outgoing["descansos_semanales"]
    weights = case.fairness_weights
    totals = weights.sum(axis=0)
    paired = {
        (min(p["personas"]), max(p["personas"]), p["turno"])
        for p in pair_services(duties)
        if len(p["personas"]) == 2
    }
    for index, proto in enumerate(model.proto.variables):
        name = proto.name
        if not name:
            if len(proto.domain) == 2 and proto.domain[0] == proto.domain[1]:
                model.add_hint(
                    model.get_int_var_from_proto_index(index), proto.domain[0]
                )
            continue
        if name.startswith("hours_gap_"):
            i = int(name.split("_")[-1])
            lower, upper = case.hours_bounds(i, state.rests[i])
            assigned = int(state.lengths[i].sum())
            value = max(0, lower - assigned, assigned - upper)
        elif name.startswith("weekly_dev_"):
            i, w = map(int, name.split("_")[2:])
            ded = sum(w * 7 <= d < (w + 1) * 7 and d % 7 < 5 for d in case.leave[i])
            ded += sum(w * 7 <= d < (w + 1) * 7 for d in state.rests[i])
            value = abs(
                int(state.lengths[i, w * 21 : (w + 1) * 21].sum())
                - round((37.5 - 7.5 * ded) * case.people[i].contract * HOUR)
            )
        else:
            kind, *numbers = name.split("_")
            ids = list(map(int, numbers))
            if kind == "pair":
                value = int(tuple(ids) in paired)
            elif kind == "holiday":
                i, holiday, d = ids
                k = list(case.deductible_rest_options(i)).index(holiday)
                value = int(state.rests[i][k] == d)
            elif kind == "weekly":
                i, d = ids
                if selected[i] is None:
                    continue
                value = int(d in selected[i])
            elif kind == "load":
                i, k = ids
                value = int(loads[i, k])
            elif kind == "dev":
                i, k = ids
                value = abs(
                    int(totals[k] * loads[i, k] - weights[i, k] * loads[:, k].sum())
                )
            elif kind == "request":
                i, d = ids
                value = int(
                    any(
                        a.person == i
                        and overlap(a.start, a.end, d * DAY, (d + 1) * DAY)
                        for a in duties
                    )
                )
            else:
                i, s = ids
                length = int(state.lengths[i, s])
                role = int(state.roles[i, s])
                value = {
                    "x": int(length > 0),
                    "l": length,
                    "s": int(length > 0 and role == 0),
                    "a": int(length > 0 and role == 1),
                    "full": int(length == FULL),
                    "fs": int(length == FULL and role == 0),
                    "fa": int(length == FULL and role == 1),
                }[kind]
        model.add_hint(model.get_int_var_from_proto_index(index), int(value))


def solve(
    case,
    seed,
    limit=1800,
    phase_limit=45,
    feasibility_limit=180,
    on_valid=None,
    origin=None,
):
    started = time.perf_counter() if origin is None else origin
    initial = construct(case, random.Random(seed), started + limit)
    initial_seconds = time.perf_counter() - started
    duties, rests = initial.duties(), initial.rests
    initial_valid = validate(case, duties, rests)["valido"]
    first_feasible = time.perf_counter() - started if initial_valid else None
    if initial_valid and on_valid:
        on_valid(duties, rests)
    model_started = time.perf_counter()
    model, variables, objectives = build_model(case)
    lengths, service, rest_choices = variables
    build_seconds = time.perf_counter() - model_started
    add_schedule_hint(model, case, initial)
    duties, rests, phases = initial.duties(), initial.rests, []
    for stage, objective in enumerate(objectives):
        if stage == 0 and initial_valid:
            model.add(objective == 0)
            phases.append(
                {
                    "criterio": "factibilidad",
                    "estado": "CONSTRUCCION_VALIDADA",
                    "segundos": 0,
                    "valor": 0,
                }
            )
            continue
        remaining = limit - (time.perf_counter() - started)
        if remaining <= 0:
            break
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        solver.parameters.random_seed = int(seed)
        solver.parameters.linearization_level = 1
        solver.parameters.max_time_in_seconds = min(
            remaining, feasibility_limit if stage == 0 else phase_limit
        )
        model.minimize(objective)
        callback = FirstSolution(
            started, case, variables, completing_hours=stage == 0, on_valid=on_valid
        )
        status = solver.solve(model, callback)
        phases.append(
            {
                "criterio": "factibilidad" if stage == 0 else stage - 1,
                "estado": solver.status_name(status),
                "segundos": solver.wall_time,
                "ramas": solver.num_branches,
                "conflictos": solver.num_conflicts,
                "fin_s": time.perf_counter() - started,
                "cota": solver.best_objective_bound,
            }
        )
        if status not in (cp_model.FEASIBLE, cp_model.OPTIMAL):
            break
        if first_feasible is None:
            first_feasible = callback.first
        duties, rests = read_solution(solver, variables)
        value = int(round(solver.objective_value))
        phases[-1]["valor"] = value
        if stage == 0 and value > 0:
            break
        # Una distancia total de cero sitúa a todas las personas dentro de sus límites.
        model.add(objective == value)
        model.clear_hints()
        for index in range(len(model.proto.variables)):
            var = model.get_int_var_from_proto_index(index)
            model.add_hint(var, solver.value(var))
    elapsed = time.perf_counter() - started
    audit = validate(case, duties, rests)
    return (
        duties,
        rests,
        {
            "metodo": "CP-SAT",
            "semilla": seed,
            "segundos": elapsed,
            "modelado_s": build_seconds,
            "construccion_inicial_s": initial_seconds,
            "inicial_valido": initial_valid,
            "primera_factible_s": first_feasible,
            "fases": phases,
            "limite_s": limit,
            "limite_por_fase_s": phase_limit,
            "criterios_fijados_sin_prueba_de_optimo": [
                p["criterio"]
                for p in phases
                if p["criterio"] != "factibilidad" and p["estado"] == "FEASIBLE"
            ],
            "valido_en_plazo": audit["valido"] and elapsed <= limit,
            "parada": (
                "fases_finalizadas"
                if len(phases) == 5
                else phases[-1]["estado"] if phases else "tiempo"
            ),
        },
    )
