"""Datos, reglas y comprobación independiente de cuadrantes individuales."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
import json
import math
from pathlib import Path
import random
from functools import cached_property

import numpy as np

HOUR = 8  # Unidades de 7,5 minutos, para representar la jornada reducida sin redondeos.
DAY = 24 * HOUR
FULL = 8 * HOUR
STARTS = (6 * HOUR, 14 * HOUR, 22 * HOUR)
GROUPS = ("servicios", "administracion", "mixto")


# Cuatro personas de servicios forman dos dotaciones. Administración cuenta por persona.
MINIMO_POR_FUNCION = (4, 1)
JORNADA_CUATRO_SEMANAS = {
    "jornada_completa_h": [140, 160],
    "referencia_h": 150,
    "descuento_dia_completo_h": 7.5,
    "proporcional_al_contrato": True,
    "limites_incluidos": True,
}


@dataclass(frozen=True)
class Person:
    id: int
    group: int
    contract: float = 1.0
    mornings_only: bool = False


@dataclass(frozen=True)
class Duty:
    person: int
    slot: int
    role: int
    duration: int

    @property
    def start(self):
        return self.slot // 3 * DAY + STARTS[self.slot % 3]

    @property
    def end(self):
        return self.start + self.duration


@dataclass
class Case:
    name: str
    start: date
    people: list
    leave: dict
    holidays: set
    preferences: dict
    history: list
    previous_weekends: dict
    incoming_credits: dict
    weeks: int = 4
    earliest_start: dict = field(default_factory=dict)
    previous_weekly_rest_until: dict = field(default_factory=dict)

    @property
    def days(self):
        return self.weeks * 7

    @property
    def slots(self):
        return self.days * 3

    def deductible_rest_options(self, person):
        # Art. 16: semana del festivo y las dos siguientes. En estos casos caben en el mes.
        options = {
            h: [
                d
                for d in range(h // 7 * 7, (h // 7 + 3) * 7)
                if d not in self.leave[person]
            ]
            for h in sorted(self.holidays)
            if h not in self.leave[person]
        }
        for number in range(min(2, self.incoming_credits[person]["days"])):
            options[-number - 1] = [
                d for d in range(self.days) if d not in self.leave[person]
            ]
        return options

    def target(self, person, rest_days):
        # Referencia de trabajo del período. Las vacaciones solo descuentan de lunes a viernes.
        deductions = sum(day % 7 < 5 for day in self.leave[person])
        deductions += sum(0 <= day < self.days for day in rest_days)
        reference = JORNADA_CUATRO_SEMANAS["referencia_h"] * self.weeks / 4
        reference -= JORNADA_CUATRO_SEMANAS["descuento_dia_completo_h"] * deductions
        return round(reference * self.people[person].contract * HOUR)

    def hours_bounds(self, person, rest_days):
        reference = self.target(person, rest_days)
        lower, upper = JORNADA_CUATRO_SEMANAS["jornada_completa_h"]
        center = JORNADA_CUATRO_SEMANAS["referencia_h"]
        scale = self.weeks / 4 * self.people[person].contract * HOUR
        return reference - round((center - lower) * scale), reference + round((upper - center) * scale)

    def available(self, duty):
        p, d, shift = self.people[duty.person], duty.slot // 3, duty.slot % 3
        if duty.start < max(
            self.earliest_start.get(p.id, 0),
            self.previous_weekly_rest_until.get(p.id, 0),
        ):
            return False
        if p.group != 2 and p.group != duty.role:
            return False
        if p.mornings_only and (
            shift != 0 or (self.start + timedelta(days=d)).weekday() >= 5
        ):
            return False
        if duty.duration < (6 if shift == 1 else 5) * HOUR:
            return False
        for b in self.leave[p.id]:
            begin = b * DAY - (8 * HOUR if b - 1 not in self.leave[p.id] else 0)
            if overlap(duty.start, duty.end, begin, (b + 1) * DAY):
                return False
        return True

    @cached_property
    def fairness_weights(self):
        return fair_weights(self)

    def to_dict(self):
        data = asdict(self)
        data["start"] = self.start.isoformat()
        data["holidays"] = sorted(self.holidays)
        for key in ("leave", "preferences"):
            data[key] = {str(k): sorted(v) for k, v in getattr(self, key).items()}
        return data


def make_case(month, absence_level, seed=831):
    starts = {2: date(2026, 2, 2), 5: date(2026, 5, 4), 11: date(2026, 11, 2)}
    holidays = {2: set(), 5: {11}, 11: {7}}  # Festividades del calendario sintético.
    # Los identificadores se mantienen en los nueve escenarios, también para P17 y P33.
    grupos = [0] * 16 + [1] * 7 + [0] * 8 + [2] * 9
    people = [
        Person(i, grupo, 0.75 if i == 16 else 1.0, i == 32)
        for i, grupo in enumerate(grupos)
    ]
    leave = {i: set() for i in range(40)}
    for group, count in enumerate(((0, 0, 0), (4, 1, 1), (8, 2, 3))[absence_level]):
        members = [p.id for p in people if p.group == group and p.id not in (16, 32)]
        for i in members[:count]:
            leave[i].update(range(7, 14))
    rng = random.Random(seed + month * 10 + absence_level)
    preferences = {
        p.id: set(rng.sample([d for d in range(28) if d not in leave[p.id]], 2))
        for p in people
    }
    incoming_night = {0, 1, 2, 3, 17}
    history = [
        Duty(p.id, -1 if p.id in incoming_night else -9, min(p.group, 1), FULL)
        for p in people
    ]
    previous = {
        p.id: [p.id in incoming_night, p.id not in incoming_night] for p in people
    }
    credits = {
        p.id: {"festive": int(p.id in incoming_night), "night": 0, "days": 0}
        for p in people
    }
    case = Case(
        f"{month:02d}_{absence_level}",
        starts[month],
        people,
        leave,
        holidays[month],
        preferences,
        history,
        previous,
        credits,
    )
    check_inputs(case)
    return case


def check_inputs(case):
    if case.start.weekday() != 0 or [p.id for p in case.people] != list(
        range(len(case.people))
    ):
        raise ValueError(
            "Se requieren semanas completas desde un lunes e identificadores consecutivos."
        )
    for group in range(3):
        ids = [p.id for p in case.people if p.group == group]
        quota = math.floor(len(ids) / 3 + 0.5)
        for day in range(case.days):
            if sum(day in case.leave[i] for i in ids) > quota:
                raise ValueError(
                    f"Cupo de ausencias superado: {GROUPS[group]}, día {day}."
                )


def overlap(a, b, c, d):
    return a < d and b > c


def rest_errors(duties):
    duties = sorted(duties, key=lambda a: a.start)
    errors, debt = [], 0
    for prior, current in zip(duties, duties[1:]):
        gap = current.start - prior.end
        base = (12 if prior.slot % 3 == 2 else 11) * HOUR
        if debt:
            if gap < base + debt:
                errors.append(
                    ("compensacion", prior.slot, current.slot, base + debt - gap)
                )
            debt = 0
        elif gap < base:
            if prior.slot % 3 != 2 and gap >= 8 * HOUR:
                debt = 11 * HOUR - gap
            else:
                errors.append(("descanso_diario", prior.slot, current.slot, base - gap))
    earliest = None
    if duties:
        last = duties[-1]
        earliest = last.end + (12 if last.slot % 3 == 2 else 11) * HOUR + debt
    return errors, {"compensacion_pendiente": debt, "proximo_inicio_minimo": earliest}


def weekly_candidates(case, person, duties, rest_days):
    result = []
    for week in range(case.weeks):
        options = []
        for d in range(week * 7, week * 7 + 7):
            if d * DAY < case.previous_weekly_rest_until.get(person, 0):
                continue
            if d in rest_days or d + 1 in rest_days:
                continue
            if not any(
                overlap(a.start, a.end, d * DAY - 8 * HOUR, (d + 2) * DAY)
                for a in duties
            ):
                options.append(d)
        result.append(options)
    return result


def free_weekends(case, duties):
    return [
        not any(
            overlap(a.start, a.end, (7 * w + 5) * DAY, (7 * w + 7) * DAY)
            for a in duties
        )
        for w in range(case.weeks)
    ]


def choose_weekly_rests(candidates, previous):
    """Elige descansos distintos y comprueba la secuencia de fines de semana."""
    states = [([], tuple(previous))]
    for options in candidates:
        next_states = {}
        for selected, past in states:
            for day in options:
                if selected and day < selected[-1] + 2:
                    continue
                weekend = day % 7 == 5
                if not any((*past[-2:], weekend)):
                    continue
                trail = (*past[-1:], weekend)
                next_states[day, trail] = (selected + [day], trail)
        states = list(next_states.values())
        if not states:
            return None
    return min(states, key=lambda item: item[0])[0]


def personal_errors(case, person, duties, rests, require_hours=True):
    errors = []
    options = case.deductible_rest_options(person)
    if len(rests) != len(options) or len(set(rests)) != len(rests):
        errors.append(("festivo_deducible", "numero de descansos"))
    else:
        for (holiday, choices), chosen in zip(options.items(), rests):
            if chosen not in choices:
                errors.append(("festivo_deducible", holiday, chosen))
    for a in duties:
        if not case.available(a):
            errors.append(("aptitud_disponibilidad", a.slot))
        if any(overlap(a.start, a.end, d * DAY, (d + 1) * DAY) for d in rests):
            errors.append(("trabajo_en_descanso_festivo", a.slot))
    sequence = [a for a in case.history if a.person == person] + duties
    daily, outgoing = rest_errors(sequence)
    errors += daily
    hours = sum(a.duration for a in duties)
    lower, upper = case.hours_bounds(person, rests)
    if hours > upper or (require_hours and hours < lower):
        errors.append(("jornada", hours - upper if hours > upper else hours - lower))
    weekly = weekly_candidates(case, person, sequence, rests)
    errors += [
        ("descanso_semanal", w) for w, candidates in enumerate(weekly) if not candidates
    ]
    selected = choose_weekly_rests(weekly, case.previous_weekends[person])
    if selected is None and all(weekly):
        errors.append(("secuencia_descansos_semanales",))
    weekends = [] if selected is None else [d % 7 == 5 for d in selected]
    outgoing.update(
        ultimos_fines_semana=weekends[-2:],
        descansos_semanales=selected,
        descansos_festivos_futuros=[d for d in rests if d >= case.days],
    )
    if selected and selected[-1] + 2 > case.days:
        outgoing["descanso_semanal_hasta"] = (selected[-1] + 2) * DAY
    return errors, outgoing


def additional_credits(case, person, duties):
    prior = case.incoming_credits[person]
    festive, night = prior["festive"], prior["night"]
    for a in duties:
        special = 0
        for d in range(a.start // DAY, (a.end - 1) // DAY + 1):
            if d in case.holidays or d % 7 == 6:
                lo, hi = d * DAY, (d + 1) * DAY
            elif d % 7 == 5:
                lo, hi = d * DAY + 15 * HOUR, (d + 1) * DAY
            elif d % 7 == 0:
                lo, hi = d * DAY, d * DAY + 6 * HOUR
            else:
                continue
            special += max(0, min(a.end, hi) - max(a.start, lo))
        festive += special >= 3 * HOUR
        night += a.slot % 3 == 2 and a.duration - special >= 3 * HOUR
    earned = festive // 3 + night // 6
    taken = min(2, prior["days"])
    balance = prior["days"] - taken + earned
    return {
        "dias_generados": earned,
        "dias_programados": taken,
        "saldo_dias": balance,
        "maximo_mes_siguiente": min(2, balance),
        "servicios_festivos_pendientes": festive % 3,
        "servicios_nocturnos_pendientes": night % 6,
    }


def validate(case, duties, rests):
    """Recalcula las reglas a partir de intervalos; no consulta variables del solucionador."""
    check_inputs(case)
    errors, outgoing, rows = [], {}, defaultdict(list)
    for a in duties:
        values = (a.person, a.slot, a.role, a.duration)
        if not (
            all(
                isinstance(v, (int, np.integer)) and not isinstance(v, bool)
                for v in values
            )
            and 0 <= a.person < len(case.people)
            and 0 <= a.slot < case.slots
            and a.role in (0, 1)
            and 5 * HOUR <= a.duration <= FULL
        ):
            errors.append({"regla": "registro", "dato": asdict(a)})
            continue
        rows[a.person].append(a)
    for p in case.people:
        found, state = personal_errors(case, p.id, rows[p.id], rests.get(p.id, []))
        errors.extend({"regla": e[0], "persona": p.id, "detalle": e[1:]} for e in found)
        state["descansos_adicionales"] = additional_credits(case, p.id, rows[p.id])
        outgoing[p.id] = state
    full = Counter(
        (a.slot, a.role)
        for values in rows.values()
        for a in values
        if a.duration == FULL
    )
    for slot in range(case.slots):
        for role in (0, 1):
            required = MINIMO_POR_FUNCION[role]
            if full[slot, role] < required:
                errors.append(
                    {
                        "regla": "cobertura_turno_completo",
                        "turno": slot,
                        "funcion": role,
                        "faltan": required - full[slot, role],
                    }
                )
    events = defaultdict(lambda: [0, 0])
    for a in case.history + [a for values in rows.values() for a in values]:
        events[a.start][a.role] += 1
        events[a.end][a.role] -= 1
    end = case.days * DAY + 6 * HOUR
    events[0]
    events[end]
    for slot in range(case.slots):
        events[6 * HOUR + slot * FULL]
    points, active = sorted(events), [0, 0]
    for left, right in zip(points, points[1:]):
        active = [active[k] + events[left][k] for k in (0, 1)]
        if max(left, 0) >= min(right, end):
            continue
        if any(active[role] < MINIMO_POR_FUNCION[role] for role in (0, 1)):
            errors.append(
                {
                    "regla": "cobertura_intervalo",
                    "desde": max(left, 0),
                    "hasta": min(right, end),
                }
            )
        if active[0] % 2:
            errors.append(
                {
                    "regla": "dotacion_incompleta",
                    "desde": max(left, 0),
                    "hasta": min(right, end),
                }
            )
    return {
        "valido": not errors,
        "numero_infracciones": len(errors),
        "errores": errors,
        "estado_salida": outgoing,
    }


def burden(case, duty):
    night = duty.duration if duty.slot % 3 == 2 else 0
    special = sum(
        max(0, min(duty.end, (d + 1) * DAY) - max(duty.start, d * DAY))
        for d in range(duty.start // DAY, (duty.end - 1) // DAY + 1)
        if d % 7 >= 5 or d in case.holidays
    )
    return night, special


def fair_weights(case):
    # La disponibilidad obligatoria fija la referencia antes de elegir el cuadrante.
    weights = np.zeros((len(case.people), 2), dtype=np.int64)
    for p in case.people:
        for s in range(case.slots):
            duty = Duty(p.id, s, 0 if p.group == 0 else 1, FULL)
            if case.available(duty):
                weights[p.id] += np.array(burden(case, duty), dtype=np.int64)
        weights[p.id] = np.rint(weights[p.id] * p.contract).astype(np.int64)
    return weights


def metrics(case, duties, rests):
    loads = np.zeros((len(case.people), 2), dtype=np.int64)
    weekly = np.zeros((len(case.people), case.weeks), dtype=np.int64)
    requests = set()
    for a in duties:
        loads[a.person] += burden(case, a)
        weekly[a.person, a.slot // 21] += a.duration
        requests.update(
            (a.person, d)
            for d in case.preferences[a.person]
            if overlap(a.start, a.end, d * DAY, (d + 1) * DAY)
        )
    weights = case.fairness_weights
    totals = weights.sum(axis=0)
    numerators = [
        int(np.abs(totals[k] * loads[:, k] - weights[:, k] * loads[:, k].sum()).sum())
        for k in (0, 1)
    ]
    balance = 0
    for p in case.people:
        for w in range(case.weeks):
            ded = sum(w * 7 <= d < (w + 1) * 7 and d % 7 < 5 for d in case.leave[p.id])
            ded += sum(w * 7 <= d < (w + 1) * 7 for d in rests[p.id])
            target = round((37.5 - 7.5 * ded) * p.contract * HOUR)
            balance += abs(int(weekly[p.id, w]) - target)
    return {
        "numeradores_reparto": numerators,
        "pesos_totales": totals.tolist(),
        "desigualdad_noches_h": numerators[0] / max(1, int(totals[0])) / HOUR,
        "desigualdad_fines_festivos_h": numerators[1] / max(1, int(totals[1])) / HOUR,
        "preferencias_incumplidas": len(requests),
        "desajuste_semanal_h": balance / HOUR,
        "horas_totales": int(weekly.sum()) / HOUR,
        "horas_nocturnas": int(loads[:, 0].sum()) / HOUR,
        "horas_fines_festivos": int(loads[:, 1].sum()) / HOUR,
    }


def quality_key(values):
    return (
        *values["numeradores_reparto"],
        values["preferencias_incumplidas"],
        values["desajuste_semanal_h"],
    )


def as_duties(lengths, roles):
    return [
        Duty(int(p), int(s), int(roles[p, s]), int(lengths[p, s]))
        for p, s in zip(*np.nonzero(lengths))
    ]


def pair_services(duties):
    groups = defaultdict(list)
    for a in duties:
        if a.role == 0:
            groups[a.slot, a.duration].append(a.person)
    return [
        {"turno": slot, "duracion": duration, "personas": people[i : i + 2]}
        for (slot, duration), people in sorted(groups.items())
        for i in range(0, len(people), 2)
    ]


def occupied_posts(duties):
    """Identifica un puesto estable durante cada intervalo completo de servicio."""
    records = []
    for slot in sorted({a.slot for a in duties}):
        services = sorted(
            (p for p in pair_services(duties) if p["turno"] == slot),
            key=lambda p: (-p["duracion"], p["personas"]),
        )
        for number, pair in enumerate(services, 1):
            records.append({**pair, "puesto": f"S{number}", "funcion": "servicios"})
        admins = sorted(
            (a for a in duties if a.slot == slot and a.role == 1),
            key=lambda a: (-a.duration, a.person),
        )
        for number, a in enumerate(admins, 1):
            records.append(
                {
                    "turno": slot,
                    "duracion": a.duration,
                    "personas": [a.person],
                    "puesto": f"A{number}",
                    "funcion": "administracion",
                }
            )
    return records


def export_result(path, case, duties, rests, metadata):
    audit = validate(case, duties, rests)
    result = {
        "caso": case.to_dict(),
        "asignaciones": [asdict(a) for a in duties],
        "descansos_festivos": rests,
        "puestos": occupied_posts(duties),
        "validacion": audit,
        "ejecucion": metadata,
        "metricas": metrics(case, duties, rests) if audit["valido"] else None,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
