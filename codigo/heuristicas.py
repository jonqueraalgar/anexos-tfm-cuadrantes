"""Búsqueda tabú y NSGA-II sobre asignaciones individuales modificables."""

from dataclasses import dataclass
from itertools import combinations
import random
import time

import numpy as np

from modelo import (
    MINIMO_POR_FUNCION,
    DAY,
    FULL,
    HOUR,
    Duty,
    as_duties,
    metrics,
    personal_errors,
    quality_key,
    validate,
    weekly_candidates,
    overlap,
    rest_errors,
)


@dataclass
class Schedule:
    lengths: np.ndarray
    roles: np.ndarray
    rests: dict

    def copy(self):
        return Schedule(
            self.lengths.copy(),
            self.roles.copy(),
            {i: list(v) for i, v in self.rests.items()},
        )

    def duties(self):
        return as_duties(self.lengths, self.roles)


def empty_schedule(case, rng):
    rests = {}
    for person in case.people:
        chosen = []
        for options in case.deductible_rest_options(person.id).values():
            chosen.append(rng.choice([day for day in options if day not in chosen]))
        rests[person.id] = chosen
    return Schedule(
        np.zeros((len(case.people), case.slots), dtype=np.int16),
        np.zeros((len(case.people), case.slots), dtype=np.int8),
        rests,
    )


def row_duties(state, person):
    return [
        Duty(person, int(s), int(state.roles[person, s]), int(state.lengths[person, s]))
        for s in np.flatnonzero(state.lengths[person])
    ]


def can_set(case, state, person, slot, role, length):
    if length and not case.available(Duty(person, slot, role, length)):
        return False
    duty = Duty(person, slot, role, length)
    if length and any(
        overlap(duty.start, duty.end, begin, end)
        for begin, end in getattr(case, "_initial_rest_windows", {}).get(person, ())
    ):
        return False
    old_length, old_role = state.lengths[person, slot], state.roles[person, slot]
    _, upper = case.hours_bounds(person, state.rests[person])
    if int(state.lengths[person].sum()) - int(old_length) + length > upper:
        return False
    # Reutiliza una comprobación solo si la fila completa y la propuesta son idénticas.
    cache = getattr(case, "_availability_cache", None)
    if cache is None:
        case._availability_cache = cache = {}
    key = (
        person,
        state.lengths[person].tobytes(),
        state.roles[person].tobytes(),
        tuple(state.rests[person]),
        slot,
        role,
        length,
    )
    if key in cache:
        return cache[key]
    state.lengths[person, slot], state.roles[person, slot] = length, role
    errors, _ = personal_errors(
        case, person, row_duties(state, person), state.rests[person], False
    )
    state.lengths[person, slot], state.roles[person, slot] = old_length, old_role
    if len(cache) > 20000:
        cache.clear()
    cache[key] = not errors
    return not errors


def hours_left(case, state):
    """Horas hasta el mínimo y margen hasta el máximo, en unidades de 7,5 minutos."""
    bounds = [case.hours_bounds(p.id, state.rests[p.id]) for p in case.people]
    lower, upper = np.asarray(bounds).T
    assigned = state.lengths.sum(axis=1)
    return lower - assigned, upper - assigned


def full_count(state, slot, role):
    return int(
        np.sum((state.lengths[:, slot] == FULL) & (state.roles[:, slot] == role))
    )


def candidates(case, state, slot, role, length, rng):
    available = [
        p.id
        for p in case.people
        if not state.lengths[p.id, slot]
        and can_set(case, state, p.id, slot, role, length)
    ]
    rng.shuffle(available)
    missing, _ = hours_left(case, state)
    available.sort(
        key=lambda i: (
            -int(slot >= 3 and state.lengths[i, slot - 3] > 0),
            -missing[i] + rng.random() * FULL * 2,
        )
    )
    return available


def cover(case, state, rng, deadline):
    slots = list(range(case.slots))
    slots.sort(key=lambda s: (s % 3 != 2, s))
    for slot in slots:
        if time.perf_counter() >= deadline:
            return
        for role in (0, 1):
            need = max(0, MINIMO_POR_FUNCION[role] - full_count(state, slot, role))
            if not need:
                continue
            options = candidates(case, state, slot, role, FULL, rng)
            take = need if len(options) >= need else 0
            if role == 0:
                available = min(need, len(options))
                take = available - available % 2
            for i in options[:take]:
                state.lengths[i, slot], state.roles[i, slot] = FULL, role


def add_extras(case, state, rng, deadline):
    """Añade refuerzos para quienes quedan bajo el mínimo. Una pareja entra y sale junta."""
    for _ in range(4):
        missing, room = hours_left(case, state)
        if not any(missing > 0) or time.perf_counter() >= deadline:
            return
        progress = False
        for slot in range(case.slots):
            if time.perf_counter() >= deadline:
                return
            minimum = (6 if slot % 3 == 1 else 5) * HOUR
            # Una persona mixta de refuerzo en administración puede acompañar a otra en servicios.
            for i in rng.sample(range(len(case.people)), len(case.people)):
                if missing[i] <= 0 or state.lengths[i, slot]:
                    continue
                partners = [
                    p.id for p in case.people if p.group == 2 and state.roles[p.id, slot] == 1
                    and minimum <= state.lengths[p.id, slot] <= room[i]
                ]
                rng.shuffle(partners)
                for j in partners:
                    length = int(state.lengths[j, slot])
                    if length == FULL and full_count(state, slot, 1) <= MINIMO_POR_FUNCION[1]:
                        continue
                    if can_set(case, state, i, slot, 0, length):
                        state.lengths[i, slot], state.roles[i, slot] = length, 0
                        state.roles[j, slot] = 0
                        missing[i] -= length
                        room[i] -= length
                        progress = True
                        break
            # Primero se pueden alargar refuerzos asignados, sin separar a una pareja.
            for role in (0, 1):
                for length in sorted(set(int(v) for v in state.lengths[:, slot] if 0 < v < FULL)):
                    ids = [i for i in range(len(case.people)) if state.lengths[i, slot] == length
                           and state.roles[i, slot] == role and room[i] > 0]
                    rng.shuffle(ids)
                    ids.sort(key=lambda i: -missing[i])
                    bundles = [[i] for i in ids] if role else [
                        ids[k:k + 2] for k in range(0, len(ids) - 1, 2)
                    ]
                    for bundle in bundles:
                        need = max(int(missing[i]) for i in bundle)
                        extra = min(FULL - length, need, *(int(room[i]) for i in bundle))
                        if extra > 0 and all(can_set(case, state, i, slot, role, length + extra)
                                             for i in bundle):
                            for i in bundle:
                                state.lengths[i, slot] += extra
                                missing[i] -= extra
                                room[i] -= extra
                            progress = True
            for role in rng.sample([0, 1], 2):
                ids = [i for i in range(len(case.people)) if room[i] >= minimum
                       and not state.lengths[i, slot] and case.available(Duty(i, slot, role, minimum))]
                rng.shuffle(ids)
                ids.sort(key=lambda i: -missing[i])
                used = set()
                for i in ids:
                    if i in used or missing[i] <= 0:
                        continue
                    partners = [None] if role else [j for j in ids if j != i and j not in used]
                    for partner in partners:
                        bundle = [i] if partner is None else [i, partner]
                        length = min(FULL, *(int(room[j]) for j in bundle))
                        if all(can_set(case, state, j, slot, role, length) for j in bundle):
                            for j in bundle:
                                state.lengths[j, slot], state.roles[j, slot] = length, role
                                missing[j] -= length
                                room[j] -= length
                            used.update(bundle)
                            progress = True
                            break
        if not progress:
            break


def trim_excess(case, state, rng):
    _, missing = hours_left(case, state)
    for i in rng.sample(range(len(case.people)), len(case.people)):
        if missing[i] >= 0:
            continue
        for s in rng.sample(
            list(np.flatnonzero(state.lengths[i])),
            int(np.count_nonzero(state.lengths[i])),
        ):
            s = int(s)
            role = int(state.roles[i, s])
            length = int(state.lengths[i, s])
            if role == 0:
                matches = [
                    j
                    for j in range(len(case.people))
                    if j != i
                    and state.roles[j, s] == 0
                    and state.lengths[j, s] == length
                    and missing[j] < 0
                ]
                if not matches:
                    continue
                bundle = [i, rng.choice(matches)]
            else:
                bundle = [i]
            if length == FULL and full_count(state, s, role) - len(bundle) < MINIMO_POR_FUNCION[role]:
                continue
            lower = (6 if s % 3 == 1 else 5) * HOUR
            reduction = min(length - lower, *(-int(missing[j]) for j in bundle))
            if all(-missing[j] >= length for j in bundle):
                reduction = length
            if reduction <= 0:
                continue
            for j in bundle:
                state.lengths[j, s] -= reduction
                missing[j] += reduction
            if missing[i] >= 0:
                break


def complete_with_mixed_partner(case, state, rng, deadline):
    """Ajusta dos servicios de una persona mixta para acompañar un refuerzo."""
    for i in rng.sample(range(len(case.people)), len(case.people)):
        missing, room = hours_left(case, state)
        if missing[i] <= 0 or case.people[i].group == 1:
            continue
        options = [
            (p.id, int(s))
            for p in case.people
            if p.group == 2 and p.id != i
            for s in np.flatnonzero(state.lengths[p.id])
            if state.roles[p.id, s] == 1
        ]
        rng.shuffle(options)
        for j, s in options:
            if time.perf_counter() >= deadline:
                return
            if state.lengths[i, s]:
                continue
            old = int(state.lengths[j, s])
            minimum = (6 if s % 3 == 1 else 5) * HOUR
            if old == FULL and full_count(state, s, 1) <= MINIMO_POR_FUNCION[1]:
                continue
            length = min(old, int(room[i]))
            if length < minimum or not can_set(case, state, i, s, 0, length):
                continue
            difference = old - length
            state.lengths[j, s] = length
            destinations = (
                [None]
                if not difference
                else [
                    int(t)
                    for t in np.flatnonzero(state.lengths[j])
                    if t != s
                    and state.roles[j, t] == 1
                    and state.lengths[j, t] + difference <= FULL
                ]
            )
            for t in destinations:
                if t is not None and not can_set(
                    case, state, j, t, 1, int(state.lengths[j, t]) + difference
                ):
                    continue
                state.roles[j, s] = 0
                state.lengths[i, s], state.roles[i, s] = length, 0
                if t is not None:
                    state.lengths[j, t] += difference
                break
            else:
                state.lengths[j, s] = old
                continue
            missing[i] -= length
            room[i] -= length
            if missing[i] <= 0:
                break


def repair_personal_rules(case, state, person, rng):
    duties = row_duties(state, person)
    for a in duties:
        if not case.available(a) or any(
            overlap(a.start, a.end, d * DAY, (d + 1) * DAY) for d in state.rests[person]
        ):
            state.lengths[person, a.slot] = 0
    history = [a for a in case.history if a.person == person]
    while True:
        duties = row_duties(state, person)
        errors, _ = rest_errors(history + duties)
        if not errors:
            break
        slots = [s for s in errors[0][1:3] if s >= 0]
        if not slots:
            raise ValueError("El historial contiene un descanso inválido.")
        state.lengths[person, rng.choice(slots)] = 0
    errors, _ = personal_errors(case, person, duties, state.rests[person], False)
    if any(
        e[0] in ("descanso_semanal", "secuencia_descansos_semanales") for e in errors
    ):
        # Para reparar descansos se elige la secuencia que retira menos horas.
        # La elección se vuelve a calcular sobre el cuadrante que se está evaluando.
        candidates = weekly_candidates(case, person, history, state.rests[person])
        states = [(0, [], tuple(case.previous_weekends[person]))]
        for options in candidates:
            following = {}
            for cost, selected, past in states:
                for day in options:
                    if selected and day < selected[-1] + 2:
                        continue
                    weekend = day % 7 == 5
                    if not any((*past[-2:], weekend)):
                        continue
                    removed = sum(
                        a.duration
                        for a in duties
                        if overlap(
                            a.start, a.end, day * DAY - 8 * HOUR, (day + 2) * DAY
                        )
                    )
                    trail = (*past[-1:], weekend)
                    key = day, trail
                    item = (cost + removed, selected + [day], trail)
                    if key not in following or item[0] < following[key][0]:
                        following[key] = item
            states = list(following.values())
        if states:
            _, selected, _ = min(states, key=lambda item: item[0])
            for a in duties:
                if any(
                    overlap(a.start, a.end, d * DAY - 8 * HOUR, (d + 2) * DAY)
                    for d in selected
                ):
                    state.lengths[person, a.slot] = 0


def move_extra_to_missing_post(case, state, rng, deadline):
    """Traslada refuerzos completos a turnos sin cubrir, conservando las horas."""
    for target in range(case.slots):
        for role in (0, 1):
            if full_count(state, target, role) >= MINIMO_POR_FUNCION[role]:
                continue
            take = 2 if role == 0 else 1
            sources = [
                s
                for s in range(case.slots)
                if s != target and full_count(state, s, role) >= MINIMO_POR_FUNCION[role] + take
            ]
            rng.shuffle(sources)
            for source in sources:
                if time.perf_counter() >= deadline:
                    return
                possible = [
                    i
                    for i in range(len(case.people))
                    if state.lengths[i, source] == FULL
                    and state.roles[i, source] == role
                    and not state.lengths[i, target]
                ]
                rng.shuffle(possible)
                members = []
                for i in possible:
                    state.lengths[i, source] = 0
                    allowed = can_set(case, state, i, target, role, FULL)
                    state.lengths[i, source] = FULL
                    if allowed:
                        members.append(i)
                    if len(members) == take:
                        break
                if len(members) < take:
                    continue
                for i in members:
                    state.lengths[i, source] = 0
                    state.lengths[i, target], state.roles[i, target] = FULL, role
                if full_count(state, target, role) >= MINIMO_POR_FUNCION[role]:
                    break


def repair(case, state, rng, deadline):
    for person in range(len(case.people)):
        if time.perf_counter() >= deadline:
            return state
        repair_personal_rules(case, state, person, rng)
    # Al cruzar filas pueden desaparecer compañeros. Se retiran los servicios impares
    # y después se busca cualquier compañero apto; no se conserva una pareja mensual.
    for s in range(case.slots):
        for length in set(int(v) for v in state.lengths[:, s] if v):
            ids = [
                i
                for i in range(len(case.people))
                if state.lengths[i, s] == length and state.roles[i, s] == 0
            ]
            if len(ids) % 2:
                state.lengths[rng.choice(ids), s] = 0
    trim_excess(case, state, rng)
    move_extra_to_missing_post(case, state, rng, deadline)
    cover(case, state, rng, deadline)
    add_extras(case, state, rng, deadline)
    complete_with_mixed_partner(case, state, rng, deadline)
    move_extra_to_missing_post(case, state, rng, deadline)
    return state


def evaluate(case, state):
    duties = state.duties()
    audit = validate(case, duties, state.rests)
    # La distancia de horas ayuda a reparar; solo el validador declara factibilidad.
    missing, room = hours_left(case, state)
    deficit = (np.maximum(missing, 0).sum() + np.maximum(-room, 0).sum()) / HOUR
    hard_errors = sum(e["regla"] != "jornada" for e in audit["errores"])
    penalty = hard_errors * (len(case.people) * case.slots * FULL / HOUR + 1) + deficit
    quality = quality_key(metrics(case, duties, state.rests))
    return (penalty, *quality), audit["valido"]


def mutate(case, parent, rng, deadline, repair_changes=False):
    child = parent.copy()
    n, slots = child.lengths.shape
    operation = rng.randrange(8)
    if operation == 0:
        # Intercambia identidades en uno o varios turnos. Cambian los compañeros.
        i, j = rng.sample(range(n), 2)
        selected = rng.sample(range(slots), rng.choice([1, 2, 3]))
        for s in selected:
            child.lengths[i, s], child.lengths[j, s] = (
                child.lengths[j, s],
                child.lengths[i, s],
            )
            child.roles[i, s], child.roles[j, s] = child.roles[j, s], child.roles[i, s]
    elif operation == 1:
        i = rng.randrange(n)
        occupied = list(np.flatnonzero(child.lengths[i]))
        if occupied:
            s = int(rng.choice(occupied))
            t = rng.randrange(slots)
            if not child.lengths[i, t]:
                child.lengths[i, t], child.roles[i, t] = (
                    child.lengths[i, s],
                    child.roles[i, s],
                )
                child.lengths[i, s] = 0
    elif operation == 2:
        i, s = rng.randrange(n), rng.randrange(slots)
        if child.lengths[i, s]:
            child.lengths[i, s] = rng.choice(
                [0, *range((6 if s % 3 == 1 else 5) * HOUR, FULL + 1)]
            )
        else:
            child.lengths[i, s] = rng.randint((6 if s % 3 == 1 else 5) * HOUR, FULL)
            child.roles[i, s] = (
                rng.randrange(2) if case.people[i].group == 2 else case.people[i].group
            )
    elif operation == 3:
        ids = [p.id for p in case.people if p.group == 2]
        i = rng.choice(ids)
        s = rng.randrange(slots)
        if child.lengths[i, s]:
            child.roles[i, s] = 1 - child.roles[i, s]
    elif operation == 4:
        i = rng.randrange(n)
        options = list(case.deductible_rest_options(i).values())
        if options:
            k = rng.randrange(len(options))
            child.rests[i][k] = rng.choice(
                [
                    d
                    for d in options[k]
                    if d not in child.rests[i][:k] + child.rests[i][k + 1 :]
                ]
            )
    elif operation == 5:
        # Retirada de una franja para reconstruir su cobertura con otras personas.
        s = rng.randrange(slots)
        child.lengths[:, s] = 0
    elif operation == 6:
        # Reabre asignaciones de personas con horas pendientes para poder cambiar
        # conjuntamente servicios, duración y compañeros al reconstruir.
        pending = [i for i, value in enumerate(hours_left(case, child)[0]) if value > 0]
        i = rng.choice(pending or list(range(n)))
        occupied = list(np.flatnonzero(child.lengths[i]))
        for raw_slot in rng.sample(occupied, min(len(occupied), rng.randint(1, 3))):
            s = int(raw_slot)
            length = int(child.lengths[i, s])
            role = int(child.roles[i, s])
            child.lengths[i, s] = 0
            if role == 0:
                partners = [
                    j
                    for j in range(n)
                    if child.lengths[j, s] == length and child.roles[j, s] == 0
                ]
                if partners:
                    child.lengths[rng.choice(partners), s] = 0
    else:
        # Intercambio de dos servicios de igual duración: mantiene las horas
        # y la cobertura, pero puede mejorar noches, festivos o preferencias.
        i, j = rng.sample(range(n), 2)
        left = [
            int(s) for s in np.flatnonzero(child.lengths[i]) if not child.lengths[j, s]
        ]
        right = [
            int(s) for s in np.flatnonzero(child.lengths[j]) if not child.lengths[i, s]
        ]
        options = [
            (s, t)
            for s in left
            for t in right
            if child.lengths[i, s] == child.lengths[j, t]
            and case.available(
                Duty(j, s, int(child.roles[i, s]), int(child.lengths[i, s]))
            )
            and case.available(
                Duty(i, t, int(child.roles[j, t]), int(child.lengths[j, t]))
            )
        ]
        if options:
            s, t = rng.choice(options)
            for slot in (s, t):
                child.lengths[i, slot], child.lengths[j, slot] = (
                    child.lengths[j, slot],
                    child.lengths[i, slot],
                )
                child.roles[i, slot], child.roles[j, slot] = (
                    child.roles[j, slot],
                    child.roles[i, slot],
                )
    if repair_changes:
        repair(case, child, rng, deadline)
    return child, (
        child.lengths.tobytes(),
        child.roles.tobytes(),
        tuple(tuple(v) for v in child.rests.values()),
    )


def initial_rest_windows(case, state, rng):
    """Elige fechas para el primer intento; la búsqueda posterior puede cambiarlas."""
    occupied = np.zeros((3, case.days + 2), dtype=int)
    windows = {}
    for person in rng.sample(case.people, len(case.people)):
        i = person.id
        past = list(case.previous_weekends[i])
        selected = []
        for w in range(case.weeks):
            saturday = w * 7 + 5
            prefer_weekend = (
                not any(past[-2:])
                or {saturday, saturday + 1} <= case.leave[i]
                or rng.random() < 1 / 3
            )
            if prefer_weekend:
                options = list(case.deductible_rest_options(i).values())
                for k, day in enumerate(state.rests[i]):
                    if day in (saturday, saturday + 1):
                        alternatives = [
                            d
                            for d in options[k]
                            if d not in (saturday, saturday + 1)
                            and d not in state.rests[i][:k] + state.rests[i][k + 1 :]
                        ]
                        if alternatives:
                            state.rests[i][k] = rng.choice(alternatives)
            candidates = weekly_candidates(
                case, i, [a for a in case.history if a.person == i], state.rests[i]
            )[w]
            candidates = [
                d
                for d in candidates
                if (not selected or d >= selected[-1] + 2)
                and (any(past[-2:]) or d % 7 == 5)
            ]
            if not candidates:
                return {}
            rng.shuffle(candidates)
            candidates.sort(
                key=lambda d: (
                    sum(day not in case.leave[i] for day in (d, d + 1)),
                    int((d % 7 == 5) != prefer_weekend),
                    int(occupied[person.group, d : d + 2].sum()),
                )
            )
            day = candidates[0]
            selected.append(day)
            past.append(day % 7 == 5)
            occupied[person.group, day : day + 2] += 1
        windows[i] = [(d * DAY - 8 * HOUR, (d + 2) * DAY) for d in selected]
    return windows


def construct_once(case, rng, deadline):
    state = empty_schedule(case, rng)
    case._initial_rest_windows = initial_rest_windows(case, state, rng)
    try:
        repair(case, state, rng, deadline)
    finally:
        del case._initial_rest_windows
    # Desde aquí solo rigen las reglas del caso; no se conservan fechas semanales fijas.
    return repair(case, state, rng, deadline)


def construct(case, rng, deadline, attempts=5):
    best = None
    best_key = None
    for _ in range(attempts):
        if best is not None and time.perf_counter() >= deadline:
            break
        state = construct_once(case, rng, deadline)
        key, valid = evaluate(case, state)
        if best_key is None or key < best_key:
            best, best_key = state, key
        if valid:
            break
    return best


def tabu(
    case,
    seed,
    limit=1800,
    iterations=150,
    neighbors=12,
    tenure=12,
    stagnation=40,
    repair_probability=0.15,
    on_valid=None,
    origin=None,
):
    started = time.perf_counter() if origin is None else origin
    deadline = started + limit
    rng = random.Random(seed)
    current = construct(case, rng, deadline)
    current_key, valid = evaluate(case, current)
    best, best_key = current.copy(), current_key
    first = time.perf_counter() - started if valid else None
    if valid and on_valid:
        on_valid(current.duties(), current.rests)
    history = [
        {
            "iteracion": 0,
            "segundos": time.perf_counter() - started,
            "clave": list(best_key),
        }
    ]
    forbidden = {}
    idle = 0
    steps = 0
    stop = "iteraciones"
    for step in range(1, iterations + 1):
        if time.perf_counter() >= deadline or idle >= stagnation:
            break
        choices = []
        for _ in range(neighbors):
            if time.perf_counter() >= deadline:
                break
            child, move = mutate(
                case,
                current,
                rng,
                deadline,
                repair_changes=rng.random() < repair_probability,
            )
            key, valid = evaluate(case, child)
            if valid and first is None:
                first = time.perf_counter() - started
            if valid and on_valid:
                on_valid(child.duties(), child.rests)
            if forbidden.get(move, 0) < step or key < best_key:
                choices.append((key, move, child))
        if not choices:
            stop = "sin_vecinos_admisibles_en_la_muestra"
            break
        key, move, current = min(choices, key=lambda item: item[0])
        forbidden[move] = step + tenure
        forbidden = {k: v for k, v in forbidden.items() if v >= step}
        steps = step
        idle += 1
        if key < best_key:
            best, best_key = current.copy(), key
            idle = 0
            history.append(
                {
                    "iteracion": step,
                    "segundos": time.perf_counter() - started,
                    "clave": list(key),
                }
            )
    elapsed = time.perf_counter() - started
    return (
        best.duties(),
        best.rests,
        {
            "metodo": "Tabu",
            "semilla": seed,
            "segundos": elapsed,
            "primera_factible_s": first,
            "limite_s": limit,
            "iteraciones": steps,
            "parametros": {
                "iteraciones": iterations,
                "vecinos": neighbors,
                "tenencia": tenure,
                "sin_mejora": stagnation,
                "probabilidad_reparacion": repair_probability,
            },
            "historia": history,
            "valido_en_plazo": best_key[0] == 0 and elapsed <= limit,
            "parada": (
                "tiempo"
                if elapsed >= limit
                else "sin_mejora" if idle >= stagnation else stop
            ),
        },
    )


def dominates(a, b):
    if a[0] != b[0]:
        return a[0] < b[0]
    return all(x <= y for x, y in zip(a[1:], b[1:])) and any(
        x < y for x, y in zip(a[1:], b[1:])
    )


def fronts(keys):
    pending = set(range(len(keys)))
    result = []
    while pending:
        front = [
            i
            for i in pending
            if not any(dominates(keys[j], keys[i]) for j in pending if i != j)
        ]
        result.append(front)
        pending.difference_update(front)
    return result


def crowding(front, keys):
    distance = {i: 0.0 for i in front}
    if len(front) <= 2:
        return {i: float("inf") for i in front}
    for k in range(1, len(keys[0])):
        ordered = sorted(front, key=lambda i: keys[i][k])
        lo, hi = keys[ordered[0]][k], keys[ordered[-1]][k]
        if hi == lo:
            continue
        distance[ordered[0]] = distance[ordered[-1]] = float("inf")
        for a, b, c in zip(ordered, ordered[1:], ordered[2:]):
            distance[b] += (keys[c][k] - keys[a][k]) / (hi - lo)
    return distance


def environmental_selection(population, keys, size):
    selected = []
    rank = {}
    distance = {}
    for r, front in enumerate(fronts(keys)):
        dist = crowding(front, keys)
        rank.update({i: r for i in front})
        distance.update(dist)
        selected.extend(sorted(front, key=lambda i: -dist[i])[: size - len(selected)])
        if len(selected) == size:
            break
    return [population[i] for i in selected], [keys[i] for i in selected]


def nsga2(
    case,
    seed,
    limit=1800,
    population_size=16,
    generations=30,
    stagnation=10,
    repair_probability=0.5,
    crossover_probability=0.9,
    on_valid=None,
    origin=None,
):
    started = time.perf_counter() if origin is None else origin
    deadline = started + limit
    rng = random.Random(seed)
    population = []
    keys = []
    first = None
    archive = []

    def remember(state, key):
        if key[0] != 0:
            return
        if on_valid:
            on_valid(state.duties(), state.rests)
        if any(old == key or dominates(old, key) for old, _, _ in archive):
            return
        archive[:] = [
            (old, prior, stamp)
            for old, prior, stamp in archive
            if not dominates(key, old)
        ]
        archive.append((key, state.copy(), time.perf_counter() - started))

    for _ in range(population_size):
        if time.perf_counter() >= deadline:
            break
        state = construct(case, rng, deadline, attempts=5 if not population else 1)
        key, valid = evaluate(case, state)
        population.append(state)
        keys.append(key)
        remember(state, key)
        if valid and first is None:
            first = time.perf_counter() - started
    best_index = min(range(len(keys)), key=lambda i: keys[i])
    best = population[best_index].copy()
    best_key = keys[best_index]
    history = [
        {
            "generacion": 0,
            "segundos": time.perf_counter() - started,
            "clave": list(best_key),
        }
    ]
    idle = 0
    steps = 0
    for generation in range(1, generations + 1):
        if time.perf_counter() >= deadline or idle >= stagnation:
            break
        ranks = {}
        distances = {}
        for rank, front in enumerate(fronts(keys)):
            ranks.update({i: rank for i in front})
            distances.update(crowding(front, keys))

        def tournament():
            a, b = rng.sample(range(len(population)), 2)
            return population[min((a, b), key=lambda i: (ranks[i], -distances[i]))]

        offspring = []
        child_keys = []
        for _ in range(len(population)):
            if time.perf_counter() >= deadline:
                break
            a, b = tournament(), tournament()
            child = a.copy()
            if rng.random() < crossover_probability:
                for i in range(len(case.people)):
                    if rng.random() < 0.5:
                        child.lengths[i] = b.lengths[i]
                        child.roles[i] = b.roles[i]
                        child.rests[i] = list(b.rests[i])
            child, _ = mutate(
                case,
                child,
                rng,
                deadline,
                repair_changes=rng.random() < repair_probability,
            )
            key, valid = evaluate(case, child)
            offspring.append(child)
            child_keys.append(key)
            remember(child, key)
            if valid and first is None:
                first = time.perf_counter() - started
        population, keys = environmental_selection(
            population + offspring, keys + child_keys, len(population)
        )
        index = min(range(len(keys)), key=lambda i: keys[i])
        steps = generation
        idle += 1
        if keys[index] < best_key:
            best, best_key = population[index].copy(), keys[index]
            idle = 0
            history.append(
                {
                    "generacion": generation,
                    "segundos": time.perf_counter() - started,
                    "clave": list(best_key),
                }
            )
    if archive:
        best_key, best, _ = min(archive, key=lambda item: item[0])
    alternatives = [
        {
            "asignaciones": [vars(a) for a in state.duties()],
            "descansos_festivos": state.rests,
            "clave": list(key),
            "validado_s": stamp,
        }
        for key, state, stamp in archive
    ]
    elapsed = time.perf_counter() - started
    return (
        best.duties(),
        best.rests,
        {
            "metodo": "NSGA-II",
            "semilla": seed,
            "segundos": elapsed,
            "primera_factible_s": first,
            "limite_s": limit,
            "generaciones": steps,
            "parametros": {
                "poblacion": population_size,
                "generaciones": generations,
                "sin_mejora": stagnation,
                "probabilidad_reparacion": repair_probability,
                "probabilidad_cruce": crossover_probability,
            },
            "historia": history,
            "alternativas": alternatives,
            "valido_en_plazo": best_key[0] == 0 and elapsed <= limit,
            "parada": (
                "tiempo"
                if elapsed >= limit
                else "sin_mejora" if idle >= stagnation else "generaciones"
            ),
        },
    )
