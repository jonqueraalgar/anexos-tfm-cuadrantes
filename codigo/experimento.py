"""Ejecución secuencial, registro y comprobación del lote de comparación."""

from collections import Counter
from datetime import datetime, timezone
import base64
import hashlib
from html import escape
import importlib.metadata
import importlib
import json
import lzma
import multiprocessing as mp
import os
from pathlib import Path
import platform
import random
import time
import traceback
import uuid

from modelo import JORNADA_CUATRO_SEMANAS, Duty, export_result, make_case, metrics, quality_key, validate

METHODS = ("CP-SAT", "Tabu", "NSGA-II")
SEEDS = tuple(range(211, 221))


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def data_hash(data):
    normalized = json.loads(json.dumps(data))
    return hashlib.sha256(json.dumps(normalized, sort_keys=True).encode()).hexdigest()


def publish_record(label, key, data):
    from IPython.display import display

    packed = base64.b64encode(
        lzma.compress(json.dumps(data, ensure_ascii=False).encode())
    ).decode()
    display(
        {
            "text/plain": label,
            "text/html": f"<p>{escape(label)}</p>",
            "application/json": {key: packed},
        },
        raw=True,
    )


def new_attempt(root):
    protocol = Path(root) / "protocolo.json"
    return {
        "id": uuid.uuid4().hex,
        "origin": time.perf_counter(),
        "inicio_utc": datetime.now(timezone.utc).isoformat(),
        "protocolo_sha256": (
            hashlib.sha256(protocol.read_bytes()).hexdigest()
            if protocol.exists()
            else "piloto"
        ),
    }


def read_checkpoint(path, attempt, case, limit):
    accepted = []
    for candidate in (path, path.with_suffix(".previous.json")):
        if not candidate.exists():
            continue
        saved = json.loads(candidate.read_text(encoding="utf-8"))
        if (
            saved.get("intento") == attempt["id"]
            and saved.get("protocolo_sha256") == attempt["protocolo_sha256"]
            and saved.get("caso_sha256") == data_hash(case.to_dict())
            and 0 <= saved.get("guardado_s", limit + 1) <= limit
        ):
            accepted.append(saved)
    return min(accepted, key=lambda item: tuple(item["clave"])) if accepted else None


def finish_run(target, case, duties, rests, metadata, checkpoint, attempt, limit):
    saved = read_checkpoint(checkpoint, attempt, case, limit)
    metadata.update(
        intento=attempt["id"],
        protocolo_sha256=attempt["protocolo_sha256"],
        inicio_utc=attempt["inicio_utc"],
        limite_total_s=limit,
        valido_en_plazo=bool(saved),
        primera_factible_s=None,
    )
    if saved:
        duties = [Duty(**a) for a in saved["asignaciones"]]
        rests = {int(i): days for i, days in saved["descansos_festivos"].items()}
        metadata.update(
            primera_factible_s=saved["primera_factible_s"],
            disponible_s=saved["guardado_s"],
            seleccion="mejor_cuadrante_guardado",
            cuadrante_sha256=data_hash(
                {
                    "asignaciones": saved["asignaciones"],
                    "descansos_festivos": saved["descansos_festivos"],
                }
            ),
        )
    if duties is None:
        result = {
            "caso": case.to_dict(),
            "ejecucion": metadata,
            "validacion": {"valido": False, "errores": []},
            "metricas": None,
        }
        save_json(target, result)
    else:
        result = export_result(target, case, duties, rests, metadata)
        if saved and not result["validacion"]["valido"]:
            raise RuntimeError(
                "El candidato guardado no supera la comprobación de cierre."
            )
    elapsed = time.perf_counter() - attempt["origin"]
    if metadata.get("alternativas"):
        metadata["archivo_alternativas_guardado_s"] = elapsed
        if elapsed > limit:
            metadata["alternativas_fuera_de_plazo"] = len(metadata.pop("alternativas"))
    if not saved:
        result["metricas"] = None
    metadata.update(
        segundos_totales=elapsed, fin_utc=datetime.now(timezone.utc).isoformat()
    )
    save_json(target, result)
    return result


def digest_sources(directory):
    names = (
        "modelo.py",
        "heuristicas.py",
        "cp_directo.py",
        "experimento.py",
    )
    return {
        name: hashlib.sha256((Path(directory) / name).read_bytes()).hexdigest()
        for name in names
    }


def jobs():
    plan = []
    for month in (2, 5, 11):
        for level in range(3):
            for seed in SEEDS:
                methods = list(METHODS)
                random.Random(seed + 100 * month + 10 * level).shuffle(methods)
                plan.extend((month, level, seed, method) for method in methods)
    return plan


def worker(root, month, level, seed, method, parameters, limit, attempt=None):
    attempt = attempt or new_attempt(root)
    started = attempt["origin"]
    # Cada ejecución usa un proceso y una CPU; las tres soluciones comparten ese límite.
    if hasattr(os, "sched_getaffinity"):
        allowed = os.sched_getaffinity(0)
        os.sched_setaffinity(0, {min(allowed)})
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import modelo, heuristicas, cp_directo

    for module in (modelo, heuristicas, cp_directo):
        importlib.reload(module)
    from modelo import Duty, export_result, make_case, metrics, quality_key, validate
    from cp_directo import solve
    from heuristicas import tabu, nsga2

    solvers = {"CP-SAT": solve, "Tabu": tabu, "NSGA-II": nsga2}
    case = make_case(month, level)
    target = Path(root) / "resultados" / f"{case.name}_{seed}_{method}.json"
    checkpoint = Path(root) / "puntos_control" / target.name
    checkpoint.unlink(missing_ok=True)
    checkpoint.with_suffix(".previous.json").unlink(missing_ok=True)
    best_key = None
    first_saved = None

    def save_candidate(duties, rests):
        nonlocal best_key, first_saved
        key = quality_key(metrics(case, duties, rests))
        if best_key is not None and key >= best_key:
            return
        audit = validate(case, duties, rests)
        if not audit["valido"]:
            raise RuntimeError("Se intentó guardar un cuadrante no válido.")
        elapsed = time.perf_counter() - started
        if elapsed >= limit:
            return
        previous = read_checkpoint(checkpoint, attempt, case, limit)
        if previous:
            save_json(checkpoint.with_suffix(".previous.json"), previous)
        payload = {
            "asignaciones": [vars(a) for a in duties],
            "descansos_festivos": rests,
            "clave": list(key),
            "validado_s": elapsed,
            "intento": attempt["id"],
            "protocolo_sha256": attempt["protocolo_sha256"],
            "caso_sha256": data_hash(case.to_dict()),
        }
        save_json(checkpoint, payload)
        payload["guardado_s"] = time.perf_counter() - started
        if first_saved is None:
            first_saved = payload["guardado_s"]
        payload["primera_factible_s"] = first_saved
        save_json(checkpoint, payload)
        best_key = key

    try:
        duties, rests, metadata = solvers[method](
            case,
            seed,
            limit=limit - 5,
            origin=started,
            on_valid=save_candidate,
            **parameters[method],
        )
        if validate(case, duties, rests)["valido"]:
            save_candidate(duties, rests)
        metadata.update(
            parametros=parameters[method], afinidad_cpu=sorted(os.sched_getaffinity(0)),
            memoria_kib=int(Path("/proc/meminfo").read_text().splitlines()[0].split()[1])
        )
        finish_run(target, case, duties, rests, metadata, checkpoint, attempt, limit)
    except Exception:
        metadata = {
            "metodo": method,
            "semilla": seed,
            "parada": "error",
            "error": traceback.format_exc(),
        }
        finish_run(target, case, None, None, metadata, checkpoint, attempt, limit)
        raise


def run_batch(
    root, parameters, limit=1800, resume=True, plan=None, source_directory=None, metodo=None
):
    root = Path(root)
    (root / "resultados").mkdir(parents=True, exist_ok=True)
    plan = jobs() if plan is None else list(plan)
    from modelo import MINIMO_POR_FUNCION

    protocol = {
        "jornada_cuatro_semanas": JORNADA_CUATRO_SEMANAS,
        "personas_por_turno_completo": {
            "servicios": MINIMO_POR_FUNCION[0],
            "administracion": MINIMO_POR_FUNCION[1],
        },
        "plantilla": {"servicios": 24, "administracion": 7, "mixto": 9},
        "casos_sha256": {f"{m:02d}_{l}": data_hash(make_case(m, l).to_dict())
                         for m, l in sorted({(m, l) for m, l, _, _ in plan})},
        "escenarios": sorted({(m, l) for m, l, _, _ in plan}),
        "semillas": sorted({s for _, _, s, _ in plan}),
        "metodos": list(METHODS),
        "parametros": parameters,
        "limite_s": limit,
        "orden": plan,
        "codigo_sha256": digest_sources(source_directory or root),
        "python": platform.python_version(),
        "plataforma": platform.platform(),
        "paquetes": {
            name: importlib.metadata.version(name) for name in ("ortools", "numpy")
        },
        "cpu": next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "memoria_gib": round(int(Path("/proc/meminfo").read_text().splitlines()[0].split()[1]) / 1048576, 1),
        "afinidad_disponible": sorted(os.sched_getaffinity(0)),
    }
    protocol_file = root / "protocolo.json"
    if protocol_file.exists():
        old = json.loads(protocol_file.read_text(encoding="utf-8"))
        protocol = json.loads(json.dumps(protocol))
        for key in (
            "orden",
            "jornada_cuatro_semanas",
            "personas_por_turno_completo",
            "plantilla",
            "casos_sha256",
            "parametros",
            "limite_s",
            "codigo_sha256",
            "python",
            "plataforma",
            "paquetes",
            "cpu",
            "memoria_gib",
            "afinidad_disponible",
        ):
            if old[key] != protocol[key]:
                raise RuntimeError(
                    f"El protocolo cambió ({key}); no se mezclarán resultados."
                )
    else:
        protocol_file.write_text(
            json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    if metodo is not None:
        if metodo not in METHODS:
            raise ValueError(f"Solución desconocida: {metodo}")
        plan = [job for job in plan if job[3] == metodo]
    total = len(plan)
    publish_record(
        f"Protocolo de {total} ejecuciones.", "protocolo_xz_base64", protocol
    )
    context = mp.get_context("fork")
    for number, (month, level, seed, method) in enumerate(plan, 1):
        path = root / "resultados" / f"{month:02d}_{level}_{seed}_{method}.json"
        if path.exists() and resume:
            result = json.loads(path.read_text(encoding="utf-8"))
            publish_record(
                f"{number}/{total} {month:02d}_{level} {method} {seed}: registro existente",
                "registro_xz_base64",
                result,
            )
            continue
        attempt = new_attempt(root)
        process = context.Process(
            target=worker,
            args=(root, month, level, seed, method, parameters, limit, attempt),
        )
        process.start()
        process.join(max(0, limit - (time.perf_counter() - attempt["origin"])))
        interrupted = process.is_alive()
        if process.is_alive():
            process.terminate()
            process.join(5)
            if process.is_alive():
                process.kill()
                process.join()
            case = make_case(month, level)
            checkpoint = root / "puntos_control" / path.name
            metadata = {"metodo": method, "semilla": seed, "parada": "limite_total"}
            finish_run(path, case, None, None, metadata, checkpoint, attempt, limit)
        if not path.exists():
            raise RuntimeError(
                f"La ejecución {number} terminó sin registro; código {process.exitcode}."
            )
        result = json.loads(path.read_text(encoding="utf-8"))
        metadata = result["ejecucion"]
        if process.exitcode and not interrupted and metadata["parada"] != "error":
            raise RuntimeError(
                f"El proceso terminó con código {process.exitcode}; revisar {path.name}."
            )
        line = (
            f"{number}/{total} {month:02d}_{level} {method} {seed}: "
            f"válido={metadata['valido_en_plazo']} {metadata['segundos_totales']:.2f} s "
            f"({metadata['parada']})"
        )
        publish_record(line, "registro_xz_base64", result)
        if metadata["parada"] == "error":
            raise RuntimeError(metadata["error"])
    return audit_batch(root, expected_jobs=plan)


def audit_batch(root, expected_jobs=None):
    root = Path(root)
    counts = Counter()
    seen = set()
    errors = []
    protocol_hash = hashlib.sha256((root / "protocolo.json").read_bytes()).hexdigest()
    for path in sorted((root / "resultados").glob("*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        metadata = result["ejecucion"]
        name = result["caso"]["name"]
        if metadata.get("protocolo_sha256") != protocol_hash:
            errors.append(f"Protocolo distinto: {path.name}")
        if metadata["parada"] == "error":
            errors.append(f"Error de ejecución: {path.name}")
        month, level = map(int, name.split("_"))
        key = (month, level, metadata["semilla"], metadata["metodo"])
        if key in seen:
            errors.append(f"Registro repetido: {key}")
        seen.add(key)
        counts[metadata["metodo"] + "_intentos"] += 1
        if "asignaciones" in result:
            case = make_case(month, level)
            if result["caso"] != json.loads(json.dumps(case.to_dict())):
                errors.append(f"Datos de entrada diferentes del caso: {path.name}")
            duties = [Duty(**a) for a in result["asignaciones"]]
            rests = {int(i): days for i, days in result["descansos_festivos"].items()}
            audit = validate(case, duties, rests)
            if audit["valido"] != result["validacion"]["valido"]:
                errors.append(f"Validación incoherente: {path.name}")
            if metadata["valido_en_plazo"] and not audit["valido"]:
                errors.append(f"Salida aceptada con incumplimientos: {path.name}")
            expected = (
                metrics(case, duties, rests) if metadata["valido_en_plazo"] else None
            )
            if result["metricas"] != expected:
                errors.append(f"Métricas distintas: {path.name}")
            if metadata["valido_en_plazo"]:
                first = metadata.get("primera_factible_s")
                saved = metadata.get("disponible_s")
                if (
                    first is None
                    or saved is None
                    or not 0 <= first <= saved <= metadata["limite_total_s"]
                ):
                    errors.append(
                        f"Disponibilidad fuera de plazo o sin evidencia: {path.name}"
                    )
                actual_hash = data_hash(
                    {
                        "asignaciones": result["asignaciones"],
                        "descansos_festivos": result["descansos_festivos"],
                    }
                )
                if actual_hash != metadata.get("cuadrante_sha256"):
                    errors.append(f"Huella del cuadrante distinta: {path.name}")
            alternatives = metadata.get("alternativas", [])
            alternative_keys = []
            for alternative in alternatives:
                alternative_duties = [Duty(**a) for a in alternative["asignaciones"]]
                alternative_rests = {
                    int(i): days
                    for i, days in alternative["descansos_festivos"].items()
                }
                if not validate(case, alternative_duties, alternative_rests)["valido"]:
                    errors.append(f"Alternativa no válida: {path.name}")
                key = (
                    0,
                    *quality_key(metrics(case, alternative_duties, alternative_rests)),
                )
                if list(key) != alternative["clave"]:
                    errors.append(f"Métricas de alternativa distintas: {path.name}")
                if (
                    not 0
                    <= alternative.get("validado_s", -1)
                    <= metadata.get("archivo_alternativas_guardado_s", -1)
                    <= metadata["limite_total_s"]
                ):
                    errors.append(f"Alternativa fuera de plazo: {path.name}")
                alternative_keys.append(key)
            if len(set(alternative_keys)) != len(alternative_keys):
                errors.append(f"Alternativas con objetivos duplicados: {path.name}")
            for i, a in enumerate(alternative_keys):
                if any(
                    all(x <= y for x, y in zip(b, a))
                    and any(x < y for x, y in zip(b, a))
                    for j, b in enumerate(alternative_keys)
                    if i != j
                ):
                    errors.append(f"Alternativa dominada en el archivo: {path.name}")
                    break
            if (
                alternative_keys
                and metadata["valido_en_plazo"]
                and min(alternative_keys)[1:] != quality_key(expected)
            ):
                errors.append(f"La salida no es la preferida del archivo: {path.name}")
        elif metadata["valido_en_plazo"]:
            errors.append(f"Salida aceptada sin asignaciones: {path.name}")
        counts[metadata["metodo"] + "_validos"] += bool(metadata["valido_en_plazo"])
    expected = set(jobs() if expected_jobs is None else expected_jobs)
    missing = expected - seen
    unexpected = seen - expected
    if missing:
        errors.append(f"Faltan {len(missing)} ejecuciones.")
    if unexpected:
        errors.append(f"Hay {len(unexpected)} ejecuciones ajenas al protocolo.")
    summary = {"registros": len(seen), "conteos": dict(counts), "errores": errors}
    (root / "auditoria.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if errors:
        raise RuntimeError("\n".join(errors))
    return summary
