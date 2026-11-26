import re
import json
import numpy as np
import urllib.parse
import urllib.request
from solarengine.physics import constants as c
from pathlib import Path
from datetime import datetime

BODIES = {
    "Sun": "10",
    "Mercury": "1",
    "Venus": "2",
    "Earth": "3",
    "Mars": "4",
    "Jupiter": "5",
    "Saturn": "6",
    "Uranus": "7",
    "Neptune": "8",
    "Pluto": "9"
}

BODIES_MOON = {
    "Sun": "10",
    "Mercury": "1",
    "Venus": "2",
    "Earth": "399",
    "Mars": "4",
    "Jupiter": "5",
    "Saturn": "6",
    "Uranus": "7",
    "Neptune": "8",
    "Pluto": "9",
    "Moon": "301"
}


def fetch_state(code: str, date: str) -> tuple[np.ndarray, np.ndarray, float]:
    """Положение (м) и скорость (м/с) тела на дату, относительно барицентра СС."""
    params = urllib.parse.urlencode({
        'format': 'json',
        'COMMAND': f"'{code}'",
        'EPHEM_TYPE': "'VECTORS'",
        'CENTER': "'500@0'",
        'TLIST': f"'{date}'",
        'OUT_UNITS': "'KM-S'",
        'REF_PLANE': "'ECLIPTIC'",
        'VEC_TABLE': "'2'"
    })
    url = "https://ssd.jpl.nasa.gov/api/horizons.api?" + params
    request = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(request, timeout=10) as response:
        data = json.loads(response.read().decode("utf-8"))
        text = data["result"]
        if "$$SOE" not in text:
            raise ValueError(f"Нет данных для {code} на {date}:\n{text}\n")
        soe_block = text.split("$$SOE")[1].split("$$EOE")[0].strip()
        
        pattern = re.compile(
            r"(?P<jdtdb>\d+\.\d+)\s*=\s*(?P<date>[^\n]+)\n"
            r"\s*X\s*=\s*(?P<X>[+-]?\d+\.\d+E[+-]\d+)\s*"
            r"Y\s*=\s*(?P<Y>[+-]?\d+\.\d+E[+-]\d+)\s*"
            r"Z\s*=\s*(?P<Z>[+-]?\d+\.\d+E[+-]\d+)\n"
            r"\s*VX\s*=\s*(?P<VX>[+-]?\d+\.\d+E[+-]\d+)\s*"
            r"VY\s*=\s*(?P<VY>[+-]?\d+\.\d+E[+-]\d+)\s*"
            r"VZ\s*=\s*(?P<VZ>[+-]?\d+\.\d+E[+-]\d+)"
        )

        records = []
        for match in pattern.finditer(soe_block):
            records.append({
                "jdtdb": float(match.group("jdtdb")),
                "date": match.group("date").strip(),
                "X": float(match.group("X")) * 1000,
                "Y": float(match.group("Y")) * 1000,
                "Z": float(match.group("Z")) * 1000,
                "VX": float(match.group("VX")) * 1000,
                "VY": float(match.group("VY")) * 1000,
                "VZ": float(match.group("VZ")) * 1000,
            })
        if len(records) != 1:
            raise ValueError(f"Непонятно, сколько записей нашлось: {len(records)}")
            
        rec = records[0]
        return np.array([rec["X"], rec["Y"], rec["Z"]]), np.array([rec["VX"], rec["VY"], rec["VZ"]]), rec["jdtdb"]

def download_initial_conditions(date: str, path: str, bodies_to_load=BODIES) -> None:
    """Скачать все тела и сохранить в JSON, чтобы дальше работать без интернета."""
    bodies = []
    for body in bodies_to_load.items():
        print(f"Загрузка {body[0]}...")
        pos, vel, jdtdb = fetch_state(body[1], date)
        bodies.append({
            "name": body[0],
            "code": body[1],
            "pos": pos.tolist(),
            "vel": vel.tolist()})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump({
            "source": "JPL Horizons API",
            "date": date,
            "jd_tdb": jdtdb,
            "time_scale": "TDB",
            "center": "500@0 (барицентр Солнечной системы)",
            "ref_plane": "ecliptic",
            "ref_system": "ICRF",
            "units": "m, m/s",
            "downloaded_at": datetime.today().isoformat(),
            "bodies": bodies
            }, 
            file, indent=2, ensure_ascii=False)
        
def load_initial_conditions(path) -> tuple[list, np.ndarray, np.ndarray]:
    if not Path(path).exists():
        raise FileNotFoundError(f"Файл {path} не найден.")
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)
        bodies = data["bodies"]
        names = [b["name"] for b in bodies]
        pos = np.array([b["pos"] for b in bodies], dtype=np.float64)
        vel = np.array([b["vel"] for b in bodies], dtype=np.float64)
        return names, pos, vel
    
def load_jd(path) -> float:
    if not Path(path).exists():
        raise FileNotFoundError(f"Файл {path} не найден.")
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)
        return data["jd_tdb"]
    
def load_date(path) -> str:
    if not Path(path).exists():
        raise FileNotFoundError(f"Файл {path} не найден.")
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)
        return data["date"]
    
def load_codes(path) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(f"Файл {path} не найден.")
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)
        return {b["name"]: b["code"] for b in data["bodies"]}

if __name__ == "__main__":
    date = "2026-11-21"
    path = f"data/solar_system_moon_{date}.json"
    if not Path(path).exists():
        download_initial_conditions(date, path, bodies_to_load=BODIES_MOON)
    names, pos, vel = load_initial_conditions(path)
    for i in range(len(names)):
        print(f"{names[i]:>8} {np.linalg.norm(pos[i])/c.AU:.2f} а.е. {np.linalg.norm(vel[i])/1000:.2f} км/с")
        
    print(f"Скачано и сохранено в {path}.")