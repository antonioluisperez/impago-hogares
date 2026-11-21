"""Descarga los ficheros longitudinales de la Encuesta de Condiciones de Vida del INE.

Microdatos anonimizados de descarga libre. Condición de uso, citar al INE como fuente (www.ine.es).
Cada zip trae cuatro ficheros, D (datos básicos del hogar), H (hogar), R (registro de personas) y P (personas de 16 o más años).
"""
import io
import urllib.request
import zipfile

from config import DATA_RAW, INE_BASE, PERIODOS


def main() -> None:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    for periodo in PERIODOS:
        destino = DATA_RAW / periodo
        if destino.exists() and any(destino.glob("*.tab")):
            print(f"ya existe {periodo}")
            continue
        destino.mkdir(exist_ok=True)
        url = f"{INE_BASE}/periodo_{periodo}.zip"
        print(f"descargando {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as r:
            exterior = zipfile.ZipFile(io.BytesIO(r.read()))
        # El zip exterior contiene un zip por fichero (D, H, R, P) con versiones CSV, R, SAS, SPSS y STATA
        for nombre in exterior.namelist():
            if not nombre.lower().endswith(".zip") or "disreg" in nombre.lower():
                continue
            interior = zipfile.ZipFile(io.BytesIO(exterior.read(nombre)))
            for f in interior.namelist():
                base = f.split("/")[-1]
                # Según el año el INE lo publica como .tab o como .csv, siempre separado por tabuladores
                if base.startswith("ECV_L") and base.lower().endswith((".tab", ".csv")):
                    (destino / (base.rsplit(".", 1)[0] + ".tab")).write_bytes(interior.read(f))
        print(f"  {sorted(p.name for p in destino.glob('*.tab'))}")


if __name__ == "__main__":
    main()
