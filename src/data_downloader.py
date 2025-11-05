import os
import requests
import zipfile

URL = "https://www.dropbox.com/scl/fi/vrmmnaip8217w7lbbc6kh/Detection.zip?rlkey=1wqa2ci00rkkw45ye3g5ke07v&st=bxwjbv33&dl=1" #falta agregar licencia, solo se hizo por automatización y pruebas
DATA_DIR = os.path.join("data", "raw")
ZIP_PATH = os.path.join(DATA_DIR, "Detection.zip")

def descargar_zip():
    """Descarga el archivo ZIP desde Dropbox."""
    os.makedirs(DATA_DIR, exist_ok=True)
    print(f"📥 Descargando dataset desde Dropbox...\n→ {URL}")
    
    with requests.get(URL, stream=True) as r:
        r.raise_for_status()
        with open(ZIP_PATH, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
    print(f"✅ Descarga completada: {ZIP_PATH}")

def descomprimir_zip():
    """Descomprime el archivo ZIP en la carpeta data/raw/."""
    print("📦 Descomprimiendo el archivo...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
        zip_ref.extractall(DATA_DIR)
    print(f"✅ Archivos extraídos en: {DATA_DIR}")

def main():
    descargar_zip()
    descomprimir_zip()

if __name__ == "__main__":
    main()
