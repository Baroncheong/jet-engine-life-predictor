"""Download NASA's C-MAPSS turbofan data into data/.

    python download_data.py                       # from NASA
    python download_data.py --zip CMAPSSData.zip  # from a copy you already have

NASA's page states no licence, so the data is not stored in this repository.
"""
import argparse
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
DATA = Path(__file__).parent / "data"

# SHA-256 of the files the published results were produced from.
EXPECTED = {
    "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
    "RUL_FD002.txt": "c851dd96a6ea6998d3c4a8f834d3c8013aa90e93a6ed950dc826ad0655b2906b",
    "RUL_FD003.txt": "df1e0566306b174a2de41c67a3e7a51877889598b78643fc3e5685259091b7cb",
    "RUL_FD004.txt": "196b836b85a95ac7fdbbf29c5fdf1657382eafa445644d114ffaaf50dc2975e1",
    "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "test_FD002.txt": "de7b5bf7e998a985c378488480528b7c02cff1406a46740def362dda8d9b4e02",
    "test_FD003.txt": "299babd63c8d987cef079c4a425429f33b3a34797d803bbe2ad48c29dbd0d790",
    "test_FD004.txt": "1dc675fff0624bac10786927c6715b37d1297657137400d2b1a3138d777a3ba5",
    "train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "train_FD002.txt": "dac6c4dbc4e7c1bdeb5747da3d313d05c395bb99801b44a002b26a2ba13d788f",
    "train_FD003.txt": "2abbe9968cc5e8eb091980f51b20f62bb4127336d3482cb52071d53bf23329e2",
    "train_FD004.txt": "27ef6160b6a1dcb2613a88de9c239f763b223f02cdc41dc5cdedc5dc189b6218",
}


def extract(archive, folder):
    """Pull out only the files we need, wherever they sit in the zip."""
    found = {Path(n).name: n for n in archive.namelist()}
    missing = set(EXPECTED) - set(found)
    if missing:
        raise SystemExit(f"Not in the zip: {', '.join(sorted(missing))}")
    folder.mkdir(exist_ok=True)
    for name, expected in EXPECTED.items():
        content = archive.read(found[name])
        (folder / name).write_bytes(content)
        same = hashlib.sha256(content).hexdigest() == expected
        print(f"{name}: {'ok' if same else 'DIFFERENT from the file used for the results'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--zip", type=Path, help="use this file instead of downloading")
    args = parser.parse_args()
    if args.zip:
        source = args.zip
    else:
        print(f"Downloading {URL}")
        with urllib.request.urlopen(URL, timeout=60) as response:
            source = io.BytesIO(response.read())
    with zipfile.ZipFile(source) as z:
        extract(z, DATA)
