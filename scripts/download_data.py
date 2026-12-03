import io
import zipfile
from urllib.request import urlopen

from src.config import DATA_DIR

URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"


def main():
    raw_dir = DATA_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    with urlopen(URL) as resp:
        outer = zipfile.ZipFile(io.BytesIO(resp.read()))
    # архив UCI вложенный: нужный CSV лежит внутри bank-additional.zip
    inner = zipfile.ZipFile(io.BytesIO(outer.read("bank-additional.zip")))
    target = raw_dir / "bank-additional-full.csv"
    target.write_bytes(inner.read("bank-additional/bank-additional-full.csv"))
    print(target)


if __name__ == "__main__":
    main()
