"""Install LEAP 71's PicoGK runtime (Apache-2.0) for Topology Optimization's Joints: PicoGK.

    python tools/get_picogk.py                 download PicoGK 2.4.0 from nuget.org (10 MB) and install it
    python tools/get_picogk.py --from FILE     install it from a picogk.2.4.0.nupkg already downloaded

Only the Windows runtime is taken from the package (runtimes/win-x64/native: picogk.26.dll, tbb12.dll), after
checking the package's SHA-256. It goes to %LOCALAPPDATA%\\DesignEngine\\picogk (or DESIGN_ENGINE_PICOGK)."""
import argparse
import hashlib
import io
import os
import sys
import urllib.request
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import picogk  # noqa: E402

URL = f"https://api.nuget.org/v3-flatcontainer/picogk/{picogk.VERSION}/picogk.{picogk.VERSION}.nupkg"
SHA256 = "43b6b3012f116ee2c8b5f03aa1275fd6efa5b276405a93aabf9824cbe3ee6c36"
INSIDE = "runtimes/win-x64/native/"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from", dest="source", help="a picogk.2.4.0.nupkg on this PC")
    args = parser.parse_args()
    if args.source:
        data = open(args.source, "rb").read()
    else:
        print(f"downloading {URL}")
        with urllib.request.urlopen(URL, timeout=120) as answer:
            data = answer.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        sys.exit(f"the package's SHA-256 is {digest}, not PicoGK {picogk.VERSION}'s {SHA256}: not installed")
    target = picogk.folder()
    os.makedirs(target, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in picogk.FILES:
            with open(os.path.join(target, name), "wb") as f:
                f.write(z.read(INSIDE + name))
    with open(os.path.join(target, "README.txt"), "w", encoding="utf-8") as f:
        f.write(f"PicoGK {picogk.VERSION} runtime by LEAP 71 (https://github.com/leap71/PicoGK), Apache-2.0 "
                f"(https://www.apache.org/licenses/LICENSE-2.0), from {URL}\n")
    print(f"PicoGK {picogk.VERSION} installed in {target}")


if __name__ == "__main__":
    main()
