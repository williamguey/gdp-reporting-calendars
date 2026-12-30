"""Acquire printed World Development Indicators editions (Open Knowledge Repository).

The 'Primary data documentation' table in each edition lists, by economy, the
fiscal year end and whether national accounts are reported on a calendar (CY)
or fiscal (FY) basis.  Text layers are used where the repository supplies them;
otherwise the PDF is downloaded.
Usage: python -I a03_wdi_print_editions.py [first] [last]
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetchlib import fetch  # noqa: E402

B = "https://openknowledge.worldbank.org/server/api/core/bitstreams/{}/content"
ED = {  # edition: (handle, type, bitstream uuid)
    2000: ("10986/13828", "txt", "a193ce9e-02d7-594e-95be-6da2e6a0ef06"),
    2002: ("10986/13921", "txt", "090619b2-5cea-51d9-a0d2-9254ad91974f"),
    2003: ("10986/13920", "txt", "ec0b18ff-b11d-5562-a0a1-6b958bc6f70e"),
    2004: ("10986/13890", "txt", "5ec8ffa7-2de7-5857-ae68-61d30b5f6090"),
    2005: ("10986/12425", "pdf", "0d2ad4d1-dbad-5852-86f9-4c380d51d42a"),
    2006: ("10986/8151", "txt", "dddd2bcf-69e3-5a49-ab2a-f9d8367841ef"),
    2007: ("10986/8150", "txt", "0d9cb5d4-c7ac-5d56-9454-0fb73925bcce"),
    2008: ("10986/11855", "txt", "e02ec92a-ef5a-5b11-9676-2d6f0d9657be"),
    2009: ("10986/4367", "txt", "e93794a8-0863-559b-bb60-0c8e127bf431"),
    2010: ("10986/4373", "txt", "41073aa9-4dcd-50b3-89a9-a12232c02eab"),
    2011: ("10986/2315", "txt", "f3b99a18-8903-5893-bcf0-2afb59242ad7"),
    2012: ("10986/6014", "txt", "939aa1b2-8313-5d4f-9dc3-6efc5606d967"),
    2013: ("10986/13191", "pdf", "870dd20f-00c3-563e-8fed-9e4a085600aa"),
    2014: ("10986/18237", "pdf", "8fc28be8-aedb-599f-a20d-50a32d0423c5"),
    2015: ("10986/21634", "pdf", "6b0c4d8f-c658-576d-8bbf-fe38602a5418"),
    2016: ("10986/23969", "pdf", "3b645acd-5290-5892-9c1a-a7e1f8e70552"),
    2017: ("10986/26447", "pdf", "5d38647c-f7a8-52e5-95a5-8156f4a621b6"),
}

if __name__ == "__main__":
    a = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    b = int(sys.argv[2]) if len(sys.argv) > 2 else 2017
    jobs = [(y, *v) for y, v in ED.items() if a <= y <= b]

    def go(j):
        y, handle, ext, uid = j
        return fetch(B.format(uid), f"wdi_print_{y}", f"wdi_{y}.{ext}",
                     note=f"WDI {y} printed edition, https://hdl.handle.net/{handle}")
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(go, jobs))
