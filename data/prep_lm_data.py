"""Build the byte-level LM data for harness/scale_lm.py: data/lm/<domain>/{train,test}.bin + README.md.

Usage (stdlib only; run isolated because it parses downloaded files). The data root is $DF_DATA_ROOT, default
"data" relative to the current directory, so run from the repository root:
  python3 -I data/prep_lm_data.py download [--only tinystories,wikitext,cpython,french]
  python3 -I data/prep_lm_data.py build     # writes the .bin files and manifest.json
  python3 -I data/prep_lm_data.py readme    # writes README.md from manifest.json
  python3 -I data/prep_lm_data.py clean     # deletes data/lm/raw (its sha256 sums stay in the manifest)

Downloads use the Python standard library (urllib.request). The paper's copy was downloaded with curl -sSL --fail
--retry 3 --max-time; this script uses urllib with the same URLs, an HTTP Range header for the TinyStories byte
ranges, the same destination files and the same size check, and has not been rerun end to end. Compare the result with
the sha256 sums in data/README.md. Downloads land in data/lm/raw/ and are untrusted data: they are parsed in memory with zipfile/tarfile/str
and never extracted or executed.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import shutil
import socket
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(os.environ.get("DF_DATA_ROOT", "data")) / "lm"
RAW = ROOT / "raw"
TRAIN_BYTES = 30 * 2**20
TEST_BYTES = 2**20
MAX_PY_BYTES = 512 * 2**10

HF = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main"
TS_TRAIN = (f"{HF}/TinyStoriesV2-GPT4-train.txt", "TinyStoriesV2-GPT4-train.bytes0-33554431.txt", 32 * 2**20)
TS_VALID = (f"{HF}/TinyStoriesV2-GPT4-valid.txt", "TinyStoriesV2-GPT4-valid.bytes0-1572863.txt", 1536 * 2**10)
WIKI_URL = "https://wikitext.smerity.com/wikitext-103-raw-v1.zip"
CPY_TAG = "v3.14.0"
CPY_URL = f"https://github.com/python/cpython/archive/refs/tags/{CPY_TAG}.tar.gz"
# www.gutenberg.org was down for maintenance on 2026-11-21; gutenberg.pglaf.org is the PGLAF mirror.
PG_URL = "https://gutenberg.pglaf.org/cache/epub/{id}/pg{id}.txt"
PG_DELAY_S = 2.0
FRENCH_TEST = (13765, 4785, 7461)
FRENCH_TRAIN = (
    14155, 5711, 798, 13951, 17489, 5097, 2650, 11049, 17457, 4650,
    13892, 13256, 14288, 36477, 18921, 39976, 16239, 13793, 32854, 17983,
    19657, 6497, 17989, 4791, 796, 11131, 14157, 17493, 5250, 13952,
    14287, 2998, 12666, 33808, 13861, 18340, 4559, 6377, 31939, 17494,
    16852, 17990, 7442, 11450, 2999, 28827, 17518, 5154, 17991, 14163,
    17519, 17553, 17992, 9645, 13856, 3000, 18922, 5423, 13857, 11770,
)  # fmt: skip
PG_START = re.compile(r"^\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG E-?BOOK.*$", re.M | re.I)
PG_END = re.compile(r"^\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG E-?BOOK.*$", re.M | re.I)
PG_CREDIT = re.compile(
    r"^\s*(\(?This (e-?book|e-?text|file) (was|has been) produced|Produced by|E-?text prepared by"
    r"|Distributed Proofreaders|Credits?:|Transcriber)",
    re.I,
)
PG_TAIL = re.compile(r"^\s*(End of (the )?Project Gutenberg|Fin (du|de ce) (Projet|Project) Gutenberg)", re.I)

LICENSES = {
    "tinystories": "CDLA-Sharing-1.0 (dataset card of roneneldan/TinyStories)",
    "wikitext": "CC BY-SA 3.0 (Wikipedia text; WikiText-103, Merity et al. 2016)",
    "cpython": "PSF License Version 2 (Python Software Foundation; see LICENSE in the tarball)",
    "french": "Public domain in the USA (Project Gutenberg); PG header/footer and trademark text stripped",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def transient(err: Exception) -> bool:
    """The errors that curl --retry retries: timeouts, failed DNS lookups and HTTP 408, 429, 500, 502, 503, 504."""
    if isinstance(err, urllib.error.HTTPError):
        return err.code in (408, 429, 500, 502, 503, 504)
    reason = err.reason if isinstance(err, urllib.error.URLError) else err
    return isinstance(reason, (TimeoutError, socket.timeout, socket.gaierror))


def http_get(url: str, dest: Path, headers: dict[str, str], max_time: int, retries: int = 3) -> None:
    """GET url into dest like `curl -sSL --fail --retry 3 --max-time max_time -o dest url`.

    Redirects are followed with the same request headers (including Range), an HTTP error status raises, a body
    shorter than its Content-Length raises, and each attempt is cut off after max_time seconds. Transient errors are
    retried after 1, 2 and 4 s; every attempt rewrites dest from the start.
    """
    for attempt in range(retries + 1):
        try:
            deadline = time.monotonic() + max_time
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=max_time) as resp, open(dest, "wb") as f:
                size = 0
                while block := resp.read(2**20):
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"no complete response within {max_time} s")
                    f.write(block)
                    size += len(block)
                want = resp.headers.get("Content-Length", "")
                if want.isdigit() and size != int(want):
                    raise http.client.IncompleteRead(b"", int(want) - size)
            return
        except (OSError, http.client.HTTPException) as err:
            if attempt == retries or not transient(err):
                raise
        time.sleep(2**attempt)


def fetch(url: str, dest: Path, expect_len: int | None = None, timeout: int = 1800) -> None:
    """Download url to dest with urllib.request; a byte range [0, expect_len) when expect_len is set."""
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    rng = {"Range": f"bytes=0-{expect_len - 1}"} if expect_len else {}
    t0 = time.time()
    try:
        http_get(url, part, rng, timeout)
    except (OSError, http.client.HTTPException) as err:
        raise RuntimeError(f"download failed for {url}: {err!r}") from err
    if expect_len is not None and part.stat().st_size != expect_len:
        raise RuntimeError(f"{url}: got {part.stat().st_size} bytes, expected {expect_len}")
    part.rename(dest)
    print(f"  {dest.name}: {dest.stat().st_size:,} B in {time.time() - t0:.0f}s", flush=True)


def strip_gutenberg(raw: bytes, book: int) -> str:
    text = raw.decode("utf-8").lstrip("\ufeff").replace("\r\n", "\n")
    start, end = PG_START.search(text), PG_END.search(text)
    if start is None or end is None or "Language: French" not in text[: start.start()]:
        raise ValueError(f"pg{book}: missing PG markers or not French")
    paras = [p for p in re.split(r"\n\s*\n", text[start.end() : end.start()].strip()) if p.strip()]
    while paras and PG_CREDIT.match(paras[0]):
        paras.pop(0)
    while paras and PG_TAIL.match(paras[-1]):
        paras.pop()
    return "\n\n".join(paras) + "\n"


def download_french() -> None:
    def get(book: int) -> Path:
        path = RAW / "gutenberg" / f"pg{book}.txt"
        if not path.exists():
            fetch(PG_URL.format(id=book), path, timeout=900)
            time.sleep(PG_DELAY_S)
        return path

    for book in FRENCH_TEST:
        get(book)
    total = 0
    for book in FRENCH_TRAIN:
        total += len(strip_gutenberg(get(book).read_bytes(), book).encode())
        if total >= TRAIN_BYTES + 2**20:
            break
    print(f"  french: {total:,} B of stripped train text downloaded", flush=True)


def download(only: set[str]) -> None:
    if "tinystories" in only:
        for url, name, n in (TS_TRAIN, TS_VALID):
            fetch(url, RAW / "tinystories" / name, expect_len=n)
    if "cpython" in only:
        fetch(CPY_URL, RAW / "cpython" / f"cpython-{CPY_TAG}.tar.gz")
    if "wikitext" in only:
        fetch(WIKI_URL, RAW / "wikitext" / "wikitext-103-raw-v1.zip")
    if "french" in only:
        download_french()


def cut_after(data: bytes, limit: int, sep: bytes) -> bytes:
    """Longest prefix of at most limit bytes that ends with sep (or all of data if it fits)."""
    if len(data) <= limit:
        return data
    k = data.rfind(sep, 0, limit - len(sep) + 1)
    if k < 0:
        raise ValueError(f"no {sep!r} boundary before {limit}")
    return data[: k + len(sep)]


def build_tinystories() -> tuple[bytes, bytes, dict]:
    sep = b"<|endoftext|>\n"

    def stories(name: str, limit: int) -> bytes:
        data = (RAW / "tinystories" / name).read_bytes()
        return cut_after(data[data.index(sep) + len(sep) :], limit, sep)

    train, test = stories(TS_TRAIN[1], TRAIN_BYTES), stories(TS_VALID[1], TEST_BYTES)
    info = {
        "train_source": f"{TS_TRAIN[0]} bytes 0-{TS_TRAIN[2] - 1}: whole stories after the first"
        " <|endoftext|>, cut after the last one that fits",
        "test_source": f"{TS_VALID[0]} (official validation split) bytes 0-{TS_VALID[2] - 1}, same rule",
        "stories": {"train": train.count(sep), "test": test.count(sep)},
    }
    return train, test, info


def read_member(zf: zipfile.ZipFile, name: str, keep: int) -> bytes:
    """Stream a whole member (so its CRC is verified) and keep the first `keep` bytes."""
    head = bytearray()
    with zf.open(name) as f:
        for block in iter(lambda: f.read(2**22), b""):
            if len(head) < keep:
                head += block[: keep - len(head)]
    return bytes(head)


def cut_wiki(data: bytes, limit: int) -> bytes:
    """Cut before the last article heading (a line ' = Title = ') that starts within limit."""
    if len(data) <= limit:
        return data
    starts = [m.start() + 1 for m in re.finditer(rb"\n = [^=\n]", data[: limit + 1])]
    return data[: starts[-1]]


def build_wikitext() -> tuple[bytes, bytes, dict]:
    with zipfile.ZipFile(RAW / "wikitext" / "wikitext-103-raw-v1.zip") as zf:
        names = zf.namelist()
        train_name = next(n for n in names if n.endswith("wiki.train.raw"))
        test_name = next(n for n in names if n.endswith("wiki.test.raw"))
        train = cut_wiki(read_member(zf, train_name, TRAIN_BYTES + 2**20), TRAIN_BYTES)
        test = cut_wiki(read_member(zf, test_name, 2**31), TEST_BYTES)
    heading = re.compile(rb"(?:^|\n) = [^=\n]")
    info = {
        "train_source": f"{WIKI_URL} :: {train_name}, leading articles up to {TRAIN_BYTES} B",
        "test_source": f"{WIKI_URL} :: {test_name} (official test split), leading articles up to {TEST_BYTES} B",
        "articles": {"train": len(heading.findall(train)), "test": len(heading.findall(test))},
    }
    return train, test, info


def cpython_files(path: Path) -> tuple[list[tuple[str, str, bytes]], dict]:
    files, skipped = [], {"not_utf8": 0, "too_large": 0, "nul": 0}
    with tarfile.open(path, "r:gz") as tf:
        for member in tf:
            if not member.isfile() or not member.name.endswith(".py"):
                continue
            fobj = tf.extractfile(member)
            data = fobj.read() if fobj is not None else b""
            try:
                data.decode("utf-8")
            except UnicodeDecodeError:
                skipped["not_utf8"] += 1
                continue
            if len(data) > MAX_PY_BYTES:
                skipped["too_large"] += 1
                continue
            if b"\x00" in data:
                skipped["nul"] += 1
                continue
            rel = member.name.split("/", 1)[1]
            files.append((hashlib.sha256(rel.encode()).hexdigest(), rel, data))
        commit = tf.pax_headers.get("comment", "unknown")
    files.sort()
    return files, {"commit": commit, "py_files": len(files), "skipped": skipped}


def build_cpython() -> tuple[bytes, bytes, dict]:
    files, info = cpython_files(RAW / "cpython" / f"cpython-{CPY_TAG}.tar.gz")
    parts: dict[str, list[bytes]] = {"test": [], "train": []}
    limits = {"test": TEST_BYTES, "train": TRAIN_BYTES}
    split, size = "test", 0
    for _, rel, data in files:
        piece = b"# file: " + rel.encode() + b"\n" + data.rstrip(b"\n") + b"\n\n\n"
        if size + len(piece) > limits[split]:
            if split == "train":
                break
            split, size = "train", 0
        parts[split].append(piece)
        size += len(piece)
    info.update(
        source=f"{CPY_URL}: .py files that decode as UTF-8, <= {MAX_PY_BYTES} B, no NUL bytes",
        split="files ordered by sha256(path); test = leading files up to 1 MiB, train = following files",
        files_used={"test": len(parts["test"]), "train": len(parts["train"])},
    )
    return b"".join(parts["train"]), b"".join(parts["test"]), info


def build_french() -> tuple[bytes, bytes, dict]:
    def text(book: int) -> bytes:
        return strip_gutenberg((RAW / "gutenberg" / f"pg{book}.txt").read_bytes(), book).encode()

    test = cut_after(b"\n\n\n".join(text(b) for b in FRENCH_TEST), TEST_BYTES, b"\n\n")
    used, chunks, size = [], [], 0
    for book in FRENCH_TRAIN:
        if size >= TRAIN_BYTES or not (RAW / "gutenberg" / f"pg{book}.txt").exists():
            break
        chunks.append(text(book))
        size += len(chunks[-1]) + 3
        used.append(book)
    train = cut_after(b"\n\n\n".join(chunks), TRAIN_BYTES, b"\n\n")
    info = {
        "source": PG_URL,
        "split": "whole books: test books are disjoint from train books",
        "test_books": list(FRENCH_TEST),
        "train_books": used,
        "note": "train = train books in list order, cut at a paragraph boundary <= 30 MiB",
    }
    return train, test, info


def raw_files() -> list[dict]:
    return [
        {"path": str(p.relative_to(RAW)), "bytes": p.stat().st_size, "sha256": sha256(p)}
        for p in sorted(RAW.rglob("*"))
        if p.is_file() and not p.name.endswith(".part")
    ]


def build() -> None:
    builders = {
        "tinystories": build_tinystories,
        "wikitext": build_wikitext,
        "cpython": build_cpython,
        "french": build_french,
    }
    manifest: dict = {"built": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "domains": {}}
    for dom, fn in builders.items():
        train, test, info = fn()
        for blob in (train, test):
            blob.decode("utf-8")
        out = ROOT / dom
        out.mkdir(parents=True, exist_ok=True)
        entry = {"license": LICENSES[dom], **info}
        for split, blob in (("train", train), ("test", test)):
            path = out / f"{split}.bin"
            path.write_bytes(blob)
            entry[split] = {"bytes": len(blob), "sha256": sha256(path)}
        manifest["domains"][dom] = entry
        print(f"{dom}: train {len(train):,} B, test {len(test):,} B", flush=True)
    manifest["raw_downloads"] = raw_files()
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")


def readme() -> None:
    man = json.loads((ROOT / "manifest.json").read_text())
    lines = [
        "# Byte-level LM data (four domains) for `harness/scale_lm.py`",
        "",
        f"Built {man['built']} by `data/prep_lm_data.py` (download, build, readme, clean).",
        "Each domain directory holds `train.bin` and `test.bin`: raw UTF-8 text bytes, read with",
        "`np.fromfile(path, dtype=np.uint8)`. `harness/scale_lm.py` keeps the last 5% of each `train.bin`",
        "as the probe region. `manifest.json` holds the full details, including the book and file lists.",
        "",
        "| domain | train.bin bytes | test.bin bytes | license |",
        "|---|---|---|---|",
    ]
    for dom, e in man["domains"].items():
        lines.append(f"| {dom} | {e['train']['bytes']:,} | {e['test']['bytes']:,} | {e['license']} |")
    total = sum(e["train"]["bytes"] + e["test"]["bytes"] for e in man["domains"].values())
    lines += ["", f"Total: {total:,} bytes.", "", "## Sources and splits", ""]
    for dom, e in man["domains"].items():
        lines.append(f"### {dom}")
        for key, val in e.items():
            if key not in ("train", "test", "license"):
                lines.append(
                    f"- {key}: {val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)}"
                )
        lines.append("")
    lines += ["## sha256", "", "| file | bytes | sha256 |", "|---|---|---|"]
    for dom, e in man["domains"].items():
        for split in ("train", "test"):
            lines.append(f"| {dom}/{split}.bin | {e[split]['bytes']:,} | `{e[split]['sha256']}` |")
    lines += ["", "Raw downloads (deleted after the build to keep the directory small):", ""]
    lines += ["| raw file | bytes | sha256 |", "|---|---|---|"]
    lines += [f"| {r['path']} | {r['bytes']:,} | `{r['sha256']}` |" for r in man["raw_downloads"]]
    (ROOT / "README.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["download", "build", "readme", "clean"])
    ap.add_argument("--only", default="tinystories,wikitext,cpython,french")
    args = ap.parse_args()
    if args.step == "download":
        download(set(args.only.split(",")))
    elif args.step == "build":
        build()
    elif args.step == "readme":
        readme()
    elif args.step == "clean":
        if not (ROOT / "manifest.json").exists():
            raise SystemExit("refusing to delete raw/ before manifest.json records its sha256 sums")
        shutil.rmtree(RAW)


if __name__ == "__main__":
    main()
