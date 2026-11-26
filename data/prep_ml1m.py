"""One-off MovieLens-1M preparation for harness/scale_rank.py.

Stages, in order (data root from DF_DATA_ROOT, default "data" relative to the current directory, so run from the
repository root):
  python3 -I data/prep_ml1m.py download   fetch ml-1m.zip and its published .md5 into ml1m/raw/
  python3 -I data/prep_ml1m.py parse      stdlib only: read the archive in place (nothing is extracted), validate every
                                          field, write int32 arrays and a manifest to ml1m/parsed/
  python3 data/prep_ml1m.py build         numpy: build the task arrays in ml1m/ from ml1m/parsed/, write README.md
                                          (any argument other than download or parse, or none, runs this stage)
The archive is untrusted input: it is opened with zipfile and parsed as text by an isolated interpreter. The numpy
stage reads only the numeric arrays that the parse stage wrote.
The download stage uses the Python standard library (urllib.request). The paper's copy was downloaded with curl
-sSfL --max-time 600; this script writes the same two files with urllib and has not been rerun end to end. parse
checks the archive against the published md5 when the md5 file was downloaded.
"""

from __future__ import annotations

import array
import hashlib
import http.client
import io
import json
import os
import re
import struct
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
ZIP = "ml-1m.zip"
MEMBERS = ("ml-1m/ratings.dat", "ml-1m/users.dat", "ml-1m/movies.dat", "ml-1m/README")
GENRES = ("Action", "Adventure", "Animation", "Children's", "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
          "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western")
AGES = (1, 18, 25, 35, 45, 50, 56)
AGE_NAMES = ("<18", "18-24", "25-34", "35-44", "45-49", "50-55", "56+")
N_OCC = 21
HIST, MIN_PREFIX, N_NEG = 50, 5, 100
SPLIT_SEED, KMEANS_SEED, NEG_SEED = 1, 2, 3
INT = re.compile(r"[0-9]+", re.ASCII)


def root() -> Path:
    return Path(os.environ.get("DF_DATA_ROOT", "data")) / "ml1m"


def http_get(url: str, dest: Path, max_time: int) -> None:
    """GET url into dest like `curl -sSfL --max-time max_time -o dest url`: redirects are followed, an HTTP error
    status raises before dest is created, a body shorter than its Content-Length raises, and the transfer is cut off
    after max_time seconds (a partial dest is left in place, as curl leaves it)."""
    deadline = time.monotonic() + max_time
    with urllib.request.urlopen(url, timeout=max_time) as resp, open(dest, "wb") as f:
        size = 0
        while block := resp.read(2**20):
            if time.monotonic() > deadline:
                raise TimeoutError(f"no complete response within {max_time} s")
            f.write(block)
            size += len(block)
        want = resp.headers.get("Content-Length", "")
        if want.isdigit() and size != int(want):
            raise http.client.IncompleteRead(b"", int(want) - size)


def download(base: Path) -> None:
    raw = base / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name in (ZIP, ZIP + ".md5"):
        if (raw / name).exists():
            print(f"{name}: present, skipped")
            continue
        t0, err = time.time(), ""
        try:
            http_get(f"{URL}{name[len(ZIP):]}", raw / name, 600)
        except (OSError, http.client.HTTPException) as e:
            err = repr(e)
        print(f"{name}: ok={not err} {time.time() - t0:.1f}s {err[-300:]}")


def fields(line: str, n: int, where: str) -> list[str]:
    f = line.split("::")
    if len(f) != n:
        raise SystemExit(f"{where}: expected {n} fields, got {len(f)}")
    return f


def num(s: str, lo: int, hi: int, where: str) -> int:
    if not INT.fullmatch(s) or not lo <= int(s) <= hi:
        raise SystemExit(f"{where}: bad integer field {s[:20]!r}")
    return int(s)


def write_i4(path: Path, values: array.array, shape: tuple) -> None:
    if values.itemsize != 4 or sys.byteorder != "little" or len(values) != shape[0] * shape[1]:
        raise SystemExit("write_i4 expects little-endian 4-byte ints matching the shape")
    header = "{'descr': '<i4', 'fortran_order': False, 'shape': %r, }" % (shape,)
    header += " " * ((-(10 + len(header) + 1)) % 64) + "\n"
    with open(path, "wb") as f:
        f.write(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header.encode("ascii") + values.tobytes())


def parse(base: Path) -> None:
    zbytes = (base / "raw" / ZIP).read_bytes()
    man = {"source": {"url": URL, "file": ZIP, "bytes": len(zbytes), "sha256": hashlib.sha256(zbytes).hexdigest(),
                      "md5": hashlib.md5(zbytes).hexdigest()}, "members": {}}
    md5_file = base / "raw" / (ZIP + ".md5")
    if md5_file.exists():
        found = re.findall(r"\b[0-9a-f]{32}\b", md5_file.read_text("ascii", "replace"))
        man["source"]["published_md5"] = found[0] if found else None
        if found and found[0] != man["source"]["md5"]:
            raise SystemExit(f"md5 mismatch: published {found[0]} vs downloaded {man['source']['md5']}")
    texts = {}
    with zipfile.ZipFile(io.BytesIO(zbytes)) as z:
        infos = {i.filename: i for i in z.infolist()}
        man["archive_listing"] = sorted(infos)
        for name in MEMBERS:
            if name not in infos or infos[name].file_size > 64 << 20:
                raise SystemExit(f"{name}: missing or larger than 64 MiB")
            data = z.read(name)
            man["members"][name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            texts[name] = data.decode("latin-1")

    ratings = array.array("i")
    for k, line in enumerate(texts["ml-1m/ratings.dat"].splitlines()):
        where = f"ratings.dat:{k + 1}"
        u, m, r, t = fields(line, 4, where)
        ratings.extend((num(u, 1, 10**6, where), num(m, 1, 10**6, where), num(r, 1, 5, where),
                        num(t, 1, 2**31 - 1, where)))
    users = array.array("i")
    for k, line in enumerate(texts["ml-1m/users.dat"].splitlines()):
        where = f"users.dat:{k + 1}"
        u, g, a, o, _zip_code = fields(line, 5, where)
        if g not in ("F", "M") or num(a, 1, 99, where) not in AGES:
            raise SystemExit(f"{where}: bad gender or age")
        users.extend((num(u, 1, 10**6, where), int(g == "M"), int(a), num(o, 0, N_OCC - 1, where)))
    movies = array.array("i")
    for k, line in enumerate(texts["ml-1m/movies.dat"].splitlines()):
        where = f"movies.dat:{k + 1}"
        m, _title, gs = fields(line, 3, where)
        names = gs.split("|")
        if not names or any(g not in GENRES for g in names):
            raise SystemExit(f"{where}: unknown genre")
        movies.append(num(m, 1, 10**6, where))
        movies.extend(int(g in names) for g in GENRES)

    out = base / "parsed"
    out.mkdir(exist_ok=True)
    write_i4(out / "ratings.npy", ratings, (len(ratings) // 4, 4))
    write_i4(out / "users.npy", users, (len(users) // 4, 4))
    write_i4(out / "movies.npy", movies, (len(movies) // 19, 19))
    readme = texts["ml-1m/README"]
    start, end = readme.find("USAGE LICENSE"), readme.find("ACKNOWLEDGEMENTS")
    lic = readme[start:end] if 0 <= start < end else ""
    man["license_text"] = "".join(c for c in lic if c == "\n" or 32 <= ord(c) < 127).strip()
    man["counts"] = {"ratings": len(ratings) // 4, "users": len(users) // 4, "movies": len(movies) // 19}
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({k: man[k] for k in ("source", "members", "counts")}, indent=1))
    print("license section found:", bool(man["license_text"]))


def two_means(x, rng, n_init=10, iters=500):
    import numpy as np

    best = None
    for _ in range(n_init):
        c0 = x[rng.integers(len(x))]
        d = ((x - c0) ** 2).sum(1)
        c = np.stack([c0, x[rng.choice(len(x), p=d / d.sum())]])
        for _ in range(iters):
            lab = ((x[:, None, :] - c[None]) ** 2).sum(2).argmin(1)
            new = np.stack([x[lab == k].mean(0) if (lab == k).any() else c[k] for k in range(2)])
            if np.array_equal(new, c):
                break
            c = new
        inertia = ((x - c[lab]) ** 2).sum()
        if best is None or inertia < best[0]:
            best = (inertia, c)
    return best[1]


def build(base: Path) -> None:
    import numpy as np

    src = base / "parsed"
    man = json.loads((src / "manifest.json").read_text())
    ratings = np.load(src / "ratings.npy", allow_pickle=False).astype(np.int64)
    users = np.load(src / "users.npy", allow_pickle=False).astype(np.int64)
    movies = np.load(src / "movies.npy", allow_pickle=False).astype(np.int64)
    users, movies = users[np.argsort(users[:, 0])], movies[np.argsort(movies[:, 0])]
    assert len(np.unique(users[:, 0])) == len(users) and len(np.unique(movies[:, 0])) == len(movies)
    uid, mid = np.unique(ratings[:, 0]), np.unique(ratings[:, 1])
    assert np.isin(uid, users[:, 0]).all() and np.isin(mid, movies[:, 0]).all()
    n_users, n_items, n_int = len(uid), len(mid), len(ratings)
    u, it = np.searchsorted(uid, ratings[:, 0]), np.searchsorted(mid, ratings[:, 1])
    assert len(np.unique(u * n_items + it)) == n_int, "duplicate (user, movie) pairs"
    order = np.lexsort((np.arange(n_int), ratings[:, 3], u))  # user, then time; ties keep file order
    u, it = u[order], it[order]
    counts = np.bincount(u, minlength=n_users)
    assert counts.min() > MIN_PREFIX
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    seq = it.astype(np.int32)

    genres = movies[np.searchsorted(movies[:, 0], mid), 1:].astype(np.uint8)
    urow = users[np.searchsorted(users[:, 0], uid)]
    demo = np.zeros((n_users, 2 + len(AGES) + N_OCC), np.uint8)
    rows = np.arange(n_users)
    demo[rows, urow[:, 1]] = 1
    demo[rows, 2 + np.searchsorted(AGES, urow[:, 2])] = 1
    demo[rows, 2 + len(AGES) + urow[:, 3]] = 1

    perm = np.random.default_rng(SPLIT_SEED).permutation(n_users)
    n_tr, n_pr = int(round(0.8 * n_users)), int(round(0.1 * n_users))
    split = np.zeros(n_users, np.int8)
    split[perm[n_tr:n_tr + n_pr]], split[perm[n_tr + n_pr:]] = 1, 2

    gseq = genres[seq].astype(np.float64)
    sums = np.add.reduceat(gseq, offsets[:-1], axis=0)
    last = offsets[1:] - 1
    ev = split > 0
    sums[ev] -= gseq[last[ev]]  # evaluation users: taste from every interaction before the held-out target
    ghist = sums / sums.sum(1, keepdims=True)
    cent = two_means(ghist[split == 0], np.random.default_rng(KMEANS_SEED))
    cluster = ((ghist[:, None, :] - cent[None]) ** 2).sum(2).argmin(1).astype(np.int8)
    if (cluster[split == 0] == 1).sum() > (cluster[split == 0] == 0).sum():
        cent, cluster = cent[::-1].copy(), (1 - cluster).astype(np.int8)

    arrays = {"item_genres": genres, "item_movie_ids": mid.astype(np.int32), "user_ids": uid.astype(np.int32),
              "user_demo": demo, "user_split": split, "user_cluster": cluster,
              "user_genre_hist": ghist.astype(np.float32), "cluster_centroids": cent.astype(np.float32),
              "seq_items": seq, "seq_offsets": offsets}
    nrng, all_items = np.random.default_rng(NEG_SEED), np.arange(n_items)
    for name, code in (("probe", 1), ("test", 2)):
        us = np.flatnonzero(split == code).astype(np.int32)
        hist = np.zeros((len(us), HIST), np.int32)
        hlen, tgt = np.zeros(len(us), np.uint8), np.zeros(len(us), np.int32)
        negs = np.zeros((len(us), N_NEG), np.int32)
        for k, x in enumerate(us):
            s = seq[offsets[x]:offsets[x + 1]]
            h = s[:-1][-HIST:]
            hist[k, HIST - len(h):], hlen[k], tgt[k] = h, len(h), s[-1]
            negs[k] = nrng.choice(np.setdiff1d(all_items, s), N_NEG, replace=False)
        arrays.update({f"{name}_users": us, f"{name}_hist": hist, f"{name}_hlen": hlen, f"{name}_target": tgt,
                       f"{name}_negs": negs})
    tr = np.flatnonzero(split == 0)
    pos = [np.arange(MIN_PREFIX, counts[x]) for x in tr]
    arrays["train_ex_flat"] = np.concatenate([offsets[x] + p for x, p in zip(tr, pos)]).astype(np.int32)
    arrays["train_ex_user"] = np.concatenate([np.full(len(p), x) for x, p in zip(tr, pos)]).astype(np.int32)
    arrays["train_ex_hlen"] = np.concatenate([np.minimum(p, HIST) for p in pos]).astype(np.uint8)

    files = {}
    for name, a in arrays.items():
        np.save(base / f"{name}.npy", a, allow_pickle=False)
        b = (base / f"{name}.npy").read_bytes()
        files[name] = {"shape": list(a.shape), "dtype": str(a.dtype), "bytes": len(b),
                       "sha256": hashlib.sha256(b).hexdigest()}

    def top(v, k=5):
        return [f"{GENRES[j]} {v[j]:.3f}" for j in np.argsort(-v)[:k]]

    sizes = {s: [int(((split == c) & (cluster == g)).sum()) for g in (0, 1)]
             for s, c in (("train", 0), ("probe", 1), ("test", 2))}
    ex_cluster = cluster[arrays["train_ex_user"]]
    trc = cluster[split == 0]
    tru = urow[split == 0]
    meta = {"n_users": n_users, "n_items": n_items, "n_interactions": n_int,
            "users_per_split": {s: int((split == c).sum()) for s, c in (("train", 0), ("probe", 1), ("test", 2))},
            "train_examples": int(len(ex_cluster)),
            "cluster_users": sizes, "cluster_train_examples": [int((ex_cluster == g).sum()) for g in (0, 1)],
            "cluster_top_genres": [top(cent[g]) for g in (0, 1)],
            "cluster_female_share_train": [float((tru[trc == g, 1] == 0).mean()) for g in (0, 1)],
            "cluster_age_mix_train": [dict(zip(AGE_NAMES, np.bincount(np.searchsorted(AGES, tru[trc == g, 2]),
                                                                    minlength=len(AGES)).tolist())) for g in (0, 1)],
            "centroid_distance": float(np.sqrt(((cent[0] - cent[1]) ** 2).sum())),
            "eval_hist_len_mean": {s: float(arrays[f"{s}_hlen"].mean()) for s in ("probe", "test")},
            "seeds": {"split": SPLIT_SEED, "kmeans": KMEANS_SEED, "negatives": NEG_SEED},
            "genres": list(GENRES), "files": files}
    (base / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    write_readme(base, man, meta)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("files", "genres")}, indent=1))


def write_readme(base: Path, man: dict, meta: dict) -> None:
    src = man["source"]
    lines = [
        "# MovieLens-1M for the rank task (harness/scale_rank.py)", "",
        f"Source: {src['url']} (GroupLens Research, University of Minnesota), downloaded into `raw/` (on 2026-11-21 "
        "for the paper). The archive is kept as downloaded and is never extracted; "
        "`data/prep_ml1m.py parse` reads it in place with an isolated interpreter (`python3 -I`).", "",
        "## Checksums", "",
        f"- `raw/{src['file']}`: {src['bytes']} bytes, sha256 `{src['sha256']}`, md5 `{src['md5']}` "
        f"(published md5 `{src.get('published_md5')}`: {'match' if src.get('published_md5') == src['md5'] else 'NOT CHECKED'})",
    ]
    lines += [f"- `{n}` (inside the zip): {v['bytes']} bytes, sha256 `{v['sha256']}`" for n, v in man["members"].items()]
    lines += [
        "", "## License (GroupLens research-use terms)", "",
        "Summary: research use only; no redistribution of the data without separate permission from GroupLens; no "
        "commercial or revenue-bearing use without permission from a GroupLens faculty member; do not state or imply "
        "endorsement by the University of Minnesota or GroupLens; acknowledge the data in publications by citing "
        "F. Maxwell Harper and Joseph A. Konstan, \"The MovieLens Datasets: History and Context\", ACM TiiS 5(4):19, "
        "2015, https://doi.org/10.1145/2827872. Keep `raw/` and the derived arrays here off public repositories. "
        "Verbatim license section of the archive README:", "", "```", man["license_text"], "```", "",
        "## Preprocessing (`data/prep_ml1m.py`)", "",
        "- Implicit feedback: every rating is an interaction. Each user's interactions are sorted by timestamp; ties "
        "keep the order of `ratings.dat`.",
        f"- Users split at random (seed {SPLIT_SEED}) into disjoint train / probe / test sets of "
        f"{meta['users_per_split']['train']} / {meta['users_per_split']['probe']} / {meta['users_per_split']['test']} "
        "users.",
        f"- Probe and test users: the last interaction is the target, the history is the up to {HIST} interactions "
        f"before it (right-aligned, pad item 0 where the length says so), and {N_NEG} negatives are drawn uniformly "
        f"without replacement from items the user never interacted with (seed {NEG_SEED}).",
        f"- Train users: one example per position after the first {MIN_PREFIX} interactions; the history is the up "
        f"to {HIST} items before the target. Examples are stored as the flat index of the target in `seq_items` plus "
        "the history length.",
        f"- Taste clusters: 2-means (k-means++ init, 10 restarts, seed {KMEANS_SEED}) on the train users' "
        "L1-normalised genre histograms over all their interactions. Every user gets the nearest centroid of their "
        "own histogram (probe and test users: every interaction before the target, not capped at 50). Cluster 0 is "
        "the larger one among train users.",
        "- Items are the movies with at least one rating, re-indexed 0..n_items-1 in movie-ID order "
        "(`item_movie_ids.npy`); users are re-indexed in user-ID order (`user_ids.npy`).",
        "- `user_demo` columns: gender one-hot (F, M), age bucket one-hot (" + ", ".join(AGE_NAMES) + "), "
        "occupation one-hot (0-20). `item_genres` columns: " + ", ".join(GENRES) + ".", "",
        "## Designs (applied at runtime by `harness/scale_rank.py`; the arrays here are design-free)", "",
        "- `blocks`: worker i is in group i % 2; group g's workers hold disjoint, even shares of the train users in "
        "taste cluster g (shuffled by block_seed). Owner = taste cluster.",
        "- `null`: train users split at random over all workers (block_seed); groups i % 2 carry no meaning. "
        "Owner = taste cluster.",
        "- `conflict`: a SYNTHETIC conflict, the ranking analogue of the vision `blocks` design (two groups sharing "
        "label indices with different meanings). Train users are split at random exactly as in `null`. Group-1 users "
        "(odd workers, and a random half of the probe and test users) see every item ID through a fixed random "
        "permutation pi without fixed points: histories, targets, negatives and candidates. pi and the probe/test "
        "halves are seeded by block_seed. Genre features follow the ID, so item k must serve movie k for group 0 and "
        "movie pi^-1(k) for group 1, and the genre histogram in the user features is computed from the IDs the user "
        "sees. Owner = group. Nothing in the real data motivates pi; it exists to create conflict on purpose.", "",
        "## Sizes", "",
        f"- {meta['n_users']} users, {meta['n_items']} items, {meta['n_interactions']} interactions, "
        f"{meta['train_examples']} train examples.",
        f"- Cluster sizes (cluster 0, cluster 1): train users {meta['cluster_users']['train']}, probe users "
        f"{meta['cluster_users']['probe']}, test users {meta['cluster_users']['test']}, train examples "
        f"{meta['cluster_train_examples']}.",
        f"- Cluster centroids, top genres: 0 = {', '.join(meta['cluster_top_genres'][0])}; "
        f"1 = {', '.join(meta['cluster_top_genres'][1])}.", "",
        "## Files", "", "| file | shape | dtype | bytes | sha256 |", "|---|---|---|---|---|",
    ]
    lines += [f"| `{n}.npy` | {tuple(v['shape'])} | {v['dtype']} | {v['bytes']} | `{v['sha256']}` |"
              for n, v in meta["files"].items()]
    lines += ["", "`meta.json` repeats these numbers; `parsed/` holds the validated int32 tables and `manifest.json`.", ""]
    (base / "README.md").write_text("\n".join(lines))


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ("download", "parse") else "build"
    {"download": download, "parse": parse, "build": build}[stage](root())
