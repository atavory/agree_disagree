# Data

The datasets are not part of this repository. Two scripts download the public sources and rebuild the
exact language-modelling and MovieLens files used in the paper; CIFAR-100 is used as published (see the end). Check your build against the byte counts and sha256 sums below.

| script | output (under the data root) | read by |
|---|---|---|
| `prep_lm_data.py` | `lm/<domain>/{train,test}.bin`: byte-level language-modelling data in four domains | `harness/scale_lm.py` |
| `prep_ml1m.py` | `ml1m/*.npy`: MovieLens-1M next-item ranking arrays | `harness/scale_rank.py` |

Do not put raw downloads or derived arrays (`raw/`, `parsed/`, `*.bin`, `*.npy`) in public repositories.
MovieLens-1M in particular may not be redistributed without separate permission from GroupLens (see its
license below).

## Running the scripts

Both scripts take the data root from `DF_DATA_ROOT`. The default is `data`, relative to the current
directory, which is also the harness default, so run the scripts from the repository root. They need
Python 3.8 or newer. Everything except the MovieLens `build` stage uses only the standard library, and
downloads go through `urllib.request`. Downloaded files are untrusted input: the scripts read them in
memory with `zipfile`, `tarfile` and string parsing and never extract or execute them. The stages that
parse downloads run in isolated mode (`python3 -I`).

Byte-level LM data:

```sh
python3 -I data/prep_lm_data.py download   # all four domains; --only tinystories,wikitext,cpython,french picks some
python3 -I data/prep_lm_data.py build      # data/lm/<domain>/{train,test}.bin and data/lm/manifest.json
python3 -I data/prep_lm_data.py readme     # data/lm/README.md from manifest.json
python3 -I data/prep_lm_data.py clean      # deletes data/lm/raw/ (manifest.json keeps its sha256 sums)
```

MovieLens-1M (the `build` stage needs numpy):

```sh
python3 -I data/prep_ml1m.py download      # ml-1m.zip and the published ml-1m.zip.md5 into data/ml1m/raw/
python3 -I data/prep_ml1m.py parse         # checks the md5, validates every field, writes data/ml1m/parsed/
python3 data/prep_ml1m.py build            # task arrays, meta.json and README.md in data/ml1m/
```

To run from inside `data/`, set the root explicitly, for example
`DF_DATA_ROOT=. python3 -I prep_lm_data.py download` or `DF_DATA_ROOT=. python3 -I prep_ml1m.py download`.

## Byte-level LM data (`prep_lm_data.py`)

Each domain directory holds `train.bin` and `test.bin`: raw UTF-8 text bytes, read with
`np.fromfile(path, dtype=np.uint8)`. `harness/scale_lm.py` keeps the last 5% of each `train.bin` as the
probe region. The build caps `train.bin` at 30 MiB (31,457,280 bytes) and `test.bin` at 1 MiB
(1,048,576 bytes) and cuts at story, article, file or paragraph boundaries. The paper's copy was built on
2026-11-21. The `build` stage records every detail, including the book and file lists, in
`lm/manifest.json`, and the `readme` stage renders it as `lm/README.md`.

| domain | train.bin bytes | test.bin bytes | license |
|---|---|---|---|
| tinystories | 31,456,938 | 1,047,830 | CDLA-Sharing-1.0 (dataset card of roneneldan/TinyStories) |
| wikitext | 31,450,669 | 1,042,878 | CC BY-SA 3.0 (Wikipedia text; WikiText-103, Merity et al. 2016) |
| cpython | 31,442,297 | 896,959 | PSF License Version 2 (Python Software Foundation; see LICENSE in the tarball) |
| french | 31,457,232 | 1,048,288 | Public domain in the USA (Project Gutenberg); PG header/footer and trademark text stripped |

Total: 129,843,091 bytes.

### Sources and splits

Train and test come from disjoint sources: different official splits (TinyStories, WikiText-103),
disjoint file sets (CPython) or disjoint books (French).

#### tinystories
- train_source: https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt bytes 0-33554431: whole stories after the first <|endoftext|>, cut after the last one that fits
- test_source: https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt (official validation split) bytes 0-1572863, same rule
- stories: {"train": 38388, "test": 1292}

Only these byte ranges are downloaded (HTTP Range requests).

#### wikitext
- train_source: https://wikitext.smerity.com/wikitext-103-raw-v1.zip :: wikitext-103-raw/wiki.train.raw, leading articles up to 31457280 B
- test_source: https://wikitext.smerity.com/wikitext-103-raw-v1.zip :: wikitext-103-raw/wiki.test.raw (official test split), leading articles up to 1048576 B
- articles: {"train": 1858, "test": 44}

#### cpython
- commit: ebf955df7a89ed0c7968f79faec1de49f61ed7cb
- py_files: 2108
- skipped: {"not_utf8": 3, "too_large": 1, "nul": 0}
- source: https://github.com/python/cpython/archive/refs/tags/v3.14.0.tar.gz: .py files that decode as UTF-8, <= 524288 B, no NUL bytes
- split: files ordered by sha256(path); test = leading files up to 1 MiB, train = following files
- files_used: {"test": 42, "train": 1746}

Each file is stored as a `# file: <path>` line, then its text without trailing newlines, then a newline
and two blank lines.

#### french
- source: https://gutenberg.pglaf.org/cache/epub/{id}/pg{id}.txt
- split: whole books: test books are disjoint from train books
- test_books: [13765, 4785, 7461]
- train_books: [14155, 5711, 798, 13951, 17489, 5097, 2650, 11049, 17457, 4650, 13892, 13256, 14288, 36477, 18921, 39976, 16239, 13793, 32854, 17983, 19657, 6497, 17989, 4791, 796, 11131, 14157, 17493, 5250, 13952, 14287, 2998, 12666, 33808, 13861, 18340, 4559, 6377, 31939, 17494, 16852, 17990, 7442, 11450, 2999, 28827, 17518, 5154, 17991]
- note: train = train books in list order, cut at a paragraph boundary <= 30 MiB

For every book the script checks that the header says `Language: French`, keeps the text between the
Project Gutenberg START and END markers, and drops leading producer, proofreader and transcriber credit
paragraphs and trailing "End of Project Gutenberg" or "Fin du Projet Gutenberg" paragraphs. The test books
are joined in the order above and cut at a paragraph boundary <= 1 MiB. The books come from the gutenberg.pglaf.org mirror because
www.gutenberg.org was down for maintenance on 2026-11-21.

### sha256

| file | bytes | sha256 |
|---|---|---|
| tinystories/train.bin | 31,456,938 | `7f0fda9e7d5829637b104d5e93d85d3a53f7da8a1b5b296da118d1ab7f0344ff` |
| tinystories/test.bin | 1,047,830 | `2ceb16471a46f51756c7e89a4d3ca685fc78a6567138540891f837b41ee886d0` |
| wikitext/train.bin | 31,450,669 | `1898dae472495db0e3aa3c04ca58e3cc3645060c21729d9f68ce3c1ee45e5841` |
| wikitext/test.bin | 1,042,878 | `dc585434ea4ecf2d93254b24a7371615c364ca87045bf00ece6a243f5057cee0` |
| cpython/train.bin | 31,442,297 | `a0dc28867483d2f78524760bef3de7fd670df28b38644136b1782b2b476832c1` |
| cpython/test.bin | 896,959 | `9aca9bdcac59982820ca1f21efb0804a2b0ca4e59b200ec83a2ed844edeb3094` |
| french/train.bin | 31,457,232 | `c0a19ca4a447863ecafa44c9912df22f3d0f044c429dc0aef945d49f6111c165` |
| french/test.bin | 1,048,288 | `1a505de0758fe3e51a54c0cdd6d58f702a8af68c7bfe2a590dead3b647fa215e` |

### Raw downloads of the paper's build

The `clean` stage deletes `lm/raw/`, and `manifest.json` keeps these sums. If a rebuilt `.bin` file
differs, compare your downloads with this table first.

| raw file | bytes | sha256 |
|---|---|---|
| cpython/cpython-v3.14.0.tar.gz | 31,151,111 | `703f51b3c79eeb0c31c044de10c0bdf3e45db86c495e13f735cd3afa01f650ab` |
| gutenberg/pg11049.txt | 413,656 | `61cbee9b9442686440b3646e259138d9b319a1ad30caaa2a9428b2b0a432d64b` |
| gutenberg/pg11131.txt | 312,767 | `1b80950058511ba8f876eb7e8860e009631be5b40ab5e7efc7a6d7e6eeee674d` |
| gutenberg/pg11450.txt | 465,519 | `68191ccc5474cf62b335bf35c2e2956bc22854d6636866294df9fa170f211d2f` |
| gutenberg/pg12666.txt | 668,033 | `09be6a40eb49199db766df4b05dcb882ca053ffda1035f8d5113462bd9086e30` |
| gutenberg/pg13256.txt | 521,850 | `b4a926e80747273132a94f0072da6a8bf38ca3eb4cdc14e4c66920232ebf89fc` |
| gutenberg/pg13765.txt | 545,907 | `e1800ec16e32ba4f09e39e73fb6d43a8fa066b43b818d38ede742854d2ee2231` |
| gutenberg/pg13793.txt | 635,528 | `913356bede5fde9489adfedea410cafa5f9d6c4adec06c4cccfa202e38f5bfa3` |
| gutenberg/pg13861.txt | 204,012 | `43ccb489417ccefb51650e709280006645c99348243ff65052181765d5b47c37` |
| gutenberg/pg13892.txt | 693,424 | `ad7b1b2e7edf8687d209ecc33fed742eb165bc5939590c2344fc4f4b5c109049` |
| gutenberg/pg13951.txt | 1,450,561 | `46c01913219e6ff165256b8cbcaec7034b004f785a147341911b3caee70ccfcc` |
| gutenberg/pg13952.txt | 1,760,010 | `56cc17b873c3e2a76d33acbb6aaf9c359321845cebe0a328fd002f9ac1ef890f` |
| gutenberg/pg14155.txt | 751,987 | `93f0a2259dbaf5fde6e7b96adc22346d52f80eb1e9319336c8381a045efe40cd` |
| gutenberg/pg14157.txt | 591,951 | `da78df3bf68c58c13372721f3e406714204bdfd5aa76cb59497288269ad3243f` |
| gutenberg/pg14163.txt | 1,311,743 | `6f2ca6dcae99d35ad11b6ea8982f0f46a6a618ad455dc283a24a28607d7de875` |
| gutenberg/pg14287.txt | 1,292,768 | `ae5b2c092ee1a1bdeada9a3f27f28f67b5f6247a8ffae0784292a943cc8cc1ef` |
| gutenberg/pg14288.txt | 809,031 | `b2b204fb216b342d9cffbaaf7df4dc99b6a014704887f1365458aa8b2aeb65c5` |
| gutenberg/pg16239.txt | 305,848 | `4638b7181e6632557bd376f09c9ae63492d18c10a55efe3e3b48bc3aa7002b88` |
| gutenberg/pg16852.txt | 974,534 | `fd7c65f34fe4df48df555303c8d64dff0af1c78ab10bf6a6256de4af690789fb` |
| gutenberg/pg17457.txt | 480,714 | `ac648c89e72a1b746817c03e53ba0f2bcb5771d0f531975d5ed929d4c30918bf` |
| gutenberg/pg17489.txt | 710,496 | `a5de514ba7b9f2e1790e7e259c4e8b7a35ae1d29e4bf9a5f8767039c58b80503` |
| gutenberg/pg17493.txt | 629,938 | `ffddbcee83e3c537b5586bfbbaf97ea6fab2b04250b9efaa63c027ab20aaffd0` |
| gutenberg/pg17494.txt | 556,738 | `79894e327a20044dad5b93dd7d1fae0a8c06b74b86cd9f19d37bb54ffbacd44f` |
| gutenberg/pg17518.txt | 786,691 | `5ceb65a2be245776a61aaa15f311b9b31964c1826121a3ba65ddd3bfae7fa4af` |
| gutenberg/pg17983.txt | 372,866 | `1e0d5b847c59360399b90b007c5134c7e76d9f0abb539637a9518181c1d1cf65` |
| gutenberg/pg17989.txt | 784,416 | `9ea7a8b127a9dfa36de0b0cf9c2e26293beea5c37a0fc988fb9308b63160f282` |
| gutenberg/pg17990.txt | 761,210 | `d3df81d687dfd2ba8e7d219287e767b659c189657c51a3f5433e1ba71f0d0613` |
| gutenberg/pg17991.txt | 727,608 | `49cacb5455e93bebcd744a572447819a9a7f7161fb3516b5fdccbac7a4e2f571` |
| gutenberg/pg18340.txt | 404,777 | `82b0bbf7cc57ec08cc81fe29ff292f2adc699405f22dfdc7286e0e7f04244a63` |
| gutenberg/pg18921.txt | 744,277 | `dd4aba8a15011cd9c59cebbe5ec95df4a46d942e83f638041566ec260fd4a912` |
| gutenberg/pg19657.txt | 1,117,118 | `91e3524d6e7816cda822f97fae3f49af204c7e32ad71ca23002de9e83e935f80` |
| gutenberg/pg2650.txt | 1,084,467 | `9ebdb837f733f41d6a822e010d1ccbf14b4ddafad0131482461edb72b55b0936` |
| gutenberg/pg28827.txt | 497,830 | `9e73b4464013c7bc0f8f0b4acccfae1348a36de2213cbfe6a8ce29baa6c61629` |
| gutenberg/pg2998.txt | 445,254 | `d23f9d231eed199a7ebab51af574a36dde00662b0310501b874b9f36db1bdd2f` |
| gutenberg/pg2999.txt | 423,676 | `264ea3604c26dc78f155e6f1ecc2810ab956626ec3ac31ceda876c38209a4e49` |
| gutenberg/pg31939.txt | 242,601 | `c421faa70420dbc6cc03145baa9c56ad727ae1eeed358b62750426d1d795c938` |
| gutenberg/pg32854.txt | 372,949 | `c2e449f8db58167e3e903697a9d9e7ac0d6864f11e2acedabd5e60b9526aa036` |
| gutenberg/pg33808.txt | 487,974 | `3d3e3f821da311575d9b3c1548cb5318bcb7005dfc2790fe1523475d145a1a97` |
| gutenberg/pg36477.txt | 450,941 | `f1e9c685ae131baf7ed1885639b9455b29702663ee9b9dc7aa4161753d02a9a9` |
| gutenberg/pg39976.txt | 589,375 | `33832fa172321ca80a5bf81824ebe0d6e858f6056a77a42b1c95a5b06e4ded49` |
| gutenberg/pg4559.txt | 222,258 | `954f8780abd0ad7918d2cb1080f84c993954ec99aa851df629b9d9f3d2a65780` |
| gutenberg/pg4650.txt | 234,120 | `1cc10ab3268a76aa01bd3f9722ae2ae0e5e36b869a18b0bb0832b75bc0327806` |
| gutenberg/pg4785.txt | 368,707 | `d722a121be5555900a3c15fba35ca5ac300295388d2bf4e1e2969a7569613d27` |
| gutenberg/pg4791.txt | 461,113 | `cc2c572afc2b2965e252ed8626c4e023b54e272f3a83594f10bc8d7bc6a9f5d6` |
| gutenberg/pg5097.txt | 942,632 | `53507b025cd3580f4fbfa546baabb36f25adfb48b581c5b5016d91ad69d36c68` |
| gutenberg/pg5154.txt | 823,333 | `c953dbf491527e766e590b012e871caf4caaa24cc657fff526cb241dd032dad2` |
| gutenberg/pg5250.txt | 932,746 | `7f549dcb77456ed43bc2e29d5966eeb11fbef5dc365d6019fc6eb51ea59ad3a4` |
| gutenberg/pg5711.txt | 1,076,977 | `7bbd0d116a119b0626b88d7f8e7e5196831e348395249df6d0ec61abc30e583b` |
| gutenberg/pg6377.txt | 333,284 | `663e51beff7391d0c9a1299ddc888fdf9f43c4295ce50e0773644f3b66dee8f2` |
| gutenberg/pg6497.txt | 1,018,417 | `1401576eda51e74741a652006ba31377c89247ffffec203e6d76c1942cd9c0af` |
| gutenberg/pg7442.txt | 693,302 | `fed682895dcb10066770d794f917f0328466017f8ae084704189c74082c634e0` |
| gutenberg/pg7461.txt | 441,239 | `55f93ec47c70eb7847922bc4b01a99fe00ff411bf87c647e4dd39df67b37f448` |
| gutenberg/pg796.txt | 1,147,092 | `5b66cefbfc576dc30beff2e49bd7ee2df7745a4b99a1e0a75c9d4f41102dbd0e` |
| gutenberg/pg798.txt | 1,076,208 | `b6f04cb3eddb53d7e35889b8910e7f83d8ab6f4c0d83e47c18d827f6b83e53f8` |
| tinystories/TinyStoriesV2-GPT4-train.bytes0-33554431.txt | 33,554,432 | `3a0c076a6b84c43111a7b228780fba4ff93e44841fd95e6e7faf63085c6f73a7` |
| tinystories/TinyStoriesV2-GPT4-valid.bytes0-1572863.txt | 1,572,864 | `9618b04298c0893ebf0a240f7c30d9fd073db846748e20dd9078f08dec612fff` |
| wikitext/wikitext-103-raw-v1.zip | 191,984,949 | `91c00ae287f0d699e18605c84afc9e45c192bc6b7797ff8837e5474655a33794` |

## MovieLens-1M (`prep_ml1m.py`)

Source: https://files.grouplens.org/datasets/movielens/ml-1m.zip (GroupLens Research, University of
Minnesota) and its published `ml-1m.zip.md5`. The archive is kept as downloaded and is never extracted.
The `download` stage always exits with status 0, so check that it printed `ok=True` for both files; the md5 check
below happens only when `raw/ml-1m.zip.md5` was downloaded. The `parse` stage reads it in place with an isolated
interpreter and stops if its md5 differs from the
published one. The `build` stage writes `ml1m/README.md` and `ml1m/meta.json`, which repeat the numbers
below.

### Checksums (the paper's copy, downloaded on 2026-11-21)

- `raw/ml-1m.zip`: 5917549 bytes, sha256 `a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20`, md5 `c4d9eecfca2ab87c1945afe126590906` (matches the published md5)
- `ml-1m/ratings.dat` (inside the zip): 24594131 bytes, sha256 `506d64ca44484487c11dc2d9a28de5c54948213e6b96285e298afe28d6ea4e0f`
- `ml-1m/users.dat` (inside the zip): 134368 bytes, sha256 `1dc3a95300cb19f7c10e027daf29b8cdf1d908dab65b5edfb45950aa389a10a3`
- `ml-1m/movies.dat` (inside the zip): 171308 bytes, sha256 `0140fc2356357c1a851d0f52e893a1e4d3696df632c4141cea8d5bc3d621f0b9`
- `ml-1m/README` (inside the zip): 5577 bytes, sha256 `2d5ddce86ccbd247207456165827b4b9ddf27282bca93807d4c763e28414f133`

### License (GroupLens research-use terms)

Summary: research use only; no redistribution of the data without separate permission from GroupLens; no
commercial or revenue-bearing use without permission from a GroupLens faculty member; do not state or imply
endorsement by the University of Minnesota or GroupLens; acknowledge the data in publications by citing
F. Maxwell Harper and Joseph A. Konstan, "The MovieLens Datasets: History and Context", ACM TiiS 5(4):19,
2015, https://doi.org/10.1145/2827872. Keep `raw/` and the derived arrays off public repositories.
Verbatim license section of the archive README:

```
USAGE LICENSE
================================================================================

Neither the University of Minnesota nor any of the researchers
involved can guarantee the correctness of the data, its suitability
for any particular purpose, or the validity of results based on the
use of the data set.  The data set may be used for any research
purposes under the following conditions:

     * The user may not state or imply any endorsement from the
       University of Minnesota or the GroupLens Research Group.

     * The user must acknowledge the use of the data set in
       publications resulting from the use of the data set
       (see below for citation information).

     * The user may not redistribute the data without separate
       permission.

     * The user may not use this information for any commercial or
       revenue-bearing purposes without first obtaining permission
       from a faculty member of the GroupLens Research Project at the
       University of Minnesota.

If you have any further questions or comments, please contact GroupLens
<grouplens-info@cs.umn.edu>. 

CITATION
================================================================================

To acknowledge use of the dataset in publications, please cite the following
paper:

F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History
and Context. ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4,
Article 19 (December 2015), 19 pages. DOI=http://dx.doi.org/10.1145/2827872
```

### Preprocessing and splits

- Implicit feedback: every rating is an interaction. Each user's interactions are sorted by timestamp; ties keep the order of `ratings.dat`.
- Users split at random (seed 1) into disjoint train / probe / test sets of 4832 / 604 / 604 users.
- Probe and test users: the last interaction is the target, the history is the up to 50 interactions before it (right-aligned, pad item 0 where the length says so), and 100 negatives are drawn uniformly without replacement from items the user never interacted with (seed 3).
- Train users: one example per position after the first 5 interactions; the history is the up to 50 items before the target. Examples are stored as the flat index of the target in `seq_items` plus the history length.
- Taste clusters: 2-means (k-means++ init, 10 restarts, seed 2) on the train users' L1-normalised genre histograms over all their interactions. Every user gets the nearest centroid of their own histogram (probe and test users: every interaction before the target, not capped at 50). Cluster 0 is the larger one among train users.
- Items are the movies with at least one rating, re-indexed 0..n_items-1 in movie-ID order (`item_movie_ids.npy`); users are re-indexed in user-ID order (`user_ids.npy`).
- `user_demo` columns: gender one-hot (F, M), age bucket one-hot (<18, 18-24, 25-34, 35-44, 45-49, 50-55, 56+), occupation one-hot (0-20). `item_genres` columns: Action, Adventure, Animation, Children's, Comedy, Crime, Documentary, Drama, Fantasy, Film-Noir, Horror, Musical, Mystery, Romance, Sci-Fi, Thriller, War, Western.

### Designs (applied at runtime by `harness/scale_rank.py`; the arrays here are design-free)

- `blocks`: worker i is in group i % 2; group g's workers hold disjoint, even shares of the train users in taste cluster g (shuffled by block_seed). Owner = taste cluster.
- `null`: train users split at random over all workers (block_seed); groups i % 2 carry no meaning. Owner = taste cluster.
- `conflict`: a SYNTHETIC conflict, the ranking analogue of the vision `blocks` design (two groups sharing label indices with different meanings). Train users are split at random exactly as in `null`. Group-1 users (odd workers, and a random half of the probe and test users) see every item ID through a fixed random permutation pi without fixed points: histories, targets, negatives and candidates. pi and the probe/test halves are seeded by block_seed. Genre features follow the ID, so item k must serve movie k for group 0 and movie pi^-1(k) for group 1, and the genre histogram in the user features is computed from the IDs the user sees. Owner = group. Nothing in the real data motivates pi; it exists to create conflict on purpose.

### Sizes

- 6040 users, 3706 items, 1000209 interactions, 774356 train examples.
- Cluster sizes (cluster 0, cluster 1): train users [2615, 2217], probe users [324, 280], test users [317, 287], train examples [418447, 355909].
- Cluster centroids, top genres: 0 = Drama 0.232, Comedy 0.213, Romance 0.091, Action 0.077, Thriller 0.076; 1 = Action 0.165, Comedy 0.119, Drama 0.119, Sci-Fi 0.110, Thriller 0.107.

### Files

The random split, the k-means initialisation and the negatives come from numpy's `default_rng` with the
seeds above. numpy does not promise identical `Generator` streams across releases, so another numpy
version can produce different arrays and hashes.

| file | shape | dtype | bytes | sha256 |
|---|---|---|---|---|
| `item_genres.npy` | (3706, 18) | uint8 | 66836 | `3de61f3a26619091dbfb09cfc286db953f3559d7d579d7d1ff8b79c57c2ae42c` |
| `item_movie_ids.npy` | (3706,) | int32 | 14952 | `1ae8601f04b6bec02c6211a648a14c6fede9ba9d5b53be3278d9f1a3cd6bdeda` |
| `user_ids.npy` | (6040,) | int32 | 24288 | `46db5b524a90ddfe2de87a6e9eec67d498c2a4bd14450564ef1fb0e5a4e66b6e` |
| `user_demo.npy` | (6040, 30) | uint8 | 181328 | `1480eb5ac07046c23e7aead038299313aa27409e984967dabe5a1b213bb9371c` |
| `user_split.npy` | (6040,) | int8 | 6168 | `666baefb1414ad3b9cfa46010adbbc1117819c55713ccc8f44cc386495432a31` |
| `user_cluster.npy` | (6040,) | int8 | 6168 | `5529ffe36180bfb8880d02b6f387e16ae59d33d7ba49e82885f0644ab8458b03` |
| `user_genre_hist.npy` | (6040, 18) | float32 | 435008 | `29b3b1e5c54f9c61d721dab82d7a126ac7106391401480c9aca97583e33f9d7b` |
| `cluster_centroids.npy` | (2, 18) | float32 | 272 | `3c0097e7d09a3b2f75996786e423cf31d2f930345dfb90023b11c8917a852ef8` |
| `seq_items.npy` | (1000209,) | int32 | 4000964 | `b44bd1a42ef61a6eae67e1e15b5faf3b8f84c9bbb9f89b264e5dd22e3e1f6847` |
| `seq_offsets.npy` | (6041,) | int64 | 48456 | `6703a9ef8ec23e00e15f2fb27e6ee9f7b3b2e4a44899122abeaa71d501afa371` |
| `probe_users.npy` | (604,) | int32 | 2544 | `706d36f833bec0780b7301368aa4f7374c0d1d8dcd136949a323a14e79187acc` |
| `probe_hist.npy` | (604, 50) | int32 | 120928 | `83144d08b49b7093879bbec89ddeee6e27682fd6d058eed38af3f2ecfdd465e7` |
| `probe_hlen.npy` | (604,) | uint8 | 732 | `5d3ca275b5af73beca79c8ac3ec3aa2a38cd1a017323aca350ec08b1dc8053c1` |
| `probe_target.npy` | (604,) | int32 | 2544 | `f11fcee440f21f45c2086cf6c44adf54804a3023cff294421c6048a78e45623a` |
| `probe_negs.npy` | (604, 100) | int32 | 241728 | `1c994cb78dc3efaafe2251c25993e6216a2e41bcc14a9cd2cd282fbdb97288a4` |
| `test_users.npy` | (604,) | int32 | 2544 | `29e496bf50902730b85d8e3f36631f5fd37b355c8ca17dfbc7c64cd8ed83a12e` |
| `test_hist.npy` | (604, 50) | int32 | 120928 | `817ae91f3fac2c544964a31fb98d3ae9f2931fa6e168ef023166f8823d6f9792` |
| `test_hlen.npy` | (604,) | uint8 | 732 | `b171a4e6852b2e6efb7c486299d41501fcbd83a5efc2029573ece9b360ea20f3` |
| `test_target.npy` | (604,) | int32 | 2544 | `016b30eb644851484f151781a438268b7b5ccd29e551bcba03b65e709889b154` |
| `test_negs.npy` | (604, 100) | int32 | 241728 | `75def4b44457cac62df398c6c516acc92e37431330be3378c38b54a3cfb8d35a` |
| `train_ex_flat.npy` | (774356,) | int32 | 3097552 | `0987192c0d2bd099104163eb1ec9ac08c71dbd73bae27eeef6ffe7363eca203a` |
| `train_ex_user.npy` | (774356,) | int32 | 3097552 | `df778954e433423748a3fffbb4dae37b712e429b00defca34295ef3e448c706b` |
| `train_ex_hlen.npy` | (774356,) | uint8 | 774484 | `debf71824abbdc820b273413257161cc978e7cf1d1ce844fe49f63dc9d38b83d` |

## CIFAR-100 (vision task)

The vision task reads the binary version of CIFAR-100 (Krizhevsky, "Learning Multiple Layers of Features from Tiny
Images", 2009), downloaded from https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz and extracted to
`data/cifar100/cifar-100-binary/`. It is not redistributed here. The copy used in the paper:

| file | bytes | sha256 |
|---|---|---|
| `cifar-100-binary/train.bin` | 153700000 | `f31298fc616915fa142368359df1c4ca2ae984d6915ca468b998a5ec6aeebf29` |
| `cifar-100-binary/test.bin` | 30740000 | `d8b1e6b7b3bee4020055f0699b111f60b1af1e262aeb93a0b659061746f8224a` |
