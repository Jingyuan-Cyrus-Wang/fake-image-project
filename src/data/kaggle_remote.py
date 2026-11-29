"""Read parts of a Kaggle dataset zip without downloading the whole archive.

Kaggle serves dataset zips from Google Cloud Storage, which supports HTTP range requests.
`remotezip` uses that to read only the zip's central directory (file listing) and the
specific members we ask for. We use this for:
  * inspecting dataset layouts before writing loaders (CLAUDE.md rule 3), and
  * pulling tiny smoke-test subsets on the local machine (CLAUDE.md rule 4).
Full downloads in Colab use the normal `kaggle datasets download` CLI instead.
"""
import argparse
import collections
import os
import random

from remotezip import RemoteZip


def signed_zip_url(dataset: str) -> str:
    """Return a short-lived signed download URL for a Kaggle dataset zip.

    Uses the credentials already configured for the kaggle CLI. The URL itself contains
    no API token (only a temporary GCS signature), and we never print it.
    """
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest

    api = KaggleApi()
    api.authenticate()
    owner, slug, _ = api.split_dataset_string(dataset)
    with api.build_kaggle_client() as client:
        req = ApiDownloadDatasetRequest()
        req.owner_slug, req.dataset_slug = owner, slug
        resp = client.datasets.dataset_api_client.download_dataset(req)
        url = resp.url  # final URL after redirects (signed GCS link)
        resp.close()
    return url


def list_members(dataset: str):
    """Return [(name, compressed_size, file_size)] for every file in the dataset zip."""
    with RemoteZip(signed_zip_url(dataset)) as z:
        return [(i.filename, i.compress_size, i.file_size) for i in z.infolist() if not i.is_dir()]


def summarize(members, depth: int = 3):
    """Group files by their first `depth` path components and count files / bytes / extensions."""
    groups = collections.defaultdict(lambda: [0, 0, collections.Counter()])
    for name, _, size in members:
        parts = name.split("/")
        key = "/".join(parts[: min(depth, len(parts) - 1)]) or "."
        g = groups[key]
        g[0] += 1
        g[1] += size
        g[2][os.path.splitext(name)[1].lower()] += 1
    for key in sorted(groups):
        n, b, ext = groups[key]
        print(f"{key:<70} {n:>7} files {b / 1e6:>9.1f} MB  {dict(ext)}")


def extract_subset(dataset: str, out_dir: str, prefixes, per_prefix: int, seed: int = 42):
    """Download `per_prefix` random files under each path prefix into out_dir (keeps zip paths)."""
    rng = random.Random(seed)
    with RemoteZip(signed_zip_url(dataset)) as z:
        names = [i.filename for i in z.infolist() if not i.is_dir()]
        for p in prefixes:
            cand = sorted(n for n in names if n.startswith(p))
            pick = rng.sample(cand, min(per_prefix, len(cand)))
            for n in pick:
                z.extract(n, out_dir)
            print(f"{p}: extracted {len(pick)} / {len(cand)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--save", help="optional path to save the full file listing (TSV)")
    args = ap.parse_args()
    m = list_members(args.dataset)
    print(f"{args.dataset}: {len(m)} files, {sum(s for _, _, s in m) / 1e9:.2f} GB uncompressed")
    summarize(m, args.depth)
    if args.save:
        with open(args.save, "w") as f:
            for name, c, s in m:
                f.write(f"{name}\t{s}\n")
