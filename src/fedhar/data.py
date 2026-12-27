"""Participant-isolated datasets and explicit local data preparation."""

import csv
import hashlib
import io
import json
import shutil
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .storage import file_sha256, write_json, write_npz

UCI_URL = (
    "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
)
LABELS = ["walking", "walking_upstairs", "walking_downstairs", "sitting", "standing", "lying"]


@dataclass
class Dataset:
    """Rows of numeric features, integer labels, participant IDs and explicit splits."""

    x: np.ndarray
    y: np.ndarray
    subjects: np.ndarray
    split: np.ndarray
    feature_names: list[str]
    class_names: list[str]
    provenance: dict

    def validate(self):
        if self.x.ndim != 2 or min(self.x.shape) < 1:
            raise ValueError("Features must be a nonempty 2-D numeric matrix.")
        if (
            not (
                np.issubdtype(self.x.dtype, np.floating) or np.issubdtype(self.x.dtype, np.integer)
            )
            or not np.isfinite(self.x).all()
        ):
            raise ValueError("Features must be numeric and finite (no NaN or infinity).")
        n, d = self.x.shape
        if any(a.ndim != 1 or len(a) != n for a in (self.y, self.subjects, self.split)):
            raise ValueError("Features, labels, subjects and splits must have the same row count.")
        if not np.issubdtype(self.y.dtype, np.integer):
            raise ValueError("Labels must be integer class indices.")
        if len(self.class_names) < 2 or len(set(self.class_names)) != len(self.class_names):
            raise ValueError("At least two unique class names are required.")
        if len(self.feature_names) != d or len(set(self.feature_names)) != d:
            raise ValueError("Feature names must be unique and match the feature dimension.")
        if not all(isinstance(s, str) and s.strip() for s in self.feature_names + self.class_names):
            raise ValueError("Feature and class names must be nonempty strings.")
        if self.y.min() < 0 or self.y.max() >= len(self.class_names):
            raise ValueError("Labels are outside the class-name mapping.")
        if set(self.split.tolist()) != {"train", "validation", "test"}:
            raise ValueError("All three splits must exist: train, validation, test.")
        if any(not str(s).strip() for s in self.subjects):
            raise ValueError("Participant IDs cannot be empty.")
        for subject in np.unique(self.subjects):
            if len(np.unique(self.split[self.subjects == subject])) != 1:
                raise ValueError(f"Participant leakage: {subject!r} appears in multiple splits.")
        if len(self.client_ids) < 2:
            raise ValueError("Federation requires at least two training participants.")
        observed = set(self.y[self.split == "train"].tolist())
        if observed != set(range(len(self.class_names))):
            raise ValueError("Every declared class must appear in training; check dummy labels.")
        return self

    @property
    def client_ids(self):
        return sorted(np.unique(self.subjects[self.split == "train"]).tolist())

    def rows(self, split):
        mask = self.split == split
        return self.x[mask], self.y[mask]

    def fingerprint(self):
        digest = hashlib.sha256()
        for a in (self.x.astype("<f8"), self.y.astype("<i8")):
            digest.update(str(a.shape).encode())
            digest.update(np.ascontiguousarray(a).tobytes())
        digest.update(
            json.dumps(
                [
                    self.subjects.tolist(),
                    self.split.tolist(),
                    self.feature_names,
                    self.class_names,
                    self.provenance,
                ],
                sort_keys=True,
            ).encode()
        )
        return digest.hexdigest()

    def summary(self):
        return {
            "rows": len(self.y),
            "features": self.x.shape[1],
            "classes": self.class_names,
            "fingerprint": self.fingerprint(),
            "provenance": self.provenance,
            "splits": {
                s: {
                    "rows": int(np.sum(self.split == s)),
                    "participants": sorted(np.unique(self.subjects[self.split == s]).tolist()),
                    "class_counts": np.bincount(
                        self.y[self.split == s], minlength=len(self.class_names)
                    ).tolist(),
                }
                for s in ("train", "validation", "test")
            },
        }

    def save(self, path):
        self.validate()
        write_npz(
            path,
            x=self.x,
            y=self.y,
            subjects=self.subjects.astype(str),
            split=self.split.astype(str),
            feature_names=np.array(self.feature_names),
            class_names=np.array(self.class_names),
            provenance=np.array(json.dumps(self.provenance)),
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as a:
            ds = cls(
                a["x"],
                a["y"],
                a["subjects"].astype(str),
                a["split"].astype(str),
                a["feature_names"].tolist(),
                a["class_names"].tolist(),
                json.loads(str(a["provenance"])),
            )
        return ds.validate()


def demo_dataset(seed=42):
    """Artificial classification fixture, NOT real wearable data or an accuracy benchmark."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 1.5, (6, 12))
    xs, ys, subjects, splits = [], [], [], []
    for i in range(10):
        # Each client has all labels, with deliberately unequal label frequencies and sensor shifts.
        y = rng.choice(6, 120, p=rng.dirichlet(np.ones(6) * 4))
        y[:6] = np.arange(6)
        x = centers[y] + rng.normal(0, 0.55, (120, 12)) + rng.normal(0, 0.2, 12)
        xs.append(x)
        ys.append(y)
        subjects.extend([f"participant_{i:02d}"] * len(y))
        splits.extend(["train" if i < 6 else "validation" if i < 8 else "test"] * len(y))
    return Dataset(
        np.concatenate(xs),
        np.concatenate(ys),
        np.array(subjects),
        np.array(splits),
        [f"feature_{i:02d}" for i in range(12)],
        LABELS.copy(),
        {
            "source": "synthetic-demo",
            "seed": seed,
            "warning": "Artificial fixture. Scores are not real-world HAR evidence.",
        },
    ).validate()


def import_csv(source, destination):
    """Import numeric features with participant, split and label columns; preserve input ordering."""
    with Path(source).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)):
            raise ValueError("CSV has duplicate column names.")
        reserved = {"participant", "split", "label"}
        if not reserved.issubset(fields):
            raise ValueError("CSV needs participant, split, label, and numeric feature columns.")
        features = [f for f in fields if f not in reserved]
        rows = list(reader)
    if not rows or not features:
        raise ValueError("CSV must contain data rows and at least one feature.")
    if any(None in r or any(v is None or not v.strip() for v in r.values()) for r in rows):
        raise ValueError("CSV contains blank values or inconsistent row lengths.")
    names = sorted({r["label"] for r in rows})
    ds = Dataset(
        np.array([[float(r[f]) for f in features] for r in rows]),
        np.array([names.index(r["label"]) for r in rows], dtype=np.int64),
        np.array([r["participant"] for r in rows]),
        np.array([r["split"] for r in rows]),
        features,
        names,
        {"source": "custom-csv", "sha256": file_sha256(source)},
    )
    ds.save(destination)
    return ds


def prepare_uci(
    destination, cache, archive=None, expected_sha256=None, validation_subjects=(5, 16, 25)
):
    """Read only named UCI members, without extracting paths from an untrusted ZIP."""
    destination, cache = Path(destination), Path(cache)
    if destination.exists():
        raise ValueError(f"Dataset already exists: {destination}. Use a new output path.")
    cache.mkdir(parents=True, exist_ok=True)
    source = Path(archive) if archive else cache / "uci-har.zip"
    if not source.exists():
        if archive:
            raise ValueError(f"Archive not found: {source}")
        with tempfile.NamedTemporaryFile(dir=cache, suffix=".part", delete=False) as out:
            temporary = Path(out.name)
            try:
                request = urllib.request.Request(UCI_URL, headers={"User-Agent": "FedHAR/0.1"})
                with urllib.request.urlopen(request, timeout=60) as response:
                    shutil.copyfileobj(response, out)
            except Exception:
                out.close()
                temporary.unlink(missing_ok=True)
                raise
        temporary.replace(source)
    checksum = file_sha256(source)
    if expected_sha256 and checksum.lower() != expected_sha256.lower():
        raise ValueError("Archive SHA-256 mismatch. No dataset was prepared.")
    with zipfile.ZipFile(source) as outer:
        nested = next((n for n in outer.namelist() if n.endswith("UCI HAR Dataset.zip")), None)
        if nested:
            if outer.getinfo(nested).file_size > 200_000_000:
                raise ValueError("Nested dataset archive is unexpectedly large.")
            context = zipfile.ZipFile(io.BytesIO(outer.read(nested)))
        else:
            context = outer
        try:

            def read(suffix):
                candidates = [
                    n
                    for n in context.namelist()
                    if n.endswith("/" + suffix) and "__MACOSX" not in n
                ]
                if len(candidates) != 1:
                    raise ValueError(f"Expected exactly one UCI member: {suffix}")
                if context.getinfo(candidates[0]).file_size > 100_000_000:
                    raise ValueError("Dataset member is unexpectedly large.")
                return context.read(candidates[0])

            x_train = np.loadtxt(io.BytesIO(read("train/X_train.txt")))
            x_test = np.loadtxt(io.BytesIO(read("test/X_test.txt")))
            y_train = np.loadtxt(io.BytesIO(read("train/y_train.txt")), dtype=np.int64) - 1
            y_test = np.loadtxt(io.BytesIO(read("test/y_test.txt")), dtype=np.int64) - 1
            s_train = np.loadtxt(io.BytesIO(read("train/subject_train.txt")), dtype=np.int64)
            s_test = np.loadtxt(io.BytesIO(read("test/subject_test.txt")), dtype=np.int64)
            features = [
                f"{i:03d}_{line.split(maxsplit=1)[1]}"
                for i, line in enumerate(read("features.txt").decode().strip().splitlines(), 1)
            ]
        finally:
            if context is not outer:
                context.close()
    if not set(validation_subjects).issubset(set(s_train.tolist())):
        raise ValueError("Validation participants must come from the official training split.")
    split = np.where(np.isin(s_train, validation_subjects), "validation", "train")
    ds = Dataset(
        np.vstack([x_train, x_test]),
        np.concatenate([y_train, y_test]),
        np.array([str(s) for s in np.concatenate([s_train, s_test])]),
        np.concatenate([split, np.full(len(y_test), "test")]),
        features,
        LABELS.copy(),
        {
            "source": "UCI HAR",
            "url": UCI_URL,
            "archive_sha256": checksum,
            "checksum_verification": "caller-supplied"
            if expected_sha256
            else "recorded-on-download",
            "doi": "10.24432/C54S4K",
            "license": "CC BY 4.0 (UCI listing)",
            "representation": "561 published engineered features; not raw phone signals",
            "validation_subjects": list(validation_subjects),
        },
    )
    ds.save(destination)
    write_json(destination.with_suffix(".manifest.json"), ds.summary())
    return ds
