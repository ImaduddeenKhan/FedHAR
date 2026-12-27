import csv
import io
import zipfile

import numpy as np
import pytest

from fedhar.data import Dataset, demo_dataset, import_csv, prepare_uci
from fedhar.storage import file_sha256


def test_roundtrip_and_participant_isolation(dataset, tmp_path):
    path = tmp_path / "data.npz"
    dataset.save(path)
    restored = Dataset.load(path)
    assert restored.fingerprint() == dataset.fingerprint()
    splits = [set(restored.subjects[restored.split == s]) for s in ("train", "validation", "test")]
    assert not splits[0] & splits[1] and not splits[0] & splits[2] and not splits[1] & splits[2]
    assert restored.summary()["splits"]["test"]["rows"] == 240


def test_participant_leakage_rejected(dataset):
    dataset.split[0] = "test"
    with pytest.raises(ValueError, match="leakage"):
        dataset.validate()


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_features_rejected(dataset, bad):
    dataset.x[0, 0] = bad
    with pytest.raises(ValueError, match="finite"):
        dataset.validate()


def test_dummy_labels_rejected(dataset):
    dataset.y[:] = 0
    with pytest.raises(ValueError, match="Every declared class"):
        dataset.validate()


@pytest.mark.parametrize(
    "mutation", ["length", "label", "features", "split", "names", "float-label", "one-client"]
)
def test_invalid_dataset_schema(dataset, mutation):
    if mutation == "length":
        dataset.y = dataset.y[:-1]
    elif mutation == "label":
        dataset.y[0] = 90
    elif mutation == "features":
        dataset.feature_names[0] = dataset.feature_names[1]
    elif mutation == "split":
        dataset.split[dataset.split == "validation"] = "val"
    elif mutation == "names":
        dataset.class_names[0] = ""
    elif mutation == "float-label":
        dataset.y = dataset.y.astype(float)
    else:
        dataset.subjects[dataset.split == "train"] = "one"
    with pytest.raises(ValueError):
        dataset.validate()


def test_fingerprint_changes_with_data_or_schema(dataset):
    old = dataset.fingerprint()
    dataset.x[0, 0] += 0.01
    assert old != dataset.fingerprint()
    old = dataset.fingerprint()
    dataset.feature_names.reverse()
    assert old != dataset.fingerprint()


def test_deterministic_fixture():
    assert demo_dataset(4).fingerprint() == demo_dataset(4).fingerprint()
    assert demo_dataset(4).fingerprint() != demo_dataset(5).fingerprint()


def test_loaded_complex_features_are_rejected(dataset, tmp_path):
    import json

    from fedhar.storage import write_npz

    path = tmp_path / "complex.npz"
    write_npz(
        path,
        x=dataset.x.astype(complex) + 1j,
        y=dataset.y,
        subjects=dataset.subjects,
        split=dataset.split,
        feature_names=np.array(dataset.feature_names),
        class_names=np.array(dataset.class_names),
        provenance=np.array(json.dumps(dataset.provenance)),
    )
    with pytest.raises(ValueError, match="numeric"):
        Dataset.load(path)


def test_custom_csv_roundtrip(dataset, tmp_path):
    path = tmp_path / "input.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["participant", "split", "label", *dataset.feature_names])
        for x, y, s, split in zip(dataset.x, dataset.y, dataset.subjects, dataset.split):
            writer.writerow([s, split, dataset.class_names[y], *x])
    imported = import_csv(path, tmp_path / "custom.npz")
    assert len(imported.y) == len(dataset.y)
    assert imported.class_names == sorted(dataset.class_names)
    assert imported.provenance["sha256"] == file_sha256(path)


@pytest.mark.parametrize(
    "text",
    [
        "a,b\n1,2\n",
        "participant,split,label,x,x\na,train,yes,1,2\n",
        "participant,split,label,x\na,train,yes,\n",
        "participant,split,label,x\n",
    ],
)
def test_bad_csv_errors(tmp_path, text):
    path = tmp_path / "bad.csv"
    path.write_text(text)
    with pytest.raises(ValueError):
        import_csv(path, tmp_path / "out.npz")


def make_uci_archive(path, nested=False):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("UCI HAR Dataset/features.txt", "1 feature\n2 other\n")
        for part, subjects in (("train", [1, 2, 5]), ("test", [9])):
            prefix = f"UCI HAR Dataset/{part}/"
            z.writestr(prefix + f"X_{part}.txt", "1 2\n" * (6 * len(subjects)))
            z.writestr(prefix + f"y_{part}.txt", "1\n2\n3\n4\n5\n6\n" * len(subjects))
            z.writestr(prefix + f"subject_{part}.txt", "".join(f"{s}\n" * 6 for s in subjects))
        # Must never be extracted.
        z.writestr("../../outside.txt", "do not extract")
    if nested:
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("UCI HAR Dataset.zip", inner.getvalue())
    else:
        path.write_bytes(inner.getvalue())


@pytest.mark.parametrize("nested", [True, False])
def test_prepare_archive_and_checksum(tmp_path, nested):
    archive = tmp_path / "archive.zip"
    make_uci_archive(archive, nested)
    ds = prepare_uci(
        tmp_path / "dataset.npz",
        tmp_path / "cache",
        archive,
        expected_sha256=file_sha256(archive),
        validation_subjects=(5,),
    )
    assert ds.client_ids == ["1", "2"]
    assert ds.rows("validation")[0].shape == (6, 2)
    assert ds.provenance["checksum_verification"] == "caller-supplied"
    assert not (tmp_path / "outside.txt").exists()


def test_bad_checksum_and_missing_archive(tmp_path):
    archive = tmp_path / "archive.zip"
    make_uci_archive(archive)
    with pytest.raises(ValueError, match="SHA-256"):
        prepare_uci(tmp_path / "out.npz", tmp_path, archive, "bad")
    with pytest.raises(ValueError, match="not found"):
        prepare_uci(tmp_path / "out.npz", tmp_path, tmp_path / "missing.zip")


def test_invalid_validation_subject_and_existing_destination(tmp_path):
    archive = tmp_path / "archive.zip"
    make_uci_archive(archive)
    with pytest.raises(ValueError, match="Validation participants"):
        prepare_uci(tmp_path / "out.npz", tmp_path, archive, validation_subjects=(9,))
    (tmp_path / "out.npz").write_text("keep")
    with pytest.raises(ValueError, match="already exists"):
        prepare_uci(tmp_path / "out.npz", tmp_path, archive)
    assert (tmp_path / "out.npz").read_text() == "keep"
