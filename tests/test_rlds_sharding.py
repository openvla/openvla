"""Exercise the OpenVLA reader on small local TFRecords, without loading a policy."""

import tempfile
import unittest
from itertools import islice
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tensorflow_datasets as tfds

from prismatic.vla.datasets import RLDSDataset


class BridgeOrig(tfds.core.GeneratorBasedBuilder, skip_registration=True):
    VERSION = tfds.core.Version("1.0.0")

    def _info(self):
        vector = tfds.features.Tensor(shape=(7,), dtype=np.float32)
        steps = tfds.features.Dataset(
            {
                "action": vector,
                "observation": {"image_0": tfds.features.Image(shape=(8, 8, 3)), "state": vector},
                "language_instruction": tfds.features.Text(),
            }
        )
        return tfds.core.DatasetInfo(builder=self, features=tfds.features.FeaturesDict({"steps": steps}))

    def _split_generators(self, dl_manager):
        return {"train": self._generate_examples()}

    def _generate_examples(self):
        for episode in range(20):
            steps = [
                {
                    "action": np.zeros(7, np.float32),
                    "observation": {"image_0": np.zeros((8, 8, 3), np.uint8), "state": np.full(7, t, np.float32)},
                    "language_instruction": str(episode) if self.labeled else "",
                }
                for t in range(3)  # Bridge drops the first and last step.
            ]
            yield episode, {"steps": steps}


class TestReadShard(unittest.TestCase):
    def prepare(self, labeled=True):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # TFDS otherwise probes GCS for metadata even when generating a local dataset.
        with patch.object(tfds.core.DatasetInfo, "initialize_from_bucket"):
            builder = BridgeOrig(data_dir=self.root)
        builder.labeled = labeled
        builder.download_and_prepare(download_config=tfds.download.DownloadConfig(try_download_gcs=False, num_shards=2))

    def read(self, **kwargs):
        return RLDSDataset(
            self.root,
            "bridge_orig",
            lambda frame: frame["task"]["language_instruction"],
            (8, 8),
            shuffle_buffer_size=1,
            **kwargs,
        )

    def test_partitions_only_training_episodes_and_keeps_global_stats(self):
        self.prepare()
        full = self.read()
        train = set(islice(full, 19))
        self.assertEqual(len(train), 19)  # train[:95%]
        self.assertEqual(len(train | {next(iter(self.read(train=False)))}), 20)

        seen = set()
        for rank, size in enumerate([7, 6, 6]):
            shard = self.read(read_shard=(rank, 3))
            self.assertEqual(len(shard), len(full))
            np.testing.assert_equal(shard.dataset_statistics, full.dataset_statistics)
            ids = list(islice(shard, 2 * size))
            self.assertEqual(len(set(ids[:size])), size)
            self.assertEqual(set(ids[:size]), set(ids[size:]))
            self.assertTrue(seen.isdisjoint(ids))
            seen.update(ids)
        self.assertEqual(seen, train)

    def test_rejects_invalid_or_empty_shards(self):
        self.prepare()
        for shard in [(-1, 2), (2, 2), (0, 0), (0, 20)]:
            with self.subTest(shard=shard), self.assertRaises(ValueError):
                self.read(read_shard=shard)

    def test_rejects_shard_without_labeled_episodes(self):
        self.prepare(labeled=False)
        with self.assertRaisesRegex(ValueError, "No usable frames"):
            self.read(read_shard=(1, 2))
