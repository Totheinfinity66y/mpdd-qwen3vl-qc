import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from PIL import Image
import build_mpdd as pipeline


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name).resolve()
        self.root = self.base / 'mpdd'
        for ci, cls in enumerate(pipeline.CLASSES):
            # Exercise both supported layouts.
            train = 'train/good' if ci % 2 else 'train_good'
            good = 'test/good' if ci % 2 else 'test_good'
            for i in range(3):
                self.image(f'{cls}/{train}/{i}.png', (ci * 25 + i, 1, 2))
            self.image(f'{cls}/{good}/0.png', (ci * 25 + 5, 2, 3))
            for i in range(5):
                self.image(f'{cls}/test/scratches/{i}.png', (ci * 25 + i + 10, 3, 4))
                path = self.root / f'{cls}/ground_truth/scratches/{i}_mask.png'
                path.parent.mkdir(parents=True, exist_ok=True)
                mask = Image.new('L', (12, 12))
                mask.putpixel((1, 1), 255)
                mask.save(path)

    def tearDown(self):
        self.tmp.cleanup()

    def image(self, rel, color):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (12, 12), color).save(path)

    def load(self, directory, name):
        return json.loads((directory / name).read_text(encoding='utf-8'))

    def test_pipeline_and_reproducibility(self):
        out, out2 = self.base / 'out', self.base / 'out2'
        counts = pipeline.build(self.root, out, pipeline.COURSE, 42, 3)
        pipeline.build(self.root, out2, pipeline.COURSE, 42, 3)
        self.assertEqual(counts, {'train_normal': 18, 'train_defect': 18, 'holdout_normal': 6, 'holdout_defect': 12, 'sft_per_style': 72})
        for file in out.iterdir():
            self.assertEqual(file.read_bytes(), (out2 / file.name).read_bytes())
        splits = self.load(out, 'splits.json')
        held = self.load(out, 'mpdd_test_holdout.json')
        full = self.load(out, 'mpdd_test_full.json')
        self.assertEqual(len(full), 36)
        self.assertEqual(len(held), 18)
        train_defects = {p for group in splits['defect_groups'].values() for p in group['train']}
        self.assertFalse(set(held) & (train_defects | set(splits['train_good'])))
        self.assertEqual(set(full) - set(held), train_defects)
        desc = pipeline.descriptions(pipeline.COURSE)
        for rel, entry in full.items():
            cls = rel.split('/')[0]
            self.assertTrue((self.root / rel).is_file())
            for template in entry['similar_templates'] + entry['random_templates']:
                self.assertIn(template, splits['train_good'])
                self.assertEqual(template.split('/')[0], cls)
            self.assertEqual(entry['conversation'][0]['Options'], {'A': 'Yes.', 'B': 'No.'})
        for style in ('direct', 'cot_generic', 'cot_prior'):
            entries = self.load(out, f'mpdd_sft_{style}.json')
            for entry in entries:
                text, response = (x['value'] for x in entry['conversations'])
                reference, query = (Path(x) for x in entry['images'])
                rel = query.relative_to(self.root).as_posix()
                cls = rel.split('/')[0]
                self.assertNotIn(rel, held)
                self.assertNotEqual(reference.read_bytes(), query.read_bytes())
                self.assertEqual(text.count('<image>'), 2)
                self.assertIn(desc[cls], text)
                self.assertIn('Question 1: ' + pipeline.question(cls) + ' \nA. Yes.\nB. No.\n', text)
                self.assertEqual(re.findall(r'\b([A-E])\b', response)[-1], 'A' if rel in train_defects else 'B')
                self.assertIn('Picture 1: <image>', text)
                self.assertIn('Picture 2: <image>', text)
                if style != 'direct':
                    self.assertIn('Think step by step', text)
                    self.assertNotIn('annotation', response)
                    self.assertNotIn('dataset labels', response)
                    if rel in train_defects:
                        self.assertIn('upper-left region', response)
                        if style == 'cot_prior':
                            self.assertIn('scratches', response)
        with self.assertRaises(ValueError):
            pipeline.build(self.root, out, pipeline.COURSE, 42, 3)

    def test_cross_split_duplicate_rejected(self):
        cls = pipeline.CLASSES[0]
        shutil.copyfile(self.root / f'{cls}/train_good/0.png', self.root / f'{cls}/test_good/0.png')
        with self.assertRaisesRegex(ValueError, 'Identical image across splits'):
            pipeline.build(self.root, self.base / 'bad', pipeline.COURSE, 42, 3)
        self.assertFalse((self.base / 'bad').exists())

    def test_invalid_masks_rejected(self):
        cls = pipeline.CLASSES[0]
        mask = self.root / f'{cls}/ground_truth/scratches/0_mask.png'
        Image.new('L', (12, 12)).save(mask)
        # All defect masks are validated when used for training; force every one empty.
        for path in self.root.glob('*/ground_truth/*/*'):
            Image.new('L', (12, 12)).save(path)
        with self.assertRaisesRegex(ValueError, 'Empty anomaly mask'):
            pipeline.build(self.root, self.base / 'bad', pipeline.COURSE, 42, 3)
        self.assertFalse((self.base / 'bad').exists())


if __name__ == '__main__':
    unittest.main()
