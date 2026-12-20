from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient
import torch

from intent_service.api import create_app
from intent_service.model import encode
from intent_service.pipeline import evaluate, load_artifact, read_csv, train

ROOT = Path(__file__).resolve().parents[1]


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.temp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.temp.name) / 'model.pt'
        with redirect_stdout(io.StringIO()):
            train(ROOT / 'data/train.csv', cls.path, epochs=20)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_model_padding_and_batch_invariance(self):
        model, bundle = load_artifact(self.path)
        with torch.inference_mode():
            single = model(encode(['refund payment'], bundle['vocab']))[0]
            batch = model(encode(['refund payment', 'a longer sentence with many words'], bundle['vocab']))[0]
        torch.testing.assert_close(single, batch)

    def test_resume_matches_uninterrupted_training(self):
        full = Path(self.temp.name) / 'full.pt'
        resumed = Path(self.temp.name) / 'resumed.pt'
        with redirect_stdout(io.StringIO()):
            train(ROOT / 'data/train.csv', full, epochs=4)
            train(ROOT / 'data/train.csv', resumed, epochs=2)
            train(ROOT / 'data/train.csv', resumed, epochs=4, resume=resumed)
        _, a = load_artifact(full)
        _, b = load_artifact(resumed)
        for key in a['model']:
            torch.testing.assert_close(a['model'][key], b['model'][key], rtol=0, atol=0)
        with self.assertRaises(ValueError):
            train(ROOT / 'data/train.csv', resumed, epochs=5, resume=resumed, seed=99)

    def test_heldout_metrics_and_training_reuse_rejected(self):
        metrics = evaluate(self.path, ROOT / 'data/test.csv')
        self.assertGreaterEqual(metrics['accuracy'], 0.66)  # synthetic fixture only
        self.assertEqual(sum(map(sum, metrics['confusion_matrix'])), 9)
        self.assertTrue(0 <= metrics['macro_f1'] <= 1)
        with self.assertRaises(ValueError):
            evaluate(self.path, ROOT / 'data/train.csv')

    def test_api_contract(self):
        with TestClient(create_app(self.path)) as client:
            self.assertEqual(client.get('/health/live').status_code, 200)
            self.assertEqual(client.get('/health/ready').json()['status'], 'ready')
            response = client.post('/predict', json={'texts': ['refund my payment', 'reset my password']})
            self.assertEqual(response.status_code, 200)
            result = response.json()
            self.assertEqual(len(result['model_version']), 16)
            self.assertEqual([item['label'] for item in result['predictions']], ['billing', 'account'])
            for item in result['predictions']:
                self.assertTrue(0 <= item['score'] <= 1)

    def test_invalid_api_inputs(self):
        with TestClient(create_app(self.path)) as client:
            for payload in ({}, {'texts': []}, {'texts': [' ']}, {'texts': ['!!!']},
                            {'texts': ['a' * 4001]}, {'texts': ['hello'] * 33}, {'texts': [4]}):
                with self.subTest(payload_type=str(payload)[:40]):
                    self.assertEqual(client.post('/predict', json=payload).status_code, 422)

    def test_missing_artifact_fails_startup(self):
        with self.assertRaises(FileNotFoundError):
            with TestClient(create_app(Path(self.temp.name) / 'missing.pt')):
                pass

    def test_bad_dataset_rejected(self):
        bad = Path(self.temp.name) / 'bad.csv'
        for text in ('wrong,header\nx,y\n', 'text,label\n,account\n', 'text,label\n!!!,account\n'):
            bad.write_text(text)
            with self.assertRaises(ValueError):
                read_csv(bad)


if __name__ == '__main__':
    unittest.main()
