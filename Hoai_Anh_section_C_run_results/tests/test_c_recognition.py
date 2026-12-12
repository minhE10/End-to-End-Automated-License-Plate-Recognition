import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from alpr.data.charset import TOKENS
from alpr.interfaces import RuntimeImage
from alpr.pipeline.predict import PlatePipeline
from alpr.recognition.crnn import CRNN, decode


def test_greedy_repeated_character_across_blank():
    a, b = TOKENS.index('A'), TOKENS.index('B')
    path = torch.tensor([[a, a, 0, a, b, b]])
    logits = torch.nn.functional.one_hot(path, num_classes=len(TOKENS)).float()
    assert decode(logits) == ['AAB']


def test_folding_preserves_logits_and_ctc_gradients():
    model = CRNN(batch_norm=True)
    x = torch.randn(2, 1, 32, 160)
    output = model(x)
    assert output.shape == (2, 40, 68)
    loss = torch.nn.CTCLoss(blank=0)(output.transpose(0, 1), torch.tensor([1, 1, 2, 3]),
                                    torch.tensor([40, 40]), torch.tensor([2, 2]))
    loss.backward()
    assert torch.isfinite(loss)
    assert model.cnn[0].weight.grad.norm() > 0
    model.eval()
    frozen = CRNN().eval()
    frozen.load_state_dict(model.inference_state())
    with torch.inference_mode():
        torch.testing.assert_close(frozen(x), model(x), atol=1e-5, rtol=1e-5)


def test_pipeline_opaque_ids_and_threshold():
    class Detector:
        def detect(self, image):
            return [dict(sample_id=image.sample_id, detection_id='box', score=0.5,
                         bbox_xyxy=[1., 0., 5., 3.])]

    class Recognizer:
        def recognize(self, crops):
            crop, = crops
            assert crop.pixels.shape == (3, 4, 3)
            return [dict(text_nfc='AAB', status='ok')]

    pixels = np.zeros((5, 6, 3), dtype=np.uint8)
    pipeline = PlatePipeline(Detector(), Recognizer(), 'smoke')
    for opaque_id in ['one', 'two']:
        result = pipeline.predict(RuntimeImage(opaque_id, pixels))
        assert (result['sample_id'], result['status'], result['text_nfc']) == (opaque_id, 'ok', 'AAB')
    pipeline.threshold = 0.6
    assert pipeline.predict(RuntimeImage('one', pixels))['status'] == 'low_confidence'


def test_kaggle_trainer_matches_local_files(tmp_path):
    root = Path(__file__).resolve().parents[1]
    notebook = json.loads((root / 'notebooks/C_train_ocr.ipynb').read_text(encoding='utf8'))
    for cell, name in zip(notebook['cells'][2:4], ['crnn.py', 'train.py']):
        exec(''.join(cell['source']), {'recognition': tmp_path})
        assert (tmp_path / name).read_text(encoding='utf8') == (
            root / 'src/alpr/recognition' / name).read_text(encoding='utf-8-sig')

