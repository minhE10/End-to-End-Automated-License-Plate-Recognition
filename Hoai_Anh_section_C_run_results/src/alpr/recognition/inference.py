"""Load a frozen CRNN and recognize pixel-only crops."""
import hashlib
from pathlib import Path

import torch

from alpr.data.charset import charset_record
from alpr.data.preprocessing import PREPROCESS_VERSION, validate_rgb
from alpr.recognition.crnn import CRNN, crop_tensor, decode


class PlateRecognizer:
    def __init__(self, checkpoint, expected_sha256, device='cpu'):
        checkpoint = Path(checkpoint)
        self.digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if self.digest != expected_sha256:
            raise ValueError('Checkpoint checksum mismatch')
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.charset = charset_record()['tokens_sha256']
        expected = dict(format_version=1, architecture_id='crnn-small-v1', charset_sha256=self.charset,
                        time_steps=40, num_classes=68, blank_index=0, input_shape=[1, 32, 160],
                        preprocess_version=PREPROCESS_VERSION, decoder_version='greedy-ctc-v1')
        if any(state.get(k) != v for k, v in expected.items()) or state['variant'] not in ('grayscale', 'clahe'):
            raise ValueError('Incompatible checkpoint metadata')
        self.variant = state['variant']
        self.device = device
        self.model = CRNN().to(device)
        self.model.load_state_dict(state['state_dict'])
        self.model.eval()

    @torch.inference_mode()
    def recognize(self, crops):
        results = []
        for crop in crops:
            result = dict(sample_id=crop.sample_id, crop_id=crop.crop_id, text_nfc='', confidence=None,
                          confidence_kind='mean_greedy_nonblank_maxprob', decoder_version='greedy-ctc-v1',
                          recognizer_checkpoint_sha256=self.digest, charset_sha256=self.charset, status='ocr_error')
            try:
                validate_rgb(crop.pixels)
                x = crop_tensor(crop.pixels, self.variant).unsqueeze(0).to(self.device)
                output = self.model(x)
                scores, ids = output.exp().max(-1)
                text = decode(output)[0]
                result.update(text_nfc=text, status='ok' if text else 'ocr_empty',
                              confidence=scores[ids != 0].mean().item() if text else None)
            except (RuntimeError, ValueError):
                pass
            results.append(result)
        return results

