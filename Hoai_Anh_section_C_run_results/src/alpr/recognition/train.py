"""Train on GT train crops and select the checkpoint by GT dev micro-CER."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from alpr.data.charset import charset_record, encode_text, validate_ctc_target
from alpr.data.loading import resolve_file
from alpr.data.preprocessing import PREPROCESS_VERSION
from alpr.evaluation.metrics import text_metrics
from alpr.recognition.crnn import CRNN, crop_tensor, decode


def dataset(bundle, split, limit, variant):
    rows = [json.loads(line) for line in (bundle / 'annotations' / f'{split}-crops.jsonl').read_text(
        encoding='utf8').splitlines()]
    split_path = bundle / 'split-manifest.json'
    if hashlib.sha256(split_path.read_bytes()).hexdigest() != '64144acff07c9a4bd55fb54d4bb6542258314416b4e9789897a09c5ba5d1d91b':
        raise ValueError('Expected the Version 1 train/dev split manifest')
    members = json.loads(split_path.read_text(encoding='utf8'))['members'][split]
    if sorted(members) != sorted(row['sample_id'] for row in rows):
        raise ValueError(f'{split} crop IDs differ from the split manifest')
    if len(rows) != {'train': 5000, 'dev': 500}[split]:
        raise ValueError(f'Unexpected {split} crop count')
    if limit:
        rows = random.Random(42).sample(rows, limit)
    samples = []
    for row in rows:
        if row['split'] != split or row['crop_kind'] != 'gt_bbox':
            raise ValueError('Unexpected crop annotation')
        target = encode_text(row['plate_text_nfc'])
        validate_ctc_target(target)
        path = resolve_file(bundle, row['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError(f"Crop checksum mismatch for {row['crop_id']}")
        with Image.open(path) as image:
            tensor = crop_tensor(np.asarray(image.convert('RGB')), variant)
        samples.append((tensor, torch.tensor(target), row['plate_text_nfc'], row['sample_id']))
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--variant', choices=['grayscale', 'clahe'], default='grayscale')
    parser.add_argument('--batch-norm', action='store_true',
                        help='Normalize convolution activations during training and fold into the exported weights')
    parser.add_argument('--ctc-init', action='store_true',
                        help='Use He initialization for ReLU convolutions and initialize the CTC blank bias')
    parser.add_argument('--batch-size', type=int, default=64)
    args = parser.parse_args()
    charset = json.loads((args.bundle / 'charset.json').read_text(encoding='utf8'))
    if charset != charset_record():
        raise ValueError('Charset differs from the pinned charset')
    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train = DataLoader(dataset(args.bundle, 'train', 1000 if args.pilot else None, args.variant),
                       batch_size=args.batch_size, shuffle=True)
    dev = DataLoader(dataset(args.bundle, 'dev', 200 if args.pilot else None, args.variant),
                     batch_size=args.batch_size)
    args.output.mkdir(parents=True, exist_ok=False)
    model = CRNN(batch_norm=args.batch_norm).to(device)
    if args.ctc_init:
        with torch.no_grad():
            for layer in model.cnn:
                if isinstance(layer, torch.nn.Conv2d):
                    torch.nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')
                    layer.bias.zero_()
            model.head.bias[0] = 5.0
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.CTCLoss(blank=0, zero_infinity=False)
    config = dict(seed=42, batch_norm=args.batch_norm, ctc_init=args.ctc_init, pilot=args.pilot, variant=args.variant, batch_size=args.batch_size,
                  epochs=2 if args.pilot else 40, patience=5, lr=0.001, torch=str(torch.__version__),
                  device=torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu')
    config_bytes = json.dumps(config, indent=2).encode()
    (args.output / 'config.json').write_bytes(config_bytes)
    best, stale = float('inf'), 0
    for epoch in range(1, config['epochs'] + 1):
        model.train()
        total_loss = 0.
        for x, targets, _, _ in train:
            optimizer.zero_grad()
            output = model(x.to(device))
            loss = criterion(output.transpose(0, 1), targets.flatten().to(device),
                             torch.full((len(x),), output.size(1)), torch.full((len(x),), targets.size(1)))
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite CTC loss')
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(x)
        model.eval()
        records = []
        with torch.inference_mode():
            for x, _, texts, ids in dev:
                for key, pred, truth in zip(ids, decode(model(x.to(device))), texts):
                    records.append(dict(sample_id=key, prediction=pred, truth=truth))
        metrics = text_metrics((r['prediction'], r['truth']) for r in records)
        metrics.update(epoch=epoch, train_loss=total_loss / len(train.dataset))
        print(metrics, flush=True)
        with (args.output / 'history.jsonl').open('a', encoding='utf8') as file:
            print(json.dumps(metrics), file=file)
        if metrics['cer_micro'] < best:
            best, stale = metrics['cer_micro'], 0
            checkpoint = args.output / 'best.pt'
            torch.save(dict(format_version=1, architecture_id='crnn-small-v1', state_dict=model.inference_state(),
                            input_shape=[1, 32, 160], time_steps=40, num_classes=68, blank_index=0,
                            charset_sha256=charset['tokens_sha256'], preprocess_version=PREPROCESS_VERSION,
                            variant=args.variant, decoder_version='greedy-ctc-v1', seed=42, epoch=epoch,
                            config_sha256=hashlib.sha256(config_bytes).hexdigest()), checkpoint)
            (args.output / 'best.sha256').write_text(hashlib.sha256(checkpoint.read_bytes()).hexdigest())
            (args.output / 'best-dev.json').write_text(json.dumps(records, ensure_ascii=False), encoding='utf8')
        else:
            stale += 1
            if stale >= config['patience']:
                break


if __name__ == '__main__':
    main()

