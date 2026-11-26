"""Seeded training view selection, independent of native augmentation and sampling RNGs."""
import hashlib


def select_draft(seed, epoch, image_id, probability):
    if probability not in (0, .25, .5):
        raise ValueError(f'Unregistered JPEG draft probability: {probability}')
    digest = hashlib.sha256(f'kdg161/jpeg/{seed}/{epoch}/{image_id}'.encode('ascii')).digest()
    return digest[0] < 256 * probability


class DraftValidation:
    """Run the deployment PIL draft transform on the original val files and keep original coordinates."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        import torch
        from quant.pipeline import decode_rtdetr_draft, transform_rtdetr_decoded
        item = self.dataset.images[index]
        data = (self.dataset.root / item['file_name']).read_bytes()
        image, _, (w, h) = transform_rtdetr_decoded(decode_rtdetr_draft(data, self.dataset.size), self.dataset.size)
        if (w, h) != (item['width'], item['height']):
            raise ValueError(f"Unexpected image dimensions: {item['file_name']}")
        return torch.from_numpy(image[0]), {'image_id': torch.tensor(item['id']), 'orig_size': torch.tensor([h, w])}
