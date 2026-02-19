from torchvision import datasets as tv_datasets
from PIL import Image
import numpy as np
import torch

# Create fake dataset similar to tests
class FakeDataset(torch.utils.data.Dataset):
    def __init__(self, train=True, transform=None, size=20):
        np.random.seed(42)
        self.train = train
        self.transform = transform
        self.size = size
        self._images = [Image.fromarray(np.uint8(np.random.rand(28, 28) * 255)) for _ in range(size)]
    def __len__(self):
        return self.size
    def __getitem__(self, idx):
        img = self._images[idx]
        label = idx % 10
        if self.transform is not None:
            img = self.transform(img)
        return img, label

# Factories
def _fake_mnist_factory(root, train, download, transform):
    return FakeDataset(train=train, transform=transform, size=20)

def _fake_emnist_factory(root, split, train, download, transform):
    return FakeDataset(train=train, transform=transform, size=30)

# Monkeypatch datasets
tv_datasets.MNIST = _fake_mnist_factory
tv_datasets.EMNIST = _fake_emnist_factory

from data import get_dataloaders

for ds in ['MNIST', 'EMNIST']:
    print('\nDataset:', ds)
    train_loader, val_loader, test_loader = get_dataloaders(dataset=ds, batch_size=4, num_workers=0, pin_memory=False)
    print('train len dataset:', len(train_loader.dataset))
    print('val len dataset:', len(val_loader.dataset))
    print('test len dataset:', len(test_loader.dataset))
    tb = next(iter(train_loader))
    print('train batch images shape:', tb[0].shape)
    vb = next(iter(val_loader))
    print('val batch images shape:', vb[0].shape)
    tb2 = next(iter(test_loader))
    print('test batch images shape:', tb2[0].shape)

