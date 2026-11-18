from torchvision.datasets import CIFAR10

# Baixa CIFAR-10 para ./data
train_dataset = CIFAR10(
    root="/mnt/d/cifar_dataset/",
    train=True,
    download=True
)

test_dataset = CIFAR10(
    root="/mnt/d/cifar_dataset/",
    train=False,
    download=True
)

print(f"Treino: {len(train_dataset)} imagens")
print(f"Teste : {len(test_dataset)} imagens")
print(f"Classes: {train_dataset.classes}")