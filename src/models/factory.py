import timm

MODELS = {
    "resnet50": "resnet50",
    "densenet121": "densenet121",
    "vit_b16": "vit_base_patch16_224",
    "swin_t": "swin_tiny_patch4_window7_224",
}
DEFAULT_LR = {"resnet50": 1e-4, "densenet121": 1e-4, "vit_b16": 3e-5, "swin_t": 5e-5}


def create_model(name, num_classes=14, pretrained=True, drop_rate=0.2):
    return timm.create_model(MODELS.get(name, name), pretrained=pretrained, num_classes=num_classes, drop_rate=drop_rate)
