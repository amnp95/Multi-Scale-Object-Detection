import torch.nn as nn
import torchvision.models as models

from src.utils import config

# =============================
# custom 
# =============================
class CustomCNN(nn.Module):
    def __init__(self):
        super().__init__()

        # for each block, the output size is halved and the number of channels is doubled
        # block one is 32x32
        # block two is 16x16
        # block three is 8x8
        
        self.features = nn.Sequential(
            # 1
            nn.Conv2d(3,32,kernel_size=3, padding=1, padding_mode="zeros"),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,stride=2),
            #2
            nn.Conv2d(32,64,kernel_size=3,padding=1,padding_mode="zeros"),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,stride=2), 
            # 3
            nn.Conv2d(64,128,kernel_size=3,padding=1,padding_mode="zeros"),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,stride=2), 
        )
        
        # now we should have 128 channels and 4x4 feature map
        self.classifier = nn.Sequential(
        
            nn.Flatten(),
            nn.Linear(128 *4 *4, 512),
            nn.ReLU(),
            nn.Dropout(0.5 ),
            nn.Linear(512,  config.NUM_CLASSES)
        )

    def forward(self, x):
        x=self.features(x)
        x=self.classifier(x)
        return x

# =============================
# vgg
# =============================
class VGG16Transfer(nn.Module):
    def __init__(self):
        super().__init__()
        
        # downld vgg
        vgg16 = models.vgg16_bn(weights=models.VGG16_BN_Weights.DEFAULT)
        
        self.features =vgg16.features
        # Freeze layers since it is huge model
        for param in self.features.parameters():
            param.requires_grad =False

        # Unfreeze from 30 to the last
        for param in self.features[30:].parameters():
            param.requires_grad= True



        # avg pool 
        self.avgpool=   nn.AdaptiveAvgPool2d( (1, 1))
        self.classifier=nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 512), 
            nn.BatchNorm1d(512), 
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, config.NUM_CLASSES)
        )



    def forward(self, x):
        x=self.features(x)
        x=self.avgpool(x)
        x=self.classifier(x)
        return x


# =============================
# helper functions 
# =============================

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        
        # Main Path: Conv -> BN -> ReLU -> Conv -> BN
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, 
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # The Shortcut (Skip Connection)
        self.shortcut = nn.Sequential()
        
        # If the input and output shapes don't match, we need to resize the shortcut
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        # The Magic Moment: 
        #Adding the original input (x) to the processed output
        out += self.shortcut(x) 
        
        out = self.relu(out)
        return out




# =============================
# wide resnet
# =============================
class WideResNetUnrolled(nn.Module):
    def __init__(self, num_classes=config.NUM_CLASSES, k=2):
        # wide resnet
        super().__init__()

        # In the wide we have very wide filter controleed by the k parameter
        # other things i ssismilar the the custommm cnn
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False),
    
            ResidualBlock(in_channels=16, out_channels=32*k, stride=1),
            ResidualBlock(in_channels=32*k, out_channels=32*k, stride=1),


            ResidualBlock(in_channels=32*k, out_channels= 64*k, stride=2),
            ResidualBlock(in_channels=64*k, out_channels= 64*k, stride=1),
            ResidualBlock(in_channels=64*k, out_channels= 64*k, stride=1),

        
            ResidualBlock(in_channels=64*k, out_channels=128*k, stride=2),
            ResidualBlock(in_channels=128*k, out_channels=128*k, stride=1),
        )

        self.classifier = nn.Sequential(
            nn.BatchNorm2d(128*k),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1,  1)),
            nn.Flatten(),
            nn.Linear(128*k, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


MODEL_CHOICES = {
    "custom_cnn": CustomCNN,
    "vgg16": VGG16Transfer,
    "wide_resnet": WideResNetUnrolled,
    "WideResNet_Unrolled": WideResNetUnrolled,
}

CHECKPOINT_STEMS = {
    "custom_cnn": "custom_cnn",
    "vgg16": "vgg16",
    "wide_resnet": "WideResNet_Unrolled",
    "WideResNet_Unrolled": "WideResNet_Unrolled",
}


def build_model(model_name: str) -> nn.Module:
    """Instantiate a supported model by its public name."""
    try:
        return MODEL_CHOICES[model_name]()
    except KeyError as exc:
        valid = ", ".join(sorted(MODEL_CHOICES))
        raise ValueError(f"Unsupported model '{model_name}'. Expected one of: {valid}.") from exc


